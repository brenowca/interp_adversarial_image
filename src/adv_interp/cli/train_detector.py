from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple, Iterable

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from adv_interp.config import load_config
from adv_interp.detection.detectors import LogisticDetector, MLPDetector
from adv_interp.detection.metrics import compute_basic_metrics
from adv_interp.utils.logging import setup_logger
from adv_interp.utils.paths import create_run_dir


def _infer_labels_from_path(path: Path, length: int, clean_tokens: Iterable[str]) -> torch.Tensor:
    name = path.parent.name.lower()
    is_clean = any(tok in name for tok in clean_tokens)
    value = 0 if is_clean else 1
    return torch.full((length,), value, dtype=torch.float32)


def _load_latents(latents_dir: Path, clean_tokens: Iterable[str]) -> Tuple[torch.Tensor, torch.Tensor]:
    latents: List[torch.Tensor] = []
    labels: List[torch.Tensor] = []
    pt_files = sorted(latents_dir.rglob("*.pt"))
    for pt_file in pt_files:
        data = torch.load(pt_file, map_location="cpu")
        if "latents" not in data:
            continue
        lat = data["latents"]
        latents.append(lat)

        if "labels" in data and data["labels"].ndim == 1 and data["labels"].unique().numel() <= 2:
            labels.append(data["labels"].float())
        else:
            labels.append(_infer_labels_from_path(pt_file, lat.shape[0], clean_tokens))

    if not latents or not labels:
        raise RuntimeError(f"No latents/labels found in {latents_dir}")
    return torch.cat(latents, dim=0), torch.cat(labels, dim=0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train detectors on SAE latents")
    parser.add_argument("--config", required=True, help="Base config path")
    parser.add_argument(
        "--detector-type",
        default="logistic",
        choices=["logistic", "mlp"],
        help="Detector architecture",
    )
    parser.add_argument(
        "--latents-dir", required=True, help="Directory with SAE latents (torch saved)"
    )
    parser.add_argument(
        "--output", type=str, default=None, help="Optional output directory"
    )
    parser.add_argument(
        "--clean-substrings",
        type=str,
        default="clean",
        help="Comma-separated substrings that indicate clean samples when inferring labels from folder names.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    run_dir = (
        Path(args.output)
        if args.output
        else create_run_dir(
            getattr(cfg, "output_root", "outputs/runs"), prefix="detector"
        )
    )
    logger = setup_logger(run_dir, "train_detector")

    clean_tokens = [tok.strip().lower() for tok in args.clean_substrings.split(",") if tok.strip()]
    latents, labels = _load_latents(Path(args.latents_dir), clean_tokens)
    input_dim = latents.shape[-1]

    if args.detector_type == "mlp":
        detector = MLPDetector(
            input_dim=input_dim, hidden_dim=getattr(cfg.detector, "hidden_dim", 256)
        )
    else:
        detector = LogisticDetector(input_dim=input_dim)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    detector.to(device)

    dataset = TensorDataset(latents, labels)
    loader = DataLoader(
        dataset, batch_size=getattr(cfg.detector, "batch_size", 256), shuffle=True
    )
    optimizer = torch.optim.Adam(
        detector.parameters(), lr=getattr(cfg.detector, "lr", 1e-3)
    )

    for epoch in range(getattr(cfg.detector, "epochs", 5)):
        for x, y in loader:
            x, y = x.to(device), y.float().to(device)
            optimizer.zero_grad()
            logits = detector(x)
            loss = F.binary_cross_entropy_with_logits(logits, y)
            loss.backward()
            optimizer.step()
        logger.info("Epoch %s | loss=%.4f", epoch, loss.item())

    torch.save(detector.state_dict(), run_dir / "detector.pt")
    logger.info("Saved detector to %s", run_dir)

    metrics = compute_basic_metrics(detector(latents.to(device)).detach().cpu(), labels)
    torch.save(metrics, run_dir / "metrics.pt")
    logger.info("Metrics: %s", metrics)


if __name__ == "__main__":
    main()
