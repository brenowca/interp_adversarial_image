from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from adv_interp.config import load_config
from adv_interp.detection.detectors import LogisticDetector, MLPDetector
from adv_interp.detection.metrics import compute_basic_metrics
from adv_interp.utils.logging import setup_logger
from adv_interp.utils.paths import create_run_dir


def _load_latents(latents_dir: Path) -> Tuple[torch.Tensor, torch.Tensor]:
    latents: List[torch.Tensor] = []
    labels: List[torch.Tensor] = []
    for pt_file in sorted(latents_dir.glob("*.pt")):
        data = torch.load(pt_file, map_location="cpu")
        latents.append(data["latents"])
        labels.append(data["labels"])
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

    latents, labels = _load_latents(Path(args.latents_dir))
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
