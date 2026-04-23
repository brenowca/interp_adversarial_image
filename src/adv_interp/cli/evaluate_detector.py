from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, List

import torch

from adv_interp.config import load_config
from adv_interp.detection.detectors import LogisticDetector, MLPDetector
from adv_interp.detection.metrics import compute_basic_metrics
from adv_interp.utils.logging import setup_logger


def _infer_labels_from_path(path: Path, length: int, clean_tokens: Iterable[str]) -> torch.Tensor:
    name = path.parent.name.lower()
    is_clean = any(tok in name for tok in clean_tokens)
    value = 0 if is_clean else 1
    return torch.full((length,), value, dtype=torch.float32)


def _load_latents_and_labels(latents_path: Path, clean_tokens: Iterable[str]) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """
    Returns (latents, labels, labels_binary_flag).
    If latents_path is a directory, recursively load all .pt files and infer labels when missing or non-binary.
    """
    if latents_path.is_file():
        data = torch.load(latents_path, map_location="cpu")
        latents = data["latents"]
        labels = data.get("labels")
        labels_binary = labels is not None and labels.ndim == 1 and labels.unique().numel() <= 2
        if labels is None:
            labels = _infer_labels_from_path(latents_path, latents.shape[0], clean_tokens)
            labels_binary = True
        return latents, labels, labels_binary

    latents_list: List[torch.Tensor] = []
    labels_list: List[torch.Tensor] = []
    labels_binary = True
    pt_files = sorted(latents_path.rglob("*.pt"))
    for pt_file in pt_files:
        data = torch.load(pt_file, map_location="cpu")
        if "latents" not in data:
            continue
        lat = data["latents"]
        latents_list.append(lat)
        if "labels" in data and data["labels"].ndim == 1 and data["labels"].unique().numel() <= 2:
            labels_list.append(data["labels"].float())
        else:
            labels_list.append(_infer_labels_from_path(pt_file, lat.shape[0], clean_tokens))
        if labels_list[-1].unique().numel() > 2:
            labels_binary = False

    if not latents_list:
        raise RuntimeError(f"No latents found under {latents_path}")

    return torch.cat(latents_list, dim=0), torch.cat(labels_list, dim=0), labels_binary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate detectors on held-out latents"
    )
    parser.add_argument("--config", required=True, help="Base config path")
    parser.add_argument("--latents", required=True, help="Path to latents .pt file")
    parser.add_argument("--detector", required=True, help="Path to detector weights")
    parser.add_argument(
        "--detector-type", choices=["logistic", "mlp"], default="logistic"
    )
    parser.add_argument(
        "--output", type=str, default=None, help="Optional output directory for metrics/logs"
    )
    parser.add_argument(
        "--clean-substrings",
        type=str,
        default="clean",
        help="Comma-separated substrings that indicate clean samples when inferring labels from folder names.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    run_dir = Path(args.output) if args.output else Path(args.latents).parent
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(run_dir, "evaluate_detector")

    clean_tokens = [tok.strip().lower() for tok in args.clean_substrings.split(",") if tok.strip()]
    latents, labels, labels_binary = _load_latents_and_labels(Path(args.latents), clean_tokens)

    input_dim = latents.shape[-1]
    if args.detector_type == "mlp":
        detector = MLPDetector(
            input_dim=input_dim, hidden_dim=getattr(cfg.detector, "hidden_dim", 256)
        )
    else:
        detector = LogisticDetector(input_dim=input_dim)
    detector.load_state_dict(torch.load(args.detector, map_location="cpu"))
    detector.eval()

    logits = detector(latents)
    if not labels_binary or labels.unique().numel() > 2:
        metrics = {"roc_auc": float("nan"), "pr_auc": float("nan"), "accuracy": float("nan")}
        logger.warning("Labels are not binary; ROC/PR undefined. Provide binary labels or clean/attack-separated latents.")
    else:
        metrics = compute_basic_metrics(logits, labels)
    torch.save(metrics, run_dir / "eval_metrics.pt")
    # Always persist metrics as JSON too (consumed by pipeline tests and notebooks).
    import json
    metrics_serializable = {k: (float(v) if v is not None else None) for k, v in metrics.items()}
    with (run_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics_serializable, f, indent=2)
    try:
        import yaml
        with (run_dir / "eval_metrics.yaml").open("w", encoding="utf-8") as f:
            yaml.safe_dump(metrics, f)
    except Exception:
        pass
    logger.info("Evaluation metrics: %s", metrics)


if __name__ == "__main__":
    main()
