from __future__ import annotations

import argparse
from pathlib import Path

import torch

from adv_interp.config import load_config
from adv_interp.detection.detectors import LogisticDetector, MLPDetector
from adv_interp.detection.metrics import compute_basic_metrics
from adv_interp.utils.logging import setup_logger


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
    args = parser.parse_args()

    cfg = load_config(args.config)
    run_dir = Path(args.output) if args.output else Path(args.latents).parent
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(run_dir, "evaluate_detector")

    latents_data = torch.load(args.latents, map_location="cpu")
    latents = latents_data["latents"]
    labels = latents_data["labels"]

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
    metrics = compute_basic_metrics(logits, labels)
    torch.save(metrics, run_dir / "eval_metrics.pt")
    try:
        import yaml
        with (run_dir / "eval_metrics.yaml").open("w", encoding="utf-8") as f:
            yaml.safe_dump(metrics, f)
    except Exception:
        pass
    logger.info("Evaluation metrics: %s", metrics)


if __name__ == "__main__":
    main()
