from __future__ import annotations

from typing import Dict

import torch

try:
    from sklearn import metrics as sk_metrics
except Exception:  # pragma: no cover
    sk_metrics = None


def compute_basic_metrics(
    logits: torch.Tensor, labels: torch.Tensor
) -> Dict[str, float]:
    """Compute ROC-AUC, PR-AUC, and accuracy for detector outputs."""
    probs = torch.sigmoid(logits).detach().cpu()
    labels_cpu = labels.detach().cpu()

    metrics: Dict[str, float] = {}
    if sk_metrics is None:
        metrics["roc_auc"] = float("nan")
        metrics["pr_auc"] = float("nan")
    else:
        metrics["roc_auc"] = sk_metrics.roc_auc_score(labels_cpu, probs)
        precision, recall, _ = sk_metrics.precision_recall_curve(labels_cpu, probs)
        metrics["pr_auc"] = sk_metrics.auc(recall, precision)

    preds = (probs > 0.5).float()
    metrics["accuracy"] = float((preds == labels_cpu).float().mean())
    return metrics
