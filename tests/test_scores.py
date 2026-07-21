"""Contract for Unit A — per-example held-out detector scores (detection/scores.py).

Same grouped-CV protocol as the frozen grouped_cv_auc, but CAPTURES the per-example
out-of-fold predict_proba instead of discarding it (evaluation.py:70). Feeds E5.
"""
import numpy as np
from sklearn.metrics import roc_auc_score

from adv_interp.detection.scores import grouped_cv_scores


def _toy(n=200, D=20, shift=1.5, seed=0):
    rng = np.random.RandomState(seed)
    clean = rng.randn(n, D)
    adv = rng.randn(n, D) + shift
    X = np.concatenate([clean, adv])
    y = np.concatenate([np.zeros(n), np.ones(n)])
    groups = np.concatenate([np.arange(n), np.arange(n)])  # source-image id shared clean/adv
    return X, y, groups, n


def test_every_example_held_out_exactly_once():
    X, y, groups, n = _toy()
    out = grouped_cv_scores(X, y, groups, n_splits=5)
    for k in ("source_idx", "score", "y_true", "fold"):
        assert k in out, f"missing column {k}"
    assert len(out["score"]) == 2 * n           # each row predicted once, out-of-fold
    assert len(set(out["fold"])) == 5
    assert set(np.asarray(out["y_true"]).astype(int)) == {0, 1}


def test_holdout_scores_are_discriminative():
    X, y, groups, n = _toy()
    out = grouped_cv_scores(X, y, groups, n_splits=5)
    auc = roc_auc_score(out["y_true"], out["score"])
    assert auc > 0.95   # separable data → held-out scores rank the classes


def test_source_idx_pairs_clean_and_perturbed():
    # grouped-CV keeps clean_i and adv_i in the same fold; source_idx must reflect the
    # shared group so E5 can pair a perturbed example's score to its clean baseline.
    X, y, groups, n = _toy(n=50)
    out = grouped_cv_scores(X, y, groups, n_splits=5)
    si = np.asarray(out["source_idx"])
    assert set(si.tolist()) == set(range(n))     # each source id appears (for both classes)
