"""grouped_cv_auc(return_models=True): AUCs unchanged; returned probes reproduce the
fold scores (decision function) exactly; held-out indices partition the rows by group."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from adv_interp.detection.evaluation import grouped_cv_auc


def test_models_reproduce_scores_and_aucs():
    rng = np.random.default_rng(0)
    n = 200
    X = np.concatenate([rng.normal(size=(n, 6)), rng.normal(0.4, 1, size=(n, 6))])
    y = np.r_[np.zeros(n), np.ones(n)]
    g = np.r_[np.arange(n), np.arange(n)]
    a = grouped_cv_auc(X, y, g)
    b = grouped_cv_auc(X, y, g, return_models=True)
    assert a["roc_auc_folds"] == b["roc_auc_folds"]
    seen = np.concatenate([m["test_idx"] for m in b["models"]])
    assert sorted(seen.tolist()) == list(range(2 * n))
    for m in b["models"]:
        te = m["test_idx"]
        assert len(set(g[te]) & set(np.delete(g, te))) == 0       # no group straddles
        tr = np.setdiff1d(np.arange(2 * n), te)
        sc = StandardScaler().fit(X[tr])
        ref = LogisticRegression(max_iter=1000).fit(sc.transform(X[tr]), y[tr])
        ours = ((X[te] - m["mean"]) / m["scale"]) @ m["coef"] + m["intercept"]
        np.testing.assert_allclose(ours, ref.decision_function(sc.transform(X[te])), atol=1e-10)
