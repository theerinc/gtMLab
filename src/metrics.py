import numpy as np
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score


def precision_at_top(y, p, frac=0.10):
    k = max(1, int(round(frac * len(y))))
    idx = np.argsort(-p, kind="stable")[:k]
    return float(np.mean(y[idx]))


def all_metrics(y, p):
    return {
        "accuracy": accuracy_score(y, (p >= 0.5).astype(int)),
        "log_loss": log_loss(y, np.clip(p, 1e-12, 1 - 1e-12)),
        "roc_auc": roc_auc_score(y, p),
        "precision@10%": precision_at_top(y, p, 0.10),
    }


def permutation_importance(predict, X, y, groups, n_repeats=20, seed=0):
    """AUC drop when all columns of one original feature are shuffled together."""
    rng = np.random.default_rng(seed)
    base = roc_auc_score(y, predict(X))
    out = {}
    for g in dict.fromkeys(groups):
        cols = [i for i, gg in enumerate(groups) if gg == g]
        drops = []
        for _ in range(n_repeats):
            Xp = X.copy()
            perm = rng.permutation(len(y))
            Xp[:, cols] = X[perm][:, cols]
            drops.append(base - roc_auc_score(y, predict(Xp)))
        out[g] = (float(np.mean(drops)), float(np.std(drops)))
    return out
