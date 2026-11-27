import numpy as np
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score, average_precision_score


def precision_at_top(y, p, frac=0.10):
    k = max(1, int(round(frac * len(y))))
    idx = np.argsort(-p, kind="stable")[:k]
    return float(np.mean(y[idx]))


def all_metrics(y, p):
    prec10 = precision_at_top(y, p, 0.10)
    return {
        "accuracy": float(accuracy_score(y, (p >= 0.5).astype(int))),
        "log_loss": float(log_loss(y, np.clip(p, 1e-12, 1 - 1e-12))),
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "precision@10%": prec10,
        "lift@10%": prec10 / float(np.mean(y)),
    }


def permutation_importance(predict, X, y, groups, n_repeats=10, seed=0, score=roc_auc_score):
    """Score drop when all columns of one original feature are shuffled together."""
    rng = np.random.default_rng(seed)
    base = score(y, predict(X))
    out = {}
    for g in dict.fromkeys(groups):
        cols = [i for i, gg in enumerate(groups) if gg == g]
        drops = []
        for _ in range(n_repeats):
            Xp = X.copy()
            Xp[:, cols] = X[rng.permutation(len(y))][:, cols]
            drops.append(base - score(y, predict(Xp)))
        out[g] = (float(np.mean(drops)), float(np.std(drops)))
    return out
