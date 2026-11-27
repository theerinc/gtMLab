"""Shared pipeline: split, scale, tune, gradcheck, train NN + LR, metrics, figures."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve, precision_recall_curve

from . import nn, gradcheck, landscape, metrics

plt.rcParams.update({"figure.dpi": 130, "font.size": 9})


def stratified_split(y, frac=0.7, seed=7):
    rng = np.random.default_rng(seed)
    tr, va = [], []
    for c in (0, 1):
        idx = rng.permutation(np.where(y == c)[0]); k = int(frac * len(idx))
        tr += list(idx[:k]); va += list(idx[k:])
    return np.array(sorted(tr)), np.array(sorted(va))


def standardize(X, tr, num_idx):
    mu, sd = X[tr][:, num_idx].mean(0), X[tr][:, num_idx].std(0)
    Xs = X.copy(); Xs[:, num_idx] = (X[:, num_idx] - mu) / sd
    return Xs, mu, sd


def tune(Xtr, ytr, grid_hidden, grid_l2, lr, epochs, seed=11):
    """Pick (hidden, l2) by log loss on an inner 75/25 split of the TRAINING rows only."""
    a, b = stratified_split(ytr, 0.75, seed)
    rows = []
    for h in grid_hidden:
        for l2 in grid_l2:
            P = nn.init_params(Xtr.shape[1], h, 0)
            P, _, _, _ = nn.train_gd(P, Xtr[a], ytr[a], Xtr[b], ytr[b], lr=lr, epochs=epochs, l2=l2, record=False)
            rows.append((h, l2, metrics.all_metrics(ytr[b], nn.forward(P, Xtr[b])[0])["log_loss"]))
    best = min(rows, key=lambda r: r[2])
    return best[0], best[1], rows


def run(name, X, y, names, groups, num_idx, fig_dir, lr=0.5, epochs=3000,
        grid_hidden=(4, 8, 16), grid_l2=(1e-3, 1e-2, 3e-2), log=print, split=None):
    os.makedirs(fig_dir, exist_ok=True)
    tr, va = split if split is not None else stratified_split(y)
    Xs, mu, sd = standardize(X, tr, num_idx)
    Xtr, Xva, ytr, yva = Xs[tr], Xs[va], y[tr], y[va]
    n_in = X.shape[1]

    h, l2, tune_rows = tune(Xtr, ytr, grid_hidden, grid_l2, lr, epochs)
    log(f"[{name}] tuning on inner train split -> hidden={h} l2={l2}")

    rel, mx, npar = gradcheck.gradcheck(Xtr[:300], ytr[:300], n_hidden=h, l2=l2)
    status = "PASS" if rel < 1e-6 else "FAIL"
    log(f"[{name}] gradcheck params={npar} relative_error={rel:.3e} max_abs_diff={mx:.3e} -> {status}")
    assert rel < 1e-6, "gradient check failed"

    params = nn.init_params(n_in, h, seed=0)
    params, snaps, tr_hist, va_hist = nn.train_gd(params, Xtr, ytr, Xva, yva, lr=lr, epochs=epochs, l2=l2)
    nn_pred = lambda Z: nn.forward(params, Z)[0]
    a, b = stratified_split(ytr, 0.75, 11)
    lr_rows = []
    for C in (0.01, 0.1, 1.0, 10.0, 100.0, 1e4):
        m = LogisticRegression(C=C, max_iter=10000).fit(Xtr[a], ytr[a])
        lr_rows.append((C, metrics.all_metrics(ytr[b], m.predict_proba(Xtr[b])[:, 1])["log_loss"]))
    best_C = min(lr_rows, key=lambda r: r[1])[0]
    log(f"[{name}] LR tuning on inner train split -> C={best_C}")
    lrm = LogisticRegression(C=best_C, max_iter=10000).fit(Xtr, ytr)
    lr_pred = lambda Z: lrm.predict_proba(Z)[:, 1]

    res = {"NN": metrics.all_metrics(yva, nn_pred(Xva)), "LR": metrics.all_metrics(yva, lr_pred(Xva))}
    tr_res = {"NN": metrics.all_metrics(ytr, nn_pred(Xtr)), "LR": metrics.all_metrics(ytr, lr_pred(Xtr))}
    log(f"[{name}] validation n={len(yva)} positives={int(yva.sum())} base rate={yva.mean():.4f}")
    for m, r in res.items():
        log("   %-3s " % m + "  ".join(f"{k}={v:.4f}" for k, v in r.items()))

    rng = np.random.default_rng(123)
    pn, pr_ = nn_pred(Xva), lr_pred(Xva)
    diffs = []
    for _ in range(1000):
        i = rng.integers(0, len(yva), len(yva))
        if yva[i].min() == yva[i].max():
            continue
        diffs.append(metrics.roc_auc_score(yva[i], pn[i]) - metrics.roc_auc_score(yva[i], pr_[i]))
    ci = (float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5)))
    log(f"[{name}] ROC AUC diff NN-LR={res['NN']['roc_auc']-res['LR']['roc_auc']:+.4f} bootstrap 95% CI [{ci[0]:+.4f}, {ci[1]:+.4f}]")

    final, dirs, coords, evr = landscape.pca_directions(snaps)
    A, B, Z = landscape.loss_grid(final, dirs, coords, Xtr, ytr, n_in, h, l2, res=41)
    pl = landscape.path_loss(final, dirs, coords, Xtr, ytr, n_in, h, l2)
    log(f"[{name}] PCA explained variance PC1={evr[0]:.4f} PC2={evr[1]:.4f} total={evr[:2].sum():.4f}")

    pi_nn = metrics.permutation_importance(nn_pred, Xva, yva, groups)
    pi_lr = metrics.permutation_importance(lr_pred, Xva, yva, groups)

    # ---- figures ----
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(tr_hist, label="NN train (BCE + L2)"); ax.plot(va_hist, label="NN validation (BCE + L2)")
    ax.axhline(tr_res["LR"]["log_loss"], ls="--", c="gray", label="LR train log loss")
    ax.axhline(res["LR"]["log_loss"], ls=":", c="k", label="LR validation log loss")
    ax.set_xlabel("GD step (full batch)"); ax.set_ylabel("loss"); ax.set_title(f"Loss curves ({name})")
    ax.set_ylim(min(tr_hist.min(), res["LR"]["log_loss"]) * 0.9, np.percentile(tr_hist, 99))
    ax.legend(); fig.tight_layout(); fig.savefig(f"{fig_dir}/loss_curves.png"); plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(10, 4.5))
    for lab, p in [("NN", nn_pred(Xva)), ("LR", lr_pred(Xva))]:
        fpr, tpr, _ = roc_curve(yva, p); axs[0].plot(fpr, tpr, label=f"{lab} (ROC AUC={res[lab]['roc_auc']:.3f})")
        pr, rc, _ = precision_recall_curve(yva, p); axs[1].plot(rc, pr, label=f"{lab} (PR AUC={res[lab]['pr_auc']:.3f})")
    axs[0].plot([0, 1], [0, 1], "k--", lw=0.8); axs[0].set_xlabel("FPR"); axs[0].set_ylabel("TPR"); axs[0].set_title("ROC (validation)")
    axs[1].axhline(yva.mean(), c="k", ls="--", lw=0.8, label=f"base rate {yva.mean():.3f}")
    axs[1].set_xlabel("Recall"); axs[1].set_ylabel("Precision"); axs[1].set_title("Precision-Recall (validation)")
    for a in axs: a.legend()
    fig.tight_layout(); fig.savefig(f"{fig_dir}/roc_pr_curves.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 5))
    cs = ax.contourf(A, B, Z, levels=40, cmap="viridis"); fig.colorbar(cs, label="train loss")
    ax.contour(A, B, Z, levels=20, colors="white", linewidths=0.4, alpha=0.5)
    ax.plot(coords[:, 0], coords[:, 1], "r-", lw=1.5, label="GD path (projected)")
    ax.plot(*coords[0], "wo", ms=7, mec="k", label="start"); ax.plot(*coords[-1], "r*", ms=13, mec="k", label="final")
    ax.set_xlabel(f"PC1 ({evr[0]*100:.1f}% var)"); ax.set_ylabel(f"PC2 ({evr[1]*100:.1f}% var)")
    ax.set_title(f"Loss landscape, PCA plane of GD path ({name})"); ax.legend(loc="best")
    fig.tight_layout(); fig.savefig(f"{fig_dir}/landscape_contour.png"); plt.close(fig)

    fig = plt.figure(figsize=(7.5, 5.5)); ax = fig.add_subplot(111, projection="3d")
    AA, BB = np.meshgrid(A, B)
    ax.plot_surface(AA, BB, Z, cmap="viridis", alpha=0.6, linewidth=0)
    ax.plot(coords[:, 0], coords[:, 1], pl, "r-", lw=2.5, label="GD path", zorder=10)
    ax.scatter(*coords[0], pl[0], c="w", edgecolors="k", s=40); ax.scatter(*coords[-1], pl[-1], c="r", marker="*", s=120)
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.set_zlabel("train loss"); ax.view_init(40, -50)
    ax.set_title(f"Loss surface + GD path ({name})"); ax.legend()
    fig.tight_layout(); fig.savefig(f"{fig_dir}/landscape_surface3d.png"); plt.close(fig)

    return {
        "tr": tr, "va": va, "sd": sd, "lr_model": lrm, "params": params, "names": names,
        "summary": {
            "n": int(len(y)), "positives": int(y.sum()), "positive_rate": float(y.mean()),
            "n_train": int(len(tr)), "n_val": int(len(va)), "val_positives": int(yva.sum()),
            "config": {"hidden": int(h), "l2": float(l2), "lr": lr, "epochs": epochs, "n_inputs": int(n_in)},
            "lr_C": float(best_C), "lr_tuning_inner_split_logloss": [[float(c), float(v)] for c, v in lr_rows],
            "tuning_inner_split_logloss": [[int(a), float(b), float(c)] for a, b, c in tune_rows],
            "gradcheck": {"relative_error": float(rel), "max_abs_diff": float(mx), "n_params": int(npar), "status": status},
            "validation_metrics": res, "auc_diff_nn_minus_lr_bootstrap95": ci, "train_metrics": tr_res,
            "nn_final_loss": {"train": float(tr_hist[-1]), "val": float(va_hist[-1])},
            "pca_explained_variance": [float(v) for v in evr[:5]],
            "permutation_importance_auc_drop": {"NN": pi_nn, "LR": pi_lr},
        },
    }
