"""Tek komutla her seyi uretir / Builds everything with one command: python main.py"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression

from src import data, nn, gradcheck, landscape, metrics

ROOT = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(ROOT, "figures"); os.makedirs(FIG, exist_ok=True)
os.makedirs(os.path.join(ROOT, "data"), exist_ok=True)
N_HIDDEN, LR, EPOCHS, L2, SPLIT_SEED = 8, 0.3, 1500, 1e-2, 7


def main():
    # 1) data
    csv = os.path.join(ROOT, "data", "synthetic_leads.csv")
    data.save_csv(data.generate(), csv)
    d = data.load_csv(csv)
    X, names, groups = data.design_matrix(d)
    y = d["converted"].astype(float)
    print(f"[data] {len(y)} SYNTHETIC leads, {X.shape[1]} columns after one-hot, positive rate {y.mean():.3f}")

    # 2) split 70/30 (stratified), standardize numeric columns with TRAIN stats only
    rng = np.random.default_rng(SPLIT_SEED)
    tr, va = [], []
    for c in (0, 1):
        idx = rng.permutation(np.where(y == c)[0]); k = int(0.7 * len(idx))
        tr += list(idx[:k]); va += list(idx[k:])
    tr, va = np.array(sorted(tr)), np.array(sorted(va))
    num_idx = [names.index(k) for k in data.NUMERIC]
    mu, sd = X[tr][:, num_idx].mean(0), X[tr][:, num_idx].std(0)
    Xs = X.copy(); Xs[:, num_idx] = (X[:, num_idx] - mu) / sd
    Xtr, Xva, ytr, yva = Xs[tr], Xs[va], y[tr], y[va]
    n_in = X.shape[1]

    # 3) gradient check
    rel, mx, npar = gradcheck.gradcheck(Xtr[:200], ytr[:200], n_hidden=N_HIDDEN, l2=L2)
    status = "PASS" if rel < 1e-6 else "FAIL"
    print(f"[gradcheck] params={npar} relative_error={rel:.3e} max_abs_diff={mx:.3e} -> {status}")
    assert rel < 1e-6

    # 4) train NN with full-batch GD
    params = nn.init_params(n_in, N_HIDDEN, seed=0)
    params, snaps, tr_hist, va_hist = nn.train_gd(params, Xtr, ytr, Xva, yva, lr=LR, epochs=EPOCHS, l2=L2)
    print(f"[nn] snapshots={snaps.shape} final train loss={tr_hist[-1]:.4f} val loss={va_hist[-1]:.4f}")
    nn_pred = lambda Z: nn.forward(params, Z)[0]

    # 5) logistic regression baseline (scikit-learn)
    lr = LogisticRegression(C=1e4, max_iter=5000).fit(Xtr, ytr)
    lr_pred = lambda Z: lr.predict_proba(Z)[:, 1]

    res = {"NN (2-layer, NumPy)": metrics.all_metrics(yva, nn_pred(Xva)),
           "Logistic Regression (sklearn)": metrics.all_metrics(yva, lr_pred(Xva))}
    tr_res = {"NN": metrics.all_metrics(ytr, nn_pred(Xtr)), "LR": metrics.all_metrics(ytr, lr_pred(Xtr))}
    base_rate = yva.mean()
    print(f"[metrics] validation set n={len(yva)}, base rate={base_rate:.3f}")
    for m, r in res.items():
        print("  %-30s " % m + "  ".join(f"{k}={v:.4f}" for k, v in r.items()))

    # 6) loss landscape
    final, dirs, coords, evr = landscape.pca_directions(snaps)
    A, B, Z = landscape.loss_grid(final, dirs, coords, Xtr, ytr, n_in, N_HIDDEN, L2)
    pl = landscape.path_loss(final, dirs, coords, Xtr, ytr, n_in, N_HIDDEN, L2)
    print(f"[pca] explained variance PC1={evr[0]:.4f} PC2={evr[1]:.4f} total={evr[:2].sum():.4f}")

    # 7) importances
    pi_nn = metrics.permutation_importance(nn_pred, Xva, yva, groups)
    pi_lr = metrics.permutation_importance(lr_pred, Xva, yva, groups)

    # true weights on the same scale as the LR design (numeric: per 1 train-std)
    w = data.TRUE_WEIGHTS
    true_lin = {"log_employees": w["log_employees"] * sd[0],
                "job_posts_90d": w["job_posts_90d"] * sd[1],
                "tech_fit": w["tech_fit"] * sd[2],
                "recent_funding": w["recent_funding"]}
    for c in data.CATS:
        for lv in data.CATS[c][1:]:
            true_lin[f"{c}={lv}"] = w[c][lv]

    # ---------- figures ----------
    plt.rcParams.update({"figure.dpi": 130, "font.size": 9})
    lr_tr_ll, lr_va_ll = tr_res["LR"]["log_loss"], res["Logistic Regression (sklearn)"]["log_loss"]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(tr_hist, label="NN train (BCE + L2)"); ax.plot(va_hist, label="NN validation")
    ax.axhline(lr_tr_ll, ls="--", c="gray", label="LR train (final)")
    ax.axhline(lr_va_ll, ls=":", c="k", label="LR validation (final)")
    ax.set_xlabel("GD step (full batch)"); ax.set_ylabel("loss"); ax.set_title("Loss curves (synthetic data)")
    ax.legend(); fig.tight_layout(); fig.savefig(f"{FIG}/loss_curves.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 5))
    cs = ax.contourf(A, B, Z, levels=40, cmap="viridis"); fig.colorbar(cs, label="train loss")
    ax.contour(A, B, Z, levels=20, colors="white", linewidths=0.4, alpha=0.5)
    ax.plot(coords[:, 0], coords[:, 1], "r.-", ms=2, lw=1, label="GD path (projected)")
    ax.plot(*coords[0], "wo", ms=7, mec="k", label="start"); ax.plot(*coords[-1], "r*", ms=13, mec="k", label="final")
    ax.set_xlabel(f"PC1 ({evr[0]*100:.1f}% var)"); ax.set_ylabel(f"PC2 ({evr[1]*100:.1f}% var)")
    ax.set_title("Loss landscape on PCA plane of GD trajectory"); ax.legend(loc="best")
    fig.tight_layout(); fig.savefig(f"{FIG}/landscape_contour.png"); plt.close(fig)

    fig = plt.figure(figsize=(7.5, 5.5)); ax = fig.add_subplot(111, projection="3d")
    AA, BB = np.meshgrid(A, B)
    ax.plot_surface(AA, BB, Z, cmap="viridis", alpha=0.75, linewidth=0, antialiased=True)
    ax.plot(coords[:, 0], coords[:, 1], pl + 0.005, "r-", lw=2, label="GD path")
    ax.scatter(*coords[0], pl[0], c="w", edgecolors="k", s=40); ax.scatter(*coords[-1], pl[-1], c="r", marker="*", s=120)
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.set_zlabel("train loss"); ax.view_init(35, -60)
    ax.set_title("Loss surface + GD path"); ax.legend()
    fig.tight_layout(); fig.savefig(f"{FIG}/landscape_surface3d.png"); plt.close(fig)

    from sklearn.metrics import roc_curve
    fig, ax = plt.subplots(figsize=(5, 5))
    for lab, p in [("NN", nn_pred(Xva)), ("LR", lr_pred(Xva))]:
        fpr, tpr, _ = roc_curve(yva, p)
        ax.plot(fpr, tpr, label=f"{lab} (AUC={metrics.all_metrics(yva, p)['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8); ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
    ax.set_title("ROC (validation)"); ax.legend(); fig.tight_layout(); fig.savefig(f"{FIG}/roc_curves.png"); plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(12, 5.5))
    order = list(true_lin.keys()); ypos = np.arange(len(order))
    axs[0].barh(ypos - 0.2, [true_lin[k] for k in order], 0.4, label="TRUE generator weight", color="#999")
    axs[0].barh(ypos + 0.2, [lr.coef_[0][names.index(k)] for k in order], 0.4, label="LR coefficient", color="#1f77b4")
    axs[0].set_yticks(ypos); axs[0].set_yticklabels(order); axs[0].invert_yaxis(); axs[0].axvline(0, c="k", lw=0.6)
    axs[0].set_title("Linear effects: true vs LR (numeric per 1 std,\nnonlinear terms not shown)"); axs[0].legend()
    g = list(pi_nn.keys()); gp = np.arange(len(g))
    axs[1].barh(gp - 0.2, [pi_nn[k][0] for k in g], 0.4, xerr=[pi_nn[k][1] for k in g], label="NN", color="#d62728")
    axs[1].barh(gp + 0.2, [pi_lr[k][0] for k in g], 0.4, xerr=[pi_lr[k][1] for k in g], label="LR", color="#1f77b4")
    axs[1].set_yticks(gp); axs[1].set_yticklabels(g); axs[1].invert_yaxis()
    axs[1].set_title("Permutation importance (AUC drop, validation)"); axs[1].legend()
    fig.tight_layout(); fig.savefig(f"{FIG}/feature_effects.png"); plt.close(fig)

    out = {"gradcheck": {"relative_error": rel, "max_abs_diff": mx, "n_params": npar, "status": status},
           "data": {"n": int(len(y)), "positive_rate": float(y.mean()), "n_train": int(len(tr)), "n_val": int(len(va)),
                    "val_base_rate": float(base_rate)},
           "validation_metrics": res, "train_metrics": tr_res,
           "nn_final_loss": {"train": float(tr_hist[-1]), "val": float(va_hist[-1])},
           "pca_explained_variance": [float(v) for v in evr[:5]],
           "permutation_importance_nn": pi_nn, "permutation_importance_lr": pi_lr,
           "true_linear_weights_std_scale": true_lin,
           "lr_coefficients": dict(zip(names, map(float, lr.coef_[0]))),
           "config": {"n_hidden": N_HIDDEN, "lr": LR, "epochs": EPOCHS, "l2": L2, "split_seed": SPLIT_SEED}}
    with open(os.path.join(ROOT, "results.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("[done] figures/ and results.json written")


if __name__ == "__main__":
    main()
