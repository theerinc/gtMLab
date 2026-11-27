"""Tek komut / one command: python main.py
1) SYNTHETIC B2B outbound data calibrated to public benchmarks -> figures/
2) Real-data check on X Education Leads.csv (if data/real/Leads.csv exists) -> figures/real/
"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src import data, benchmarks as bm, experiment, real_data

ROOT = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(ROOT, "figures")
REAL_CSV = os.path.join(ROOT, "data", "real", "Leads.csv")


def importance_plot(pi, path, title, top=None):
    g = sorted(pi["NN"], key=lambda k: -max(pi["NN"][k][0], pi["LR"][k][0]))[:top]
    gp = np.arange(len(g))
    fig, ax = plt.subplots(figsize=(7, 0.35 * len(g) + 1.5))
    ax.barh(gp - 0.2, [pi["NN"][k][0] for k in g], 0.4, xerr=[pi["NN"][k][1] for k in g], label="NN", color="#d62728")
    ax.barh(gp + 0.2, [pi["LR"][k][0] for k in g], 0.4, xerr=[pi["LR"][k][1] for k in g], label="LR", color="#1f77b4")
    ax.set_yticks(gp); ax.set_yticklabels(g); ax.invert_yaxis(); ax.axvline(0, c="k", lw=0.6)
    ax.set_xlabel("ROC AUC drop when feature is shuffled (validation)"); ax.set_title(title); ax.legend()
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def synthetic():
    os.makedirs(os.path.join(ROOT, "data"), exist_ok=True)
    csv = os.path.join(ROOT, "data", "synthetic_leads.csv")
    gen, info = data.generate()
    data.save_csv(gen, csv)
    d = data.load_csv(csv)
    X, names, groups = data.design_matrix(d)
    y = d["replied"].astype(float)
    print(f"[synthetic] {len(y)} SYNTHETIC leads, {X.shape[1]} inputs, replied={int(y.sum())} ({y.mean()*100:.2f}%)")
    num_idx = [names.index(k) for k in data.NUMERIC]
    out = experiment.run("synthetic", X, y, names, groups, num_idx, FIG)

    # calibration table: benchmark rate vs expected (true p) vs realized
    p = info["p_true"]
    li = d["channel"] == "LinkedIn"; em = ~li
    acc = d["accepted"] == 1
    R = bm.REACHIUM
    calib = [
        {"feature": "channel", "level": "Email: reply / sent", "n": int(em.sum()), "source": "lemlist (2025-26)",
         "benchmark_rate": bm.LEMLIST["email_reply"], "expected_rate": float(p[em].mean()), "realized_rate": float(y[em].mean())},
        {"feature": "channel", "level": "LinkedIn: accepted / sent", "n": int(li.sum()), "source": "Reachium (2025-26)",
         "benchmark_rate": R["acceptance"], "expected_rate": float(np.nanmean(info["p_accept"][li])), "realized_rate": float(acc[li].mean())},
        {"feature": "channel", "level": "LinkedIn: reply / accepted", "n": int((li & acc).sum()), "source": "Reachium (2025-26)",
         "benchmark_rate": R["reply_of_accepted"],
         "expected_rate": float(np.sum(info["p_accept"][li] * info["p_reply_given_accept"][li]) / np.sum(info["p_accept"][li])),
         "realized_rate": float(y[li & acc].mean())},
        {"feature": "channel", "level": "LinkedIn: reply / sent", "n": int(li.sum()), "source": "Reachium (2025-26)",
         "benchmark_rate": R["reply_of_sent"], "expected_rate": float(p[li].mean()), "realized_rate": float(y[li].mean())},
    ]
    for col, levels in [("industry", data.INDUSTRIES), ("seniority", data.SENIORITIES)]:
        for lv in levels:
            m = d[col] == lv
            if col == "industry":
                src, bench = f"B2B Data Index: {bm.INDUSTRY_MAP[lv]}", bm.BDI_INDUSTRY[bm.INDUSTRY_MAP[lv]][1] / 100
            else:
                src, bench = f"B2B Data Index: {bm.SENIORITY_MAP[lv]}", bm.BDI_JOB_LEVEL[bm.SENIORITY_MAP[lv]][1] / 100
            # compare on the Email channel, where the B2B Data Index (cold email) applies
            calib.append({"feature": col, "level": lv, "n": int((m & em).sum()), "source": src, "benchmark_rate": bench,
                          "expected_rate": float(p[m & em].mean()), "realized_rate": float(y[m & em].mean())})
    pe = np.sort(p[em])[::-1]
    inst = {"email_avg_true_p": float(pe.mean()),
            "email_top10pct_true_p": float(pe[: len(pe) // 10].mean()),
            "email_top25pct_true_p": float(pe[: len(pe) // 4].mean())}
    refs = {"lemlist_linkedin_reply_reference_only": bm.LEMLIST["linkedin_reply"],
            "instantly_email_average_reference_only": bm.INSTANTLY["average"]}

    fig, axs = plt.subplots(1, 3, figsize=(15, 5.2), gridspec_kw={"width_ratios": [1.4, 1, 0.8]})
    for ax, col in zip(axs, ["channel", "industry", "seniority"]):
        rows = [c for c in calib if c["feature"] == col]
        x = np.arange(len(rows))
        ax.bar(x - 0.27, [r["benchmark_rate"] * 100 for r in rows], 0.27, label="benchmark target", color="#999")
        ax.bar(x, [r["expected_rate"] * 100 for r in rows], 0.27, label="synthetic expected", color="#2ca02c")
        ax.bar(x + 0.27, [r["realized_rate"] * 100 for r in rows], 0.27, label="synthetic realized", color="#1f77b4")
        ax.set_xticks(x); ax.set_xticklabels([r["level"].replace(": ", ":\n") for r in rows], fontsize=7)
        ax.set_ylabel("rate %")
    axs[0].axhline(bm.LEMLIST["linkedin_reply"] * 100, ls="--", c="#d62728", lw=1,
                   label="lemlist LinkedIn reply 14.48% (reference only)")
    axs[0].axhline(bm.INSTANTLY["average"] * 100, ls=":", c="#9467bd", lw=1,
                   label="Instantly email avg 3.43% (reference only)")
    axs[0].set_title("Channel targets: Email = lemlist, LinkedIn = Reachium")
    axs[1].set_title("Industry, Email channel (B2B Data Index)"); axs[2].set_title("Seniority, Email channel (B2B Data Index)")
    axs[0].legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    fig.suptitle("Calibration check. Channel totals match benchmarks; industry/seniority only keep benchmark ratios "
                 "(absolute levels differ by design)", fontsize=9)
    fig.tight_layout(); fig.savefig(f"{FIG}/calibration.png"); plt.close(fig)

    # true weights vs LR coefficients (log-odds, numeric per 1 train std)
    ind, sen = data.benchmark_offsets(); w = data.ASSUMED_WEIGHTS; sd = out["sd"]
    true_lin = {"log_employees": (w["log_employees"] * sd[0], "fictional"),
                "job_posts_90d": (w["job_posts_90d"] * sd[1], "fictional"),
                "tech_fit": (w["tech_fit"] * sd[2], "fictional"),
                "recent_funding": (w["recent_funding"], "fictional")}
    for lv in data.INDUSTRIES[1:]: true_lin[f"industry={lv}"] = (ind[lv], "fictional, BDI ratio")
    for lv in data.SENIORITIES[1:]: true_lin[f"seniority={lv}"] = (sen[lv], "fictional, BDI ratio")
    for lv in data.DEPARTMENTS[1:]: true_lin[f"department={lv}"] = (w["department"][lv], "fictional")
    lg = lambda q: np.log(q / (1 - q))
    true_lin["channel=LinkedIn"] = (lg(bm.REACHIUM["reply_of_sent"]) - lg(bm.LEMLIST["email_reply"]), "benchmark totals, approx.")
    coef = dict(zip(names, out["lr_model"].coef_[0]))
    fig, axs = plt.subplots(1, 2, figsize=(13, 5.5))
    order = list(true_lin); ypos = np.arange(len(order))
    axs[0].barh(ypos - 0.2, [true_lin[k][0] for k in order], 0.4, label="TRUE generator weight", color="#999")
    axs[0].barh(ypos + 0.2, [coef[k] for k in order], 0.4, label="LR coefficient", color="#1f77b4")
    axs[0].set_yticks(ypos); axs[0].set_yticklabels([f"{k} [{true_lin[k][1]}]" for k in order])
    axs[0].invert_yaxis(); axs[0].axvline(0, c="k", lw=0.6); axs[0].legend()
    axs[0].set_title("Log-odds effects: true vs LR\n(numeric per 1 std; e^2, threshold, interaction not shown)")
    pi = out["summary"]["permutation_importance_auc_drop"]
    g = list(pi["NN"]); gp = np.arange(len(g))
    axs[1].barh(gp - 0.2, [pi["NN"][k][0] for k in g], 0.4, xerr=[pi["NN"][k][1] for k in g], label="NN", color="#d62728")
    axs[1].barh(gp + 0.2, [pi["LR"][k][0] for k in g], 0.4, xerr=[pi["LR"][k][1] for k in g], label="LR", color="#1f77b4")
    axs[1].set_yticks(gp); axs[1].set_yticklabels(g); axs[1].invert_yaxis(); axs[1].legend()
    axs[1].set_title("Permutation importance (ROC AUC drop, validation)")
    fig.tight_layout(); fig.savefig(f"{FIG}/feature_effects.png"); plt.close(fig)

    s = out["summary"]
    s.update({"calibration": calib, "instantly_reference": inst, "reference_only_rates": refs,
              "channel_mix": {"Email": int(em.sum()), "LinkedIn": int(li.sum()), "linkedin_share_setting": data.LINKEDIN_SHARE},
              "channel_positives": {"Email": int(y[em].sum()), "LinkedIn": int(y[li].sum())},
              "channel_intercepts": info["intercepts"],
              "true_log_odds_weights": {k: [float(v[0]), v[1]] for k, v in true_lin.items()},
              "lr_coefficients": {k: float(v) for k, v in coef.items()}})
    print("[synthetic] calibration (benchmark / expected / realized); industry & seniority on Email rows:")
    for c in calib:
        print(f"   {c['feature']}={c['level']:<28} n={c['n']:<6} {c['benchmark_rate']*100:6.2f}% {c['expected_rate']*100:6.2f}% {c['realized_rate']*100:6.2f}%")
    print(f"[synthetic] email channel true-p: avg={inst['email_avg_true_p']*100:.2f}% "
          f"top25%={inst['email_top25pct_true_p']*100:.2f}% top10%={inst['email_top10pct_true_p']*100:.2f}%")
    return s


def real():
    if not os.path.exists(REAL_CSV):
        print(f"[real] WARNING: {REAL_CSV} not found, skipping real-data check. "
              "Run: python scripts/download_real_data.py")
        return None
    real_data.verify(REAL_CSV)
    # split on the label only, then fit preprocessing statistics on train rows
    _, y, _, _, _, _ = real_data.load(REAL_CSV)
    split = experiment.stratified_split(y)
    X, y, names, groups, num_idx, info = real_data.load(REAL_CSV, train_idx=split[0])
    print(f"[real] X Education Leads.csv: {info['n']} rows, {X.shape[1]} inputs, converted={info['positives']} "
          f"({info['positives']/info['n']*100:.2f}%)")
    fdir = os.path.join(FIG, "real")
    out = experiment.run("real: X Education", X, y, names, groups, num_idx, fdir, split=split)
    importance_plot(out["summary"]["permutation_importance_auc_drop"], f"{fdir}/feature_importance.png",
                    "Permutation importance, X Education (validation)", top=15)
    s = out["summary"]; s["preprocessing"] = info
    return s


def main():
    results = {"synthetic": synthetic(), "real_x_education": real()}
    with open(os.path.join(ROOT, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("[done] figures/, figures/real/ and results.json written")


if __name__ == "__main__":
    main()
