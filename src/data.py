"""SENTETIK B2B outbound lead verisi / SYNTHETIC B2B outbound lead data.

Tum satirlar yapaydir. Kanal, sektor ve kidem etkileri kamuya acik benchmark
oranlarina kalibre edilmistir (src/benchmarks.py). Diger etkiler varsayimdir.
All rows are synthetic. Channel, industry and seniority effects are calibrated to
public benchmark rates (src/benchmarks.py); the remaining effects are assumptions.
"""
import numpy as np
from . import benchmarks as bm

SEED = 42
N_ROWS = 30000
LINKEDIN_SHARE = 0.25          # design choice, see README (lemlist volume share is 7.3%)
ACCEPT_SCORE_SCALE = 0.5       # assumption: profile fit moves acceptance half as much as reply
NOISE_STD = 0.6

INDUSTRIES = ["Manufacturing", "SaaS", "FinTech", "E-commerce", "Healthcare"]
SENIORITIES = ["Manager", "VP", "C-level"]
DEPARTMENTS = ["Finance", "Sales", "Marketing", "RevOps", "IT"]
CHANNELS = ["Email", "LinkedIn"]
MIX = {  # population mix; all shares are assumptions
    "industry": [0.20, 0.30, 0.15, 0.20, 0.15],
    "seniority": [0.55, 0.30, 0.15],
    "department": [0.15, 0.30, 0.25, 0.10, 0.20],
    "channel": [1 - LINKEDIN_SHARE, LINKEDIN_SHARE],
}


def logit(p):
    return np.log(p / (1 - p))


def benchmark_offsets():
    """Log-odds offsets vs the baseline level, derived from benchmark medians."""
    ind = {k: logit(bm.BDI_INDUSTRY[bm.INDUSTRY_MAP[k]][1] / 100)
              - logit(bm.BDI_INDUSTRY[bm.INDUSTRY_MAP["Manufacturing"]][1] / 100) for k in INDUSTRIES}
    sen = {k: logit(bm.BDI_JOB_LEVEL[bm.SENIORITY_MAP[k]][1] / 100)
              - logit(bm.BDI_JOB_LEVEL[bm.SENIORITY_MAP["Manager"]][1] / 100) for k in SENIORITIES}
    return ind, sen


# Effects with NO benchmark source (assumptions, kept moderate)
ASSUMED_WEIGHTS = {
    "log_employees": 0.30,          # e = log10(employees) - 2.3
    "log_employees_sq": -0.50,      # e^2, mid-market sweet spot
    "job_posts_90d": 0.05,
    "hiring_spike": 0.70,           # 1[job_posts_90d >= 6]
    "recent_funding": 0.50,
    "tech_fit": 1.20,               # (tech_fit - 0.5)
    "tech_fit_x_senior": 1.50,      # (tech_fit - 0.5) * 1[VP or C-level]
    "department": {"Finance": 0.0, "Sales": 0.4, "Marketing": 0.2, "RevOps": 0.6, "IT": -0.2},
}


def _features(n, rng):
    log_emp = np.clip(rng.normal(2.3, 0.6, n), 1.0, 4.3)
    employees = np.round(10 ** log_emp).astype(int)
    log_emp = np.log10(employees)
    f = {
        "employees": employees,
        "industry": rng.choice(INDUSTRIES, n, p=MIX["industry"]),
        "seniority": rng.choice(SENIORITIES, n, p=MIX["seniority"]),
        "department": rng.choice(DEPARTMENTS, n, p=MIX["department"]),
        "job_posts_90d": rng.poisson(np.exp(0.6 * (log_emp - 2.3) + 1.0)),
        "recent_funding": (rng.random(n) < 0.2).astype(int),
        "tech_fit": np.round(rng.beta(2, 2, n), 3),
        "channel": rng.choice(CHANNELS, n, p=MIX["channel"]),
    }
    return f


def _linear_part(f):
    """Everything except the channel intercepts, plus noise added later."""
    w = ASSUMED_WEIGHTS
    ind, sen = benchmark_offsets()
    e = np.log10(f["employees"]) - 2.3
    senior = np.isin(f["seniority"], ["VP", "C-level"]).astype(float)
    return (w["log_employees"] * e + w["log_employees_sq"] * e ** 2
            + w["job_posts_90d"] * f["job_posts_90d"] + w["hiring_spike"] * (f["job_posts_90d"] >= 6)
            + w["recent_funding"] * f["recent_funding"] + w["tech_fit"] * (f["tech_fit"] - 0.5)
            + w["tech_fit_x_senior"] * (f["tech_fit"] - 0.5) * senior
            + np.vectorize(ind.get)(f["industry"]) + np.vectorize(sen.get)(f["seniority"])
            + np.vectorize(w["department"].get)(f["department"]))


def _sig(z):
    return 1 / (1 + np.exp(-z))


def _solve_intercept(z_rest, target, weights=None):
    """Bisection: weighted mean of sigmoid(a + z_rest) equals target."""
    w = np.ones_like(z_rest) if weights is None else weights
    lo, hi = -20.0, 10.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if np.sum(w * _sig(mid + z_rest)) / np.sum(w) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def generate(n=N_ROWS, seed=SEED):
    """Email: one stage, replied ~ Bern(sigmoid(a_E + f + noise)), calibrated to lemlist.
    LinkedIn: two stages (Reachium funnel):
        accepted ~ Bern(sigmoid(b_acc + 0.5 f + noise2)),   mean p_acc = 27.11%
        replied  = accepted * Bern(sigmoid(b_rep + f + noise)), sum(p_acc p_rep)/sum(p_acc) = 27.55%
    so E[replied | LinkedIn] = 27.11% x 27.55% = 7.47% (Reachium reply per sent request).
    """
    rng = np.random.default_rng(seed)
    f = _features(n, rng)
    noise = rng.normal(0, NOISE_STD, n)
    noise2 = rng.normal(0, NOISE_STD, n)
    score = _linear_part(f)
    z_rest = score + noise
    em, li = f["channel"] == "Email", f["channel"] == "LinkedIn"
    a_email = _solve_intercept(z_rest[em], bm.LEMLIST["email_reply"])
    z_acc_rest = ACCEPT_SCORE_SCALE * score + noise2
    b_acc = _solve_intercept(z_acc_rest[li], bm.REACHIUM["acceptance"])
    p_acc = _sig(b_acc + z_acc_rest)
    b_rep = _solve_intercept(z_rest[li], bm.REACHIUM["reply_of_accepted"], weights=p_acc[li])
    p_email = _sig(a_email + z_rest)
    p_rep = _sig(b_rep + z_rest)
    p = np.where(em, p_email, p_acc * p_rep)
    u1, u2 = rng.random(n), rng.random(n)
    accepted = np.where(li, (u1 < p_acc).astype(int), -1)          # -1 = not applicable (email)
    replied_li = (accepted == 1) & (u2 < p_rep)
    replied_em = em & (u2 < p_email)
    f["accepted"] = accepted
    f["replied"] = (replied_li | replied_em).astype(int)
    return f, {"intercepts": {"Email": a_email, "LinkedIn_accept": b_acc, "LinkedIn_reply": b_rep},
               "p_true": p, "p_accept": np.where(li, p_acc, np.nan), "p_reply_given_accept": np.where(li, p_rep, np.nan)}


COLUMNS = ["employees", "industry", "seniority", "department", "job_posts_90d",
           "recent_funding", "tech_fit", "channel", "accepted", "replied"]
# 'accepted' is an outcome (LinkedIn only, -1 for email); it is NOT used as a model input.


def save_csv(d, path):
    with open(path, "w") as fh:
        fh.write("# SYNTHETIC DATA / SENTETIK VERI - generated by src/data.py, seed=%d, "
                 "calibrated to public benchmark rates (see README)\n" % SEED)
        fh.write(",".join(COLUMNS) + "\n")
        for i in range(len(d["replied"])):
            fh.write(",".join(str(d[c][i]) for c in COLUMNS) + "\n")


def load_csv(path):
    rows = [l.rstrip("\n").split(",") for l in open(path) if not l.startswith("#")]
    head, rows = rows[0], rows[1:]
    cols = {h: [r[i] for r in rows] for i, h in enumerate(head)}
    out = {c: np.array(cols[c]) for c in ["industry", "seniority", "department", "channel"]}
    for c in ["employees", "job_posts_90d", "recent_funding", "accepted", "replied"]:
        out[c] = np.array(cols[c], dtype=int)
    out["tech_fit"] = np.array(cols["tech_fit"], dtype=float)
    return out


CATS = {"industry": INDUSTRIES, "seniority": SENIORITIES, "department": DEPARTMENTS, "channel": CHANNELS}
NUMERIC = ["log_employees", "job_posts_90d", "tech_fit"]


def design_matrix(d):
    """Numeric + binary + one-hot (baseline dropped). Returns X (unscaled), names, groups."""
    cols, names, groups = [], [], []
    num = {"log_employees": np.log10(d["employees"]), "job_posts_90d": d["job_posts_90d"].astype(float),
           "tech_fit": d["tech_fit"]}
    for k in NUMERIC:
        cols.append(num[k]); names.append(k); groups.append(k)
    cols.append(d["recent_funding"].astype(float)); names.append("recent_funding"); groups.append("recent_funding")
    for c, levels in CATS.items():
        for lv in levels[1:]:
            cols.append((d[c] == lv).astype(float)); names.append(f"{c}={lv}"); groups.append(c)
    return np.column_stack(cols), names, groups
