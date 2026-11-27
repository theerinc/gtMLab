"""X Education Lead Scoring (Kaggle) - indirme ve on isleme / download and preprocessing.

Kaggle: https://www.kaggle.com/datasets/venkatasubramanian/lead-scoring-case-study (license: Unknown)
The CSV is NOT committed to this repo because the license is unknown.
Run `python scripts/download_real_data.py` to place it at data/real/Leads.csv.
"""
import csv, os, urllib.request
import numpy as np

KAGGLE_URL = "https://www.kaggle.com/datasets/venkatasubramanian/lead-scoring-case-study"
MIRROR_URL = "https://raw.githubusercontent.com/Devimullapudi/Lead_Scoring_Case-Study/main/Leads.csv"
EXPECTED_ROWS, EXPECTED_COLS, EXPECTED_POS = 9240, 37, 3561
TARGET = "Converted"

DROP_REASONS = {
    "Prospect ID": "identifier",
    "Lead Number": "identifier",
    "Tags": "leakage: sales team status tags written after contact (e.g. 'Will revert after reading the email', 'Closed by Horizzon')",
    "Lead Quality": "leakage: sales rep judgement recorded after contact",
    "Lead Profile": "leakage: profile assigned by sales after qualification",
    "Asymmetrique Activity Index": "leakage: vendor score computed from post-contact activity",
    "Asymmetrique Profile Index": "leakage: vendor score computed from post-contact activity",
    "Asymmetrique Activity Score": "leakage: vendor score computed from post-contact activity",
    "Asymmetrique Profile Score": "leakage: vendor score computed from post-contact activity",
    "Last Activity": "leakage: last activity can be the conversion step itself (e.g. 'SMS Sent', 'Had a Phone Conversation')",
    "Last Notable Activity": "leakage: same as Last Activity",
}


def download(dest):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    urllib.request.urlretrieve(MIRROR_URL, dest)
    verify(dest)


def _read(path):
    with open(path, encoding="utf-8", errors="replace", newline="") as fh:
        rows = list(csv.reader(fh))
    return rows[0], rows[1:]


def verify(path):
    head, rows = _read(path)
    pos = sum(r[head.index(TARGET)] == "1" for r in rows)
    ok = (len(rows), len(head), pos) == (EXPECTED_ROWS, EXPECTED_COLS, EXPECTED_POS)
    if not ok:
        raise ValueError(f"Unexpected file: rows={len(rows)} cols={len(head)} positives={pos}")
    return len(rows), len(head), pos


def _is_missing(v):
    return v.strip() == "" or v.strip() == "Select"


def load(path, train_idx=None, rare_min=30):
    """Returns X (unscaled), y, names, groups, numeric column indices, info dict.

    'Select' and empty strings are missing. Numeric: log1p, missing -> median (from
    train rows) + missing indicator. Categorical: missing -> 'Missing', levels with
    < rare_min train rows -> 'Other', one-hot with the most frequent level dropped.
    Columns with a single value in train are dropped as constant.
    """
    head, rows = _read(path)
    y = np.array([float(r[head.index(TARGET)]) for r in rows])
    n = len(rows)
    tr = np.arange(n) if train_idx is None else np.asarray(train_idx)
    numeric = ["TotalVisits", "Total Time Spent on Website", "Page Views Per Visit"]
    used = [h for h in head if h not in DROP_REASONS and h != TARGET]
    cols, names, groups, num_idx, constant = [], [], [], [], []
    for h in used:
        raw = [r[head.index(h)] for r in rows]
        if h in numeric:
            miss = np.array([_is_missing(v) for v in raw])
            vals = np.array([np.nan if m else float(v) for v, m in zip(raw, miss)])
            vals = np.log1p(vals)
            med = np.nanmedian(vals[tr])
            vals[miss] = med
            num_idx.append(len(cols)); cols.append(vals); names.append(f"log1p({h})"); groups.append(h)
            if miss[tr].any():
                cols.append(miss.astype(float)); names.append(f"{h}=missing"); groups.append(h)
            continue
        vals = np.array(["Missing" if _is_missing(v) else v.strip() for v in raw], dtype=object)
        levels, counts = np.unique(vals[tr], return_counts=True)
        if len(levels) <= 1:
            constant.append(h); continue
        if set(levels) <= {"Yes", "No"}:  # binary flag
            cols.append((vals == "Yes").astype(float)); names.append(f"{h}=Yes"); groups.append(h)
            continue
        keep = set(levels[counts >= rare_min])
        vals = np.array([v if v in keep else "Other" for v in vals], dtype=object)
        levels, counts = np.unique(vals[tr], return_counts=True)
        if len(levels) <= 1:
            constant.append(h); continue
        base = levels[np.argmax(counts)]
        for lv in levels:
            if lv == base:
                continue
            cols.append((vals == lv).astype(float)); names.append(f"{h}={lv}"); groups.append(h)
    info = {"n": n, "positives": int(y.sum()), "used_columns": [h for h in used if h not in constant],
            "constant_dropped": constant, "leakage_dropped": DROP_REASONS}
    return np.column_stack(cols), y, names, groups, num_idx, info
