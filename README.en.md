# nn-from-scratch: a pure NumPy neural network for B2B lead scoring

[Türkçe sürüm: README.md](README.md)

> **WARNING: every row in `data/synthetic_leads.csv` is SYNTHETIC.** It does not describe any real company, person or CRM record. Channel, industry and seniority effects are calibrated to public benchmark rates; all other effects are clearly labeled assumptions. The real-data check is a separate section and that data is not stored in this repo.

## Purpose (GTM / RevOps context)

Outbound teams contact thousands of people per week, and only about 1 to 3 percent of cold emails get a reply. Lead scoring ranks the list by a "will reply" probability using firmographic, technographic and channel information known before outreach. This project:

- Implements a 2-layer neural network in NumPy only, derives backprop by hand and verifies it with a numerical gradient check.
- Projects the training path onto 2 PCA directions and plots the loss landscape.
- Compares against scikit-learn logistic regression with imbalance-aware metrics (PR AUC, precision@top-10%, lift).
- Puts the learned effects next to the TRUE generator weights.
- Runs the same network on a real lead scoring dataset (X Education, Kaggle).

Engagement columns (email opens/clicks, web visits) are deliberately absent from the synthetic data.

## Part 1: synthetic data calibrated to benchmarks

### Sources (opened and read on 2026-11-27)

| Source | Link | License |
|---|---|---|
| lemlist, The Outbound Report 2026 | https://www.lemlist-lab.com/ | Public summary of the report; no license stated; used only as a rate reference. |
| Instantly, Cold Email Benchmark Report 2026 | https://instantly.ai/cold-email-benchmark-report-2026 | Public summary of the report; no license stated; used only as a rate reference. |
| B2B Data Index, Cold Email Benchmark Dataset 2026 | https://huggingface.co/datasets/b2bdataindex/cold-email-benchmarks-2026 (JSON: https://b2bdataindex.com/api/v1/benchmark-data.json) | CC BY 4.0 (Hugging Face card). JSON meta: "Open research data, attribution to b2bdataindex.com required". |

### Which rate came from where

| Rate | Value | Source | Use |
|---|---|---|---|
| Email reply rate | 1.40% | lemlist (TEST 01, 58.2M emails) | Email channel intercept calibrated to it |
| LinkedIn reply rate | 14.48% | lemlist (TEST 01, 4.6M messages) | LinkedIn channel intercept calibrated to it |
| Channel volume share | email 92.7% / LinkedIn 7.3% | lemlist (TEST 01) | Channel mix |
| Interested rate | 0.10% (email) / 1.03% (LinkedIn) | lemlist (TEST 01) | Verified, not used as a target (about 34 positives in 20,000 rows) |
| Average / top 25% / top 10% reply | 3.43% / 5.5%+ / 10.7%+ | Instantly | Verified, reference comparison only |
| Industry reply medians | technology-software 5.0%, ecommerce 4.8%, healthcare-medical 3.0%, manufacturing-engineering 2.6%, finance-banking 2.2% | B2B Data Index | Industry log-odds offsets |
| Job level reply medians | manager 4.0%, vp_director 2.5%, c_suite 1.4% | B2B Data Index | Seniority log-odds offsets |

Industry mapping: SaaS = technology-software, E-commerce = ecommerce, Healthcare = healthcare-medical, Manufacturing = manufacturing-engineering, FinTech = finance-banking (closest row; there is no FinTech row). B2B Data Index values describe well-targeted campaigns to verified lists and sit above the lemlist average, so only the ratios between levels (log-odds differences) are used. Read but not used: Turkey reply median 2.4% (range 1.5% to 3.8%).

Not available: none of the three sources gives a usable rate for department, company size, job postings, funding or tech fit. Those effects are marked as assumptions.

### Generation rules

`src/data.py`, `src/benchmarks.py`. 20,000 rows, seed = 42, logit noise N(0, 0.6).

```
e = log10(employees) - 2.3,   senior = 1 if VP or C-level
z = a[channel]                                    # calibrated channel intercept
    + logit(r_industry)  - logit(r_Manufacturing) # B2B Data Index
    + logit(r_seniority) - logit(r_Manager)       # B2B Data Index
    + 0.30*e - 0.50*e^2                           # assumption (mid-market sweet spot)
    + 0.05*job_posts_90d + 0.70*1[job_posts_90d >= 6]   # assumption (hiring threshold)
    + 0.50*recent_funding                         # assumption
    + 1.20*(tech_fit - 0.5)                       # assumption
    + 1.50*(tech_fit - 0.5)*senior                # assumption (interaction)
    + department: Finance 0, Sales 0.4, Marketing 0.2, RevOps 0.6, IT -0.2   # assumption
    + N(0, 0.6)
p = sigmoid(z),   replied ~ Bernoulli(p)
```

Feature distributions: employees 10^N(2.3, 0.6) clipped to [10, ~20000]; industry, seniority and department mixes are assumptions (see `MIX` in `src/data.py`); job_posts_90d Poisson(exp(0.6*e + 1.0)); recent_funding Bernoulli(0.2); tech_fit Beta(2, 2); channel from the lemlist volume split.

Benchmark log-odds offsets: SaaS +0.679, E-commerce +0.636, Healthcare +0.147, FinTech -0.171; VP -0.486, C-level -1.077. Channel intercepts are solved by bisection so the expected mean p per channel equals the lemlist rate exactly: a[Email] = -5.122, a[LinkedIn] = -2.469 (difference +2.653).

Result: 20,000 rows, 433 positives (2.17%), close to the lemlist combined reply rate of 2.35%.

### Calibration check (actual run)

| Feature | Level | n | Source | Benchmark | Synthetic expected | Synthetic realized |
|---|---|---|---|---|---|---|
| channel | Email | 18599 | lemlist | 1.40% | 1.40% | 1.37% |
| channel | LinkedIn | 1401 | lemlist | 14.48% | 14.48% | 12.78% |
| industry | Manufacturing | 3974 | B2B Data Index | 2.60% | 1.68% | 1.79% |
| industry | SaaS | 5963 | B2B Data Index | 5.00% | 3.00% | 2.72% |
| industry | FinTech | 3000 | B2B Data Index | 2.20% | 1.35% | 1.63% |
| industry | E-commerce | 4089 | B2B Data Index | 4.80% | 2.96% | 2.45% |
| industry | Healthcare | 2974 | B2B Data Index | 3.00% | 1.90% | 1.71% |
| seniority | Manager | 10988 | B2B Data Index | 4.00% | 2.75% | 2.60% |
| seniority | VP | 6020 | B2B Data Index | 2.50% | 2.07% | 1.88% |
| seniority | C-level | 2992 | B2B Data Index | 1.40% | 1.21% | 1.14% |

Industry and seniority absolute levels are lower by design (the overall base comes from lemlist); order and ratios are preserved. The LinkedIn realized gap is sampling noise on 1401 rows.

Instantly reference: the top 25% campaign threshold is 1.6x the average (5.5% / 3.43%), the top 10% threshold 3.1x (10.7% / 3.43%). In the synthetic Email channel, the best 25% of leads by true p average 3.49% (2.5x the mean) and the best 10% average 5.29% (3.8x). Definitions differ (campaign threshold vs lead group mean), so this is an order-of-magnitude check only.

![Calibration](figures/calibration.png)

### Results (validation, n = 6001, 130 positives, base rate 2.17%)

| Model | Accuracy | Log loss | ROC AUC | PR AUC | Precision@top-10% | Lift@top-10% |
|---|---|---|---|---|---|---|
| NN (2-layer, pure NumPy) | 0.9783 | 0.0855 | 0.8245 | 0.1848 | 0.1100 | 5.08 |
| Logistic Regression (scikit-learn, C=1.0) | 0.9782 | 0.0847 | 0.8274 | 0.1879 | 0.1117 | 5.15 |

ROC AUC difference (NN - LR) = -0.0029, bootstrap 95% CI [-0.0070, +0.0021]: no significant difference.

Accuracy is meaningless here (predicting "no reply" for everyone gives about 97.8%). PR AUC and lift are what matter: 11% of the top 600 scored leads reply versus 2.2% at random, about 5x more replies for the same outbound effort. The nonlinear terms do not give the NN a measurable edge at this data size.

![Loss curves](figures/loss_curves.png)

![ROC and PR](figures/roc_pr_curves.png)

### Feature effects: learned vs true

Left: TRUE generator log-odds weights vs LR coefficients (numeric per 1 std; each row is tagged [benchmark] or [assumed]). Right: permutation importance for NN and LR (validation ROC AUC drop, 10 repeats).

![Feature effects](figures/feature_effects.png)

LR recovers channel (LinkedIn), seniority (C-level, VP) and industry effects in the right direction and close in size (largest gap: E-commerce, true +0.64, LR about half). Channel is by far the most important feature, followed by tech_fit and department. ICP takeaway: per B2B Data Index, reply rates fall with seniority (manager 4.0%, VP 2.5%, C-level 1.4%); in this data the only thing favoring C-level is the assumed tech_fit x seniority interaction.

### Loss landscape (synthetic)

Explained variance: PC1 95.92%, PC2 3.64%, total 99.55%.

![Contour + GD path](figures/landscape_contour.png)

![3D surface + GD path](figures/landscape_surface3d.png)

## Part 2: real-data check (X Education)

**This is inbound lead data from an education company (X Education, online courses); it is not B2B outbound data.** Target: `Converted`. The goal is to show the same NumPy network works on real, messy data.

### Source and license

- Original: Kaggle, https://www.kaggle.com/datasets/venkatasubramanian/lead-scoring-case-study (license: **Unknown**). Kaggle requires login to download.
- Copy used: https://raw.githubusercontent.com/Devimullapudi/Lead_Scoring_Case-Study/main/Leads.csv (public GitHub copy).
- Verification: 9240 rows, 37 columns, 3561 rows with Converted = 1 (38.54%). The original Kaggle page was rate limited for automated access; only title, description and license (Unknown) could be read via its API. Row count and class split (9240 records; 0: 5679, 1: 3561) match the data explorer of another Kaggle copy of the same data (abhishekks03/leads-conversion-logistic-regression, Leads.csv), and the columns match the original description. Two independent GitHub copies (Devimullapudi and BharatPanera) were compared row by row: identical content, only line endings (LF / CRLF) differ. File bytes cannot be compared directly with the Kaggle total size (2,380,888), which may include every file in the dataset.
- Because the license is unknown, the CSV is **not committed**. `python scripts/download_real_data.py` downloads it to `data/real/Leads.csv` (gitignored) and checks rows, columns and positives.

### Preprocessing (`src/real_data.py`)

- `Select` and empty strings are missing. Categoricals: missing becomes a "Missing" level; levels seen fewer than 30 times in train go to "Other"; the most frequent level is the dropped baseline (one-hot).
- Numeric (TotalVisits, Total Time Spent on Website, Page Views Per Visit): log1p, missing filled with the train median plus a missing indicator, standardized with train statistics.
- Yes/No columns become 0/1.
- Constant in train, dropped: Magazine, Receive More Updates About Our Courses, Update me on Supply Chain Content, Get updates on DM Content, I agree to pay the amount through cheque.
- Dropped for leakage:

| Column | Reason |
|---|---|
| Prospect ID, Lead Number | Identifiers |
| Tags | Status tags written by sales after contact (e.g. "Will revert after reading the email", "Closed by Horizzon") |
| Lead Quality | Sales rep judgement after contact |
| Lead Profile | Profile assigned after qualification |
| Asymmetrique Activity/Profile Index and Score (4 columns) | Scores computed from post-contact activity |
| Last Activity, Last Notable Activity | The last activity can be the conversion step itself (e.g. "SMS Sent", "Had a Phone Conversation") |

Result: 66 input columns. Split: stratified 70% train (6467) / 30% validation (2773), seed = 7. Preprocessing statistics from train rows only.

### Results (validation, n = 2773, 1069 positives, base rate 38.55%)

| Model | Accuracy | Log loss | ROC AUC | PR AUC | Precision@top-10% | Lift@top-10% |
|---|---|---|---|---|---|---|
| NN (2-layer, pure NumPy, 8 hidden units) | 0.8154 | 0.4192 | 0.8790 | 0.8310 | 0.9603 | 2.49 |
| Logistic Regression (scikit-learn, C=1.0) | 0.7948 | 0.4632 | 0.8498 | 0.7944 | 0.9278 | 2.41 |

ROC AUC difference (NN - LR) = +0.0292, bootstrap 95% CI [+0.0213, +0.0367]: on this data the NN is significantly better. The top feature for both models is "Total Time Spent on Website"; a plausible but unverified explanation is that its relationship with conversion is nonlinear and interacts with Lead Origin. This also shows that on inbound data, on-site behavior is a strong signal; the synthetic outbound data deliberately has no such engagement data.

![Loss curves (real)](figures/real/loss_curves.png)

![ROC and PR (real)](figures/real/roc_pr_curves.png)

![Feature importance (real)](figures/real/feature_importance.png)

Explained variance: PC1 88.07%, PC2 9.08%, total 97.15%.

![Contour (real)](figures/real/landscape_contour.png)

![3D surface (real)](figures/real/landscape_surface3d.png)

## Architecture and backprop

Exactly 2 layers: `X -> tanh hidden (h) -> sigmoid output`. Loss: binary cross entropy + L2 (weights only).

```
Z1 = X W1 + b1,   H = tanh(Z1),   Z2 = H W2 + b2,   P = sigmoid(Z2)
L  = -(1/n) * sum[ y log P + (1-y) log(1-P) ] + (lambda/2) * (||W1||^2 + ||W2||^2)

dZ2 = (P - y) / n                  # sigmoid + BCE simplify together
dW2 = H^T dZ2 + lambda W2,   db2 = sum(dZ2)
dH  = dZ2 W2^T
dZ1 = dH * (1 - H^2)               # tanh'(z) = 1 - tanh(z)^2
dW1 = X^T dZ1 + lambda W1,   db1 = sum(dZ1)
```

Training: full-batch gradient descent, learning rate 0.5, 3000 steps; the full parameter vector and train/validation loss are recorded every step. Hidden size {4, 8, 16}, L2 {1e-3, 1e-2, 3e-2} and LR's C {0.01, 0.1, 1, 10, 100, 1e4} are chosen by log loss on a 25% inner split of the training rows, without touching validation. Chosen: synthetic h=16, L2=1e-3; real h=8, L2=1e-3; LR C=1.0 on both.

### Gradient check

Central differences per parameter, h = 1e-5, float64, 300 training rows. `main.py` stops if it fails.

| Data | Parameters | Relative error | Max abs diff | Result |
|---|---|---|---|---|
| Synthetic | 273 | 6.200e-11 | 1.591e-11 | PASS |
| X Education | 545 | 1.138e-10 | 1.285e-11 | PASS |

### Loss landscape method

1. Subtract the final parameters from every snapshot: `D = theta_t - theta_final`.
2. PCA via NumPy SVD on `D`; the top 2 right singular vectors are the directions.
3. Evaluate the training loss on a 41 x 41 grid over `theta_final + a*d1 + b*d2`.
4. Project the GD path onto that plane and draw it on the contour and 3D surface.

## How to run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_real_data.py   # optional: real data (data/real/, not committed)
python main.py
```

`main.py` generates the synthetic data and runs the synthetic experiment; if `data/real/Leads.csv` exists it also runs the real-data experiment, otherwise it prints a warning and skips it. Outputs: `figures/`, `figures/real/`, `results.json`. Runtime: a few minutes on CPU.

## Limitations

- The synthetic data is calibrated to benchmark averages but does not reproduce a real pipeline's distributions, missing data or correlations. Department, size, job posting, funding and tech_fit effects are unsourced assumptions.
- Benchmarks use different definitions (lemlist: replies / messages sent; B2B Data Index: median of the 10th to 90th percentile range on well-targeted lists; Instantly: campaign level). None is a lead-level probability.
- Only 130 positives in the synthetic validation set, so PR AUC and precision@10% are noisy.
- Synthetic NN training loss is still decreasing slightly at 3000 steps; longer training was not tested.
- X Education is inbound education sales data and says nothing direct about B2B outbound. Leakage columns were picked by hand; hidden leakage cannot be fully ruled out.
- The landscape is a 2D slice through the PCA plane of a 273 or 545 dimensional surface.
- The network itself is NumPy only; scikit-learn is used for the baseline model and metrics.
