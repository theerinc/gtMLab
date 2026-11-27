# nn-from-scratch: a pure NumPy neural network for B2B lead scoring

[Türkçe sürüm: README.md](README.md)

> **WARNING: every row in `data/synthetic_leads.csv` is SYNTHETIC.** It does not describe any real company, person or CRM record.
>
> **Total (channel) rates come from real benchmarks; title and industry effects (and all other feature effects) are fictional.** Email and LinkedIn total reply rates are calibrated exactly to 2025-2026 benchmark reports. The direction and relative size of title and industry effects are inspired by B2B Data Index medians, but they are not measured lead-level effects. Department, company size, job postings, funding and tech fit effects are entirely fictional.

## Purpose (GTM / RevOps context)

Outbound teams contact thousands of people per week. Roughly 1 to 3 percent of cold emails and about 7 percent of LinkedIn connection requests get a reply. Lead scoring ranks the list by a "will reply" probability using firmographic, technographic and channel information known before outreach. This project:

- Implements a 2-layer neural network in NumPy only, derives backprop by hand and verifies it with a numerical gradient check.
- Projects the training path onto 2 PCA directions and plots the loss landscape.
- Compares against scikit-learn logistic regression with imbalance-aware metrics (PR AUC, precision@top-10%, lift).
- Puts the learned effects next to the TRUE generator weights.

Engagement columns (email opens/clicks, web visits) are deliberately absent. A short additional validation on a real dataset is at the end.

## Sources (opened and read on 2026-11-27)

| Source | Data period / year | Sample | License / use |
|---|---|---|---|
| [lemlist, The Outbound Report 2026](https://www.lemlist-lab.com/) | Aug 2025 - Jul 2026 | 62.8M messages, 111K campaigns, 9,487 senders | Public summary of the report; no license stated; rate reference only. |
| [Instantly, Cold Email Benchmark Report 2026](https://instantly.ai/cold-email-benchmark-report-2026) | 2025-01-01 - 2025-12-18 (page metadata), report updated 2026-01-12 | "Billions" of email interactions (no exact count) | Public summary of the report; no license stated; rate reference only. |
| [B2B Data Index, Cold Email Benchmark Dataset 2026](https://huggingface.co/datasets/b2bdataindex/cold-email-benchmarks-2026) ([JSON](https://b2bdataindex.com/api/v1/benchmark-data.json)) | data_year 2026, last updated 2026-04-24 | 74 countries, 14 industries, 4 job levels; campaign count not given | CC BY 4.0 (Hugging Face card); JSON: "Open research data, attribution to b2bdataindex.com required". |
| [Reachium, LinkedIn Outreach Benchmarks 2026](https://www.reachium.io/research/linkedin-outreach-benchmarks-2026) | 8 Jan 2025 - 6 Aug 2026 (pulled and published 6 Aug 2026) | 180,155 connection requests matured at least 30 days (of 204,847 sent); one platform's customers | Public research page; no license stated; the page provides a citation format; rate reference only. |

### Which rate came from where

| Rate | Value | Source | Use |
|---|---|---|---|
| Email reply / sent | 1.40% | lemlist (TEST 01, 58.2M emails) | **Email channel target** |
| Email average / top 25% / top 10% | 3.43% / 5.5%+ / 10.7%+ | Instantly | Verified; reference comparison (below) |
| LinkedIn accepted / requests sent | 27.11% (48,836 / 180,155) | Reachium | **LinkedIn stage 1 target** |
| LinkedIn replied / accepted | 27.55% (13,456 / 48,836) | Reachium | **LinkedIn stage 2 target** |
| LinkedIn replied / requests sent | 7.47% (derived) | Reachium | **LinkedIn total target** (product of the two stages) |
| LinkedIn meeting / accepted | 1.99% (973) | Reachium | Verified; not used (too few positives) |
| LinkedIn reply rate | 14.48% | lemlist | **No longer a target**, reference only (lemlist divides by messages, not requests) |
| Interested rate | 0.10% (email) / 1.03% (LinkedIn) | lemlist | Verified; not used |
| Industry reply medians | technology-software 5.0%, ecommerce 4.8%, healthcare-medical 3.0%, manufacturing-engineering 2.6%, finance-banking 2.2% | B2B Data Index | Relative size of industry effects (log-odds differences) |
| Job level reply medians | manager 4.0%, vp_director 2.5%, c_suite 1.4% | B2B Data Index | Relative size of seniority effects (log-odds differences) |

In Reachium, a "reply" is any inbound message, positive or negative ("not interested" counts). That matches the definition of the `replied` target here.

Not available: none of the four sources gives a usable rate for department, company size, job postings, funding or tech fit. Reachium has separate studies on acceptance by industry and company size; I did not open and verify them, so they are not used.

## Synthetic data generation

`src/data.py`, `src/benchmarks.py`. 30,000 rows, seed = 42, logit noise N(0, 0.6).

### LinkedIn modeling choice: two stages

LinkedIn is generated in two stages: first `accepted`, then `replied` only for accepted requests. Why:

1. Reachium's measurements are two-stage (27.11% accepted, 27.55% of accepted replied); 7.47% is derived from them. Two stages let all three numbers be checked.
2. In a real LinkedIn flow a reply can only follow an acceptance; a one-stage model loses that structure.
3. The model target is still one thing: `replied` per request sent. The `accepted` column stays in the CSV as an outcome field but is **not** a model input (that would leak).

```
f(x) = industry + seniority + 0.30*e - 0.50*e^2 + 0.05*job_posts_90d + 0.70*1[job_posts_90d >= 6]
       + 0.50*recent_funding + 1.20*(tech_fit - 0.5) + 1.50*(tech_fit - 0.5)*senior + department
       (e = log10(employees) - 2.3, senior = 1 if VP or C-level; all coefficients fictional)

Email:     replied  ~ Bernoulli(sigmoid(a_E + f(x) + N(0, 0.6)))
LinkedIn:  accepted ~ Bernoulli(sigmoid(b_acc + 0.5*f(x) + N(0, 0.6)))
           replied  = accepted * Bernoulli(sigmoid(b_rep + f(x) + N(0, 0.6)))
```

Intercepts are solved by bisection:
- a_E: mean p on Email rows = 1.40% (lemlist). a_E = -5.118.
- b_acc: mean acceptance probability on LinkedIn rows = 27.11%. b_acc = -1.292.
- b_rep: acceptance-weighted mean reply probability = 27.55%. b_rep = -1.764.
- So the expected LinkedIn reply per request sent = 27.11% x 27.55% = 7.47%.

That profile fit moves acceptance half as much as reply (0.5*f) is a fictional assumption.

Industry and seniority log-odds offsets (from B2B Data Index medians): SaaS +0.679, E-commerce +0.636, Healthcare +0.147, FinTech -0.171 (vs Manufacturing); VP -0.486, C-level -1.077 (vs Manager). Department: Sales +0.4, Marketing +0.2, RevOps +0.6, IT -0.2 (vs Finance, fictional).

### Channel mix choice

In lemlist, 7.3% of volume is LinkedIn. With that share, 30,000 rows would give only about 2,200 LinkedIn rows and the realized rate would drift from target through sampling noise (the previous version had 1,401 rows and 12.78% vs a 14.48% target). So the LinkedIn share is set to **25%** (a design choice representing a mixed-channel team) and total rows raised to 30,000. Result: 22,545 Email and 7,455 LinkedIn rows. The overall positive rate (2.81%) is not a benchmark; it follows from this channel mix.

Other distributions (fictional): employees 10^N(2.3, 0.6) clipped to [10, ~20000]; industry Manufacturing 0.20, SaaS 0.30, FinTech 0.15, E-commerce 0.20, Healthcare 0.15; seniority Manager 0.55, VP 0.30, C-level 0.15; department Finance 0.15, Sales 0.30, Marketing 0.25, RevOps 0.10, IT 0.20; job_posts_90d Poisson(exp(0.6*e + 1.0)); recent_funding Bernoulli(0.2); tech_fit Beta(2, 2).

### Calibration check (actual run)

| Breakdown | n | Source | Benchmark | Synthetic expected | Synthetic realized |
|---|---|---|---|---|---|
| Email: reply / sent | 22545 | lemlist | 1.40% | 1.40% | 1.27% |
| LinkedIn: accepted / sent | 7455 | Reachium | 27.11% | 27.11% | 27.63% |
| LinkedIn: reply / accepted | 2060 | Reachium | 27.55% | 27.55% | 26.94% |
| LinkedIn: reply / sent | 7455 | Reachium | 7.47% | 7.47% | 7.44% |
| Industry (Email rows): Manufacturing | 4502 | B2B Data Index | 2.60% | 0.98% | 1.04% |
| SaaS | 6692 | B2B Data Index | 5.00% | 1.87% | 1.52% |
| FinTech | 3415 | B2B Data Index | 2.20% | 0.81% | 0.70% |
| E-commerce | 4541 | B2B Data Index | 4.80% | 1.81% | 1.61% |
| Healthcare | 3395 | B2B Data Index | 3.00% | 1.08% | 1.21% |
| Seniority (Email rows): Manager | 12384 | B2B Data Index | 4.00% | 1.70% | 1.55% |
| VP | 6795 | B2B Data Index | 2.50% | 1.22% | 1.07% |
| C-level | 3366 | B2B Data Index | 1.40% | 0.66% | 0.65% |

Channel totals hit their targets exactly in expectation; realized gaps are Bernoulli sampling noise (Email 1.27% is about 1.6 standard errors below on 22,545 rows). Industry and seniority absolute levels are lower by design, because B2B Data Index describes well-targeted verified lists and the overall base comes from lemlist; only order and relative ratios are kept.

Instantly reference: the top 25% campaign threshold is 1.6x the average (5.5% / 3.43%), the top 10% threshold 3.1x (10.7% / 3.43%). In the synthetic Email channel, the best 25% of leads by true p average 3.50% (2.5x the mean) and the best 10% average 5.29% (3.8x). Definitions differ, so this is an order-of-magnitude check only.

![Calibration](figures/calibration.png)

LinkedIn targets in the chart come from Reachium; lemlist's 14.48% LinkedIn value and Instantly's 3.43% email average are shown only as dashed reference lines.

## Results (validation, n = 9001, 253 positives, base rate 2.81%)

| Model | Accuracy | Log loss | ROC AUC | PR AUC | Precision@top-10% | Lift@top-10% |
|---|---|---|---|---|---|---|
| NN (2-layer, pure NumPy, 16 hidden units) | 0.9719 | 0.1100 | 0.7957 | 0.1299 | 0.1222 | 4.35 |
| Logistic Regression (scikit-learn, C=0.1) | 0.9719 | 0.1101 | 0.7957 | 0.1284 | 0.1211 | 4.31 |

ROC AUC difference (NN - LR) = +0.0000, bootstrap 95% CI [-0.0012, +0.0014]: no difference.

Accuracy is meaningless here (predicting "no reply" for everyone gives about 97.2%). PR AUC and lift matter: 12.2% of the top 900 scored leads reply versus 2.8% at random, about 4.3x more replies for the same outbound effort. The nonlinear terms do not give the NN a measurable edge at this data size.

![Loss curves](figures/loss_curves.png)

![ROC and PR](figures/roc_pr_curves.png)

### Feature effects: learned vs true

Left: TRUE generator log-odds weights vs LR coefficients (numeric per 1 std). Tags: [benchmark totals, approx.] approximate LinkedIn effect derived from channel totals (logit(7.47%) - logit(1.40%) = +1.74); [fictional, BDI ratio] fiction inspired by B2B Data Index ratios; [fictional] entirely fictional. Right: permutation importance for NN and LR (validation ROC AUC drop, 10 repeats).

![Feature effects](figures/feature_effects.png)

Channel is by far the most important feature, followed by tech_fit, department and job_posts_90d. LR recovers channel, seniority and industry effects in the right direction. ICP note: per B2B Data Index, email reply rates fall with seniority (manager 4.0%, VP 2.5%, C-level 1.4%); in this data the only thing favoring C-level is the fictional tech_fit x seniority interaction.

### Loss landscape

Explained variance: PC1 96.15%, PC2 3.33%, total 99.48%.

![Contour + GD path](figures/landscape_contour.png)

![3D surface + GD path](figures/landscape_surface3d.png)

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

Training: full-batch gradient descent, learning rate 0.5, 3000 steps; the full parameter vector and train/validation loss are recorded every step. Split: stratified 70% train (20,999) / 30% validation (9,001), seed = 7; numeric features standardized with train statistics; categoricals one-hot (15 inputs). Hidden size {4, 8, 16}, L2 {1e-3, 1e-2, 3e-2} and LR's C {0.01, 0.1, 1, 10, 100, 1e4} were chosen by log loss on a 25% inner split of the training rows without touching validation: h=16, L2=1e-3, C=0.1.

### Gradient check

Central differences per parameter, h = 1e-5, float64, 300 training rows. `main.py` stops if it fails.

| Data | Parameters | Relative error | Max abs diff | Result |
|---|---|---|---|---|
| Synthetic | 273 | 6.038e-11 | 1.155e-11 | PASS |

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
python scripts/download_real_data.py   # optional: additional validation data (data/real/, not committed)
python main.py
```

`main.py` generates the synthetic data and runs the main experiment; if `data/real/Leads.csv` exists it also runs the additional validation, otherwise it prints a warning and skips it. Outputs: `figures/`, `figures/real/`, `results.json`. Runtime: about 2 minutes on CPU.

## Limitations

- Only channel totals are calibrated to benchmarks; feature effects are fictional. The data does not reproduce a real pipeline's distributions, missing data or correlations.
- Benchmarks use different definitions: lemlist replies / messages sent; Reachium replies / accepted and replies / requests sent; B2B Data Index median of the 10th to 90th percentile range on well-targeted lists; Instantly campaign level. None is a lead-level probability.
- Reachium is one platform's customer base, and the largest 10 workspaces account for 76.19% of requests; B2B Data Index is measured on email, so applying its industry and seniority gaps to LinkedIn is an assumption.
- The LinkedIn share (25%) is a design choice; the overall positive rate depends on it.
- Synthetic NN training loss is still decreasing slightly at 3000 steps; longer training was not tested.
- The landscape is a 2D slice through the PCA plane of a 273-dimensional surface.
- The network itself is NumPy only; scikit-learn is used for the baseline model and metrics.

## Additional validation: real data (X Education)

This section is secondary. Its purpose is to show the same NumPy network works on real, messy data.

**This is inbound lead data from an education company (X Education, online courses); it is not B2B outbound data and it is not recent.** Target: `Converted`.

### Data year

No source states the collection year. What is known:
- The data was prepared by UpGrad and IIIT-B for a lead scoring case study assignment ("Acknowledgements" note on Kaggle copies).
- The Kaggle page used (venkatasubramanian/lead-scoring-case-study, version 1) was published / last updated on 2022-01-31.
- The oldest GitHub copies of this case study found are from June 2019 (e.g. bhardwaj-sunil/Lead_Scoring_Case_Study, 2019-06-16); the funnel image in the description has 2019-01-08 in its file name.
- Conclusion: the data existed by early 2019 at the latest; **collection year not stated.**

### Source and license

- Original: Kaggle, https://www.kaggle.com/datasets/venkatasubramanian/lead-scoring-case-study (license: **Unknown**). Kaggle requires login; the page was rate limited for automated access, and only title, description, date and license could be read via its API.
- Copy used: https://raw.githubusercontent.com/Devimullapudi/Lead_Scoring_Case-Study/main/Leads.csv
- Verification: 9240 rows, 37 columns, 3561 with Converted = 1 (38.54%). Row count and class split match the data explorer of another Kaggle copy (abhishekks03/leads-conversion-logistic-regression). Two independent GitHub copies (Devimullapudi and BharatPanera) are identical row by row, differing only in line endings.
- Because the license is unknown, the CSV is not committed; `scripts/download_real_data.py` downloads it to `data/real/` (gitignored).

### Preprocessing

- `Select` and empty strings are missing; categoricals get a "Missing" level, levels seen fewer than 30 times in train become "Other"; one-hot. Numeric: log1p, train-median fill plus a missing indicator. Yes/No columns become 0/1. Constant columns dropped (Magazine, Receive More Updates About Our Courses, Update me on Supply Chain Content, Get updates on DM Content, I agree to pay the amount through cheque).
- Dropped for leakage: Prospect ID, Lead Number (identifiers); Tags (sales status tags after contact); Lead Quality (rep judgement); Lead Profile (assigned after qualification); 4 Asymmetrique columns (scores from post-contact activity); Last Activity, Last Notable Activity (the last activity can be the conversion step itself).
- 66 inputs; stratified 70% train (6467) / 30% validation (2773).

### Results (validation, n = 2773, base rate 38.55%)

| Model | Accuracy | Log loss | ROC AUC | PR AUC | Precision@top-10% | Lift@top-10% |
|---|---|---|---|---|---|---|
| NN (8 hidden units) | 0.8154 | 0.4192 | 0.8790 | 0.8310 | 0.9603 | 2.49 |
| Logistic Regression (C=1.0) | 0.7948 | 0.4632 | 0.8498 | 0.7944 | 0.9278 | 2.41 |

ROC AUC difference (NN - LR) = +0.0292, bootstrap 95% CI [+0.0213, +0.0367]: here the NN is significantly better. The top feature is "Total Time Spent on Website" (an inbound engagement signal). Gradient check: 545 parameters, relative error 1.138e-10, PASS. PCA explained variance: PC1 88.07%, PC2 9.08%.

![Loss curves (real)](figures/real/loss_curves.png)

![ROC and PR (real)](figures/real/roc_pr_curves.png)

![Feature importance (real)](figures/real/feature_importance.png)

![Contour (real)](figures/real/landscape_contour.png)

![3D surface (real)](figures/real/landscape_surface3d.png)
