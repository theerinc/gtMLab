# nn-from-scratch: a pure NumPy neural network for B2B lead scoring

[Türkçe sürüm: README.md](README.md)

> **WARNING: All data in this project is SYNTHETIC.** It does not describe any real company, person or CRM record. It is generated in `src/data.py` from known weights, noise and a fixed seed. The goal is to demonstrate the method, not to predict real conversion rates.

## Purpose (GTM / RevOps context)

B2B sales teams face hundreds of leads every week and must decide which to work first. Lead scoring turns firmographic and technographic signals into a "replied / won" probability and ranks the list. This project:

- Implements a 2-layer neural network with NumPy only and derives backprop by hand.
- Verifies the gradients numerically (gradient check).
- Projects the training trajectory onto 2 PCA directions and plots the loss landscape.
- Compares against scikit-learn logistic regression and puts the learned effects next to the TRUE weights used to generate the data.

Engagement data (email opens/clicks, web visits) is deliberately excluded: features are limited to firmographic, technographic and channel information available before outreach.

## Data and generation rules

`data/synthetic_leads.csv`, 1000 rows, seed = 42.

| Column | Generation |
|---|---|
| employees | 10^N(2.3, 0.6), clipped to [10, ~20000] |
| industry | Manufacturing 0.20, SaaS 0.30, FinTech 0.15, E-commerce 0.20, Healthcare 0.15 |
| seniority | Manager 0.55, VP 0.30, C-level 0.15 |
| department | Finance 0.15, Sales 0.30, Marketing 0.25, RevOps 0.10, IT 0.20 |
| job_posts_90d | Poisson(exp(0.6 * (log10(employees) - 2.3) + 1.0)), open roles in the last 90 days |
| recent_funding | Bernoulli(0.20) |
| tech_fit | Beta(2, 2), tech stack fit between 0 and 1 |
| channel | Outbound Email 0.45, LinkedIn 0.30, Referral 0.10, Event 0.15 |
| converted | Target: replied / won (0/1) |

Target logit (e = log10(employees) - 2.3, senior = 1 if VP or C-level):

```
z = -2.7
    + 0.35 * e - 0.60 * e^2                                 # mid-market sweet spot (nonlinear)
    + 0.08 * job_posts_90d + 0.80 * 1[job_posts_90d >= 6]   # hiring spike threshold
    + 0.70 * recent_funding
    + 1.20 * (tech_fit - 0.5)
    + 1.50 * (tech_fit - 0.5) * senior                      # interaction: senior buyer x tech fit
    + industry:   Manufacturing 0, SaaS 0.9, FinTech 0.7, E-commerce 0.4, Healthcare 0.1
    + seniority:  Manager 0, VP 0.8, C-level 0.6
    + department: Finance 0, Sales 0.6, Marketing 0.3, RevOps 0.9, IT -0.2
    + channel:    Outbound Email 0, LinkedIn 0.3, Referral 1.0, Event 0.5
    + N(0, 0.6)                                             # logit noise
p = sigmoid(z),  converted ~ Bernoulli(p)
```

Positive rate: 29.5%. Bernoulli sampling plus noise means no model can reach 100%.

Preprocessing: categoricals one-hot encoded (first level dropped as baseline), numeric columns (log10 employees, job_posts_90d, tech_fit) standardized with training statistics only. Split: stratified 70% train (699) / 30% validation (301), seed = 7. 17 input columns.

## Architecture

Exactly 2 layers: `X (17) -> tanh hidden (8) -> sigmoid output (1)`, 153 parameters.

Loss: binary cross entropy + L2 (lambda = 0.01, weights only).

### Backprop

```
Z1 = X W1 + b1,   H = tanh(Z1),   Z2 = H W2 + b2,   P = sigmoid(Z2)

dZ2 = (P - y) / n                  # sigmoid + BCE simplify together
dW2 = H^T dZ2 + lambda W2,   db2 = sum(dZ2)
dH  = dZ2 W2^T
dZ1 = dH * (1 - H^2)               # tanh'(z) = 1 - tanh(z)^2
dW1 = X^T dZ1 + lambda W1,   db1 = sum(dZ1)
```

`flatten` / `unflatten` in `src/nn.py` map parameters to a single vector, used by both the gradient check and the landscape.

## Gradient check

Central differences per parameter, h = 1e-5, float64, on 200 training rows.

| Parameters | Relative error | Max abs diff | Result |
|---|---|---|---|
| 153 | 1.074e-10 | 1.609e-11 | PASS (< 1e-6) |

## Training

Full-batch gradient descent, learning rate 0.3, 1500 steps. The full parameter vector and train/validation loss are stored at every step (1501 x 153). Hidden size (4 / 8) and L2 (1e-3 to 3e-2) were picked with a small sweep on an inner split of the training set, without touching validation.

![Loss curves](figures/loss_curves.png)

The NN curve includes the L2 term; LR lines are plain log loss.

## Results (validation, n = 301, positive rate 29.6%)

| Model | Accuracy | Log loss | ROC AUC | Precision@top-10% |
|---|---|---|---|---|
| NN (2-layer, pure NumPy) | 0.7608 | 0.5280 | 0.7358 | 0.7333 |
| Logistic Regression (scikit-learn) | 0.7674 | 0.5284 | 0.7338 | 0.7333 |

Precision@top-10% is the share of true positives among the top 30 scored leads. A random ranking would give about 0.30, so both models lift it about 2.5x. That is the question a sales team cares about: "if we work the top 30 leads, how many respond?"

Takeaway: even with nonlinear terms in the generator, 1000 rows and logit noise are not enough for the NN to beat LR meaningfully; the gaps are within validation noise. An honest result: on small B2B datasets a simple model is often enough. All numbers come from `python main.py` and `results.json`.

![ROC](figures/roc_curves.png)

## Loss landscape

1. Subtract the final parameters from every snapshot: `D = theta_t - theta_final`.
2. PCA via NumPy SVD on `D`; the top 2 right singular vectors are the directions.
3. Evaluate the training loss on a 61 x 61 grid over `theta_final + a * d1 + b * d2`.
4. Project the GD path onto that plane and draw it on the contour and 3D surface.

Explained variance: PC1 = 92.56%, PC2 = 6.00%, total = 98.56%.

![Contour + GD path](figures/landscape_contour.png)

![3D surface + GD path](figures/landscape_surface3d.png)

## Feature effects: learned vs true

Left: TRUE linear generator weights vs LR coefficients (numeric features per 1 std, one-hot relative to baseline; nonlinear terms not shown). Right: permutation importance for NN and LR (validation AUC drop when all columns of a feature are shuffled together, 20 repeats).

![Feature effects](figures/feature_effects.png)

tech_fit, job_posts_90d, department and seniority are the strongest groups for both models, consistent with the generator. LR recovers RevOps, VP, Marketing and Referral close to their true values, but with 699 training rows it overstates Sales (1.13 vs true 0.6) and flips the sign for FinTech and Event. Practical ICP lesson: with small samples, trust group-level effects more than individual coefficients.

## How to run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

## Limitations

- Synthetic data; it does not reflect real pipeline distributions, missing data or label delay.
- 301 validation rows; metric gaps at this size are not statistically significant. No cross-validation or bootstrap intervals.
- The landscape is a 2D slice through the PCA plane of the trajectory, not the full 153-dimensional surface.
- Precision@top-10% uses 30 leads; one lead moves it by 3.3 points.
- LR captures only linear terms; interactions and thresholds are not modeled by it.
- The network itself is NumPy only; scikit-learn is used for the baseline model and metrics.
