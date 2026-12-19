<p align="center">
  <img src="banner.png" alt="Superstore — Profit Margin Regression" width="100%">
</p>

<h1 align="center">Superstore — Profit Margin Regression</h1>

<p align="center">
  <img alt="Best model" src="https://img.shields.io/badge/best_model-Gradient%20Boosting-success">
  <img alt="Test R2" src="https://img.shields.io/badge/Test_R%C2%B2-0.963-blue">
  <img alt="CV R2" src="https://img.shields.io/badge/5_fold_CV_R%C2%B2-0.957-blue">
  <img alt="Test MAE" src="https://img.shields.io/badge/Test_MAE-0.061-informational">
  <img alt="Python" src="https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white">
  <img alt="scikit-learn" src="https://img.shields.io/badge/scikit--learn-pipelines-F7931E?logo=scikitlearn&logoColor=white">
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/License-MIT-green"></a>
</p>

<p align="center">
  A team project by <b>Gradient Zero</b>: predict how profitable an order line will be — its <b>profit margin</b> (<code>Profit / Sales</code>) — using only information known <i>at the time of sale</i>. Built progressively: from a naive baseline, through linear and tree models, to ensembles, with leakage-aware validation and a data-backed error analysis.
</p>

---

## 🎯 The problem

Before an order is placed, can we tell whether it will be profitable? The honest version of this question only allows **pre-sale information**: order metrics (`Sales`, `Quantity`, `Discount`) and order attributes (`Category`, `Sub-Category`, `Segment`, `Ship Mode`, `Region`). `Profit` itself is strictly excluded — it's the answer, not a feature.

**Why predict margin instead of raw profit?** A handful of very large orders (up to ~\$22.6K in sales) dominate the raw profit scale. Verified in the notebook: a 3-feature linear model on raw profit produces unstable 5-fold CV results (R² from **−0.724 to 0.464**, mean **0.153**), while the same model on `Profit / Sales` is stable and strong (**0.747**). Scaling the target fixes the model.

## 📊 Results: the full model progression

Every step adds something measurable. All numbers are honest: CV on the training set only, final metrics on a held-out test set.

| # | Model | Features | 5-fold CV R² | Test R² | Test MAE | Test RMSE |
|---|---|---|---:|---:|---:|---:|
| 0 | Baseline (average margin) | none | −0.001 | 0.000 | 0.292 | 0.473 |
| 1 | Linear Regression (discount only) | 1 numeric | 0.745 | 0.749 | 0.170 | 0.237 |
| 2 | Decision Tree (depth 3) | 3 numeric | 0.871 | 0.880 | 0.125 | 0.164 |
| 3 | Decision Tree (depth 6) | 3 numeric + 5 categorical | 0.939 | 0.944 | 0.076 | 0.112 |
| 4 | Random Forest | 3 numeric + 5 categorical | 0.956 | 0.961 | 0.059 | 0.093 |
| 5 | **Gradient Boosting** 🏆 | 3 numeric + 5 categorical | **0.957** | **0.963** | 0.061 | **0.091** |

The winning model cuts the baseline's test MAE by **~79%** (0.292 → 0.061) and explains ~96% of the variance in order-line profitability.

<p align="center">
  <img src="images/pred_vs_actual.png" width="480" alt="Actual vs predicted margins (Gradient Boosting)">
</p>

## 🧭 How the project is built

1. **EDA with a target-formulation check** — why margin beats raw profit, verified in code.
2. **Feature engineering** — two leak-free feature sets: core numeric (`Sales`, `Quantity`, `Discount`) and full pre-sale features (adding 5 categorical columns via `OneHotEncoder` **inside a scikit-learn pipeline**, fit strictly on each training fold).
3. **Progressive modeling** — naive baseline → linear model → shallow tree → depth sweep with CV → ensembles.
4. **Validation** — a leakage check with `GroupKFold` by `Order ID`.
5. **Error analysis** — where and why the best model is still wrong.

## 🔍 What the data says

The target itself is unusual: most order lines earn a positive margin concentrated around +30%, with a long, painful tail reaching down to −2.3 — those are the order lines this project is built to catch.

<p align="center">
  <img src="images/margin_distribution.png" width="560" alt="Distribution of profit margin">
</p>

### Discount is the story

`Discount` correlates with margin at **r = −0.86**. The linear model (`Margin ≈ 0.425 − 1.944 × Discount`) puts the **break-even point at ~22% discount**, and every discount tier from 30% up loses money on average:

<p align="center">
  <img src="images/margin_by_discount.png" width="560" alt="Average margin by discount level">
</p>

### Regional gaps are a discounting problem, not a geography problem

Central looks like a bad region (−10.4% average margin vs +21.9% in West) — but at **zero discount, all four regions are virtually identical** (33.6%–34.5% base margin). Central simply discounts much harder (24.0% average discount, with 12.9% of its rows at a brutal 80%):

<p align="center">
  <img src="images/margin_by_region.png" width="440" alt="Margin by region">
</p>

### Product mix carries strong signal

`Binders` (−20.0%), `Appliances` (−15.7%), `Tables` (−14.8%), `Bookcases` (−12.7%) and `Machines` (−7.2%) lose money on average, while `Labels` (+43.0%), `Paper` (+42.6%) and `Envelopes` (+42.3%) exceed +42%. That's why adding the 5 categorical columns lifts the depth-3 tree's CV R² from 0.871 to 0.891:

<p align="center">
  <img src="images/margin_by_subcategory.png" width="560" alt="Margin by sub-category">
</p>

<p align="center">
  <img src="images/correlation.png" width="440" alt="Correlation heatmap">
</p>

### Regularization matters

Sweeping tree depth with 5-fold CV (test set untouched): depth 6 reaches **CV R² = 0.939** with a tiny train–CV gap (0.004); an unconstrained tree (depth 100) memorizes the training data (train R² = 1.000) and *drops* to 0.924 (gap 0.076). Deeper isn't better.

<p align="center">
  <img src="images/linear_model_fit.png" width="560" alt="Discount vs margin with linear fit">
</p>

## 🛡️ Validation: the leakage check

A Superstore order contains multiple line items, so a random row split puts items of the same order in both train and test — 67.7% of test rows share an `Order ID` with training rows. Does that inflate the scores? We re-ran the same training set with **`GroupKFold(5)` grouped by `Order ID`**:

| Model | KFold CV R² | GroupKFold CV R² |
|---|---:|---:|
| Decision Tree (depth 6) | 0.939 | 0.939 |
| Random Forest | 0.956 | 0.957 |
| Gradient Boosting | 0.957 | 0.956 |

Identical within ±0.001 — performance is **not** inflated by split-order leakage and generalizes to completely unseen orders.

## 🔬 Error analysis: where is the best model wrong?

Residual error is lowest for **Office Supplies** (MAE 0.045) — not because it's stable overall (it actually has the widest margin spread), but because once `(Sub-Category, Discount)` is known its within-group spread collapses (0.057) and it supplies 60.3% of all training rows. Error concentrates in `Machines` (0.133), `Fasteners` (0.131), `Accessories` (0.113) and at steep discounts (MAE 0.125 at 50% discount, 0.150 at 60%), where product-level factors outside our pre-sale features create noise.

## 🎁 Conclusion in one paragraph

The dataset is clean (9,994 rows, zero missing, 18.7% of rows losing money). **Discount is the primary driver of profitability** (r = −0.86, break-even ≈ 22%); regional and category gaps trace back to discounting behavior; pre-sale categorical context adds real predictive power; CV-guided regularization prevents overfitting; and **Gradient Boosting** reaches **Test R² = 0.963 / MAE = 0.061**, with a `GroupKFold` check confirming no leakage. All findings reflect predictive association rather than causation.

## 📁 Repository structure

```
gradient-zero-superstore-regression/
├── Gradient_Zero_Superstore_Regression.ipynb   # the full project notebook
├── Sample - Superstore.csv                     # dataset (9,994 rows, 2014–2017)
├── images/                                     # figures used in this README
├── requirements.txt
├── LICENSE
└── README.md
```

## 🚀 Getting started

```bash
git clone https://github.com/<your-username>/gradient-zero-superstore-regression.git
cd gradient-zero-superstore-regression
pip install -r requirements.txt
jupyter notebook Gradient_Zero_Superstore_Regression.ipynb
```

The notebook reads `Sample - Superstore.csv` from the repo root — it runs top-to-bottom with no path edits.

## 👥 Project Team — Gradient Zero

| | | |
|---|---|---|
| Mustafa Darwish | Abdullah Mabrouk | Ziad Sultan |
| Mohamed Hammad | Abdullah Elfar | Ammar Ali |
| Esraa Masoud | Esraa Elsaeed | Mariam Mohamed |
| Enas Badawy | | |

## 📄 License

Released under the [MIT License](LICENSE).
