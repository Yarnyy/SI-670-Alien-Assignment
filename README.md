# Predicting Multi-Planet Exoplanet Host Stars

SI 670 Applied Machine Learning, Fall 2026 (Team Alien)

**Question:** using only a star's observable properties (temperature, radius, mass, metallicity, surface gravity), can we predict whether it hosts one known planet or several?

**Short answer:** somewhat. The best model, a Random Forest, reaches a test ROC AUC of **0.71** (0.5 = random guessing). The signal is real but weak, and adding observational context such as distance, brightness, and discovery method does not improve it.

## Project layout

```
si670-exoplanet-project/
├── multiplanet_hosts.ipynb   # full analysis, run top to bottom
├── data/                     # input CSV from the NASA Exoplanet Archive
├── figures/                  # fig1–fig8, saved by the notebook (300 dpi)
└── results/                  # metric tables (CSV), saved by the notebook
```

## Data

- **Source:** NASA Exoplanet Archive, [Planetary Systems Composite Parameters (PSCompPars)](https://exoplanetarchive.ipac.caltech.edu/cgi-bin/TblView/nph-tblView?app=ExoTbls&config=PSCompPars) table
- **File used:** `data/PSCompPars_2026.11.14_13.55.11.csv` (downloaded 2026-11-14): 6,470 planets around 4,862 host stars
- **Unit of analysis:** the table has one row per planet, so we collapse it to **one row per star**. This stops multi-planet stars from being counted several times and keeps the same star out of both the train and test sets.
- **Target:** `is_multi = 1` if the star has 2 or more known planets (`sy_pnum >= 2`), else 0. About 22% of stars are multi-planet hosts.
- **Cleaning:** we drop stars that are missing any stellar feature (13.4% of stars, under our 20% threshold). This leaves **4,191 stars** (24.6% multi-planet).

| Feature | Meaning | Used in |
|---|---|---|
| `st_teff` | Stellar surface temperature (K) | Both experiments |
| `log_st_rad` | log10 stellar radius (solar radii) | Both experiments |
| `log_st_mass` | log10 stellar mass (solar masses) | Both experiments |
| `st_met` | Metallicity [Fe/H] (dex) | Both experiments |
| `st_logg` | Surface gravity, log10(cm/s²) | Both experiments |
| `log_sy_dist` | log10 distance from Earth (pc) | Experiment 2 only |
| `sy_kmag` | K-band brightness (mag) | Experiment 2 only |
| `sy_snum` | Number of stars in the system | Experiment 2 only |
| `first_discoverymethod` | How the star's first planet was found | Experiment 2 only |

Left out to avoid leakage: `sy_pnum` (the answer itself), all planet (`pl_`) columns, and `ttv_flag`. Also left out: `st_spectype`, which is about 65% missing.

## Methods

- 80/20 stratified train/test split (3,352 / 839 stars), `random_state = 42`
- Each model runs in a pipeline: `StandardScaler` on numeric features (plus `OneHotEncoder` on discovery method in Experiment 2), then the classifier
- Models: a baseline that always predicts "1 planet", Logistic Regression, k-Nearest Neighbors, Decision Tree, and Random Forest
- Class imbalance: `class_weight="balanced"` (k-NN uses `weights="distance"`)
- Tuning: `GridSearchCV` with 5-fold stratified cross-validation on the training set, scored by ROC AUC
- Interpretation: permutation importance on the test set and Logistic Regression coefficients

## Results

### Experiment 1: stellar features only (held-out test set)

| Model | Accuracy | Balanced Acc. | Precision | Recall | F1 | ROC AUC | PR AUC |
|---|---|---|---|---|---|---|---|
| Baseline (always 1 planet) | 0.754 | 0.500 | 0.000 | 0.000 | 0.000 | 0.500 | 0.246 |
| Logistic Regression | 0.557 | 0.541 | 0.279 | 0.510 | 0.361 | 0.572 | 0.297 |
| k-Nearest Neighbors | 0.753 | 0.499 | 0.000 | 0.000 | 0.000 | 0.643 | 0.344 |
| Decision Tree | 0.564 | 0.582 | 0.307 | 0.617 | 0.410 | 0.610 | 0.330 |
| **Random Forest** | 0.738 | **0.636** | **0.464** | 0.437 | **0.450** | **0.713** | **0.474** |

Accuracy is misleading here: the baseline scores 75% by never predicting a multi-planet star. Balanced accuracy, ROC AUC, and PR AUC are the metrics to compare.

**Confusion matrix (Random Forest, 839 test stars):**

| | Predicted 1 planet | Predicted 2+ planets |
|---|---|---|
| **True 1 planet** (633) | 529 (84%) | 104 (16%) |
| **True 2+ planets** (206) | 116 (56%) | 90 (44%) |

The model catches 44% of multi-planet hosts, and 46% of the stars it flags really are multi-planet hosts. Random guessing would get 25%.

**Which stellar properties matter?** Permutation importance (drop in test ROC AUC when a feature is shuffled) ranks **mass** first (0.12), then temperature (0.09), surface gravity (0.07), metallicity (0.07), and radius (0.07). Logistic Regression gives mass the largest coefficient, and it is negative: lower-mass stars are somewhat more likely to be multi-planet hosts. Mass, radius, gravity, and temperature are strongly correlated with each other, so treat individual coefficients with caution.

### Experiment 2: adding observational context

| Model | ROC AUC, stellar only | ROC AUC, stellar + context |
|---|---|---|
| Logistic Regression | 0.572 | 0.582 |
| k-Nearest Neighbors | 0.643 | 0.649 |
| Decision Tree | 0.610 | 0.604 |
| Random Forest | 0.713 | 0.694 |

Adding distance, brightness, number of stars, and discovery method changes ROC AUC by at most ±0.02. Even with context available, the Random Forest relies mostly on the stellar features. The predictive signal, weak as it is, comes from the stars themselves rather than from how they were observed.

### Precision vs. recall trade-off (Random Forest)

| Goal: catch this share of multi-planet hosts | Threshold | Precision |
|---|---|---|
| 80% | ≈ 0.31 | ≈ 0.34 |
| 60% | ≈ 0.42 | ≈ 0.38 |
| 40% | ≈ 0.51 | ≈ 0.47 |

## Limitations

- **Detection bias:** a star with "1 known planet" may have more planets that haven't been found yet, so the labels are noisy.
- **Selection bias:** after cleaning, about 99% of stars were found by transit (81%) or radial velocity (18%), so the results mostly describe those survey populations.
- **Missing data is not random:** only 8% of the dropped stars are multi-planet hosts, compared with 24% of the kept stars.
- **Snapshot of a changing catalog:** the archive updates often, so a newer download will give slightly different counts and scores. Re-runs on the same machine give identical numbers, but running on a different computer or Python setup can shift some scores in the second or third decimal.

## Figures

| File | Contents |
|---|---|
| `figures/fig1_class_balance.png` | Number of known planets per star |
| `figures/fig2_feature_distributions.png` | Stellar feature distributions, single- vs. multi-planet hosts |
| `figures/fig3_model_comparison.png` | ROC AUC, PR AUC, recall, and F1 by model vs. baseline |
| `figures/fig4_roc_curves.png` | ROC curves, stellar features only |
| `figures/fig5_confusion_matrix.png` | Confusion matrix for the best model (Random Forest) |
| `figures/fig6_feature_importance.png` | Permutation importance of stellar features |
| `figures/fig7_stellar_vs_context.png` | ROC AUC with and without observational context |
| `figures/fig8_precision_recall_tradeoff.png` | Precision and recall by decision threshold |

## Result tables

| File | Contents |
|---|---|
| `results/test_metrics_stellar_only.csv` | Test metrics, Experiment 1 |
| `results/test_metrics_with_context.csv` | Test metrics, Experiment 2 |
| `results/roc_auc_stellar_vs_context.csv` | ROC AUC comparison between experiments |
| `results/permutation_importance_Stellar.csv` | Permutation importance, Random Forest (stellar only) |

## How to run

Requirements: Python 3.10+ (tested with 3.12), pandas 2.2.2, numpy 1.26.4, scikit-learn 1.4.2, matplotlib 3.8.4, and Jupyter.

```bash
pip install pandas numpy scikit-learn matplotlib jupyter
cd si670-exoplanet-project
jupyter notebook multiplanet_hosts.ipynb
```

Then choose **Kernel → Restart & Run All**. The notebook uses paths relative to `si670-exoplanet-project/`. A full run takes about 1–2 minutes.

To use a newer copy of the data, download PSCompPars from the archive link above (**Download Table → CSV, all columns**) into `data/`. Then update `data_path` in the Setup cell (section 1).

**Google Colab:** upload the notebook and the CSV, then set `data_path` to the uploaded file's path.
