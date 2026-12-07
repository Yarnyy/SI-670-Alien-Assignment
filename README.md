# Predicting Multi-Planet Exoplanet Host Stars

SI 670 Applied Machine Learning, Fall 2026 (Team Alien)

Can a star's observable properties (temperature, radius, mass, metallicity, surface gravity) predict whether it hosts one known planet or several? The notebook trains and compares a baseline, Logistic Regression, k-NN, Decision Tree, and Random Forest classifiers.

## Project layout

```
si670-exoplanet-project/
├── multiplanet_hosts.ipynb   # main analysis, run top to bottom
├── multiplanet_hosts.py      # same code as a plain script (# %% cells)
├── data/                     # put the input CSV here (see "Getting the data")
├── figures/                  # created by the notebook: fig1–fig8 PNGs
├── results/                  # created by the notebook: metric tables (CSV)
└── ANALYSIS_NOTES.md         # results summary and discussion notes
```

## Requirements

- Python 3.10 or newer (tested with 3.12)
- pandas, numpy, scikit-learn, matplotlib
- Jupyter (only if you run the `.ipynb`)

Install everything with:

```bash
pip install pandas numpy scikit-learn matplotlib jupyter
```

Versions used to produce the reported results: pandas 2.2.2, numpy 1.26.4, scikit-learn 1.4.2, matplotlib 3.8.4.

## Getting the data

The input is the **Planetary Systems Composite Parameters (PSCompPars)** table from the NASA Exoplanet Archive. If the CSV isn't included with this submission, download it yourself:

1. Go to https://exoplanetarchive.ipac.caltech.edu/cgi-bin/TblView/nph-tblView?app=ExoTbls&config=PSCompPars
2. Click **Download Table**, choose **CSV format**, and select **all columns** (not just the default ones).
3. Save the file in `data/`.

The notebook needs at least these columns: `pl_name`, `hostname`, `sy_pnum`, `sy_snum`, `sy_dist`, `sy_kmag`, `discoverymethod`, `disc_year`, `st_teff`, `st_rad`, `st_mass`, `st_met`, `st_logg`. The archive's `#` comment header at the top of the file is fine; the notebook skips it.

Our results use the version downloaded on 2026-11-14 (`PSCompPars_2026.11.14_13.55.11.csv`, 6,470 planets). The archive updates often, so a newer download will give slightly different counts and scores.

## How to run

1. Open a terminal in `si670-exoplanet-project/` (the notebook uses paths relative to this folder).
2. If your CSV has a different filename, edit `DATA_PATH` in the **Setup** cell (section 1):
   ```python
   DATA_PATH = Path("data/PSCompPars_2026.11.14_13.55.11.csv")
   ```
3. Run the notebook top to bottom:
   ```bash
   jupyter notebook multiplanet_hosts.ipynb
   ```
   Then choose **Kernel → Restart & Run All**. Or run the script version instead:
   ```bash
   python multiplanet_hosts.py
   ```

A full run takes about 1–2 minutes on a laptop. All randomness uses `RANDOM_STATE = 42`, so reruns on the same CSV give the same numbers.

**Google Colab:** upload the notebook and the CSV, then set `DATA_PATH = Path("PSCompPars_....csv")` (or wherever you uploaded it). Colab already has all required packages.

## Outputs

| Path | Contents |
|---|---|
| `figures/fig1_class_balance.png` … `fig8_precision_recall_tradeoff.png` | Eight 300 dpi figures used in the poster and report |
| `results/test_metrics_stellar_only.csv` | Test-set metrics for every model, stellar features only |
| `results/test_metrics_with_context.csv` | Same, with observational context features added |
| `results/roc_auc_stellar_vs_context.csv` | ROC AUC comparison between the two feature sets |
| `results/permutation_importance_stellar.csv` | Permutation importance for the best model |

See [ANALYSIS_NOTES.md](ANALYSIS_NOTES.md) for the pipeline details, result tables, and interpretation.

