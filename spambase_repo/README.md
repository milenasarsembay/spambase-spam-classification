# Email spam classification with Spambase (CMP6202)

Compares logistic regression (plain and log-transformed), random forest and gradient boosting
for spam detection, with and without two collection-specific features (`george`, `650`).

## Run it
```bash
pip install -r requirements.txt
python spambase_experiment.py      
```
All tables, figures and `facts.json` are written to `results/`. The report quotes these files.

## Contents
| Path | What it is |
|---|---|
| `spambase_experiment.py` | Full pipeline: load, grouped split, EDA, tuning, test evaluation, extras |
| `data/spambase.data`, `data/spambase.names` | Raw UCI Spambase files (CC BY 4.0; Hopkins et al., 1999) |
| `results/` | CSV metrics, figures, `facts.json` (all numbers quoted in the report) |

## Method in brief
* 80/20 split with `StratifiedGroupKFold` (seed 42); emails identical on the 55 shared features stay together.
* 5-fold grouped CV inside the training set; `GridSearchCV` scored on spam F1.
* One evaluation on the held-out test set; McNemar tests, bootstrap CIs, permutation importance, threshold tuning.

Reported run: Python 3.13, scikit-learn 1.9.1, pandas 3.0.5, numpy 2.5.3.
Data source: https://doi.org/10.24432/C53G6X
