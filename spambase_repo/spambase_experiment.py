"""
CMP6202 - Email spam classification with Spambase.

Run from the repository root:  python spambase_experiment.py
Everything the report quotes (tables, figures) is written to ./results.

Pipeline
  1. Load data + read feature names from spambase.names
  2. Grouped, stratified 80/20 split (identical inputs never straddle the split)
  3. EDA on the TRAINING set only
  4. Grid-search each model with 5-fold grouped CV (scored on spam F1)
  5. Evaluate once on the held-out test set
  6. Extras: McNemar test, bootstrap CIs, permutation importance, threshold tuning
"""
import re, json, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import binomtest, skew
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (confusion_matrix, f1_score, precision_score, recall_score,
                             accuracy_score, precision_recall_curve)

warnings.filterwarnings("ignore")
SEED = 42
OUT = "results"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
C_LEG, C_SPAM = "#3b6ea5", "#d1603d"

# ---------------------------------------------------------------- 1. load
names = [m.group(1) for line in open("data/spambase.names")
         for m in [re.match(r"^(\S+?):\s*continuous", line)] if m]
assert len(names) == 57, "expected 57 feature names"          # punctuation in char_freq_* trips naive parsers
df = pd.read_csv("data/spambase.data", header=None, names=names + ["spam"])
X, y = df[names], df["spam"].to_numpy()
DROP = ["word_freq_george", "word_freq_650"]                    # collection-specific features (see UCI docs)
SHARED = [c for c in names if c not in DROP]                    # the 55 features common to both experiments

# ---------------------------------------------------------------- 2. split
# Group rows that are identical on the 55 shared features, so duplicates cannot leak across the split.
groups = pd.factorize(X[SHARED].round(8).astype(str).agg("|".join, axis=1))[0]
train_idx, test_idx = next(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(X, y, groups))
Xtr, ytr, Xte, yte, gtr = X.iloc[train_idx], y[train_idx], X.iloc[test_idx], y[test_idx], groups[train_idx]
assert not set(groups[train_idx]) & set(groups[test_idx])
cv = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(Xtr, ytr, gtr))
facts = dict(rows=len(df), spam=int(y.sum()), duplicates=int(df.duplicated().sum()),
             train=len(train_idx), test=len(test_idx), test_spam=int(yte.sum()),
             missing=int(df.isna().sum().sum()))

# ---------------------------------------------------------------- 3. EDA (training data only)
nz = (Xtr > 0).groupby(ytr).mean() * 100                        # % of emails in each class containing the feature
gap = (nz.loc[1] - nz.loc[0]).sort_values()
top = pd.concat([gap.head(5), gap.tail(5)])
eda = pd.DataFrame({"legit_pct": nz.loc[0, top.index], "spam_pct": nz.loc[1, top.index], "gap": top})
eda.round(1).to_csv(f"{OUT}/eda_top_features.csv")
corr = Xtr.corr().abs().where(np.triu(np.ones((57, 57), bool), 1)).stack()
facts["corr_pairs_gt_0.7"] = int((corr > 0.7).sum())
facts["corr_top"] = [(a, b, round(float(v), 2)) for (a, b), v in corr.sort_values(ascending=False).head(3).items()]
sk = Xtr.apply(skew)
facts["skew_gt_5"] = int((sk > 5).sum())
cap = Xtr["capital_run_length_total"]
facts["cap_total_median"], facts["cap_total_max"] = float(cap.median()), float(cap.max())
facts["cap_total_p99"] = float(cap.quantile(.99))
facts["cap_median_spam_vs_legit"] = [float(cap[ytr == 1].median()), float(cap[ytr == 0].median())]

fig, ax = plt.subplots(figsize=(6.4, 3.4))                      # Fig 1: class balance
cnt = np.bincount(ytr); ax.bar(["Legitimate", "Spam"], cnt, color=[C_LEG, C_SPAM])
for i, v in enumerate(cnt): ax.text(i, v + 30, f"{v:,}  ({v/len(ytr):.1%})", ha="center")
ax.set_ylabel("Emails"); ax.set_title("Class balance in the training set"); fig.tight_layout()
fig.savefig(f"{OUT}/fig1_class_balance.png", dpi=200); plt.close(fig)

fig, ax = plt.subplots(figsize=(6.4, 3.8))                      # Fig 2: most class-separating features
lab = [c.replace("word_freq_", "word: ").replace("char_freq_", "char: ") for c in top.index]
pos = np.arange(len(top)); ax.barh(pos + .2, eda.legit_pct, .4, color=C_LEG, label="Legitimate")
ax.barh(pos - .2, eda.spam_pct, .4, color=C_SPAM, label="Spam")
ax.set_yticks(pos); ax.set_yticklabels(lab); ax.invert_yaxis(); ax.legend(frameon=False)
ax.set_xlabel("% of emails in the class where the feature is present")
ax.set_title("Features with the largest class gap (training set)"); fig.tight_layout()
fig.savefig(f"{OUT}/fig2_feature_presence.png", dpi=200); plt.close(fig)

fig, ax = plt.subplots(figsize=(6.4, 3.4))                      # Fig 3: heavy tails
ax.boxplot([np.log10(cap[ytr == 0]), np.log10(cap[ytr == 1])], tick_labels=["Legitimate", "Spam"], showfliers=True,
           flierprops=dict(markersize=2, alpha=.4))
ax.set_ylabel("log10(total capital letters)"); ax.set_title("capital_run_length_total is heavily right-skewed")
fig.tight_layout(); fig.savefig(f"{OUT}/fig3_capital_total_box.png", dpi=200); plt.close(fig)

# ---------------------------------------------------------------- 4. models and tuning
log1p = FunctionTransformer(np.log1p, feature_names_out="one-to-one")
MODELS = {
    "Logistic Regression": (Pipeline([("s", StandardScaler()), ("m", LogisticRegression(max_iter=2000))]),
                            {"m__C": [0.1, 1, 10, 100]}),
    "Logistic Regression + log1p": (Pipeline([("l", log1p), ("s", StandardScaler()), ("m", LogisticRegression(max_iter=2000))]),
                                    {"m__C": [0.1, 1, 10, 100]}),
    "Random Forest": (RandomForestClassifier(100, random_state=SEED, n_jobs=2),
                      {"max_depth": [10, 20, None], "min_samples_leaf": [1, 3]}),
    "Gradient Boosting": (HistGradientBoostingClassifier(random_state=SEED),
                          {"learning_rate": [0.05, 0.1], "max_depth": [3, None], "max_iter": [200, 400]}),
}
FEATURE_SETS = {"All 57": names, "Without george/650": SHARED}
cv_rows, test_rows, fitted, preds = [], [], {}, {}
for fs, cols in FEATURE_SETS.items():
    for mn, (est, grid) in MODELS.items():
        gs = GridSearchCV(est, grid, scoring="f1", cv=cv, return_train_score=True, n_jobs=2).fit(Xtr[cols], ytr)
        i = gs.best_index_
        cv_rows.append(dict(features=fs, model=mn, train_f1=gs.cv_results_["mean_train_score"][i], val_f1=gs.best_score_,
                            val_sd=gs.cv_results_["std_test_score"][i], params=json.dumps(gs.best_params_)))
        p = gs.predict(Xte[cols]); tn, fp, fn, tp = confusion_matrix(yte, p).ravel()
        test_rows.append(dict(features=fs, model=mn, accuracy=accuracy_score(yte, p), precision=precision_score(yte, p),
                              recall=recall_score(yte, p), f1=f1_score(yte, p), FP=fp, FN=fn, TP=tp, TN=tn))
        fitted[(fs, mn)], preds[(fs, mn)] = gs.best_estimator_, p
base = np.zeros_like(yte)
test_rows.insert(0, dict(features="-", model="Majority baseline", accuracy=accuracy_score(yte, base), precision=0.0,
                         recall=0.0, f1=0.0, FP=0, FN=int(yte.sum()), TP=0, TN=int((yte == 0).sum())))
cvdf, tdf = pd.DataFrame(cv_rows), pd.DataFrame(test_rows)
cvdf.round(4).to_csv(f"{OUT}/cross_validation_metrics.csv", index=False)
tdf.round(4).to_csv(f"{OUT}/test_metrics.csv", index=False)

# ---------------------------------------------------------------- 5. extras on the full-feature models
def mcnemar(a, b):                                              # exact two-sided McNemar on paired correctness
    ca, cb = a == yte, b == yte
    n01, n10 = int((ca & ~cb).sum()), int((~ca & cb).sum())
    return n01, n10, binomtest(n01, n01 + n10, .5).pvalue if n01 + n10 else 1.0
rf, lr, gb, lrl = (preds[("All 57", m)] for m in ["Random Forest", "Logistic Regression", "Gradient Boosting", "Logistic Regression + log1p"])
facts["mcnemar_rf_vs_lr"] = mcnemar(rf, lr)
facts["mcnemar_rf_vs_lrlog"] = mcnemar(rf, lrl)
facts["mcnemar_rf_vs_gb"] = mcnemar(rf, gb)
rng = np.random.default_rng(SEED); ci = {}
for mn in MODELS:
    p = preds[("All 57", mn)]; s = []
    for _ in range(2000):
        b = rng.integers(0, len(yte), len(yte)); s.append(f1_score(yte[b], p[b]))
    ci[mn] = [float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))]
facts["f1_bootstrap_ci"] = ci

best = fitted[("All 57", "Random Forest")]                     # permutation importance on held-out data
pi = permutation_importance(best, Xte[names], yte, scoring="f1", n_repeats=10, random_state=SEED, n_jobs=2)
imp = pd.Series(pi.importances_mean, index=names).sort_values(ascending=False)
imp.head(10).round(4).to_csv(f"{OUT}/permutation_importance_top10.csv", header=["f1_drop"])
fig, ax = plt.subplots(figsize=(6.4, 3.6)); t = imp.head(10)[::-1]
ax.barh([c.replace("word_freq_", "word: ").replace("char_freq_", "char: ") for c in t.index], t.values, color=C_LEG)
ax.set_xlabel("Drop in spam F1 when the feature is shuffled"); ax.set_title("Random Forest: permutation importance (test set)")
fig.tight_layout(); fig.savefig(f"{OUT}/fig5_permutation_importance.png", dpi=200); plt.close(fig)

# threshold tuning: choose the cut-off on out-of-fold TRAINING probabilities so <=1% of legitimate mail is flagged
oof = cross_val_predict(fitted[("All 57", "Random Forest")], Xtr[names], ytr, cv=cv, method="predict_proba")[:, 1]
cands = np.linspace(.2, .95, 76)
thr = min((t for t in cands if ((oof[ytr == 0] >= t).mean() <= .01)), default=.5)
pte = fitted[("All 57", "Random Forest")].predict_proba(Xte[names])[:, 1]
res = {}
for label, t in [("default 0.50", .5), (f"tuned {thr:.2f}", thr)]:
    p = (pte >= t).astype(int); tn, fp, fn, tp = confusion_matrix(yte, p).ravel()
    res[label] = dict(threshold=float(t), FP=int(fp), FN=int(fn), precision=float(precision_score(yte, p)),
                      recall=float(recall_score(yte, p)), f1=float(f1_score(yte, p)))
facts["threshold"] = res

# ---------------------------------------------------------------- 6. figures: comparison + confusion matrices + PR
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.4))
sub = tdf[tdf.features == "All 57"].set_index("model")
for ax, (col, ttl) in zip(axs, [("f1", "Spam F1"), (None, "Errors on 921 test emails")]):
    if col:
        ax.barh(sub.index[::-1], sub[col][::-1], color=C_LEG); ax.set_xlim(.8, 1); ax.set_title(ttl)
        for i, v in enumerate(sub[col][::-1]): ax.text(v + .002, i, f"{v:.3f}", va="center", fontsize=8)
    else:
        w = np.arange(len(sub)); ax.barh(w[::-1] + .2, sub.FP, .4, color=C_LEG, label="Legitimate flagged (FP)")
        ax.barh(w[::-1] - .2, sub.FN, .4, color=C_SPAM, label="Spam missed (FN)"); ax.set_yticks([]); ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.12))
        ax.set_title(ttl)
fig.tight_layout(); fig.savefig(f"{OUT}/fig4_model_comparison.png", dpi=200); plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.2))
for ax, mn in zip(axs, ["Logistic Regression", "Random Forest"]):
    cm = confusion_matrix(yte, preds[("All 57", mn)]); ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm): ax.text(j, i, v, ha="center", va="center", color="white" if v > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], ["Legit", "Spam"]); ax.set_yticks([0, 1], ["Legit", "Spam"]); ax.set_title(mn)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
fig.tight_layout(); fig.savefig(f"{OUT}/fig6_confusion_matrices.png", dpi=200); plt.close(fig)

json.dump(facts, open(f"{OUT}/facts.json", "w"), indent=1, default=float)
print(cvdf.round(3).to_string()); print(tdf.round(3).to_string()); print(json.dumps(facts, indent=1, default=float))
print(imp.head(10).round(4)); print(eda.round(1))
