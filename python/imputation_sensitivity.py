"""R1.6 / Section V-D: sensitivity of the categorization stage to the imputation medians.

The pipeline (load_and_preprocess.m) imputes missing values with medians computed over the whole
dataset. This script recomputes the medians on the training partition only, applies them to all
rows, and re-runs every step that the Python companion code can reproduce:
  - the 48 scoring features and the category scores (training-only mean and std),
  - the weak labels of the same alerts,
  - the Python port of the cost-sensitive SVM (stratified split; release-ordered fixed split,
    train+validation, and prequential retraining, where each prequential step uses the medians
    of the earlier releases only).
The alerts and the 66-D signature are taken from the MATLAB run and kept fixed: re-imputing
them requires re-running the MATLAB pipeline. Writes results_py/imputation_sensitivity.json.
"""
import json, os
import numpy as np, pandas as pd
from common import *
from svm_port import CostSensitiveOVR

OUT = os.path.join(HERE, "results_py"); os.makedirs(OUT, exist_ok=True)
S, M = load_stratified(), load_temporal()
T0 = load_table()
rel, order = release_index(T0)
cols = all_fault_cols()
res = {}

# 1. which columns are imputed, and how much the medians move
raw = pd.read_csv(CSV)
med = {}
for c in raw.columns:
    if c in ID_COLS:
        continue
    v = pd.to_numeric(raw[c], errors="coerce").astype(float).values.copy()
    v[np.isinf(v)] = np.nan
    if np.isnan(v).any():
        med[c] = dict(n_missing=int(np.isnan(v).sum()), full=float(np.nanmedian(v)),
                      stratified_train=float(np.nanmedian(v[S["train"]])),
                      release_train=float(np.nanmedian(v[S["t_train"]])),
                      scoring_feature=c in cols)
res["imputed_columns"] = med


def run(T_imp, train, alerts, labels_ref):
    cs = cat_scores(T_imp, train)
    lab = weak_labels(T_imp, cs, alerts)
    return lab, int(np.sum(lab[alerts] != labels_ref[alerts])), int(alerts.sum())


def svm(X, lab, trm, tem):
    m = CostSensitiveOVR().fit(X[trm], lab[trm])
    yp = m.predict(X[tem])
    return macro_f1(lab[tem], yp), float(np.mean(yp == lab[tem]))


# 2. stratified split
for name, T in (("full_medians", T0), ("train_medians", load_table(fit_mask=S["train"]))):
    lab, nchg, n = run(T, S["train"], S["alerts"], S["labels"])
    X = np.hstack([T[cols].values, S["R_norm"]])
    tr = S["alerts"] & S["train"] & (lab > 0); te = S["alerts"] & S["test"] & (lab > 0)
    f1, acc = svm(X, lab, tr, te)
    res[f"stratified_{name}"] = dict(labels_changed=nchg, n_alerts=n, py_svm_macroF1=f1, py_svm_acc=acc)

# 3. release-ordered split
A, ttr, tva, tte = M["alerts"], S["t_train"], S["t_val"], S["t_test"]
for name, T in (("full_medians", T0), ("train_medians", load_table(fit_mask=ttr))):
    lab, nchg, n = run(T, ttr, A, M["labels"])
    X = np.hstack([T[cols].values, M["R_norm"]])
    te = A & tte & (lab > 0)
    fixed = svm(X, lab, A & ttr & (lab > 0), te)
    trval = svm(X, lab, A & (ttr | tva) & (lab > 0), te)
    res[f"release_{name}"] = dict(labels_changed=nchg, n_alerts=n,
                                  test_era_labels_changed=int(np.sum(lab[A & tte] != M["labels"][A & tte])),
                                  py_fixed_macroF1=fixed[0], py_train_val_macroF1=trval[0])

# prequential retraining; with train_medians, each step imputes with the medians of earlier releases
for name in ("full_medians", "train_medians"):
    yt, yp = [], []
    for r in sorted(np.unique(rel[tte])):
        past = rel < r
        T = T0 if name == "full_medians" else load_table(fit_mask=past)
        lab = weak_labels(T, cat_scores(T, ttr), A)
        X = np.hstack([T[cols].values, M["R_norm"]])
        trm = A & (lab > 0) & past; tem = A & (lab > 0) & (rel == r)
        if tem.sum() == 0:
            continue
        m = CostSensitiveOVR().fit(X[trm], lab[trm])
        yt += lab[tem].tolist(); yp += m.predict(X[tem]).tolist()
    res[f"release_{name}"]["py_prequential_macroF1"] = macro_f1(np.array(yt), np.array(yp))
    res[f"release_{name}"]["py_prequential_n"] = len(yt)
    res[f"release_{name}"]["py_prequential_perclass"] = per_class(np.array(yt), np.array(yp))

json.dump(res, open(os.path.join(OUT, "imputation_sensitivity.json"), "w"), indent=1)
print(json.dumps({k: {q: w for q, w in v.items() if "perclass" not in q} for k, v in res.items() if k != "imputed_columns"}, indent=1))
for name in ("full_medians", "train_medians"):
    for r in res[f"release_{name}"]["py_prequential_perclass"]:
        print(name, SHORT[r["c"] - 1], round(r["P"], 2), round(r["R"], 2), round(r["F1"], 2), r["support"])
