"""R1.5: why does categorization collapse under the release-ordered split?

Inputs: MATLAB results (stratified run in workspace_full.mat, release-ordered run in the module
caches). Outputs: results_py/temporal_diagnosis.json.
"""
import json, os
import numpy as np
from scipy.stats import ks_2samp
from common import *
from svm_port import CostSensitiveOVR

OUT = os.path.join(HERE, "results_py"); os.makedirs(OUT, exist_ok=True)
T = load_table(); S = load_stratified(); M = load_temporal()
rel, order = release_index(T)
ttr, tva, tte = S["t_train"], S["t_val"], S["t_test"]
res = {}

# ---- 1. Release-ordered per-class breakdown (MATLAB run, as reported in the submission)
yt, yp = M["y_true"], M["y_pred"]
res["temporal_classifier"] = M["classifier"]
res["temporal_perclass"] = per_class(yt, yp)
res["temporal_macroF1"] = macro_f1(yt, yp)
res["temporal_acc"] = float(np.mean(yt == yp))
maj = np.bincount(yt).argmax()
res["temporal_majority_macroF1"] = macro_f1(yt, np.full_like(yt, maj))
res["temporal_pred_share_RA"] = float(np.mean(yp == 5))

# ---- 2. Label scarcity and label shift across eras (release-ordered run)
L, A = M["labels"], M["alerts"]
eras = {"train": ttr, "val": tva, "test": tte}
res["era_n"] = {k: int(m.sum()) for k, m in eras.items()}
res["era_releases"] = {k: int(len(np.unique(rel[m]))) for k, m in eras.items()}
res["era_alerts"] = {k: int((A & m).sum()) for k, m in eras.items()}
res["era_alert_rate"] = {k: float((A & m).sum() / m.sum()) for k, m in eras.items()}
res["era_label_counts"] = {k: np.bincount(L[A & m], minlength=7)[1:].tolist() for k, m in eras.items()}
res["era_deg"] = {k: int((S["deg"] & m).sum()) for k, m in eras.items()}
p = np.array(res["era_label_counts"]["train"], float); q = np.array(res["era_label_counts"]["test"], float)
res["label_tvd_train_test"] = float(0.5 * np.abs(p / p.sum() - q / q.sum()).sum())
res["test_alerts_in_unseen_classes"] = int(sum(q[i] for i in range(6) if p[i] == 0))
# stratified reference
SL, SA = S["labels"], S["alerts"]
res["strat_label_counts"] = {k: np.bincount(SL[SA & S[k]], minlength=7)[1:].tolist() for k in ["train", "val", "test"]}
res["strat_alert_rate"] = {k: float((SA & S[k]).sum() / S[k].sum()) for k in ["train", "val", "test"]}

# ---- 3. Feature drift: normal-operation instances, train era vs test era (KS per feature)
norm = ~S["deg"]
def drift(X, a, b):
    ks = np.array([ks_2samp(X[a, j], X[b, j]).statistic for j in range(X.shape[1])])
    return ks
Xsig_t = M["R_norm"]; Xsig_s = S["R_norm"]
ks_t = drift(Xsig_t, norm & ttr, norm & tte)
ks_s = drift(Xsig_s, norm & S["train"], norm & S["test"])
res["sig_ks_temporal"] = dict(median=float(np.median(ks_t)), frac_gt_0_2=float(np.mean(ks_t > 0.2)),
                              frac_gt_0_5=float(np.mean(ks_t > 0.5)))
res["sig_ks_stratified"] = dict(median=float(np.median(ks_s)), frac_gt_0_2=float(np.mean(ks_s > 0.2)))
cols = all_fault_cols(); Xraw = T[cols].values
ks_raw = drift(Xraw, norm & ttr, norm & tte)
grp_ks = {}
for k, c in enumerate(CLASSES[:5]):
    j = [cols.index(f) for f in GROUPS[c]]
    grp_ks[SHORT[k]] = float(np.median(ks_raw[j]))
res["raw_ks_temporal_by_group"] = grp_ks
res["raw_ks_temporal_median"] = float(np.median(ks_raw))
ks_raw_s = drift(Xraw, norm & S["train"], norm & S["test"])
res["raw_ks_stratified_median"] = float(np.median(ks_raw_s))
# AE score inflation on normal instances (release-ordered run)
res["ae_normal_median"] = {k: float(np.median(M["ae"][norm & m])) for k, m in eras.items()}
res["ae_thr_temporal"] = M["thr"]

# ---- 4. Weak-label instability: same test-era alerts, statistics from another era
cs_tr = cat_scores(T, ttr)                       # as in the run
cs_te = cat_scores(T, tte)                       # statistics re-estimated on the test era
cs_all = cat_scores(T, np.ones(len(T), bool))
idx = A & tte
l_tr = weak_labels(T, cs_tr, idx)[idx]
l_te = weak_labels(T, cs_te, idx)[idx]
l_all = weak_labels(T, cs_all, idx)[idx]
assert np.all(l_tr == L[idx])
def kappa(a, b):
    k = np.arange(1, 7); po = np.mean(a == b)
    pe = sum(np.mean(a == c) * np.mean(b == c) for c in k)
    return float((po - pe) / (1 - pe))
res["relabel_agree_testera_stats"] = float(np.mean(l_tr == l_te))
res["relabel_kappa_testera_stats"] = kappa(l_tr, l_te)
res["relabel_agree_all_stats"] = float(np.mean(l_tr == l_all))
res["relabel_counts_testera_stats"] = np.bincount(l_te, minlength=7)[1:].tolist()

# ---- 5. Category overlap: relative top-2 margin of the category scores, rule overrides
def margins(cs, mask):
    s = np.sort(cs[mask][:, :5], 1)
    return (s[:, -1] - s[:, -2]) / np.maximum(s[:, -1], 1e-12)
mt = margins(cs_tr, idx)
ms = margins(S["catScores"], SA)
res["margin_temporal_test_median"] = float(np.median(mt))
res["margin_temporal_test_frac_lt_0_1"] = float(np.mean(mt < 0.1))
res["margin_stratified_median"] = float(np.median(ms))
res["margin_stratified_frac_lt_0_1"] = float(np.mean(ms < 0.1))
lab_s, base_s = weak_labels(T, S["catScores"], SA, return_parts=True)
res["override_share_stratified"] = float(np.mean(lab_s[SA] != base_s[SA]))
lab_t, base_t = weak_labels(T, cs_tr, idx, return_parts=True)
res["override_share_temporal_test"] = float(np.mean(lab_t[idx] != base_t[idx]))

# ---- 6. Re-running the intended cost-sensitive SVM (Python port) under three protocols
X = np.hstack([Xraw, M["R_norm"]])
lab = L
def fitpred(trm, tem):
    m = CostSensitiveOVR().fit(X[trm], lab[trm]); return m.predict(X[tem])
tr_alerts = A & ttr & (lab > 0); te_alerts = A & tte & (lab > 0)
yp1 = fitpred(tr_alerts, te_alerts)
res["py_fixed_split"] = dict(n_train=int(tr_alerts.sum()), macroF1=macro_f1(lab[te_alerts], yp1),
                             acc=float(np.mean(yp1 == lab[te_alerts])))
trv = A & (ttr | tva) & (lab > 0)
yp2 = fitpred(trv, te_alerts)
res["py_train_plus_val"] = dict(n_train=int(trv.sum()), macroF1=macro_f1(lab[te_alerts], yp2),
                                acc=float(np.mean(yp2 == lab[te_alerts])),
                                perclass=per_class(lab[te_alerts], yp2))
# prequential: for each test-era release, retrain on all weakly labelled alerts of earlier releases
test_rel = sorted(np.unique(rel[tte]))
yt_all, yp_all = [], []
for r in test_rel:
    trm = A & (lab > 0) & (rel < r)
    tem = A & (lab > 0) & (rel == r)
    if tem.sum() == 0:
        continue
    yp_r = fitpred(trm, tem)
    yt_all += lab[tem].tolist(); yp_all += yp_r.tolist()
yt_all, yp_all = np.array(yt_all), np.array(yp_all)
res["py_prequential"] = dict(n_test=int(len(yt_all)), macroF1=macro_f1(yt_all, yp_all),
                             acc=float(np.mean(yt_all == yp_all)), perclass=per_class(yt_all, yp_all))
# stratified replication of the port (calibration of the port against MATLAB)
Xs = np.hstack([Xraw, S["R_norm"]])
trs = SA & S["train"] & (SL > 0); tes = SA & S["test"] & (SL > 0)
m = CostSensitiveOVR().fit(Xs[trs], SL[trs]); yps = m.predict(Xs[tes])
res["py_stratified_replication"] = dict(macroF1=macro_f1(SL[tes], yps), acc=float(np.mean(yps == SL[tes])),
                                        matlab_macroF1=macro_f1(S["y_true"], S["y_pred"]),
                                        matlab_acc=float(np.mean(S["y_true"] == S["y_pred"])))

json.dump(res, open(os.path.join(OUT, "temporal_diagnosis.json"), "w"), indent=1, default=float)
print(json.dumps({k: v for k, v in res.items() if "perclass" not in k}, indent=1, default=float))
for r in res["temporal_perclass"]:
    print("temporal", SHORT[r["c"] - 1], r)
for r in res["py_prequential"]["perclass"]:
    print("preq", SHORT[r["c"] - 1], r)
