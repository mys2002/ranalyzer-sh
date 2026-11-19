"""R1.3 (operational meaning of alerts) and R1-m3 (per-class confidence intervals).

Stratified run only (results/workspace_full.mat). Output: results_py/alerts_and_ci.json
"""
import json, os
import numpy as np
from scipy.stats import binom, spearmanr
from common import *

OUT = os.path.join(HERE, "results_py"); os.makedirs(OUT, exist_ok=True)
T = load_table(); S = load_stratified()
rel, order = release_index(T)
te, A, deg = S["test"], S["alerts"], S["deg"]
rho, eexp, L = S["rho"], S["eta_exp"], S["labels"]
res = {}

# ---- alert composition on the test split
al = A & te
res["n_test"] = int(te.sum()); res["n_alerts"] = int(al.sum())
res["alert_rate"] = float(al.sum() / te.sum())
tp = al & deg; mo = al & ~deg
res["n_tp"] = int(tp.sum()); res["n_multivar_only"] = int(mo.sum())
res["mo_low_eta_exp"] = int((mo & (eexp < 60)).sum())              # label undefined by construction
res["mo_low_eta_exp_and_rho_lt_0_9"] = int((mo & (eexp < 60) & (rho < 0.9)).sum())
res["mo_rho_lt_0_9_total"] = int((mo & (rho < 0.9)).sum())
res["mo_near_threshold"] = int((mo & (eexp >= 60) & (rho >= 0.9) & (rho < 0.95)).sum())
res["mo_rho_ge_0_95_eexp_ge_60"] = int((mo & (eexp >= 60) & (rho >= 0.95)).sum())
res["mo_label_counts"] = np.bincount(L[mo], minlength=7)[1:].tolist()
res["tp_label_counts"] = np.bincount(L[tp], minlength=7)[1:].tolist()
res["mo_n_releases"] = int(len(np.unique(rel[mo])))
# release-level corroboration: does the alert's release contain any rho-degraded test (any split)?
deg_rel = set(np.unique(rel[deg]))
res["mo_in_release_with_degraded"] = int(sum(r in deg_rel for r in rel[mo]))
res["n_releases_with_degraded"] = len(deg_rel)
res["share_tests_in_releases_with_degraded"] = float(np.mean([r in deg_rel for r in rel]))
# same share within the test split, and the binomial tail probability that at least as many of the
# multivariate-only alerts fall in those releases by chance (Section VI-B: 56%, p = 2.4e-4)
share_te = float(np.mean([r in deg_rel for r in rel[te]]))
res["share_test_split_in_releases_with_degraded"] = share_te
res["mo_release_binomial_p"] = float(binom.sf(res["mo_in_release_with_degraded"] - 1, int(mo.sum()), share_te))
# per-release: alerts per test instance vs degraded share (all splits), Spearman over releases
rels = np.unique(rel)
ar = np.array([np.mean(A[rel == r]) for r in rels])
dr = np.array([np.mean(deg[rel == r]) for r in rels])
rs = spearmanr(ar, dr)
res["release_alert_vs_degraded_spearman"] = dict(rho=float(rs.correlation), p=float(rs.pvalue), n=len(rels))

# ---- threshold-free and budgeted operating points (test split)
s, y = S["ae"][te], deg[te]
res["auc"] = auc(s, y)
o = np.argsort(-s)
for frac in [0.01, 0.02, 0.05]:
    k = int(round(frac * len(s)))
    res[f"prec_at_{int(frac*100)}pct"] = float(y[o[:k]].mean())
    res[f"rec_at_{int(frac*100)}pct"] = float(y[o[:k]].sum() / y.sum())
    res[f"k_at_{int(frac*100)}pct"] = k
res["prevalence"] = float(y.mean())

# ---- per-class 95% CIs for the stratified categorization table (Table V)
yt, yp = S["y_true"], S["y_pred"]
rng = np.random.RandomState(42)
B = 2000
boot = {c: [] for c in range(1, 7)}
n = len(yt)
for _ in range(B):
    i = rng.randint(0, n, n)
    for r in per_class(yt[i], yp[i]):
        if r["support"] > 0:
            boot[r["c"]].append(r["F1"])
rows = []
for r in per_class(yt, yp):
    c = r["c"]
    lo, hi = (np.percentile(boot[c], 2.5), np.percentile(boot[c], 97.5)) if boot[c] else (np.nan, np.nan)
    rows.append(dict(cls=SHORT[c - 1], support=r["support"], P=r["P"], R=r["R"], F1=r["F1"],
                     F1_lo=float(lo), F1_hi=float(hi),
                     R_wilson=wilson(r["tp"], r["support"]), P_wilson=wilson(r["tp"], r["npred"])))
res["perclass_ci"] = rows
# classifier vs. labeler disagreement and score margin (R3.2: what the classifier adds)
cs = S["catScores"]
srt = np.sort(cs[S["test_idx"]][:, :5], 1)
margin = (srt[:, -1] - srt[:, -2]) / np.maximum(srt[:, -1], 1e-12)
dis = yt != yp
res["disagree_n"] = int(dis.sum())
res["margin_median_agree"] = float(np.median(margin[~dis]))
res["margin_median_disagree"] = float(np.median(margin[dis]))
lab, base = weak_labels(T, cs, A, return_parts=True)
ov = (lab != base)[S["test_idx"]]
res["disagree_on_overridden"] = int((dis & ov).sum()); res["n_overridden_test"] = int(ov.sum())
res["disagree_rate_overridden"] = float(dis[ov].mean()) if ov.any() else float("nan")
res["disagree_rate_not_overridden"] = float(dis[~ov].mean())
json.dump(res, open(os.path.join(OUT, "alerts_and_ci.json"), "w"), indent=1, default=float)
for k, v in res.items():
    if k != "perclass_ci":
        print(k, v)
for r in rows:
    print(r)
