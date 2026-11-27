"""Shared helpers for the Python companion analyses of the TNSM revision.

Re-implements, in Python, the preprocessing, derived features, and weak-label rules of
MATLAB/load_and_preprocess.m, feature_engineering.m, and fault_diagnosis.m, and loads the
outputs of the MATLAB pipeline:
  * stratified (primary) run: MATLAB/results/workspace_full.mat, written by main_self_healing.m;
  * release-ordered run: the module caches MATLAB/results/{fault_diagnosis,anomaly_detection,
    residuals}.mat, which temporal_holdout_eval.m (step 14) overwrites last.
If these files are absent, the loaders fall back to data/matlab_outputs.npz, a compact export of
the same arrays (see export_matlab_outputs.py), so the Python analyses run without MATLAB.

Environment variables: RSH_CSV (dataset CSV), RSH_RESULTS (MATLAB results folder),
RSH_NPZ (compact export).
"""
import os
import numpy as np
import pandas as pd
import h5py

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = os.environ.get("RSH_CSV", os.path.join(HERE, "..", "MATLAB", "data", "processed-dataset.csv"))
RES = os.environ.get("RSH_RESULTS", os.path.join(HERE, "..", "MATLAB", "results"))
NPZ = os.environ.get("RSH_NPZ", os.path.join(HERE, "..", "data", "matlab_outputs.npz"))

CLASSES = ["PHY_regression", "MAC_scheduling", "RLCPDCP_reliability",
           "RRCNAS_signaling", "RA_procedure", "cross_layer"]
SHORT = ["PHY", "MAC", "RLC/PDCP", "RRC/NAS", "RA", "Cross"]
ID_COLS = ["log_id", "protocol_stack", "git_hash", "flow_type"]

GROUPS = {
    "PHY_regression": ["avg_snr", "avg_rsrp", "avg_dl_bler", "avg_ul_bler", "snr_range",
                       "dl_bler_range", "avg_dl_mcs0", "avg_dl_mcs1", "avg_ul_mcs0", "avg_ul_mcs1"],
    "MAC_scheduling": ["dl_harq_retx_ratio", "ul_harq_retx_ratio", "dl_error_rate", "ul_error_rate",
                       "ul_dtx_ratio", "avg_nprb", "pucch0_dtx", "ulsch_dtx", "mac_ul_discard_events"],
    "RLCPDCP_reliability": ["avg_packet_loss_percent", "total_lost_packets", "dlsch_errors",
                            "ulsch_errors", "LCID1_tx", "LCID1_rx", "LCID2_tx", "LCID2_rx",
                            "LCID4_tx", "LCID4_rx"],
    "RRCNAS_signaling": ["rrc_completion_rate", "pdu_setup_rate", "connection_stability", "rrc_setup",
                         "successful_rrc", "rrc_ue_remove", "pdu_setup_initiat", "pdu_setup_resp",
                         "ngap_initial_context_setup_response", "active_pdu_session"],
    "RA_procedure": ["ra_success_rate", "msg3_failure_rate", "msg2_cce_failure_rate", "msg1_found",
                     "msg2_sent", "msg3_scheduled", "msg3_received", "successful_cbra",
                     "msg3_retransmission"],
}


def _ratio(num, den):
    num = np.asarray(num, float); den = np.asarray(den, float)
    out = np.zeros_like(num)
    ok = den > 0
    out[ok] = num[ok] / den[ok]
    return out


def load_table(csv=CSV, fit_mask=None):
    """CSV -> imputed table with the derived rates of feature_engineering.m.

    Missing values are replaced by column medians. By default (as in load_and_preprocess.m) the
    medians are computed over the whole dataset; with fit_mask they are computed over the rows
    in fit_mask only (e.g., the training partition) and applied to all rows."""
    T = pd.read_csv(csv)
    for c in T.columns:
        if c in ID_COLS:
            continue
        v = pd.to_numeric(T[c], errors="coerce").astype(float)
        v[np.isinf(v)] = np.nan
        ref = v.values if fit_mask is None else v.values[fit_mask]
        med = np.nanmedian(ref) if np.isfinite(ref).any() else 0.0
        T[c] = v.fillna(med)
    d = T
    d["dl_harq_retx_ratio"] = _ratio(d.dlsch_round_1 + d.dlsch_round_2 + d.dlsch_round_3,
                                     d.dlsch_round_1 + d.dlsch_round_2 + d.dlsch_round_3 + d.dlsch_round_0)
    d["ul_harq_retx_ratio"] = _ratio(d.ulsch_round_1 + d.ulsch_round_2 + d.ulsch_round_3,
                                     d.ulsch_round_1 + d.ulsch_round_2 + d.ulsch_round_3 + d.ulsch_round_0)
    d["ra_success_rate"] = _ratio(d.successful_cbra, d.msg1_found)
    d["msg3_failure_rate"] = _ratio(d.failed_msg3, d.msg3_scheduled)
    d["msg2_cce_failure_rate"] = _ratio(d.msg2_cce_failure, d.gnb_preparing_msg2)
    d["connection_stability"] = _ratio(d.successful_rrc, d.successful_rrc + d.rrc_ue_remove)
    d["rrc_completion_rate"] = _ratio(d.successful_rrc, d.rrc_setup)
    d["pdu_setup_rate"] = _ratio(d.pdu_setup_resp, d.pdu_setup_initiat)
    d["dl_error_rate"] = _ratio(d.dlsch_errors, d.mac_tx)
    d["ul_error_rate"] = _ratio(d.ulsch_errors, d.mac_rx)
    d["ul_dtx_ratio"] = _ratio(d.ulsch_dtx, d.mac_rx)
    d["snr_range"] = d.max_snr - d.min_snr
    d["dl_bler_range"] = d.max_dl_bler - d.min_dl_bler
    return d


def release_index(T):
    """Release order = order of first appearance in the time-sorted CSV (MATLAB unique 'stable')."""
    hashes = T["git_hash"].astype(str)
    order = list(dict.fromkeys(hashes))
    return np.array([order.index(h) for h in hashes]), order


def all_fault_cols():
    cols = []
    for c in CLASSES[:5]:
        for f in GROUPS[c]:
            if f not in cols:
                cols.append(f)
    return cols


def cat_scores(T, train_mask):
    """Mean |z| per category with TRAINING-only mean/std (fault_diagnosis.m, step 2)."""
    S = np.zeros((len(T), 6))
    for k, c in enumerate(CLASSES[:5]):
        X = T[GROUPS[c]].values.astype(float)
        mu = X[train_mask].mean(0)
        sd = X[train_mask].std(0, ddof=1)
        sd[(sd < np.finfo(float).eps) | np.isnan(sd)] = 1.0
        S[:, k] = np.mean(np.abs((X - mu) / sd), 1)
    return S


def weak_labels(T, S, alert_mask, return_parts=False):
    """Argmax / cross-layer rule, then the four domain-rule overrides in code order."""
    n = len(T)
    lab = np.zeros(n, int)
    base = np.zeros(n, int)
    idx = np.where(alert_mask)[0]
    for i in idx:
        s = S[i]
        elevated = s > (s.mean() + 0.5 * s.std(ddof=1))   # over 6 entries (cross-layer entry = 0)
        lab[i] = 6 if elevated.sum() >= 3 else int(np.argmax(s)) + 1
    base[:] = lab
    nprb_med = np.median(T["avg_nprb"].values)
    for i in idx:
        if T.ra_success_rate.iat[i] < 0.5 and T.connection_stability.iat[i] < 0.5:
            lab[i] = 5
        if T.avg_dl_bler.iat[i] > 0.3 and T.rrc_completion_rate.iat[i] > 0.8:
            lab[i] = 1
        if T.dl_harq_retx_ratio.iat[i] > 0.5 and T.avg_nprb.iat[i] < nprb_med:
            lab[i] = 2
        if T.rrc_completion_rate.iat[i] < 0.7 and T.pdu_setup_rate.iat[i] < 0.7:
            lab[i] = 4
    if return_parts:
        return lab, base
    return lab


# ---------------------------------------------------------------- MATLAB result loaders
def _arr(ds):
    return np.array(ds)


def _str(ds):
    return "".join(chr(c) for c in np.array(ds).flatten())


def _from_npz(prefix):
    z = np.load(NPZ, allow_pickle=False)
    out = {}
    for k in z.files:
        if k.startswith(prefix):
            v = z[k]
            out[k[len(prefix):]] = str(v) if v.dtype.kind == "U" else v
    for k in ("thr", "thr_youden"):
        if k in out:
            out[k] = float(out[k])
    return out


def load_stratified(path=None):
    """Stratified (primary) run, from results/workspace_full.mat (in-memory structs)."""
    path = path or os.path.join(RES, "workspace_full.mat")
    if not os.path.exists(path):
        return _from_npz("s_")
    h = h5py.File(path, "r")
    d, a, s = h["diagResults"], h["anomResults"], h["splits"]
    out = dict(
        classifier=_str(d["classifierType"]),
        test_idx=_arr(d["test/idx"]).flatten().astype(int) - 1,
        y_true=_arr(d["test/y_true"]).flatten().astype(int),
        y_pred=_arr(d["test/y_pred"]).flatten().astype(int),
        labels=_arr(d["faultLabels"]).flatten().astype(int),
        catScores=_arr(d["catScores"]).T,
        alerts=_arr(a["ae_labels"]).flatten().astype(bool),
        ae=_arr(a["ae_scores"]).flatten(),
        thr=float(_arr(a["threshold"]).flatten()[0]),
        thr_youden=float(_arr(a["threshold_youden"]).flatten()[0]),
        train=_arr(s["trainIdx"]).flatten().astype(bool),
        val=_arr(s["valIdx"]).flatten().astype(bool),
        test=_arr(s["testIdx"]).flatten().astype(bool),
        t_train=_arr(s["temporal/trainIdx"]).flatten().astype(bool),
        t_val=_arr(s["temporal/valIdx"]).flatten().astype(bool),
        t_test=_arr(s["temporal/testIdx"]).flatten().astype(bool),
        deg=_arr(h["data/degradation"]).flatten().astype(bool),
        rho=_arr(h["data/rho"]).flatten(),
        eta_exp=_arr(h["data/expected_eff"]).flatten(),
        R_norm=_arr(h["residuals/R_norm"]).T,
        presence=_arr(h["tempResults/faultPresence"]).T.astype(bool),   # releases x classes
    )
    return out


def load_temporal(results=None):
    """Release-ordered run: the module caches that temporal_holdout_eval.m overwrites last."""
    results = results or RES
    if not os.path.exists(os.path.join(results, "fault_diagnosis.mat")):
        return _from_npz("t_")
    hd = h5py.File(os.path.join(results, "fault_diagnosis.mat"), "r")["diagResults"]
    ha = h5py.File(os.path.join(results, "anomaly_detection.mat"), "r")["anomResults"]
    hr = h5py.File(os.path.join(results, "residuals.mat"), "r")["residuals"]
    return dict(
        classifier=_str(hd["classifierType"]),
        test_idx=_arr(hd["test/idx"]).flatten().astype(int) - 1,
        y_true=_arr(hd["test/y_true"]).flatten().astype(int),
        y_pred=_arr(hd["test/y_pred"]).flatten().astype(int),
        labels=_arr(hd["faultLabels"]).flatten().astype(int),
        catScores=_arr(hd["catScores"]).T,
        alerts=_arr(ha["ae_labels"]).flatten().astype(bool),
        ae=_arr(ha["ae_scores"]).flatten(),
        thr=float(_arr(ha["threshold"]).flatten()[0]),
        R_norm=_arr(hr["R_norm"]).T,
    )


# ---------------------------------------------------------------- metrics
def per_class(y_true, y_pred, classes=range(1, 7)):
    rows = []
    for c in classes:
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        fn = int(np.sum((y_true == c) & (y_pred != c)))
        p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
        f = 2 * p * r / max(p + r, np.finfo(float).eps)
        rows.append(dict(c=c, tp=tp, fp=fp, fn=fn, support=int(np.sum(y_true == c)),
                         npred=int(np.sum(y_pred == c)), P=p, R=r, F1=f))
    return rows


def macro_f1(y_true, y_pred):
    """Mean F1 over classes with test support > 0 (evaluation_metrics.m)."""
    rows = per_class(y_true, y_pred)
    f = [r["F1"] for r in rows if r["support"] > 0]
    return float(np.mean(f)) if f else float("nan")


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def auc(scores, labels):
    labels = np.asarray(labels, bool)
    o = np.argsort(-np.asarray(scores), kind="mergesort")
    l = labels[o]
    tp = np.concatenate([[0], np.cumsum(l)]) / max(l.sum(), 1)
    fp = np.concatenate([[0], np.cumsum(~l)]) / max((~l).sum(), 1)
    return float(np.trapezoid(tp, fp))
