# `matlab_outputs.npz`

This file is a compact export of the MATLAB outputs that the Python companion analyses read. It was written by `python/export_matlab_outputs.py` from the run that produced the paper. Rows follow the order of `processed-dataset.csv`, which is chronological by `log_id`. Indices are 0-based.

| Key (prefix `s_` = stratified run, `t_` = release-ordered run) | Shape | Meaning |
|---|---|---|
| `s_alerts`, `t_alerts` | 8611 | autoencoder alert at the F1-optimal threshold |
| `s_labels`, `t_labels` | 8611 | weak label (0 = no alert, 1-6 = PHY, MAC, RLC/PDCP, RRC/NAS, RA, Cross-Layer) |
| `s_catScores`, `t_catScores` | 8611 x 6 | category scores of Algorithm 2 (training-only normalization) |
| `s_R_norm`, `t_R_norm` | 8611 x 66 | normalized hybrid signature |
| `s_ae`, `t_ae`, `s_thr`, `t_thr`, `s_thr_youden` | | autoencoder scores and thresholds |
| `s_test_idx`, `s_y_true`, `s_y_pred` (and `t_`) | | test alerts, their weak labels, and the classifier's predictions |
| `s_classifier`, `t_classifier` | | classifier actually used (`ECOC-SVM (cost-sensitive)` or the `RandomForest` fallback) |
| `s_train`, `s_val`, `s_test` | 8611 | stratified split |
| `s_t_train`, `s_t_val`, `s_t_test` | 8611 | release-ordered split (releases 1-39 / 40-47 / 48-65) |
| `s_deg`, `s_rho`, `s_eta_exp` | 8611 | degradation label, observed/expected efficiency, expected efficiency (%) |
| `s_presence` | 65 x 6 | weak category present in a release (longitudinal analysis) |
