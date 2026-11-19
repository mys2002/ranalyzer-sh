# Exact specification of the weak labels

This file restates Algorithm 2 and Table III of the paper at the level of dataset columns. `python/common.py` implements it and `python/verify_port.py` checks it against MATLAB. The check reproduces the category scores to within 1e-12, and the labels of all 332 stratified-run and 227 release-ordered-run alerts exactly.

## 1. Preprocessing (`load_and_preprocess.m`)

- Read `processed-dataset.csv`. The identifiers `log_id`, `protocol_stack`, `git_hash`, and `flow_type` are not used as features.
- In every numeric column, replace `Inf` by `NaN`, then replace `NaN` by the column median over the **full dataset**. `avg_snr`, `min_snr`, `max_snr`, and `avg_nprb` are missing for 1,975 tests; the six `*_mcs0` columns are missing for 6,437 tests.

## 2. Derived features (`feature_engineering.m`, computed after imputation)

`ratio(a, b)` is `a / b` when `b > 0` and 0 otherwise.

| Name | Definition |
|---|---|
| `dl_harq_retx_ratio` | ratio(dlsch_round_1 + dlsch_round_2 + dlsch_round_3, dlsch_round_0 + ... + dlsch_round_3) |
| `ul_harq_retx_ratio` | same with `ulsch_round_*` |
| `ra_success_rate` | ratio(successful_cbra, msg1_found) |
| `msg3_failure_rate` | ratio(failed_msg3, msg3_scheduled) |
| `msg2_cce_failure_rate` | ratio(msg2_cce_failure, gnb_preparing_msg2) |
| `connection_stability` | ratio(successful_rrc, successful_rrc + rrc_ue_remove) |
| `rrc_completion_rate` | ratio(successful_rrc, rrc_setup) |
| `pdu_setup_rate` | ratio(pdu_setup_resp, pdu_setup_initiat) |
| `dl_error_rate` | ratio(dlsch_errors, mac_tx) |
| `ul_error_rate` | ratio(ulsch_errors, mac_rx) |
| `ul_dtx_ratio` | ratio(ulsch_dtx, mac_rx) |
| `snr_range` | max_snr - min_snr |
| `dl_bler_range` | max_dl_bler - min_dl_bler |

## 3. Scoring groups (48 features)

| Category (id) | Features |
|---|---|
| PHY regression (1) | avg_snr, avg_rsrp, avg_dl_bler, avg_ul_bler, snr_range, dl_bler_range, avg_dl_mcs0, avg_dl_mcs1, avg_ul_mcs0, avg_ul_mcs1 |
| MAC scheduling (2) | dl_harq_retx_ratio, ul_harq_retx_ratio, dl_error_rate, ul_error_rate, ul_dtx_ratio, avg_nprb, pucch0_dtx, ulsch_dtx, mac_ul_discard_events |
| RLC/PDCP reliability (3) | avg_packet_loss_percent, total_lost_packets, dlsch_errors, ulsch_errors, LCID1_tx, LCID1_rx, LCID2_tx, LCID2_rx, LCID4_tx, LCID4_rx |
| RRC/NAS signaling (4) | rrc_completion_rate, pdu_setup_rate, connection_stability, rrc_setup, successful_rrc, rrc_ue_remove, pdu_setup_initiat, pdu_setup_resp, ngap_initial_context_setup_response, active_pdu_session |
| RA procedure (5) | ra_success_rate, msg3_failure_rate, msg2_cce_failure_rate, msg1_found, msg2_sent, msg3_scheduled, msg3_received, successful_cbra, msg3_retransmission |
| Cross-layer (6) | (no features; emergent) |

## 4. Labeling an alert (`fault_diagnosis.m`)

1. For each category c = 1..5, compute the score s_c as the mean of |(x_i - mu_i) / sigma_i| over the features i of its group. Here mu_i and sigma_i are the mean and the sample standard deviation (N-1) over the **training partition**, and sigma_i is set to 1 when it is below machine epsilon. Set s_6 = 0.
2. Compute the mean m and sample standard deviation sd of the **six** entries (s_1, ..., s_5, 0). If at least 3 entries exceed m + 0.5 sd, the label is 6 (Cross-Layer). Otherwise the label is argmax over c of s_c.
3. Apply the domain rules in this order; each later rule overrides earlier ones:
   - (a) `ra_success_rate < 0.5` and `connection_stability < 0.5` -> 5 (RA)
   - (b) `avg_dl_bler > 0.3` and `rrc_completion_rate > 0.8` -> 1 (PHY)
   - (c) `dl_harq_retx_ratio > 0.5` and `avg_nprb < median(avg_nprb over the full dataset)` -> 2 (MAC)
   - (d) `rrc_completion_rate < 0.7` and `pdu_setup_rate < 0.7` -> 4 (RRC/NAS)

Alerts are the tests whose autoencoder score exceeds the F1-optimal threshold chosen on the validation partition.

## 5. Classifier (`fault_diagnosis.m`)

The classifier is `fitcecoc` with one-vs-all coding, RBF-SVM learners (`Standardize` true, `KernelScale` auto), and a cost matrix. Misclassifying true class i costs min(N / (6 N_i), 10), where N_i of the N training alerts belong to class i. It is trained on the training-partition alerts. Its inputs are the 48 features above concatenated with the 66-D normalized signature (114 features), with NaN and Inf set to 0. If `fitcecoc` fails, a 100-tree `TreeBagger` is used instead.
