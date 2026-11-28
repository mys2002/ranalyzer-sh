# RANalyzer-SH

Code for the paper:

> M. Y. Selim, "Toward Self-Healing 5G Open RAN: Multivariate Anomaly Categorization and Operator Triage Guidance," submitted to *IEEE Transactions on Network and Service Management*.

The code produces the tables and figures of the paper from the public [RANalyzer dataset](https://github.com/wineslab/RANalyzer-Dataset) of over-the-air tests of OpenAirInterface (OAI) releases.

The pipeline runs offline in three stages:

1. **Detection.** An autoencoder scores a 66-dimensional signature: residuals of an environment model for four environment-sensitive KPIs (throughput efficiency, jitter, packet loss, and first-round HARQ retransmissions), plus deviations from normal operation for 62 protocol and transport counters.
2. **Categorization.** A classifier trained on rule-generated (weak) labels assigns each alert to one of six protocol-layer categories. These are hypotheses for triage, not verified diagnoses.
3. **Triage guidance.** A lookup maps each category to candidate actions and a suggested check. Nothing is executed.

## Layout

| Path | Content |
|---|---|
| `MATLAB/` | Main pipeline (MATLAB R2024a). Entry point is `main_self_healing.m`. See `MATLAB/README.md`. |
| `python/` | Python analyses added in the revision: a port of the preprocessing and weak-label rules (checked against MATLAB), release-ordered diagnosis, alert characterization, confidence intervals, comparison with the OAI developer record, and Fig. 2. |
| `data/matlab_outputs.npz` | Export (2.7 MB) of the MATLAB outputs used by the Python code, so the Python part runs without MATLAB. See `data/README.md`. |
| `expected/` | Reference outputs: `paper_values.txt`, `results_py/`, `oai_interval_layer_changes.csv`, `figures/`. |
| `expert_annotation/` | Template and protocol for the blinded expert annotation. See `expert_annotation/README.md`. |
| `docs/weak_labels.md` | The derived features and weak-label rules (Algorithm 2, Table III). |
| `scripts/fetch_data.sh` | Downloads the dataset at the pinned commit and checks its SHA-256. |

## Running

```bash
git clone https://github.com/mys2002/ranalyzer-sh.git
cd ranalyzer-sh
bash scripts/fetch_data.sh        # -> MATLAB/data/processed-dataset.csv
```

**MATLAB** (needs the Statistics and Machine Learning Toolbox and the Deep Learning Toolbox):

```matlab
cd MATLAB
main_self_healing                 % writes results/, figures/, results/paper_values.txt
```

Compare `MATLAB/results/paper_values.txt` with `expected/paper_values.txt`.

**Python** (Python 3.11+, about a minute; the paper used 3.13 with scikit-learn 1.9):

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r python/requirements.txt
# optional, for the developer-record comparison (Sec. VI-F): blobless OAI clone, ~40 MB
git clone --filter=blob:none --bare https://github.com/OPENAIRINTERFACE/openairinterface5g.git oai.git
export OAI_GIT=$PWD/oai.git
cd python && bash run_all.sh      # prints REPRODUCED if outputs match expected/
```

`run_all.sh` uses `MATLAB/results/workspace_full.mat` if it exists and `data/matlab_outputs.npz` otherwise. After a new MATLAB run, `python3 python/export_matlab_outputs.py` regenerates the export.

## Where results come from

| Paper item | Code |
|---|---|
| Detection, categorization, injection, exogenous ablation, longitudinal dynamics (Tables V-VII, Figs. 1, 3, 4) | `MATLAB/main_self_healing.m` |
| Weak labels (Algorithm 2, Table III) | `MATLAB/feature_engineering.m`, `MATLAB/fault_diagnosis.m`; Python port in `python/common.py` |
| Check of the Python port (Sec. V-I) | `python/verify_port.py` |
| Alert budgets, 51 multivariate-only alerts (Sec. VI-B) | `python/alerts_and_ci.py` |
| Wilson intervals (Table VII), classifier-rule disagreements (Sec. VI-C) | `python/alerts_and_ci.py` |
| Release-ordered breakdown (Sec. VI-E, Table VIII) | `MATLAB/temporal_holdout_eval.m` (step 14), `python/temporal_diagnosis.py` |
| Imputation medians fit on the training data only (Secs. V-D, VI-E) | `python/imputation_sensitivity.py` |
| Fig. 2 | `python/make_fig_confusion.py` |
| OAI developer-record comparison (Sec. VI-F) | `python/code_change_evidence.py` (keyword variant: `python/code_change_keywords.py`) |
| Regression in release `a3b9db2` (Sec. VI-F) | `python/case_a3b9db2.py` |

## Notes

- **Data.** `processed-dataset.csv` from wineslab/RANalyzer-Dataset at commit `32253c890fd05761c7fa205428c2571554f8bd6c` (SHA-256 `39285b531ff24612afba1057c54610e5df130b498eb24e8966fe3e4ee3f7069a`; 8,611 tests, 65 releases, CC-BY-4.0). It is downloaded, not redistributed.
- **Splits.** The stratified split uses `cvpartition` (30% hold-out, then 50/50, stratified by the degradation label) with `rng(42,'twister')`. The release-ordered split sorts releases by their first test in `log_id`: 1-39 train, 40-47 validation, 48-65 test.
- **Leakage.** Baselines and normalization statistics are fit on the training partition only. Three things are computed on the full dataset: the imputation medians, the PRB median in rule (c), and the 100-tree forest that defines the labels. `python/imputation_sensitivity.py` recomputes the imputation medians on the training partition only and re-runs the steps the Python code reproduces (weak labels and the Python categorizer); the MATLAB pipeline uses full-dataset medians.
- **Result files.** Step 14 of `main_self_healing.m` (release-ordered evaluation) overwrites `results/{residuals,anomaly_detection,fault_diagnosis,evaluation_metrics}.mat` with the release-ordered versions. The stratified results are kept in `results/workspace_full.mat`, and the Python loaders expect this.
- **Classifier fallback.** In the release-ordered run the training set lacks two of the six categories, `fitcecoc` fails, and `fault_diagnosis.m` falls back to a 100-tree random forest (reported in the paper). `python/temporal_diagnosis.py` also re-runs the intended cost-sensitive SVM using `python/svm_port.py`. That port approximates MATLAB's automatic kernel scale, so the stratified macro-F1 differs slightly (0.640 vs. 0.628).

## License and citation

Code is MIT (see `LICENSE`). The dataset is distributed by its authors under CC-BY-4.0; please also cite R. Shirkhani et al., "RANalyzer: Automated Continuous RAN Software Evaluation and Regression Analysis," IEEE NetSoft 2026. Citation metadata for this code is in `CITATION.cff` and will be updated once the paper is published.
