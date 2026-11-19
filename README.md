# RANalyzer-SH: multivariate anomaly categorization and operator triage guidance for software-driven 5G Open RAN

Companion code for the paper

> M. Y. Selim, "Toward Self-Healing 5G Open RAN: Multivariate Anomaly Categorization and Operator Triage Guidance," submitted to *IEEE Transactions on Network and Service Management* (manuscript TNSM-2026-11616, revised version).

The code reproduces every number, table, and figure of the paper from the public [RANalyzer dataset](https://github.com/wineslab/RANalyzer-Dataset) of over-the-air (OTA) tests of OpenAirInterface (OAI) releases.

RANalyzer-SH is an **offline** pipeline with three stages:

1. **Detection.** An autoencoder scores a 66-dimensional hybrid residual-deviation signature: environment-model residuals for four end-to-end KPIs plus normal-operation deviations for 62 protocol and transport counters.
2. **Categorization.** A classifier trained on rule-generated (weak) labels assigns each alert one of six protocol-layer categories. The categories are hypotheses for triage, not verified diagnoses.
3. **Triage guidance.** A lookup maps the category to a class of candidate actions and a suggested check, for operator review. Nothing is executed.

## Repository layout

| Path | Content |
|---|---|
| `MATLAB/` | The pipeline that produced the paper's results (MATLAB R2024a). Entry point: `main_self_healing.m`. See [`MATLAB/README.md`](MATLAB/README.md). |
| `python/` | Python companion analyses added in the revision. They re-implement the preprocessing and weak-label rules, verify them against MATLAB, and compute the release-ordered diagnosis, alert characterization, per-class intervals, developer-record comparison, and Fig. 2. |
| `data/matlab_outputs.npz` | Compact export (2.7 MB) of the MATLAB outputs that the Python analyses use. With it, the Python analyses run without MATLAB. See [`data/README.md`](data/README.md). |
| `expected/` | Reference outputs: `paper_values.txt` (MATLAB), `results_py/*.json` and `oai_interval_layer_changes.csv` (Python), and `figures/`. |
| `expert_annotation/` | Template and protocol for a blinded expert annotation of the alerts. See [`expert_annotation/README.md`](expert_annotation/README.md). |
| `docs/weak_labels.md` | Exact specification of the derived features and the weak-label rules (Algorithm 2 and Table III of the paper). |
| `scripts/fetch_data.sh` | Downloads the dataset at the pinned commit and checks its SHA-256. |

## Quick start

```bash
git clone https://github.com/mys2002/ranalyzer-sh.git
cd ranalyzer-sh
bash scripts/fetch_data.sh                  # -> MATLAB/data/processed-dataset.csv (checksum verified)
```

**MATLAB pipeline** (about 5 minutes on a standard workstation). It needs the Statistics and Machine Learning Toolbox and the Deep Learning Toolbox.

```matlab
cd MATLAB
main_self_healing          % writes results/, figures/, and results/paper_values.txt
```

Compare `MATLAB/results/paper_values.txt` with `expected/paper_values.txt`.

**Python companion analyses** (about 1 minute). They need Python 3.11 or later; the paper used Python 3.13 with scikit-learn 1.9.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r python/requirements.txt
# optional, for the developer-record comparison (Section VI-F): a blobless clone of OAI (~40 MB)
git clone --filter=blob:none --bare https://github.com/OPENAIRINTERFACE/openairinterface5g.git oai.git
export OAI_GIT=$PWD/oai.git
cd python && bash run_all.sh               # ends with REPRODUCED when outputs match expected/
```

`run_all.sh` reads the MATLAB results if `MATLAB/results/workspace_full.mat` exists. Otherwise it reads `data/matlab_outputs.npz`. After a fresh MATLAB run, `python3 python/export_matlab_outputs.py` regenerates the export.

## Where each result comes from

| Paper item | Produced by |
|---|---|
| Detection, categorization, injection, exogenous ablation, longitudinal dynamics (Tables V-VII, Figs. 1, 3, 4) | `MATLAB/main_self_healing.m`. Values are printed to `results/paper_values.txt`. |
| Weak labels (Algorithm 2, Table III) | `MATLAB/feature_engineering.m`, `MATLAB/fault_diagnosis.m`; re-implemented in `python/common.py` |
| Verification of the Python re-implementation (Section V-I) | `python/verify_port.py` |
| Alert budgets and the 51 multivariate-only alerts (Section VI-B) | `python/alerts_and_ci.py` |
| Wilson intervals (Table VII), classifier-rule disagreements (Section VI-C) | `python/alerts_and_ci.py` |
| Release-ordered breakdown and its causes (Section VI-E, Table VIII) | MATLAB step 14 (`temporal_holdout_eval.m`) + `python/temporal_diagnosis.py` |
| Fig. 2 (agreement matrices) | `python/make_fig_confusion.py` |
| Comparison with the OAI developer record (Section VI-F) | `python/code_change_evidence.py` (keyword variant: `python/code_change_keywords.py`) |
| Expert-documented regression of release `a3b9db2` (Section VI-F) | `python/case_a3b9db2.py` |

## Reproducibility notes

- **Data.** The pipeline uses `processed-dataset.csv` from wineslab/RANalyzer-Dataset, commit `32253c890fd05761c7fa205428c2571554f8bd6c`, SHA-256 `39285b531ff24612afba1057c54610e5df130b498eb24e8966fe3e4ee3f7069a` (8,611 tests, 65 releases, CC-BY-4.0). It is downloaded, not redistributed.
- **Splits.** The stratified split uses MATLAB `cvpartition` (30% hold-out, then 50/50, stratified by the degradation label), with seed 42 (`rng(42,'twister')`). The release-ordered split orders releases by their first test in the time-stamped `log_id`: releases 1-39 are training, 40-47 validation, and 48-65 test.
- **Leakage control.** Every baseline and normalization statistic is fit on the training partition, with three exceptions computed over the whole dataset: the imputation medians, the PRB median in domain rule (c), and the 100-tree labeling forest, which defines the labels themselves.
- **Caches.** `main_self_healing.m` runs the release-ordered evaluation last (step 14), which overwrites `results/{residuals,anomaly_detection,fault_diagnosis,evaluation_metrics}.mat` with their release-ordered versions. The stratified results are in `results/workspace_full.mat`. The Python loaders rely on this behavior.
- **Classifier fallback.** If `fitcecoc` fails, `fault_diagnosis.m` falls back to a 100-tree random forest. This happens only in the release-ordered run, whose training set lacks two of the six categories. The paper reports this, and `python/temporal_diagnosis.py` also re-runs the intended cost-sensitive SVM (Python port in `python/svm_port.py`).
- **Determinism.** Seeds are fixed throughout. The Python port of the SVM approximates MATLAB's automatic kernel scale, so it reproduces the stratified macro-F1 to within about 0.01 (0.640 vs. 0.628), not exactly.

## License and citation

Code: MIT (see `LICENSE`). The RANalyzer dataset is distributed by its authors under CC-BY-4.0; please also cite R. Shirkhani et al., "RANalyzer: Automated Continuous RAN Software Evaluation and Regression Analysis," IEEE NetSoft 2026. Citation metadata for this code is in `CITATION.cff` and will be updated with the publication details.
