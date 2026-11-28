# MATLAB pipeline

This is the code that produced the results of the paper (MATLAB R2024a with the Statistics and Machine Learning Toolbox and the Deep Learning Toolbox). Some module headers still carry working titles from development; the code is unchanged from the version that produced the paper's numbers, except that an unused step in `load_and_preprocess.m`, which built a z-scored copy of the table with full-dataset statistics, was removed. No reported number depends on it: every z-score used downstream is fitted on the training partition.

## Run

```matlab
cd MATLAB                 % this folder; data/processed-dataset.csv must exist (see data/README.md)
main_self_healing         % about 5 minutes; seeds fixed with rng(42,'twister')
```

The run prints a labeled block of every value that the paper reports and saves it to `results/paper_values.txt`. Compare it with `../expected/paper_values.txt`.

## Steps of `main_self_healing.m`

| Step | Module | Paper |
|---|---|---|
| 1 | `load_and_preprocess.m`: median imputation and the 100-tree **labeling** forest that defines rho and the degradation labels | Sec. V-A, V-B |
| 2 | `feature_engineering.m`: 13 derived features and the five scoring groups | Table III |
| 3 | `split_data.m`: stratified 70/15/15 split and release-ordered split (releases 1-39 / 40-47 / 48-65) | Sec. V-D |
| 4 | `environmental_model.m`: the 200-tree **signature** forest f_env (four outputs, training split) | Sec. IV-C |
| 5 | `compute_residuals.m`: 66-D hybrid signature with training-only baselines and z-scores | Sec. IV-C |
| 6 | `anomaly_detection.m`: stacked autoencoder [66-32-16-8], F1-optimal threshold, Isolation Forest | Sec. VI-B, Table VI, Fig. 1 |
| 7 | `fault_diagnosis.m`: weak labels (Algorithm 2), k-means ARI, cost-sensitive ECOC-SVM, 5-fold CV, expert-label loader | Sec. VI-C, Table VII |
| 8 | `recovery_recommendation.m`: action-class lookup and cross-release disappearance | Table IV, Sec. VI-G |
| 9 | `temporal_analysis.m`: per-release category presence, persistence, reintroductions | Sec. VI-H, Fig. 4 |
| 10 | `evaluation_metrics.m` (with `bootstrap_ci.m`): metrics and bootstrap intervals | Sec. VI |
| 11 | `visualization.m`: figures in `figures/` | Figs. 1, 4 |
| 12 | `synthetic_fault_injection.m`: controlled injection (writes `figures/fig12_synthetic_injection.png`) | Sec. VI-D, Fig. 3 |
| 13 | `exogenous_ablation_eval.m`, `diagnosis_feature_ablation.m`, `counter_exogeneity_check.m` | Sec. IV-C, VI-I |
| 14 | `temporal_holdout_eval.m`: release-ordered re-run of steps 4-7 and 10 | Sec. VI-E, Table VIII |
| 15 | saves `results/workspace_full.mat`; `export_paper_values.m` | |

Step 14 overwrites the module caches (`results/residuals.mat`, `anomaly_detection.mat`, `fault_diagnosis.mat`, `evaluation_metrics.mat`) with their release-ordered versions. The stratified results stay in `results/workspace_full.mat`. The Python companion analyses rely on this behavior (see `../python/common.py`).

Fig. 2 of the paper is drawn by `../python/make_fig_confusion.py` from the outputs of steps 7 and 14.
