%% main_self_healing.m — Master Pipeline: Closed-Loop Self-Healing for 5G O-RAN
% This script runs the complete self-healing analysis pipeline on the
% RANalyzer dataset. Each module is called in sequence, with progress
% reporting and timing.
%
% Pipeline:
%   1. Load and preprocess dataset
%   2. Feature engineering (derived features + fault taxonomy groups)
%   3. Stratified data splitting (70/15/15)
%   4. Environmental baseline model (multi-output Random Forest)
%   5. Environmentally-normalized residual computation
%   6. Anomaly detection (autoencoder + comparisons)
%   7. Fault diagnosis (multi-class classification)
%   8. Recovery recommendation (rule-based + longitudinal validation)
%   9. Temporal fault analysis (cross-release evolution)
%  10. Comprehensive evaluation metrics
%  11. Visualization (all paper figures)
%
% Usage:
%   Run this script from the MATLAB directory:
%   >> main_self_healing
%
% Prerequisites:
%   - processed-dataset.csv in data/ subfolder
%   - Statistics and Machine Learning Toolbox (recommended)
%   - Deep Learning Toolbox (optional; PCA fallback available)
%
% Author: M. Youssef
% Date: 2026

%% ===================================================================
%  CONFIGURATION
%  ===================================================================
clear; clc; close all;

fprintf('============================================================\n');
fprintf(' Closed-Loop Self-Healing for Software-Driven 5G Open RAN\n');
fprintf(' Pipeline Execution\n');
fprintf('============================================================\n');
fprintf(' Start time: %s\n', datestr(now));
fprintf('============================================================\n\n');

% Reproducibility
rng(42, 'twister');

% Paths
baseDir = fileparts(mfilename('fullpath'));
addpath(baseDir);

dataDir    = fullfile(baseDir, 'data');
resultsDir = fullfile(baseDir, 'results');
figDir     = fullfile(baseDir, 'figures');

% Create output directories
if ~exist(resultsDir, 'dir'), mkdir(resultsDir); end
if ~exist(figDir, 'dir'),     mkdir(figDir); end
if ~exist(dataDir, 'dir'),    mkdir(dataDir); end

csvPath = fullfile(dataDir, 'processed-dataset.csv');

% Check if dataset exists
if ~exist(csvPath, 'file')
    fprintf('[WARN] Dataset not found at: %s\n', csvPath);
    fprintf('[INFO] Attempting to download...\n');
    try
        download_dataset();
    catch ME
        error('Dataset not found and download failed: %s\nPlease run download_dataset() first.', ME.message);
    end
    if ~exist(csvPath, 'file')
        error('Dataset still not found after download attempt. Please place processed-dataset.csv in: %s', dataDir);
    end
end

totalTimer = tic;

%% ===================================================================
%  STEP 1: Load and Preprocess
%  ===================================================================
stepTimer = tic;
fprintf('\n>>> STEP 1/11: Load and Preprocess\n');
data = load_and_preprocess(csvPath);
fprintf('[TIME] Step 1 completed in %.1f seconds\n', toc(stepTimer));

%% ===================================================================
%  STEP 2: Feature Engineering
%  ===================================================================
stepTimer = tic;
fprintf('\n>>> STEP 2/11: Feature Engineering\n');
data = feature_engineering(data);
fprintf('[TIME] Step 2 completed in %.1f seconds\n', toc(stepTimer));

%% ===================================================================
%  STEP 3: Data Splitting
%  ===================================================================
stepTimer = tic;
fprintf('\n>>> STEP 3/11: Data Splitting\n');
splits = split_data(data);
fprintf('[TIME] Step 3 completed in %.1f seconds\n', toc(stepTimer));

%% ===================================================================
%  STEP 4: Environmental Baseline Model
%  ===================================================================
stepTimer = tic;
fprintf('\n>>> STEP 4/11: Environmental Baseline Model\n');
[envModels, envMetrics] = environmental_model(data, splits);
fprintf('[TIME] Step 4 completed in %.1f seconds\n', toc(stepTimer));

%% ===================================================================
%  STEP 5: Residual Computation
%  ===================================================================
stepTimer = tic;
fprintf('\n>>> STEP 5/15: Residual Computation\n');
residuals = compute_residuals(data, envModels, splits.trainIdx);  % leakage-free
fprintf('[TIME] Step 5 completed in %.1f seconds\n', toc(stepTimer));

%% ===================================================================
%  STEP 6: Anomaly Detection
%  ===================================================================
stepTimer = tic;
fprintf('\n>>> STEP 6/11: Anomaly Detection\n');
anomResults = anomaly_detection(data, residuals, splits);
fprintf('[TIME] Step 6 completed in %.1f seconds\n', toc(stepTimer));

%% ===================================================================
%  STEP 7: Fault Diagnosis
%  ===================================================================
stepTimer = tic;
fprintf('\n>>> STEP 7/11: Fault Diagnosis\n');
diagResults = fault_diagnosis(data, residuals, anomResults, splits);
fprintf('[TIME] Step 7 completed in %.1f seconds\n', toc(stepTimer));

%% ===================================================================
%  STEP 8: Recovery Recommendation
%  ===================================================================
stepTimer = tic;
fprintf('\n>>> STEP 8/11: Recovery Recommendation\n');
recResults = recovery_recommendation(data, diagResults);
fprintf('[TIME] Step 8 completed in %.1f seconds\n', toc(stepTimer));

%% ===================================================================
%  STEP 9: Temporal Analysis
%  ===================================================================
stepTimer = tic;
fprintf('\n>>> STEP 9/11: Temporal Analysis\n');
tempResults = temporal_analysis(data, diagResults);
fprintf('[TIME] Step 9 completed in %.1f seconds\n', toc(stepTimer));

%% ===================================================================
%  STEP 10: Evaluation Metrics
%  ===================================================================
stepTimer = tic;
fprintf('\n>>> STEP 10/11: Evaluation Metrics\n');
evalResults = evaluation_metrics(data, splits, anomResults, diagResults);
fprintf('[TIME] Step 10 completed in %.1f seconds\n', toc(stepTimer));

%% ===================================================================
%  STEP 11: Visualization
%  ===================================================================
stepTimer = tic;
fprintf('\n>>> STEP 11/11: Visualization\n');
try
    visualization(data, residuals, envModels, envMetrics, ...
        anomResults, diagResults, recResults, tempResults, evalResults);
    fprintf('[TIME] Step 11 completed in %.1f seconds\n', toc(stepTimer));
catch ME
    fprintf('[WARN] Visualization failed: %s\n', ME.message);
    fprintf('[INFO] This may occur in environments without display.\n');
    fprintf('[INFO] All numeric results have been saved to: %s\n', resultsDir);
end

%% ===================================================================
%  STEP 12: Synthetic fault injection (non-circular diagnosis validation)
%  ===================================================================
%  Run BEFORE the temporal/exogenous re-runs so it uses the stratified
%  trained statistics; it is self-contained and does not overwrite caches.
stepTimer = tic;
fprintf('\n>>> STEP 12/15: Synthetic Fault Injection\n');
try
    synthEval = synthetic_fault_injection(data, splits);
catch ME
    fprintf('[WARN] Synthetic injection failed: %s\n', ME.message);
    synthEval = struct('available', false, 'error', ME.message);
end
fprintf('[TIME] Step 12 completed in %.1f seconds\n', toc(stepTimer));

%% ===================================================================
%  STEP 13: Exogenous-only end-to-end ablation (M5)
%  ===================================================================
stepTimer = tic;
fprintf('\n>>> STEP 13/15: Exogenous-Only Ablation (end-to-end)\n');
try
    exogEval = exogenous_ablation_eval(data, splits);
catch ME
    fprintf('[WARN] Exogenous ablation failed: %s\n', ME.message);
    exogEval = struct('available', false, 'error', ME.message);
end
fprintf('[TIME] Step 13 completed in %.1f seconds\n', toc(stepTimer));

%% ===================================================================
%  STEP 13b: Diagnosis feature ablation (raw vs. residual)
%  ===================================================================
stepTimer = tic;
fprintf('\n>>> STEP 13b: Diagnosis Feature Ablation (raw vs. residual)\n');
try
    diagAblation = diagnosis_feature_ablation(data, residuals, anomResults, splits);
catch ME
    fprintf('[WARN] Diagnosis feature ablation failed: %s\n', ME.message);
    diagAblation = struct('available', false, 'error', ME.message);
end
fprintf('[TIME] Step 13b completed in %.1f seconds\n', toc(stepTimer));

%% ===================================================================
%  STEP 13c: Counter exogeneity check (median R^2 of 62 counters on E(t))
%  ===================================================================
stepTimer = tic;
fprintf('\n>>> STEP 13c: Counter Exogeneity Check (median counter R^2)\n');
try
    envModels.metrics = envMetrics;   % attach for the reference throughput R^2
    exoCheck = counter_exogeneity_check(data, splits, envModels);
catch ME
    fprintf('[WARN] Counter exogeneity check failed: %s\n', ME.message);
    exoCheck = struct('available', false, 'error', ME.message);
end
fprintf('[TIME] Step 13c completed in %.1f seconds\n', toc(stepTimer));

%% ===================================================================
%  STEP 14: Temporal (release-ordered) hold-out evaluation (M2)
%  ===================================================================
%  NOTE: this re-invokes the module functions and therefore overwrites the
%  per-module .mat caches with TEMPORAL versions. The in-memory stratified
%  structs (saved in workspace_full.mat below) remain authoritative.
stepTimer = tic;
fprintf('\n>>> STEP 14/15: Temporal Release-Ordered Evaluation\n');
try
    tempEval = temporal_holdout_eval(data, splits);
catch ME
    fprintf('[WARN] Temporal hold-out failed: %s\n', ME.message);
    tempEval = struct('available', false, 'error', ME.message);
end
fprintf('[TIME] Step 14 completed in %.1f seconds\n', toc(stepTimer));

%% ===================================================================
%  STEP 15: SAVE WORKSPACE AND PRINT SUMMARY
%  ===================================================================
fprintf('\n>>> STEP 15/15: Saving workspace\n');
save(fullfile(resultsDir, 'workspace_full.mat'), '-v7.3');

% Emit a single labeled block of every value the paper needs (console +
% results/paper_values.txt) so the LaTeX \rerun{...} placeholders can be
% filled precisely after this run.
try
    export_paper_values(data, splits, anomResults, diagResults, ...
        evalResults, recResults, tempResults, synthEval, exogEval, tempEval, ...
        diagAblation, exoCheck);
catch ME
    fprintf('[WARN] export_paper_values failed: %s\n', ME.message);
end

totalTime = toc(totalTimer);

fprintf('\n============================================================\n');
fprintf(' PIPELINE COMPLETE\n');
fprintf('============================================================\n');
fprintf(' Total execution time: %.1f seconds (%.1f minutes)\n', totalTime, totalTime/60);
fprintf(' Results saved to:     %s\n', resultsDir);
fprintf(' Figures saved to:     %s\n', figDir);
fprintf('============================================================\n');

% Final summary table
fprintf('\n  Key Results:\n');
fprintf('  %-45s  %s\n', 'Dataset size', sprintf('%d samples', height(data.T)));
fprintf('  %-45s  %s\n', 'Degraded samples', ...
    sprintf('%d (%.1f%%)', sum(data.degradation), 100*mean(data.degradation)));
fprintf('  %-45s  %s\n', 'Anomaly detection method', anomResults.ae_method);
fprintf('  %-45s  %s\n', 'Anomaly AUC-ROC', ...
    sprintf('%.4f', anomResults.ae_metrics.AUC));
fprintf('  %-45s  %s\n', 'Anomaly detection recall', ...
    sprintf('%.4f (detected %d of %d degraded)', ...
    anomResults.ae_metrics.recall, anomResults.ae_metrics.TP, ...
    anomResults.ae_metrics.TP + anomResults.ae_metrics.FN));
fprintf('  %-45s  %s\n', 'Fault diagnosis classifier', diagResults.classifierType);
fprintf('  %-45s  %s\n', 'Fault diagnosis macro F1', ...
    sprintf('%.4f', evalResults.diagnosis.macroF1));
fprintf('  %-45s  %s\n', 'Fault diagnosis weighted F1', ...
    sprintf('%.4f', evalResults.diagnosis.weightedF1));
if isfield(evalResults, 'ci')
    fprintf('  %-45s  %s\n', 'Detection AUC 95% CI', ...
        sprintf('[%.3f, %.3f]', evalResults.ci.auc(2), evalResults.ci.auc(3)));
    fprintf('  %-45s  %s\n', 'Diagnosis macro-F1 95% CI', ...
        sprintf('[%.3f, %.3f]', evalResults.ci.macroF1(2), evalResults.ci.macroF1(3)));
end
if isfield(diagResults, 'cvMacroF1')
    fprintf('  %-45s  %s\n', 'Diagnosis 5-fold CV macro-F1', ...
        sprintf('%.4f', diagResults.cvMacroF1));
end
if isfield(diagResults, 'aux') && isfield(diagResults.aux, 'ari_heuristic_vs_kmeans')
    fprintf('  %-45s  %s\n', 'k-means vs heuristic ARI', ...
        sprintf('%.3f', diagResults.aux.ari_heuristic_vs_kmeans));
end
if exist('synthEval', 'var') && isfield(synthEval, 'available') && synthEval.available
    fprintf('  %-45s  %s\n', 'Synthetic diagnosis accuracy', ...
        sprintf('%.3f (macro-F1 %.3f)', synthEval.accuracy, synthEval.macroF1));
    fprintf('  %-45s  %s\n', 'Synthetic detect: scalar vs multivar', ...
        sprintf('%.0f%% vs %.0f%%', 100*synthEval.scalarOverall, 100*synthEval.multivarOverall));
end
if exist('exogEval', 'var') && isfield(exogEval, 'available') && exogEval.available
    fprintf('  %-45s  %s\n', 'Exogenous-only AUC / macro-F1', ...
        sprintf('%.3f / %.3f', exogEval.detectionAUC, exogEval.macroF1));
end
if exist('tempEval', 'var') && isfield(tempEval, 'available') && tempEval.available
    fprintf('  %-45s  %s\n', 'Temporal AUC / macro-F1', ...
        sprintf('%.3f / %.3f', tempEval.detectionAUC, tempEval.macroF1));
end
if exist('diagAblation', 'var') && isfield(diagAblation, 'available') && diagAblation.available
    fprintf('  %-45s  %s\n', 'Diag macro-F1 raw/residual/both', ...
        sprintf('%.3f / %.3f / %.3f', diagAblation.raw.macroF1, ...
        diagAblation.residual.macroF1, diagAblation.both.macroF1));
end
fprintf('  %-45s  %s\n', 'Recovery alignment rate', ...
    sprintf('%.1f%%', 100*recResults.actionAlignmentRate));
if isfield(recResults, 'baselines')
    fprintf('  %-45s  %s\n', 'Recovery majority-class baseline', ...
        sprintf('%.1f%%', 100*recResults.baselines.majorityClassRate));
    fprintf('  %-45s  %s\n', 'Recovery random baseline', ...
        sprintf('%.1f%%', 100*recResults.baselines.randomRate));
end
fprintf('  %-45s  %s\n', 'Overall MTTR', ...
    sprintf('%.1f releases', tempResults.overallMTTR));
if isfield(splits, 'temporal') && isfield(splits.temporal, 'nTrainReleases')
    fprintf('  %-45s  %s\n', 'Temporal split', ...
        sprintf('Train: %d releases, Test: %d releases', ...
        splits.temporal.nTrainReleases, splits.temporal.nTestReleases));
end
fprintf('\n');
