%% temporal_holdout_eval.m — Release-ordered (temporal) hold-out evaluation
% Operationally realistic evaluation for a CI/CD/CT deployment: train on the
% earliest software releases and test on the most recent (unseen) releases,
% so no future-release information leaks into training. Reuses the SAME
% module functions as the stratified pipeline, with every statistic fit on
% the temporal-train era only (leakage-free).
%
% NOTE: because this re-invokes the module functions, it overwrites the
% per-module .mat caches (residuals.mat, fault_diagnosis.mat,
% evaluation_metrics.mat) with their TEMPORAL versions. The authoritative
% artifacts are workspace_full.mat (all in-memory structs) and
% temporal_holdout.mat (this summary). Run AFTER the stratified figures.
%
% Usage:
%   tempEval = temporal_holdout_eval(data, splits)
%
% Author: M. Y. Selim, 2026.

function tempEval = temporal_holdout_eval(data, splits)
    fprintf('\n=== Temporal (Release-Ordered) Hold-out Evaluation ===\n');
    tempEval = struct('available', false);

    if ~isfield(splits, 'temporal') || ~isfield(splits.temporal, 'available') || ...
            ~splits.temporal.available
        fprintf('[WARN] Temporal split unavailable (no git_hash?). Skipping.\n');
        return;
    end

    % Build a splits-shaped struct that the module functions understand
    ts = struct();
    ts.trainIdx = splits.temporal.trainIdx;
    ts.valIdx   = splits.temporal.valIdx;
    ts.testIdx  = splits.temporal.testIdx;
    ts.train    = splits.temporal.train;
    ts.val      = splits.temporal.val;
    ts.test     = splits.temporal.test;

    nTrainDeg = sum(data.degradation(ts.trainIdx));
    nValDeg   = sum(data.degradation(ts.valIdx));
    nTestDeg  = sum(data.degradation(ts.testIdx));
    fprintf('[INFO] Degraded counts -> train: %d, val: %d, test: %d\n', ...
        nTrainDeg, nValDeg, nTestDeg);

    if nTrainDeg < 2 || nTestDeg < 1
        fprintf(['[WARN] Too few degraded instances in the temporal eras ', ...
            'for a stable evaluation; reporting what is available.\n']);
    end

    try
        [envM, ~] = environmental_model(data, ts);
        residT    = compute_residuals(data, envM, ts.trainIdx);   % train-only baseline
        anomT     = anomaly_detection(data, residT, ts);
        diagT     = fault_diagnosis(data, residT, anomT, ts);
        evalT     = evaluation_metrics(data, ts, anomT, diagT);

        tempEval.available    = true;
        tempEval.splitReleases = struct( ...
            'train', splits.temporal.nTrainReleases, ...
            'val',   splits.temporal.nValReleases, ...
            'test',  splits.temporal.nTestReleases);
        tempEval.nTrainDeg = nTrainDeg;
        tempEval.nValDeg   = nValDeg;
        tempEval.nTestDeg  = nTestDeg;
        tempEval.anom      = anomT.ae_metrics;
        tempEval.diag      = evalT.diagnosis;
        tempEval.detectionAUC = anomT.ae_metrics.AUC;
        tempEval.macroF1      = evalT.diagnosis.macroF1;

        fprintf('\n  --- Temporal hold-out summary ---\n');
        fprintf('  Releases  train/val/test : %d / %d / %d\n', ...
            splits.temporal.nTrainReleases, splits.temporal.nValReleases, ...
            splits.temporal.nTestReleases);
        fprintf('  Detection AUC-ROC        : %.3f\n', tempEval.detectionAUC);
        fprintf('  Diagnosis macro-F1       : %.3f\n', tempEval.macroF1);
    catch ME
        fprintf('[WARN] Temporal evaluation failed: %s\n', ME.message);
        tempEval.error = ME.message;
    end

    resultsDir = fullfile(fileparts(mfilename('fullpath')), 'results');
    if ~exist(resultsDir, 'dir'), mkdir(resultsDir); end
    save(fullfile(resultsDir, 'temporal_holdout.mat'), 'tempEval', '-v7.3');
    fprintf('=== Temporal hold-out evaluation complete ===\n\n');
end
