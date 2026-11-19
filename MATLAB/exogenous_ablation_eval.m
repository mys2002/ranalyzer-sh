%% exogenous_ablation_eval.m — End-to-end exogenous-only ablation
% Reruns the FULL pipeline (environmental model -> residuals -> anomaly
% detection -> fault diagnosis) using only clearly exogenous environmental
% inputs (SNR, RSRP, target rate), excluding the potential confounders BLER
% and PRB utilisation (which a scheduler/PHY fault can itself perturb), and
% reports the change in detection AUC and diagnosis macro-F1 relative to the
% full model.
%
% This is the GENUINE end-to-end ablation requested in review. The previous
% environmental_model-internal version compared only the env-model R^2 and
% therefore could not substantiate a claim about diagnosis macro-F1.
%
% Usage:
%   exogEval = exogenous_ablation_eval(data, splits)
%
% Author: M. Y. Selim, 2026.

function exogEval = exogenous_ablation_eval(data, splits)
    fprintf('\n=== Exogenous-Only End-to-End Ablation ===\n');
    exogEval = struct('available', false);

    exogCols = {'avg_snr', 'avg_rsrp', 'target_rate_mbps'};
    fprintf('[INFO] Exogenous-only env inputs: %s\n', strjoin(exogCols, ', '));

    try
        [envE, ~] = environmental_model(data, splits, exogCols);
        residE    = compute_residuals(data, envE, splits.trainIdx);
        anomE     = anomaly_detection(data, residE, splits);
        diagE     = fault_diagnosis(data, residE, anomE, splits);
        evalE     = evaluation_metrics(data, splits, anomE, diagE);

        exogEval.available    = true;
        exogEval.inputs       = exogCols;
        exogEval.detectionAUC = anomE.ae_metrics.AUC;
        exogEval.macroF1      = evalE.diagnosis.macroF1;
        exogEval.weightedF1   = evalE.diagnosis.weightedF1;

        fprintf('\n  --- Exogenous-only end-to-end summary ---\n');
        fprintf('  Detection AUC-ROC  : %.3f\n', exogEval.detectionAUC);
        fprintf('  Diagnosis macro-F1 : %.3f\n', exogEval.macroF1);
        fprintf('  (Compare against the full-model values printed earlier.)\n');
    catch ME
        fprintf('[WARN] Exogenous ablation failed: %s\n', ME.message);
        exogEval.error = ME.message;
    end

    resultsDir = fullfile(fileparts(mfilename('fullpath')), 'results');
    if ~exist(resultsDir, 'dir'), mkdir(resultsDir); end
    save(fullfile(resultsDir, 'exogenous_ablation.mat'), 'exogEval', '-v7.3');
    fprintf('=== Exogenous ablation complete ===\n\n');
end
