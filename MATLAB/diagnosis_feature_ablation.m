%% diagnosis_feature_ablation.m — Raw vs. residual diagnosis feature ablation
% Trains the SAME cost-sensitive ECOC-SVM diagnosis classifier on three
% feature representations and compares macro-F1 on the test alerts:
%   'raw'      — raw taxonomy KPI features (no environment normalization)
%   'residual' — environment-normalized residual signature only
%   'both'     — raw + residual (the configuration used in the main results)
% The weak labels are generated identically across modes, so the comparison
% isolates the contribution of the environment-normalized residual
% representation to diagnosis. We report whatever the data shows.
%
% NOTE: this re-invokes fault_diagnosis and therefore overwrites
% results/fault_diagnosis.mat; it is run after the main stratified pass and
% ends on the 'both' mode so the canonical cache is restored.
%
% Usage:
%   diagAblation = diagnosis_feature_ablation(data, residuals, anomResults, splits)
%
% Author: M. Y. Selim, 2026.

function diagAblation = diagnosis_feature_ablation(data, residuals, anomResults, splits)
    fprintf('\n=== Diagnosis Feature Ablation (raw vs. residual) ===\n');
    diagAblation = struct('available', false);

    modes = {'raw', 'residual', 'both'};
    nClasses = 6;
    res = struct();

    try
        for m = 1:numel(modes)
            mode = modes{m};
            dR = fault_diagnosis(data, residuals, anomResults, splits, mode);
            if isfield(dR, 'test') && ~isempty(dR.test.y_true)
                mf1 = macroF1Local(dR.test.y_true, dR.test.y_pred, 1:nClasses);
                acc = mean(dR.test.y_pred == dR.test.y_true);
            else
                mf1 = NaN; acc = NaN;
            end
            res.(mode) = struct('macroF1', mf1, 'accuracy', acc, ...
                'nFeatures', numel(dR.featureNames));
            fprintf('  [%-8s] macro-F1 = %.3f  accuracy = %.3f  (%d features)\n', ...
                mode, mf1, acc, numel(dR.featureNames));
        end
        diagAblation.available = true;
        diagAblation.raw      = res.raw;
        diagAblation.residual = res.residual;
        diagAblation.both     = res.both;

        fprintf('\n  Summary (test macro-F1): raw=%.3f | residual=%.3f | both=%.3f\n', ...
            res.raw.macroF1, res.residual.macroF1, res.both.macroF1);
    catch ME
        fprintf('[WARN] Diagnosis feature ablation failed: %s\n', ME.message);
        diagAblation.error = ME.message;
    end

    resultsDir = fullfile(fileparts(mfilename('fullpath')), 'results');
    if ~exist(resultsDir, 'dir'), mkdir(resultsDir); end
    save(fullfile(resultsDir, 'diagnosis_feature_ablation.mat'), 'diagAblation', '-v7.3');
    fprintf('=== Diagnosis feature ablation complete ===\n\n');
end

%% ===================================================================
function f1 = macroF1Local(y_true, y_pred, classes)
%MACROF1LOCAL Unweighted mean F1 over classes present in y_true.
    f1s = [];
    for c = classes
        tp = sum(y_true == c & y_pred == c);
        fp = sum(y_true ~= c & y_pred == c);
        fn = sum(y_true == c & y_pred ~= c);
        if (tp + fn) == 0, continue; end
        prec = tp / max(tp + fp, 1);
        rec  = tp / max(tp + fn, 1);
        f1s(end + 1) = 2 * prec * rec / max(prec + rec, eps); %#ok<AGROW>
    end
    if isempty(f1s), f1 = NaN; else, f1 = mean(f1s); end
end
