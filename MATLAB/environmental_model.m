%% environmental_model.m — Multi-output environmental baseline model
% Trains Random Forest regressors to predict expected KPI values given
% radio/environmental conditions, enabling environmentally-normalized
% anomaly detection.
%
% Usage:
%   [envModels, metrics] = environmental_model(data, splits)
%
% Reference:
%   The environmental model captures the expected relationship between
%   radio conditions (SNR, RSRP, BLER) and performance KPIs, so that
%   deviations attributable to software faults can be isolated.

function [envModels, metrics] = environmental_model(data, splits, inputColsOverride)
%ENVIRONMENTAL_MODEL Train multi-output environmental baseline models.
%   [envModels, metrics] = ENVIRONMENTAL_MODEL(data, splits) trains
%   Random Forest models to predict throughput_efficiency, jitter,
%   packet_loss, and dlsch_round_1 from radio environment features.
%
%   [...] = ENVIRONMENTAL_MODEL(data, splits, inputColsOverride) uses a
%   caller-supplied cell array of input feature names instead of the
%   default radio+load set. This supports the exogenous-only ablation
%   (e.g. {'avg_snr','avg_rsrp','target_rate_mbps'}).

    fprintf('\n=== Environmental Baseline Model ===\n');

    rng(42, 'twister');
    resultsDir = fullfile(fileparts(mfilename('fullpath')), 'results');
    if ~exist(resultsDir, 'dir'), mkdir(resultsDir); end

    T_train = splits.train.T;
    T_val   = splits.val.T;
    T_test  = splits.test.T;

    %% ---------------------------------------------------------------
    %  1. Define inputs and outputs
    %  ---------------------------------------------------------------
    if nargin >= 3 && ~isempty(inputColsOverride)
        inputCols = intersectCols(data.T, inputColsOverride);
    else
        inputCols = intersectCols(data.T, {'avg_snr', 'avg_rsrp', 'target_rate_mbps', ...
                                            'avg_dl_bler', 'avg_ul_bler', 'avg_nprb'});
    end
    outputCols = intersectCols(data.T, {'throughput_efficiency_percent', ...
                                         'avg_jitter_ms', 'avg_packet_loss_percent', ...
                                         'dlsch_round_1'});

    fprintf('[INFO] Input features  (%d): %s\n', numel(inputCols), strjoin(inputCols, ', '));
    fprintf('[INFO] Output targets  (%d): %s\n', numel(outputCols), strjoin(outputCols, ', '));

    if isempty(inputCols) || isempty(outputCols)
        error('Required columns not found in dataset.');
    end

    X_train = table2array(T_train(:, inputCols));
    X_val   = table2array(T_val(:, inputCols));
    X_test  = table2array(T_test(:, inputCols));

    %% ---------------------------------------------------------------
    %  2. Train per-output Random Forest models
    %  ---------------------------------------------------------------
    fprintf('\n--- Training Random Forest (TreeBagger) ---\n');

    nTrees = 200;
    envModels = struct();
    metrics = struct();

    for i = 1:numel(outputCols)
        col = outputCols{i};
        colClean = matlab.lang.makeValidName(col);
        fprintf('  [%d/%d] Target: %s\n', i, numel(outputCols), col);

        y_train = T_train.(col);
        y_val   = T_val.(col);
        y_test  = T_test.(col);

        try
            mdl = TreeBagger(nTrees, X_train, y_train, ...
                'Method', 'regression', ...
                'MinLeafSize', 5, ...
                'NumPredictorsToSample', 'all', ...
                'OOBPrediction', 'on', ...
                'OOBPredictorImportance', 'on', ...
                'Options', statset('UseParallel', false));

            y_pred_train = predict(mdl, X_train);
            y_pred_val   = predict(mdl, X_val);
            y_pred_test  = predict(mdl, X_test);

            % Feature importance
            imp = mdl.OOBPermutedPredictorDeltaError;
        catch ME
            fprintf('    [WARN] TreeBagger failed (%s), using fitlm fallback\n', ME.message);
            mdl = fitlm(X_train, y_train);
            y_pred_train = predict(mdl, X_train);
            y_pred_val   = predict(mdl, X_val);
            y_pred_test  = predict(mdl, X_test);
            imp = abs(mdl.Coefficients.Estimate(2:end))';
        end

        % Compute metrics on test set
        m = computeRegressionMetrics(y_test, y_pred_test);
        m.importance = imp;
        m.inputCols = inputCols;

        % Also compute on validation set
        m.val = computeRegressionMetrics(y_val, y_pred_val);

        envModels.(colClean) = mdl;
        metrics.(colClean) = m;

        fprintf('    Test  R2=%.4f  RMSE=%.4f  MAE=%.4f\n', m.R2, m.RMSE, m.MAE);
        fprintf('    Val   R2=%.4f  RMSE=%.4f  MAE=%.4f\n', m.val.R2, m.val.RMSE, m.val.MAE);
    end

    %% ---------------------------------------------------------------
    %  3. Train XGBoost comparison (ensemble boosting)
    %  ---------------------------------------------------------------
    fprintf('\n--- Training Boosted Ensemble Comparison ---\n');

    for i = 1:numel(outputCols)
        col = outputCols{i};
        colClean = matlab.lang.makeValidName(col);
        fprintf('  [%d/%d] Target: %s (boosted)\n', i, numel(outputCols), col);

        y_train = T_train.(col);
        y_test  = T_test.(col);

        try
            % Gradient boosting (LSBoost) via the modern fitrensemble API.
            % MaxNumSplits is a TREE property, so it must be passed through a
            % tree template (the previous fitensemble(...,'MaxNumSplits',..)
            % form was invalid and silently produced NaN columns).
            tBoost = templateTree('MaxNumSplits', 20);
            mdl_boost = fitrensemble(X_train, y_train, ...
                'Method', 'LSBoost', 'NumLearningCycles', 200, ...
                'LearnRate', 0.1, 'Learners', tBoost);
            y_pred_boost = predict(mdl_boost, X_test);
            m_boost = computeRegressionMetrics(y_test, y_pred_boost);
            fprintf('    Boosted  R2=%.4f  RMSE=%.4f  MAE=%.4f\n', ...
                m_boost.R2, m_boost.RMSE, m_boost.MAE);
            metrics.(colClean).boosted = m_boost;
            envModels.([colClean '_boosted']) = mdl_boost;
        catch ME
            fprintf('    [WARN] Boosted ensemble failed: %s\n', ME.message);
            metrics.(colClean).boosted = struct('R2', NaN, 'RMSE', NaN, 'MAE', NaN);
        end
    end

    %% ---------------------------------------------------------------
    %  4. Compute full-dataset predictions (for residual computation)
    %  ---------------------------------------------------------------
    fprintf('\n[INFO] Computing full-dataset predictions for residuals\n');
    X_all = table2array(data.T(:, inputCols));

    predictions = struct();
    for i = 1:numel(outputCols)
        col = outputCols{i};
        colClean = matlab.lang.makeValidName(col);
        try
            predictions.(colClean) = predict(envModels.(colClean), X_all);
        catch
            predictions.(colClean) = zeros(height(data.T), 1);
        end
    end
    envModels.predictions = predictions;
    envModels.outputCols = outputCols;
    envModels.inputCols = inputCols;

    %% ---------------------------------------------------------------
    %  5. Exogenous-only ablation
    %  ---------------------------------------------------------------
    %  Train a model using ONLY clearly exogenous variables (SNR, RSRP,
    %  target_rate) — excluding BLER and PRB which can be affected by
    %  software faults. This addresses the causal confound concern.
    fprintf('\n--- Exogenous-Only Ablation ---\n');

    exogCols = intersectCols(data.T, {'avg_snr', 'avg_rsrp', 'target_rate_mbps'});
    fprintf('[INFO] Exogenous inputs (%d): %s\n', numel(exogCols), strjoin(exogCols, ', '));

    metrics.exogenous_ablation = struct();
    if numel(exogCols) >= 2
        X_train_exog = table2array(T_train(:, exogCols));
        X_val_exog   = table2array(T_val(:, exogCols));
        X_all_exog   = table2array(data.T(:, exogCols));

        for i = 1:numel(outputCols)
            col = outputCols{i};
            colClean = matlab.lang.makeValidName(col);
            y_train_i = T_train.(col);
            y_val_i   = T_val.(col);

            try
                mdl_exog = TreeBagger(nTrees, X_train_exog, y_train_i, ...
                    'Method', 'regression', 'MinLeafSize', 5, ...
                    'Options', statset('UseParallel', false));
                y_pred_val_exog = predict(mdl_exog, X_val_exog);
                m_exog = computeRegressionMetrics(y_val_i, y_pred_val_exog);
                metrics.exogenous_ablation.(colClean) = m_exog;
                fprintf('  %-35s  R2=%.4f  (full model: R2=%.4f)\n', ...
                    col, m_exog.R2, metrics.(colClean).val.R2);
            catch ME
                fprintf('  [WARN] Exogenous ablation failed for %s: %s\n', col, ME.message);
                metrics.exogenous_ablation.(colClean) = struct('R2',NaN,'RMSE',NaN,'MAE',NaN);
            end
        end
    else
        fprintf('  [WARN] Insufficient exogenous columns for ablation\n');
    end

    %% ---------------------------------------------------------------
    %  6. Save results
    %  ---------------------------------------------------------------
    save(fullfile(resultsDir, 'environmental_models.mat'), 'envModels', 'metrics', '-v7.3');
    fprintf('\n[SAVED] environmental_models.mat\n');

    % Print summary table
    fprintf('\n  Environmental Model Summary (Test Set):\n');
    fprintf('  %-35s  %8s  %8s  %8s\n', 'Target', 'R2', 'RMSE', 'MAE');
    fprintf('  %s\n', repmat('-', 1, 65));
    for i = 1:numel(outputCols)
        colClean = matlab.lang.makeValidName(outputCols{i});
        m = metrics.(colClean);
        fprintf('  %-35s  %8.4f  %8.4f  %8.4f\n', outputCols{i}, m.R2, m.RMSE, m.MAE);
    end
    fprintf('\n=== Environmental model complete ===\n\n');
end

%% ===================================================================
function m = computeRegressionMetrics(y_true, y_pred)
%COMPUTEREGRESSIONMETRICS Compute R2, RMSE, MAE for regression.
    residuals = y_true - y_pred;
    m.RMSE = sqrt(mean(residuals.^2));
    m.MAE  = mean(abs(residuals));
    SS_res = sum(residuals.^2);
    SS_tot = sum((y_true - mean(y_true)).^2);
    if SS_tot < eps
        m.R2 = 0;
    else
        m.R2 = 1 - SS_res / SS_tot;
    end
    m.residuals = residuals;
end

%% ===================================================================
function validCols = intersectCols(T, requestedCols)
    validCols = intersect(matlab.lang.makeValidName(requestedCols), ...
                          T.Properties.VariableNames, 'stable');
end
