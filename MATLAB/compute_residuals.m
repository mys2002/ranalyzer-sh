%% compute_residuals.m — Environmentally-normalized residual vectors
% Computes R(t) = X_observed - X_expected for multiple KPIs, producing
% residual vectors that isolate software-induced deviations from
% environment-expected behavior.
%
% Usage:
%   residuals = compute_residuals(data, envModels)
%
% Reference:
%   Residual normalization removes the confounding effect of radio
%   conditions, enabling detection of genuine software faults.

function residuals = compute_residuals(data, envModels, trainMask)
%COMPUTE_RESIDUALS Compute environmentally-normalized residual vectors.
%   residuals = COMPUTE_RESIDUALS(data, envModels) returns a struct with
%   per-KPI residual vectors and a combined residual matrix.
%
%   residuals = COMPUTE_RESIDUALS(data, envModels, trainMask) restricts
%   every baseline/normalization statistic (the normal-operation mean for
%   non-modeled features and the per-feature z-score parameters) to the
%   logical TRAINING mask, eliminating train/test leakage. If trainMask is
%   omitted, statistics are fit over all rows (legacy behaviour).
%
%   The residual matrix is built from ALL numeric analysis features
%   (target KPIs, protocol events, transport counters, MCS) — not just
%   the environmental model outputs. For the env-model target KPIs we
%   subtract the model's prediction; for all other features we subtract
%   the global mean of normal-operation instances so that the residual
%   captures deviation from typical (normal) protocol behaviour.
%
%   Leakage control: when trainMask is supplied, the normal-operation
%   baseline and the z-score parameters are estimated on training rows
%   only, so no validation/test information enters the residual encoding.

    fprintf('\n=== Computing Environmentally-Normalized Residuals ===\n');

    T = data.T;
    fg = data.feature_groups;
    n = height(T);

    % ---- Leakage-control mask -------------------------------------
    if nargin < 3 || isempty(trainMask)
        trainMask = true(n, 1);     % legacy: fit statistics on all rows
        fprintf('[INFO] No trainMask supplied; baselines fit on ALL rows.\n');
    else
        trainMask = logical(trainMask(:));
        fprintf('[INFO] Baselines/z-scores fit on %d training rows only.\n', ...
            sum(trainMask));
    end

    % ---- Collect the full set of analysis columns ----
    allAnalysisCols = unique([fg.target_kpis, fg.protocol_events, ...
                              fg.transport, fg.mcs], 'stable');
    % Keep only columns actually present and numeric
    keep = false(size(allAnalysisCols));
    for k = 1:numel(allAnalysisCols)
        if ismember(allAnalysisCols{k}, T.Properties.VariableNames) && ...
                isnumeric(T.(allAnalysisCols{k}))
            keep(k) = true;
        end
    end
    allAnalysisCols = allAnalysisCols(keep);

    nKPI = numel(allAnalysisCols);
    fprintf('[INFO] Building residual matrix with %d features\n', nKPI);

    %% ---------------------------------------------------------------
    %  1. Compute per-feature residuals
    %  ---------------------------------------------------------------
    residuals = struct();
    residuals.outputCols = allAnalysisCols;
    R_matrix = zeros(n, nKPI);

    % Predictions from the environmental model (only available for a few KPIs)
    envPredCols = envModels.outputCols;
    predictions = envModels.predictions;

    fprintf('  %-35s  %10s  %10s  %10s  %s\n', ...
        'Feature', 'Mean|R|', 'Std|R|', 'Max|R|', 'Method');
    fprintf('  %s\n', repmat('-', 1, 85));

    for i = 1:nKPI
        col = allAnalysisCols{i};
        colClean = matlab.lang.makeValidName(col);
        observed = T.(col);

        if ismember(col, envPredCols) && isfield(predictions, colClean)
            % This KPI has an environmental-model prediction — use it
            expected = predictions.(colClean);
            method = 'env_model';
        else
            % Baseline = mean of TRAINING normal-operation instances only
            % (leakage-free when trainMask is supplied).
            normalMask = (~data.degradation) & trainMask;
            if ~any(normalMask)        % degenerate guard
                normalMask = ~data.degradation;
            end
            expected = repmat(mean(observed(normalMask), 'omitnan'), n, 1);
            method = 'global_mean';
        end

        R = observed - expected;
        R_matrix(:, i) = R;
        residuals.perKPI.(colClean) = R;

        fprintf('  %-35s  %10.4f  %10.4f  %10.4f  %s\n', ...
            col, mean(abs(R)), std(abs(R)), max(abs(R)), method);
    end

    %% ---------------------------------------------------------------
    %  2. Z-score normalize residuals per feature
    %  ---------------------------------------------------------------
    fprintf('\n[INFO] Z-score normalizing residuals per feature (train stats)\n');
    R_norm = zeros(size(R_matrix));
    for i = 1:nKPI
        mu = mean(R_matrix(trainMask, i));      % training-only mean
        sigma = std(R_matrix(trainMask, i));    % training-only std
        if isnan(sigma) || sigma < eps, sigma = 1; end
        if isnan(mu), mu = 0; end
        R_norm(:, i) = (R_matrix(:, i) - mu) / sigma;
    end

    %% ---------------------------------------------------------------
    %  3. Composite anomaly score (L2 norm of normalized residuals)
    %  ---------------------------------------------------------------
    compositeScore = sqrt(sum(R_norm.^2, 2));
    fprintf('[INFO] Composite anomaly score: mean=%.4f, std=%.4f\n', ...
        mean(compositeScore), std(compositeScore));

    %% ---------------------------------------------------------------
    %  4. Store results
    %  ---------------------------------------------------------------
    residuals.R_matrix = R_matrix;
    residuals.R_norm = R_norm;
    residuals.compositeScore = compositeScore;
    residuals.n = n;
    residuals.nKPI = nKPI;

    % Save
    resultsDir = fullfile(fileparts(mfilename('fullpath')), 'results');
    if ~exist(resultsDir, 'dir'), mkdir(resultsDir); end
    save(fullfile(resultsDir, 'residuals.mat'), 'residuals', '-v7.3');
    fprintf('[SAVED] residuals.mat\n');

    fprintf('=== Residual computation complete ===\n\n');
end
