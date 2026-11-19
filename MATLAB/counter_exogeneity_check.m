%% counter_exogeneity_check.m — Do the 62 counters depend on the environment?
% Substantiates the paper's design choice (Sec. IV-C1) of baselining the 62
% protocol/transport counters by their normal-operation training mean rather
% than by an environmental regression. For each non-modeled counter we fit one
% Random Forest (same configuration as f_env: 200 trees, min leaf 5) that
% predicts the counter from the environmental inputs E(t), training on the
% training split and scoring R^2 on the held-out test split. A low median R^2
% confirms the environment explains little of these counters' variance, so a
% constant-mean baseline is the appropriate reference.
%
% Usage:
%   exo = counter_exogeneity_check(data, splits, envModels)
%
% Returns a struct with:
%   .medianR2   median test R^2 across the counters   (the number cited in the paper)
%   .meanR2 .p25 .p75   distribution summaries
%   .counterCols .R2     per-counter columns and their R^2
%   .nCounters .refR2_throughput   bookkeeping for the paper sentence
%
% Author: M. Y. Selim, 2026.

function exo = counter_exogeneity_check(data, splits, envModels)
    fprintf('\n=== Counter Exogeneity Check (median R^2 of 62 counters on E(t)) ===\n');
    rng(42, 'twister');
    exo = struct('available', false);

    T  = data.T;
    fg = data.feature_groups;

    % ---- Environmental inputs E(t) (reuse the env-model inputs) ---------
    if nargin >= 3 && isfield(envModels, 'inputCols') && ~isempty(envModels.inputCols)
        inputCols = envModels.inputCols;
    else
        inputCols = {'avg_snr','avg_rsrp','target_rate_mbps', ...
                     'avg_dl_bler','avg_ul_bler','avg_nprb'};
    end
    inputCols = inputCols(ismember(inputCols, T.Properties.VariableNames));

    % ---- The 62 non-modeled counters = all analysis cols minus env targets
    allAnalysisCols = unique([fg.target_kpis, fg.protocol_events, ...
                              fg.transport, fg.mcs], 'stable');
    present = ismember(allAnalysisCols, T.Properties.VariableNames);
    allAnalysisCols = allAnalysisCols(present);
    modeledCols = {};
    if nargin >= 3 && isfield(envModels, 'outputCols'), modeledCols = envModels.outputCols; end
    counterCols = setdiff(allAnalysisCols, modeledCols, 'stable');
    if isempty(inputCols) || isempty(counterCols)
        fprintf('[WARN] Missing inputs or counter columns; skipping.\n');
        return;
    end

    % ---- Train/test masks (reuse the stratified split) -----------------
    trMask = logical(splits.trainIdx(:));
    teMask = logical(splits.testIdx(:));
    Xtr = table2array(T(trMask, inputCols));
    Xte = table2array(T(teMask, inputCols));
    Xtr(isnan(Xtr) | isinf(Xtr)) = 0;
    Xte(isnan(Xte) | isinf(Xte)) = 0;

    R2 = nan(numel(counterCols), 1);
    for c = 1:numel(counterCols)
        y    = T.(counterCols{c});
        ytr  = y(trMask);  yte = y(teMask);
        ytr(isnan(ytr) | isinf(ytr)) = 0;
        yte(isnan(yte) | isinf(yte)) = 0;
        if std(yte) < eps || std(ytr) < eps        % constant target -> R^2 undefined
            continue;
        end
        try
            mdl  = TreeBagger(200, Xtr, ytr, 'Method', 'regression', 'MinLeafSize', 5);
            yhat = predict(mdl, Xte);
        catch                                       % fallback if TreeBagger unavailable
            mdl  = fitrensemble(Xtr, ytr, 'Method', 'Bag', 'NumLearningCycles', 200, ...
                                'Learners', templateTree('MinLeafSize', 5));
            yhat = predict(mdl, Xte);
        end
        sse = sum((yte - yhat).^2);
        sst = sum((yte - mean(yte)).^2);
        R2(c) = 1 - sse / max(sst, eps);            % can be negative (worse than mean)
    end

    valid = ~isnan(R2);
    exo.available  = true;
    exo.counterCols = counterCols;
    exo.R2         = R2;
    exo.nCounters  = sum(valid);
    exo.medianR2   = median(R2(valid));
    exo.meanR2     = mean(R2(valid));
    exo.p25        = prctile(R2(valid), 25);
    exo.p75        = prctile(R2(valid), 75);

    % Throughput-efficiency reference R^2 (from env model, for the paper sentence)
    exo.refR2_throughput = NaN;
    if nargin >= 3 && isfield(envModels, 'metrics')
        try
            mt = envModels.metrics;
            if istable(mt) && any(strcmpi(mt.Properties.VariableNames, 'R2'))
                exo.refR2_throughput = mt.R2(1);
            end
        catch
        end
    end

    fprintf('  Counters evaluated         : %d\n', exo.nCounters);
    fprintf('  Median test R^2 on E(t)    : %.3f  [IQR %.3f, %.3f]\n', ...
        exo.medianR2, exo.p25, exo.p75);
    fprintf('  Mean   test R^2 on E(t)    : %.3f\n', exo.meanR2);
    fprintf('  (Reference: throughput-efficiency R^2 = 0.519)\n');

    resultsDir = fullfile(fileparts(mfilename('fullpath')), 'results');
    if ~exist(resultsDir, 'dir'), mkdir(resultsDir); end
    save(fullfile(resultsDir, 'counter_exogeneity.mat'), 'exo', '-v7.3');
    fprintf('=== Counter exogeneity check complete ===\n\n');
end
