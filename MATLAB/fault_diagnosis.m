%% fault_diagnosis.m — Multi-class fault diagnosis with taxonomy
% Classifies detected anomalies into fault categories using a
% domain-informed taxonomy: PHY regression, MAC scheduling,
% RLC/PDCP reliability, RRC/NAS signaling, RA procedure, cross-layer.
%
% Usage:
%   [diagResults] = fault_diagnosis(data, residuals, anomResults, splits)

function diagResults = fault_diagnosis(data, residuals, anomResults, splits, featureMode)
%FAULT_DIAGNOSIS Classify anomalies into fault taxonomy categories.
%   diagResults = FAULT_DIAGNOSIS(data, residuals, anomResults, splits)
%   returns diagnosis labels, classifier model, and evaluation metrics.
%
%   diagResults = FAULT_DIAGNOSIS(..., featureMode) selects the classifier
%   feature representation for the raw-vs-residual ablation:
%     'both'     (default) raw taxonomy features + residual signature
%     'raw'      raw taxonomy KPI features only (no environment normalization)
%     'residual' environment-normalized residual signature only
%   The weak labels are generated identically in all modes, so the modes are
%   directly comparable.

    fprintf('\n=== Fault Diagnosis ===\n');

    if nargin < 5 || isempty(featureMode), featureMode = 'both'; end

    rng(42, 'twister');
    resultsDir = fullfile(fileparts(mfilename('fullpath')), 'results');
    if ~exist(resultsDir, 'dir'), mkdir(resultsDir); end

    T = data.T;
    faultFeats = data.fault_features;

    % Leakage control: signature z-scores use TRAINING statistics only.
    if isfield(splits, 'trainIdx') && ~isempty(splits.trainIdx)
        trainMask = logical(splits.trainIdx(:));
    else
        trainMask = true(height(T), 1);
    end

    %% ---------------------------------------------------------------
    %  1. Define fault taxonomy
    %  ---------------------------------------------------------------
    taxonomy = {
        'PHY_regression',      1;
        'MAC_scheduling',      2;
        'RLCPDCP_reliability', 3;
        'RRCNAS_signaling',    4;
        'RA_procedure',        5;
        'cross_layer',         6;
    };
    nClasses = size(taxonomy, 1);
    classNames = taxonomy(:, 1);
    classIDs = cell2mat(taxonomy(:, 2));

    fprintf('[INFO] Fault taxonomy: %d classes\n', nClasses);
    for i = 1:nClasses
        fprintf('       [%d] %s\n', classIDs(i), classNames{i});
    end

    %% ---------------------------------------------------------------
    %  2. Generate diagnosis labels using domain rules + clustering
    %  ---------------------------------------------------------------
    fprintf('\n[INFO] Generating fault labels from KPI patterns\n');

    anomalousMask = anomResults.ae_labels;
    anomIdx = find(anomalousMask);
    nAnom = numel(anomIdx);
    fprintf('[INFO] Anomalous samples to diagnose: %d\n', nAnom);

    % Compute per-category anomaly scores for each sample
    catScores = zeros(height(T), nClasses);

    catNames = fieldnames(faultFeats);
    for c = 1:numel(catNames)
        cols = faultFeats.(catNames{c});
        if isempty(cols), continue; end

        % Find which taxonomy class this maps to
        taxIdx = find(strcmpi(classNames, catNames{c}));
        if isempty(taxIdx), continue; end

        % Compute mean absolute z-score for this category's features
        colIdx = ismember(T.Properties.VariableNames, cols);
        if ~any(colIdx), continue; end

        vals = table2array(T(:, colIdx));
        % Z-score using TRAINING statistics only (no val/test leakage)
        mu = mean(vals(trainMask, :), 1, 'omitnan');
        sigma = std(vals(trainMask, :), 0, 1, 'omitnan');
        sigma(sigma < eps | isnan(sigma)) = 1;
        mu(isnan(mu)) = 0;
        zvals = (vals - mu) ./ sigma;
        catScores(:, taxIdx) = mean(abs(zvals), 2, 'omitnan');
    end

    % Assign each anomalous sample to the category with highest deviation
    faultLabels = zeros(height(T), 1);  % 0 = normal
    for i = 1:nAnom
        idx = anomIdx(i);
        scores = catScores(idx, :);

        % Check for cross-layer: if multiple categories are significantly elevated
        elevated = scores > (mean(scores) + 0.5 * std(scores));
        if sum(elevated) >= 3
            faultLabels(idx) = 6;  % cross_layer
        else
            [~, bestCat] = max(scores);
            faultLabels(idx) = bestCat;
        end
    end

    % Refine using domain rules
    faultLabels = applyDomainRules(T, faultLabels, anomalousMask);

    % Print distribution
    fprintf('\n  Fault Distribution:\n');
    fprintf('  %-25s  %6s  %7s\n', 'Category', 'Count', 'Percent');
    fprintf('  %s\n', repmat('-', 1, 42));
    for c = 1:nClasses
        cnt = sum(faultLabels == c);
        fprintf('  %-25s  %6d  %6.1f%%\n', classNames{c}, cnt, 100*cnt/max(nAnom,1));
    end
    fprintf('  %-25s  %6d\n', 'Normal (no fault)', sum(faultLabels == 0));

    %% ---------------------------------------------------------------
    %  2b. Label provenance, independent k-means cross-check, experts
    %  ---------------------------------------------------------------
    %  Every weak label so far is HEURISTIC (taxonomy-signature argmax +
    %  domain rules). We (a) record provenance per sample, (b) build an
    %  INDEPENDENT k-means(k=nClasses) clustering of the anomalous
    %  signatures and report agreement with the heuristic labels via the
    %  Adjusted Rand Index (an unsupervised sanity check that the taxonomy
    %  reflects real structure rather than an arbitrary rule), and (c)
    %  override with expert labels from data/expert_labels.csv if present.
    labelSource = repmat({'none'}, height(T), 1);
    labelSource(faultLabels > 0) = {'heuristic'};

    [kmeansLabels, ariHeurKmeans] = kmeansCrossCheck( ...
        catScores, anomalousMask, faultLabels, nClasses);
    diagAux = struct();
    diagAux.kmeansLabels = kmeansLabels;
    diagAux.ari_heuristic_vs_kmeans = ariHeurKmeans;
    fprintf('[INFO] k-means vs heuristic taxonomy agreement: ARI = %.3f\n', ariHeurKmeans);

    % Expert-label override (strongest ground truth, if available)
    [faultLabels, labelSource, nExpert] = applyExpertLabels( ...
        data, T, faultLabels, labelSource, classNames);
    diagAux.nExpertLabels = nExpert;
    fprintf('[INFO] Expert-validated labels applied: %d\n', nExpert);

    % Export a template for expert labelling of the current alert set
    exportExpertTemplate(T, faultLabels, classNames, resultsDir);

    %% ---------------------------------------------------------------
    %  3. Train multi-class classifier
    %  ---------------------------------------------------------------
    fprintf('\n[INFO] Training multi-class fault classifier\n');

    % Build feature matrix from all fault-related features
    allFaultCols = {};
    for c = 1:numel(catNames)
        allFaultCols = [allFaultCols, faultFeats.(catNames{c})]; %#ok<AGROW>
    end
    allFaultCols = unique(allFaultCols, 'stable');
    allFaultCols = intersect(allFaultCols, T.Properties.VariableNames, 'stable');

    % Build the classifier feature matrix according to featureMode. The
    % "raw" arm uses raw taxonomy KPIs (no environment normalization); the
    % "residual" arm uses the environment-normalized residual signature; the
    % default "both" concatenates them. Labels are identical across modes.
    rawX = table2array(T(:, allFaultCols));
    resN = residuals.R_norm;
    resNames = arrayfun(@(i) sprintf('residual_%d', i), 1:size(resN,2), 'Uni', 0);
    switch lower(featureMode)
        case 'raw'
            X_fault = rawX;                 featureNames = allFaultCols;
        case 'residual'
            X_fault = resN;                 featureNames = resNames;
        otherwise
            X_fault = [rawX, resN];         featureNames = [allFaultCols, resNames];
    end
    fprintf('[INFO] Feature mode: %s (%d features)\n', featureMode, size(X_fault,2));

    % Only use anomalous samples for training the fault classifier
    anomTrainIdx = anomalousMask & splits.trainIdx & (faultLabels > 0);
    anomValIdx   = anomalousMask & splits.valIdx   & (faultLabels > 0);
    anomTestIdx  = anomalousMask & splits.testIdx  & (faultLabels > 0);

    X_train_f = X_fault(anomTrainIdx, :);
    y_train_f = faultLabels(anomTrainIdx);
    X_val_f   = X_fault(anomValIdx, :);
    y_val_f   = faultLabels(anomValIdx);
    X_test_f  = X_fault(anomTestIdx, :);
    y_test_f  = faultLabels(anomTestIdx);

    fprintf('[INFO] Fault classifier training samples: %d\n', numel(y_train_f));

    if numel(unique(y_train_f)) < 2
        fprintf('[WARN] Fewer than 2 fault classes in training. Using all anomalous data.\n');
        anomTrainIdx = anomalousMask & (faultLabels > 0);
        X_train_f = X_fault(anomTrainIdx, :);
        y_train_f = faultLabels(anomTrainIdx);
    end

    % Handle NaN/Inf in features
    X_train_f(isnan(X_train_f)) = 0;
    X_val_f(isnan(X_val_f)) = 0;
    X_test_f(isnan(X_test_f)) = 0;
    X_train_f(isinf(X_train_f)) = 0;
    X_val_f(isinf(X_val_f)) = 0;
    X_test_f(isinf(X_test_f)) = 0;

    try
        % Build cost matrix inversely proportional to class frequency
        % (penalise misclassification of rare classes more heavily)
        classSupports = histc(y_train_f, 1:nClasses); %#ok<HISTC>
        totalN = sum(classSupports);
        costMatrix = zeros(nClasses);
        for ci = 1:nClasses
            for cj = 1:nClasses
                if ci ~= cj && classSupports(ci) > 0
                    costMatrix(ci, cj) = min(totalN / max(classSupports(ci) * nClasses, 1), 10);
                end
            end
        end
        fprintf('[INFO] Cost-sensitive ECOC: max cost weight = %.2f\n', max(costMatrix(:)));

        % Try cost-sensitive ECOC multi-class SVM
        tpl = templateSVM('KernelFunction', 'rbf', 'Standardize', true, ...
            'KernelScale', 'auto');
        faultClassifier = fitcecoc(X_train_f, y_train_f, ...
            'Learners', tpl, ...
            'Coding', 'onevsall', ...
            'Cost', costMatrix);
        y_pred_test = predict(faultClassifier, X_test_f);
        y_pred_val  = predict(faultClassifier, X_val_f);
        classifierType = 'ECOC-SVM (cost-sensitive)';
        fprintf('[OK]   Cost-sensitive ECOC-SVM classifier trained\n');
    catch ME1
        fprintf('[WARN] ECOC failed: %s\n', ME1.message);
        try
            % Fallback: TreeBagger
            faultClassifier = TreeBagger(100, X_train_f, y_train_f, ...
                'Method', 'classification', ...
                'MinLeafSize', 3, ...
                'OOBPredictorImportance', 'on');
            y_pred_test = str2double(predict(faultClassifier, X_test_f));
            y_pred_val  = str2double(predict(faultClassifier, X_val_f));
            classifierType = 'RandomForest';
            fprintf('[OK]   Random Forest classifier trained\n');
        catch ME2
            fprintf('[WARN] TreeBagger failed: %s\n', ME2.message);
            % Nearest-centroid fallback
            faultClassifier = [];
            classifierType = 'NearestCentroid';
            y_pred_test = nearestCentroidPredict(X_train_f, y_train_f, X_test_f);
            y_pred_val  = nearestCentroidPredict(X_train_f, y_train_f, X_val_f);
            fprintf('[OK]   Nearest centroid fallback\n');
        end
    end

    %% ---------------------------------------------------------------
    %  3b. 5-fold cross-validated macro-F1 on the (weak) training labels
    %  ---------------------------------------------------------------
    cvMacroF1 = NaN;
    try
        if exist('tpl', 'var') && numel(y_train_f) >= 10 && numel(unique(y_train_f)) >= 2
            % Stratify only if every class has >=5 samples (one per fold);
            % otherwise use a non-stratified partition to avoid the benign
            % "class not present in one or more folds" warning. macroF1Score
            % already skips classes absent from a fold.
            uy = unique(y_train_f);
            classCounts = arrayfun(@(c) sum(y_train_f == c), uy);
            if all(classCounts >= 5)
                cvp = cvpartition(y_train_f, 'KFold', 5);
            else
                cvp = cvpartition(numel(y_train_f), 'KFold', 5);
            end
            f1folds = nan(cvp.NumTestSets, 1);
            for kf = 1:cvp.NumTestSets
                tr = training(cvp, kf); te = test(cvp, kf);
                if numel(unique(y_train_f(tr))) < 2, continue; end
                mdlcv = fitcecoc(X_train_f(tr,:), y_train_f(tr), ...
                    'Learners', tpl, 'Coding', 'onevsall');
                pcv = predict(mdlcv, X_train_f(te,:));
                f1folds(kf) = macroF1Score(y_train_f(te), pcv, 1:nClasses);
            end
            cvMacroF1 = mean(f1folds, 'omitnan');
            fprintf('[INFO] 5-fold CV macro-F1 (training weak labels): %.3f\n', cvMacroF1);
        end
    catch MEcv
        fprintf('[WARN] 5-fold CV failed: %s\n', MEcv.message);
    end

    %% ---------------------------------------------------------------
    %  3c. Cost-insensitive ECOC comparison (quantify cost-sensitive gain)
    %  ---------------------------------------------------------------
    macroF1_costInsensitive = NaN;
    try
        if exist('tpl', 'var') && numel(unique(y_train_f)) >= 2
            mdlCI = fitcecoc(X_train_f, y_train_f, 'Learners', tpl, 'Coding', 'onevsall');
            ypCI = predict(mdlCI, X_test_f);
            macroF1_costInsensitive = macroF1Score(y_test_f, ypCI, 1:nClasses);
            fprintf('[INFO] Cost-insensitive ECOC macro-F1 (test): %.3f\n', ...
                macroF1_costInsensitive);
        end
    catch MEci
        fprintf('[WARN] Cost-insensitive comparison failed: %s\n', MEci.message);
    end

    %% ---------------------------------------------------------------
    %  4. Evaluate per-class metrics
    %  ---------------------------------------------------------------
    fprintf('\n--- Per-Class Test Metrics ---\n');
    fprintf('  %-25s  %8s  %8s  %8s  %6s\n', 'Category', 'Prec', 'Recall', 'F1', 'N');
    fprintf('  %s\n', repmat('-', 1, 60));

    perClassMetrics = struct();
    presentClasses = unique([y_test_f; y_pred_test]);

    for c = 1:nClasses
        classID = classIDs(c);
        truePos = sum((y_test_f == classID) & (y_pred_test == classID));
        falsePos = sum((y_test_f ~= classID) & (y_pred_test == classID));
        falseNeg = sum((y_test_f == classID) & (y_pred_test ~= classID));
        nClass = sum(y_test_f == classID);

        prec = truePos / max(truePos + falsePos, 1);
        rec  = truePos / max(truePos + falseNeg, 1);
        f1   = 2 * prec * rec / max(prec + rec, eps);

        perClassMetrics.(classNames{c}) = struct('precision', prec, ...
            'recall', rec, 'F1', f1, 'support', nClass);

        fprintf('  %-25s  %8.3f  %8.3f  %8.3f  %6d\n', ...
            classNames{c}, prec, rec, f1, nClass);
    end

    % Overall accuracy
    overallAcc = sum(y_pred_test == y_test_f) / max(numel(y_test_f), 1);
    fprintf('  %-25s  %8.3f\n', 'Overall Accuracy', overallAcc);

    %% ---------------------------------------------------------------
    %  5. Confusion matrix
    %  ---------------------------------------------------------------
    allClasses = 1:nClasses;
    confMat = zeros(nClasses);
    for i = 1:numel(y_test_f)
        trueC = y_test_f(i);
        predC = y_pred_test(i);
        if trueC >= 1 && trueC <= nClasses && predC >= 1 && predC <= nClasses
            confMat(trueC, predC) = confMat(trueC, predC) + 1;
        end
    end

    %% ---------------------------------------------------------------
    %  6. Store results
    %  ---------------------------------------------------------------
    diagResults = struct();
    diagResults.faultLabels = faultLabels;
    diagResults.taxonomy = taxonomy;
    diagResults.classNames = classNames;
    diagResults.classIDs = classIDs;
    diagResults.classifier = faultClassifier;
    diagResults.classifierType = classifierType;
    diagResults.featureMode = featureMode;
    diagResults.perClassMetrics = perClassMetrics;
    diagResults.confusionMatrix = confMat;
    diagResults.overallAccuracy = overallAcc;
    diagResults.featureNames = featureNames;
    diagResults.catScores = catScores;
    diagResults.allFaultCols = allFaultCols;
    diagResults.cvMacroF1 = cvMacroF1;
    diagResults.macroF1_costInsensitive = macroF1_costInsensitive;
    diagResults.labelSource = labelSource;
    diagResults.aux = diagAux;
    % Expose test-set predictions + provenance for CI / by-source analysis
    diagResults.test = struct();
    diagResults.test.idx    = find(anomTestIdx);
    diagResults.test.y_true = y_test_f;
    diagResults.test.y_pred = y_pred_test;
    diagResults.test.source = labelSource(anomTestIdx);

    save(fullfile(resultsDir, 'fault_diagnosis.mat'), 'diagResults', '-v7.3');
    fprintf('\n[SAVED] fault_diagnosis.mat\n');
    fprintf('=== Fault diagnosis complete ===\n\n');
end

%% ===================================================================
function labels = applyDomainRules(T, labels, anomMask)
%APPLYDOMAINRULES Refine fault labels using domain knowledge.

    anomIdx = find(anomMask & labels > 0);
    for i = 1:numel(anomIdx)
        idx = anomIdx(i);

        % Rule 1: High RA failure with low connection => RA_procedure
        if hasCol(T, 'ra_success_rate') && T.ra_success_rate(idx) < 0.5 && ...
           hasCol(T, 'connection_stability') && T.connection_stability(idx) < 0.5
            labels(idx) = 5;  % RA_procedure
        end

        % Rule 2: Very high BLER with normal signaling => PHY_regression
        if hasCol(T, 'avg_dl_bler') && T.avg_dl_bler(idx) > 0.3 && ...
           hasCol(T, 'rrc_completion_rate') && T.rrc_completion_rate(idx) > 0.8
            labels(idx) = 1;  % PHY_regression
        end

        % Rule 3: High HARQ retx with low PRB usage => MAC_scheduling
        if hasCol(T, 'dl_harq_retx_ratio') && T.dl_harq_retx_ratio(idx) > 0.5 && ...
           hasCol(T, 'avg_nprb') && T.avg_nprb(idx) < median(T.avg_nprb)
            labels(idx) = 2;  % MAC_scheduling
        end

        % Rule 4: RRC failure with PDU failure => RRCNAS_signaling
        if hasCol(T, 'rrc_completion_rate') && T.rrc_completion_rate(idx) < 0.7 && ...
           hasCol(T, 'pdu_setup_rate') && T.pdu_setup_rate(idx) < 0.7
            labels(idx) = 4;  % RRCNAS_signaling
        end
    end
end

%% ===================================================================
function tf = hasCol(T, col)
    tf = ismember(col, T.Properties.VariableNames);
end

%% ===================================================================
function y_pred = nearestCentroidPredict(X_train, y_train, X_test)
%NEARESTCENTROIDPREDICT Simple nearest-centroid classifier fallback.
    classes = unique(y_train);
    centroids = zeros(numel(classes), size(X_train, 2));
    for i = 1:numel(classes)
        centroids(i, :) = mean(X_train(y_train == classes(i), :), 1);
    end
    y_pred = zeros(size(X_test, 1), 1);
    for i = 1:size(X_test, 1)
        dists = sum((centroids - X_test(i, :)).^2, 2);
        [~, minIdx] = min(dists);
        y_pred(i) = classes(minIdx);
    end
end

%% ===================================================================
function [kmLabels, ari] = kmeansCrossCheck(catScores, anomMask, heurLabels, nClasses)
%KMEANSCROSSCHECK Independent k-means clustering of anomalous signatures.
%   Clusters the per-category deviation signatures of the anomalous samples
%   into nClasses groups and reports the Adjusted Rand Index between the
%   cluster assignment and the heuristic taxonomy labels. A high ARI means
%   the taxonomy reflects genuine structure in the signature space rather
%   than an arbitrary rule.
    kmLabels = zeros(numel(heurLabels), 1);
    ari = NaN;
    idx = find(anomMask & (heurLabels > 0));
    if numel(idx) < nClasses + 1, return; end
    X = catScores(idx, :);
    X(isnan(X) | isinf(X)) = 0;
    try
        rng(42, 'twister');
        k = min(nClasses, size(unique(X, 'rows'), 1));
        if k < 2, return; end
        cl = kmeans(X, k, 'Replicates', 5, 'MaxIter', 200, ...
            'EmptyAction', 'singleton');
        kmLabels(idx) = cl;
        ari = adjustedRandIndex(heurLabels(idx), cl);
    catch
        ari = NaN;
    end
end

%% ===================================================================
function [labels, source, nExpert] = applyExpertLabels(~, T, labels, source, classNames)
%APPLYEXPERTLABELS Override weak labels with expert ground truth if present.
%   Reads data/expert_labels.csv with columns log_id, fault_category, where
%   fault_category is a taxonomy name (e.g. 'RA_procedure') or integer id
%   1..6. Matched rows override the weak label and are tagged 'expert'.
    nExpert = 0;
    baseDir = fileparts(mfilename('fullpath'));
    fpath = fullfile(baseDir, 'data', 'expert_labels.csv');
    if ~exist(fpath, 'file'), return; end
    try
        E = readtable(fpath, 'TextType', 'string');
    catch
        return;
    end
    if ~ismember('log_id', E.Properties.VariableNames) || ...
       ~ismember('fault_category', E.Properties.VariableNames) || ...
       ~ismember('log_id', T.Properties.VariableNames)
        fprintf('[WARN] expert_labels.csv unusable (missing columns)\n');
        return;
    end
    Tids = string(T.log_id);
    for r = 1:height(E)
        cid = mapCategory(E.fault_category(r), classNames);
        if isnan(cid), continue; end
        m = (Tids == string(E.log_id(r)));
        if any(m)
            labels(m) = cid;
            source(m) = {'expert'};
            nExpert = nExpert + sum(m);
        end
    end
end

function cid = mapCategory(cat, classNames)
    cid = NaN;
    if isnumeric(cat)
        if cat >= 1 && cat <= numel(classNames), cid = double(cat); end
        return;
    end
    s = strtrim(string(cat));
    if s == "", return; end
    v = str2double(s);
    if ~isnan(v) && v >= 1 && v <= numel(classNames), cid = v; return; end
    k = find(strcmpi(classNames, s), 1);
    if ~isempty(k), cid = k; end
end

%% ===================================================================
function exportExpertTemplate(T, labels, classNames, resultsDir)
%EXPORTEXPERTTEMPLATE Write a CSV of current alerts for expert labelling.
    idx = find(labels > 0);
    if isempty(idx), return; end
    if ismember('log_id', T.Properties.VariableNames)
        logid = string(T.log_id(idx));
    else
        logid = string((1:numel(idx))');
    end
    if ismember('git_hash', T.Properties.VariableNames)
        gh = string(T.git_hash(idx));
    else
        gh = strings(numel(idx), 1);
    end
    heur = strings(numel(idx), 1);
    for i = 1:numel(idx)
        heur(i) = string(classNames{labels(idx(i))});
    end
    Out = table(logid, gh, heur, strings(numel(idx), 1), ...
        'VariableNames', {'log_id', 'git_hash', 'heuristic_label', 'fault_category'});
    try
        writetable(Out, fullfile(resultsDir, 'expert_labels_to_fill.csv'));
        fprintf(['[INFO] Wrote expert-labelling template: ', ...
            'results/expert_labels_to_fill.csv (%d alerts)\n'], numel(idx));
    catch ME
        fprintf('[WARN] Could not write expert template: %s\n', ME.message);
    end
end

%% ===================================================================
function ari = adjustedRandIndex(a, b)
%ADJUSTEDRANDINDEX Adjusted Rand Index between two label vectors.
    a = a(:); b = b(:);
    n = numel(a);
    if n < 2, ari = NaN; return; end
    ua = unique(a); ub = unique(b);
    C = zeros(numel(ua), numel(ub));
    for i = 1:numel(ua)
        for j = 1:numel(ub)
            C(i, j) = sum(a == ua(i) & b == ub(j));
        end
    end
    sumi = sum(C, 2); sumj = sum(C, 1);
    nc = @(x) sum(x .* (x - 1) / 2);
    index    = sum(sum(C .* (C - 1) / 2));
    sa = nc(sumi); sb = nc(sumj);
    expected = sa * sb / (n * (n - 1) / 2);
    maxIndex = 0.5 * (sa + sb);
    if (maxIndex - expected) == 0
        ari = 0;
    else
        ari = (index - expected) / (maxIndex - expected);
    end
end

%% ===================================================================
function f1 = macroF1Score(y_true, y_pred, classes)
%MACROF1SCORE Unweighted mean F1 over classes present in y_true.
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
