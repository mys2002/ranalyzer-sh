%% anomaly_detection.m — Multi-method anomaly detection on residuals
% Trains an autoencoder (or PCA fallback) on normal-operation residuals
% and flags anomalous samples using reconstruction error. Compares with
% Isolation Forest and the RANalyzer single-metric baseline.
%
% Usage:
%   [anomResults] = anomaly_detection(data, residuals, splits)
%
% Reference:
%   The autoencoder learns a compressed representation of normal residual
%   patterns; samples with high reconstruction error indicate anomalous
%   (potentially faulty) software behavior.

function anomResults = anomaly_detection(data, residuals, splits)
%ANOMALY_DETECTION Detect anomalies using autoencoder + comparisons.
%   anomResults = ANOMALY_DETECTION(data, residuals, splits) returns
%   anomaly scores, thresholds, labels, and comparison metrics.

    fprintf('\n=== Anomaly Detection ===\n');

    rng(42, 'twister');
    resultsDir = fullfile(fileparts(mfilename('fullpath')), 'results');
    if ~exist(resultsDir, 'dir'), mkdir(resultsDir); end

    R_norm = residuals.R_norm;
    nFeatures = size(R_norm, 2);

    % Separate normal and degraded samples
    trainIdx = splits.trainIdx;
    valIdx   = splits.valIdx;
    testIdx  = splits.testIdx;

    labels_all = data.degradation;  % true = degraded/anomalous

    % Training data: only normal samples from the training set
    normalTrainMask = trainIdx & ~labels_all;
    R_normal_train = R_norm(normalTrainMask, :);

    R_train = R_norm(trainIdx, :);
    R_val   = R_norm(valIdx, :);
    R_test  = R_norm(testIdx, :);

    y_train = labels_all(trainIdx);
    y_val   = labels_all(valIdx);
    y_test  = labels_all(testIdx);

    fprintf('[INFO] Normal training samples: %d\n', size(R_normal_train, 1));
    fprintf('[INFO] Total features: %d\n', nFeatures);

    anomResults = struct();

    %% ---------------------------------------------------------------
    %  1. Autoencoder-based anomaly detection
    %  ---------------------------------------------------------------
    fprintf('\n--- Method 1: Autoencoder ---\n');

    aeSuccess = false;
    try
        % Try Deep Learning Toolbox autoencoder
        % Adapt architecture to input dimensionality
        if nFeatures >= 32
            hiddenSizes = [32, 16, 8];
        elseif nFeatures >= 16
            hiddenSizes = [16, 8, 4];
        else
            hiddenSizes = [max(round(nFeatures*0.75),2), max(round(nFeatures*0.5),2), max(round(nFeatures*0.25),2)];
        end
        fprintf('[INFO] Training stacked autoencoder [%d -> %s -> %d]\n', ...
            nFeatures, strjoin(arrayfun(@num2str, hiddenSizes, 'Uni', 0), ' -> '), nFeatures);

        % Train stacked sparse autoencoders
        ae1 = trainAutoencoder(R_normal_train', hiddenSizes(1), ...
            'MaxEpochs', 200, ...
            'L2WeightRegularization', 0.001, ...
            'SparsityRegularization', 1, ...
            'SparsityProportion', 0.10, ...
            'ScaleData', false, ...
            'ShowProgressWindow', false);

        features1 = encode(ae1, R_normal_train');
        ae2 = trainAutoencoder(features1, hiddenSizes(2), ...
            'MaxEpochs', 200, ...
            'L2WeightRegularization', 0.001, ...
            'SparsityRegularization', 1, ...
            'SparsityProportion', 0.10, ...
            'ScaleData', false, ...
            'ShowProgressWindow', false);

        features2 = encode(ae2, features1);
        ae3 = trainAutoencoder(features2, hiddenSizes(3), ...
            'MaxEpochs', 200, ...
            'L2WeightRegularization', 0.001, ...
            'SparsityRegularization', 1, ...
            'SparsityProportion', 0.10, ...
            'ScaleData', false, ...
            'ShowProgressWindow', false);

        % Reconstruct through the chain: encode down, then decode back up
        % (Using individual AEs avoids issues with stack+predict syntax)
        enc1_all = encode(ae1, R_norm');          % nFeatures x N -> 32 x N
        enc2_all = encode(ae2, enc1_all);         % 32 x N -> 16 x N
        enc3_all = encode(ae3, enc2_all);         % 16 x N -> 8 x N
        dec3_all = decode(ae3, enc3_all);         % 8 x N -> 16 x N
        dec2_all = decode(ae2, dec3_all);         % 16 x N -> 32 x N
        dec1_all = decode(ae1, dec2_all);         % 32 x N -> nFeatures x N
        reconstructed = dec1_all';                % N x nFeatures

        ae_recon_error = sqrt(sum((R_norm - reconstructed).^2, 2));

        anomResults.ae_model = struct('ae1',ae1,'ae2',ae2,'ae3',ae3);
        anomResults.ae_method = 'deep_autoencoder';
        aeSuccess = true;
        fprintf('[OK]   Deep autoencoder trained successfully\n');

    catch ME
        fprintf('[WARN] Deep autoencoder failed: %s\n', ME.message);
        fprintf('[INFO] Falling back to PCA-based reconstruction\n');
    end

    if ~aeSuccess
        % PCA-based reconstruction error (fallback)
        [coeff, ~, ~, ~, explained] = pca(R_normal_train);

        % Select components explaining 95% variance
        cumExplained = cumsum(explained);
        nComp = find(cumExplained >= 95, 1, 'first');
        if isempty(nComp), nComp = min(size(R_normal_train, 2), 3); end
        nComp = max(nComp, 2);  % At least 2 components
        fprintf('[INFO] PCA: %d components explain %.1f%% variance\n', ...
            nComp, cumExplained(min(nComp, numel(cumExplained))));

        % Project and reconstruct
        mu_train = mean(R_normal_train, 1);
        R_centered = R_norm - mu_train;
        projected = R_centered * coeff(:, 1:nComp);
        reconstructed = projected * coeff(:, 1:nComp)';
        ae_recon_error = sqrt(sum((R_centered - reconstructed).^2, 2));

        anomResults.ae_model = struct('coeff', coeff, 'nComp', nComp, 'mu', mu_train);
        anomResults.ae_method = 'pca_reconstruction';
    end

    anomResults.ae_scores = ae_recon_error;

    %% ---------------------------------------------------------------
    %  2. Select threshold using validation set ROC
    %  ---------------------------------------------------------------
    fprintf('\n--- Threshold Selection (Validation Set) ---\n');

    scores_val = ae_recon_error(valIdx);
    [fpr_val, tpr_val, thresholds_val, auc_val] = computeROC(scores_val, y_val);
    fprintf('[INFO] Validation AUC: %.4f\n', auc_val);

    % Threshold 1: Youden's J statistic
    J = tpr_val - fpr_val;
    [~, bestIdx] = max(J);
    youdenThreshold = thresholds_val(bestIdx);
    fprintf('[INFO] Youden-J threshold:           %.4f\n', youdenThreshold);

    % Threshold 2: F1-optimal (preferred for imbalanced data: 1.7% positives)
    scores_val_arr = ae_recon_error(valIdx);
    f1_scores_val = zeros(size(thresholds_val));
    for ti = 1:numel(thresholds_val)
        pred_t = scores_val_arr >= thresholds_val(ti);
        tp_t   = sum(pred_t & y_val);
        fp_t   = sum(pred_t & ~y_val);
        fn_t   = sum(~pred_t & y_val);
        prec_t = tp_t / max(tp_t + fp_t, 1);
        rec_t  = tp_t / max(tp_t + fn_t, 1);
        f1_scores_val(ti) = 2 * prec_t * rec_t / max(prec_t + rec_t, eps);
    end
    [~, bestIdxF1] = max(f1_scores_val);
    f1Threshold = thresholds_val(bestIdxF1);
    fprintf('[INFO] F1-optimal threshold:         %.4f\n', f1Threshold);

    % Use F1-optimal as primary (Youden over-penalises FPR at low prevalence)
    bestThreshold = f1Threshold;
    anomResults.threshold_youden = youdenThreshold;
    anomResults.threshold_f1opt  = f1Threshold;
    anomResults.threshold = bestThreshold;
    anomResults.val_auc = auc_val;

    % Apply threshold
    ae_labels = ae_recon_error > bestThreshold;

    %% ---------------------------------------------------------------
    %  3. Isolation Forest comparison
    %  ---------------------------------------------------------------
    fprintf('\n--- Method 2: Isolation Forest / Mahalanobis ---\n');

    iforestSuccess = false;
    try
        % iforest available in R2023b+
        [iforestModel, tf_train, scores_train] = iforest(R_normal_train, ...
            'NumLearners', 200, ...
            'NumObservationsPerLearner', min(256, size(R_normal_train, 1)));
        [tf_all, if_scores_all] = isanomaly(iforestModel, R_norm);
        % isanomaly returns scores where higher = more anomalous
        % Normalize to [0, 1]
        if_scores_all = (if_scores_all - min(if_scores_all)) / ...
                        (max(if_scores_all) - min(if_scores_all) + eps);
        anomResults.if_method = 'isolation_forest';
        iforestSuccess = true;
        fprintf('[OK]   Isolation Forest trained\n');
    catch ME
        fprintf('[WARN] iforest unavailable: %s\n', ME.message);
        fprintf('[INFO] Using Mahalanobis distance baseline\n');
    end

    if ~iforestSuccess
        % Mahalanobis distance baseline
        mu_normal = mean(R_normal_train, 1);
        C = cov(R_normal_train);
        % Regularize covariance matrix
        C = C + 1e-6 * eye(size(C));
        R_centered_all = R_norm - mu_normal;
        if_scores_all = sqrt(sum((R_centered_all / C) .* R_centered_all, 2));
        % Normalize
        if_scores_all = (if_scores_all - min(if_scores_all)) / ...
                        (max(if_scores_all) - min(if_scores_all) + eps);
        anomResults.if_method = 'mahalanobis';
    end

    anomResults.if_scores = if_scores_all;

    %% ---------------------------------------------------------------
    %  4. RANalyzer baseline comparison (single-metric: rho < 0.9)
    %  ---------------------------------------------------------------
    fprintf('\n--- Method 3: RANalyzer Baseline (rho < 0.9) ---\n');

    baseline_labels = data.degradation;  % Already computed as rho < 0.9

    %% ---------------------------------------------------------------
    %  5. Evaluate all methods on test set
    %  ---------------------------------------------------------------
    fprintf('\n--- Test Set Evaluation ---\n');

    % Autoencoder / PCA
    ae_test_labels = ae_labels(testIdx);
    ae_metrics = computeClassMetrics(y_test, ae_test_labels);
    scores_test_ae = ae_recon_error(testIdx);
    [~, ~, ~, ae_test_auc] = computeROC(scores_test_ae, y_test);
    ae_metrics.AUC = ae_test_auc;
    ae_metrics.AUPR = computeAUPRC(scores_test_ae, y_test);   % prevalence-sensitive
    fprintf('  Autoencoder/PCA: Prec=%.3f  Rec=%.3f  F1=%.3f  AUC=%.3f  AUPR=%.3f\n', ...
        ae_metrics.precision, ae_metrics.recall, ae_metrics.F1, ae_metrics.AUC, ae_metrics.AUPR);

    % Second operating point: AE at the Youden-J threshold (reported as a
    % comparison row in the paper's anomaly-detection table).
    ae_labels_youden = ae_recon_error > youdenThreshold;
    ae_metrics_youden = computeClassMetrics(y_test, ae_labels_youden(testIdx));
    ae_metrics_youden.AUC = ae_test_auc;
    fprintf('  AE @Youden-J:    Prec=%.3f  Rec=%.3f  F1=%.3f\n', ...
        ae_metrics_youden.precision, ae_metrics_youden.recall, ae_metrics_youden.F1);
    fprintf('  AE test alerts (F1-opt threshold): %d\n', sum(ae_test_labels));

    % Isolation Forest / Mahalanobis
    if_scores_test = if_scores_all(testIdx);
    [~, ~, ~, if_test_auc] = computeROC(if_scores_test, y_test);
    % Use same Youden approach for IF threshold
    [fpr_if, tpr_if, thr_if, ~] = computeROC(if_scores_all(valIdx), y_val);
    J_if = tpr_if - fpr_if;
    [~, bestIdx_if] = max(J_if);
    if_threshold = thr_if(bestIdx_if);
    if_test_labels = if_scores_all(testIdx) > if_threshold;
    if_metrics = computeClassMetrics(y_test, if_test_labels);
    if_metrics.AUC = if_test_auc;
    if_metrics.AUPR = computeAUPRC(if_scores_test, y_test);   % prevalence-sensitive
    fprintf('  %s: Prec=%.3f  Rec=%.3f  F1=%.3f  AUC=%.3f  AUPR=%.3f\n', ...
        anomResults.if_method, if_metrics.precision, if_metrics.recall, ...
        if_metrics.F1, if_metrics.AUC, if_metrics.AUPR);

    % Baseline
    baseline_test = baseline_labels(testIdx);
    baseline_metrics = computeClassMetrics(y_test, baseline_test);
    fprintf('  Baseline (rho<0.9): Prec=%.3f  Rec=%.3f  F1=%.3f\n', ...
        baseline_metrics.precision, baseline_metrics.recall, baseline_metrics.F1);

    %% ---------------------------------------------------------------
    %  6. Store results
    %  ---------------------------------------------------------------
    anomResults.ae_metrics = ae_metrics;
    anomResults.ae_metrics_youden = ae_metrics_youden;
    anomResults.n_alerts_test = sum(ae_test_labels);
    anomResults.n_alerts_all  = sum(ae_labels);
    anomResults.if_metrics = if_metrics;
    anomResults.if_threshold = if_threshold;
    anomResults.baseline_metrics = baseline_metrics;
    anomResults.ae_labels = ae_labels;
    anomResults.if_labels = if_scores_all > if_threshold;
    anomResults.baseline_labels = baseline_labels;

    % ROC data for plotting
    [anomResults.roc.ae.fpr, anomResults.roc.ae.tpr, ~, anomResults.roc.ae.auc] = ...
        computeROC(ae_recon_error(testIdx), y_test);
    [anomResults.roc.if.fpr, anomResults.roc.if.tpr, ~, anomResults.roc.if.auc] = ...
        computeROC(if_scores_all(testIdx), y_test);

    save(fullfile(resultsDir, 'anomaly_detection.mat'), 'anomResults', '-v7.3');
    fprintf('\n[SAVED] anomaly_detection.mat\n');
    fprintf('=== Anomaly detection complete ===\n\n');
end

%% ===================================================================
function [fpr, tpr, thresholds, auc] = computeROC(scores, labels)
%COMPUTEROC Compute ROC curve and AUC.
    labels = logical(labels);
    [sortedScores, sortIdx] = sort(scores, 'descend');
    sortedLabels = labels(sortIdx);

    nPos = sum(labels);
    nNeg = sum(~labels);

    if nPos == 0 || nNeg == 0
        fpr = [0; 1]; tpr = [0; 1]; thresholds = [max(scores); min(scores)]; auc = 0.5;
        return;
    end

    tp = cumsum(sortedLabels);
    fp = cumsum(~sortedLabels);
    tpr = [0; tp / nPos];
    fpr = [0; fp / nNeg];
    thresholds = [sortedScores(1) + 1; sortedScores];

    auc = trapz(fpr, tpr);
end

%% ===================================================================
function aupr = computeAUPRC(scores, labels)
%COMPUTEAUPRC Area under the precision-recall curve (trapezoidal).
    labels = logical(labels(:));
    nPos = sum(labels);
    if nPos == 0, aupr = NaN; return; end
    [~, sortIdx] = sort(scores(:), 'descend');
    sl = labels(sortIdx);
    tp = cumsum(sl);
    fp = cumsum(~sl);
    recall    = tp / nPos;
    precision = tp ./ max(tp + fp, 1);
    % Prepend the (recall=0, precision=1) point for a proper start.
    recall    = [0; recall];
    precision = [1; precision];
    aupr = trapz(recall, precision);
end

%% ===================================================================
function m = computeClassMetrics(y_true, y_pred)
%COMPUTECLASSMETRICS Compute precision, recall, F1 for binary classification.
    y_true = logical(y_true);
    y_pred = logical(y_pred);
    TP = sum(y_true & y_pred);
    FP = sum(~y_true & y_pred);
    FN = sum(y_true & ~y_pred);
    TN = sum(~y_true & ~y_pred);

    m.precision = TP / max(TP + FP, 1);
    m.recall    = TP / max(TP + FN, 1);
    m.F1 = 2 * m.precision * m.recall / max(m.precision + m.recall, eps);
    m.accuracy  = (TP + TN) / numel(y_true);
    m.TP = TP; m.FP = FP; m.FN = FN; m.TN = TN;
end
