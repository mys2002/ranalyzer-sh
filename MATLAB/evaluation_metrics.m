%% evaluation_metrics.m — Comprehensive evaluation metrics computation
% Computes all metrics for paper reporting: precision, recall, F1,
% AUC-ROC, AUC-PR, confusion matrix, per-class accuracy, and
% end-to-end pipeline accuracy.
%
% Usage:
%   [evalResults] = evaluation_metrics(data, splits, anomResults, diagResults)

function evalResults = evaluation_metrics(data, splits, anomResults, diagResults)
%EVALUATION_METRICS Compute comprehensive evaluation metrics.
%   evalResults = EVALUATION_METRICS(...) returns a struct with all
%   metrics needed for paper tables and figures.

    fprintf('\n=== Comprehensive Evaluation Metrics ===\n');

    resultsDir = fullfile(fileparts(mfilename('fullpath')), 'results');
    if ~exist(resultsDir, 'dir'), mkdir(resultsDir); end

    y_true = data.degradation;
    y_test = data.degradation(splits.testIdx);

    evalResults = struct();

    %% ---------------------------------------------------------------
    %  1. Anomaly detection metrics
    %  ---------------------------------------------------------------
    fprintf('\n--- Anomaly Detection Metrics (Test Set) ---\n');

    methods = {'ae', 'if', 'baseline'};
    methodNames = {sprintf('Autoencoder/%s', anomResults.ae_method), ...
                   anomResults.if_method, ...
                   'RANalyzer baseline'};

    anomEval = struct();
    for m = 1:numel(methods)
        mName = methods{m};
        if isfield(anomResults, [mName '_metrics'])
            met = anomResults.([mName '_metrics']);
        else
            met = struct('precision', NaN, 'recall', NaN, 'F1', NaN, ...
                'accuracy', NaN, 'AUC', NaN);
        end
        anomEval.(mName) = met;
    end

    fprintf('  %-30s  %8s  %8s  %8s  %8s  %8s\n', ...
        'Method', 'Prec', 'Recall', 'F1', 'Acc', 'AUC');
    fprintf('  %s\n', repmat('-', 1, 78));
    for m = 1:numel(methods)
        met = anomEval.(methods{m});
        auc_val = NaN;
        if isfield(met, 'AUC'), auc_val = met.AUC; end
        fprintf('  %-30s  %8.4f  %8.4f  %8.4f  %8.4f  %8.4f\n', ...
            methodNames{m}, met.precision, met.recall, met.F1, met.accuracy, auc_val);
    end

    evalResults.anomaly = anomEval;

    %% ---------------------------------------------------------------
    %  2. Fault diagnosis metrics
    %  ---------------------------------------------------------------
    fprintf('\n--- Fault Diagnosis Metrics ---\n');

    diagEval = struct();
    diagEval.classifierType = diagResults.classifierType;
    diagEval.overallAccuracy = diagResults.overallAccuracy;
    diagEval.confusionMatrix = diagResults.confusionMatrix;
    diagEval.perClass = diagResults.perClassMetrics;

    % Compute macro and weighted averages
    classNames = diagResults.classNames;
    nClasses = numel(classNames);
    precs = zeros(nClasses, 1);
    recs  = zeros(nClasses, 1);
    f1s   = zeros(nClasses, 1);
    supports = zeros(nClasses, 1);

    for c = 1:nClasses
        if isfield(diagEval.perClass, classNames{c})
            m = diagEval.perClass.(classNames{c});
            precs(c) = m.precision;
            recs(c)  = m.recall;
            f1s(c)   = m.F1;
            supports(c) = m.support;
        end
    end

    % Macro average (unweighted)
    validClasses = supports > 0;
    diagEval.macroPrec   = mean(precs(validClasses));
    diagEval.macroRecall = mean(recs(validClasses));
    diagEval.macroF1     = mean(f1s(validClasses));

    % Weighted average
    totalSupport = sum(supports);
    if totalSupport > 0
        diagEval.weightedPrec   = sum(precs .* supports) / totalSupport;
        diagEval.weightedRecall = sum(recs .* supports) / totalSupport;
        diagEval.weightedF1     = sum(f1s .* supports) / totalSupport;
    else
        diagEval.weightedPrec = 0; diagEval.weightedRecall = 0; diagEval.weightedF1 = 0;
    end

    fprintf('  Classifier: %s\n', diagEval.classifierType);
    fprintf('  Overall accuracy: %.4f\n', diagEval.overallAccuracy);
    fprintf('  Macro    Prec=%.4f  Recall=%.4f  F1=%.4f\n', ...
        diagEval.macroPrec, diagEval.macroRecall, diagEval.macroF1);
    fprintf('  Weighted Prec=%.4f  Recall=%.4f  F1=%.4f\n', ...
        diagEval.weightedPrec, diagEval.weightedRecall, diagEval.weightedF1);

    evalResults.diagnosis = diagEval;

    %% ---------------------------------------------------------------
    %  2b. Bootstrap 95% confidence intervals + by-source diagnosis
    %  ---------------------------------------------------------------
    fprintf('\n--- Bootstrap 95%% Confidence Intervals ---\n');
    ci = struct('auc', [NaN NaN NaN], 'macroF1', [NaN NaN NaN]);
    try
        sTest = anomResults.ae_scores(splits.testIdx);
        yTest = double(data.degradation(splits.testIdx));
        [aucEst, aucLo, aucHi] = bootstrap_ci(@aucScore, sTest, yTest, 2000);
        ci.auc = [aucEst, aucLo, aucHi];
        fprintf('  Detection AUC-ROC  : %.3f  [%.3f, %.3f]\n', aucEst, aucLo, aucHi);
    catch ME
        fprintf('  [WARN] AUC CI failed: %s\n', ME.message);
    end
    try
        if isfield(diagResults, 'test') && ~isempty(diagResults.test.y_true)
            yt = diagResults.test.y_true; yp = diagResults.test.y_pred;
            nCl = numel(diagResults.classNames);
            [f1Est, f1Lo, f1Hi] = bootstrap_ci( ...
                @(a, b) macroF1Local(a, b, 1:nCl), yt, yp, 2000);
            ci.macroF1 = [f1Est, f1Lo, f1Hi];
            fprintf('  Diagnosis macro-F1 : %.3f  [%.3f, %.3f]\n', f1Est, f1Lo, f1Hi);
        end
    catch ME
        fprintf('  [WARN] macro-F1 CI failed: %s\n', ME.message);
    end
    evalResults.ci = ci;

    % Diagnosis accuracy split by label provenance (M1: expert vs heuristic)
    try
        if isfield(diagResults, 'test') && isfield(diagResults.test, 'source')
            src = diagResults.test.source;
            for s = {'expert', 'heuristic'}
                msk = strcmp(src, s{1});
                if any(msk)
                    accS = mean(diagResults.test.y_pred(msk) == diagResults.test.y_true(msk));
                    fprintf('  Diagnosis accuracy [%-9s n=%3d] : %.3f\n', ...
                        s{1}, sum(msk), accS);
                    evalResults.diagnosis.bySource.(s{1}) = ...
                        struct('n', sum(msk), 'accuracy', accS);
                end
            end
        end
    catch
    end

    %% ---------------------------------------------------------------
    %  3. End-to-end pipeline accuracy
    %  ---------------------------------------------------------------
    fprintf('\n--- End-to-End Pipeline Metrics ---\n');

    % Pipeline accuracy: correctly detected AND correctly diagnosed
    faultLabels = diagResults.faultLabels;
    aeLabels = anomResults.ae_labels;

    testMask = splits.testIdx;

    % True degraded samples
    trueAnomTest = y_test;
    predAnomTest = aeLabels(testMask);

    % Correct detection
    correctDetection = (trueAnomTest == predAnomTest);
    detectionAcc = mean(correctDetection);

    % For correctly detected anomalies, check diagnosis
    correctlyDetectedAnom = trueAnomTest & predAnomTest;
    if sum(correctlyDetectedAnom) > 0
        % Pipeline accuracy = correct detection * correct diagnosis
        % (We consider correct if the fault label is non-zero for anomalous)
        diagLabelsTest = faultLabels(testMask);
        validDiag = diagLabelsTest(correctlyDetectedAnom) > 0;
        diagAccGivenDetection = mean(validDiag);
    else
        diagAccGivenDetection = 0;
    end

    pipelineAcc = detectionAcc * diagAccGivenDetection;

    fprintf('  Detection accuracy:     %.4f\n', detectionAcc);
    fprintf('  Diagnosis|Detection:    %.4f\n', diagAccGivenDetection);
    fprintf('  End-to-end pipeline:    %.4f\n', pipelineAcc);

    evalResults.pipeline = struct();
    evalResults.pipeline.detectionAccuracy = detectionAcc;
    evalResults.pipeline.diagnosisAccuracy = diagAccGivenDetection;
    evalResults.pipeline.endToEndAccuracy = pipelineAcc;

    %% ---------------------------------------------------------------
    %  4. Ablation bookkeeping
    %  ---------------------------------------------------------------
    %  The earlier "with/without normalization" comparison was CIRCULAR:
    %  the "without" arm used the RANalyzer baseline, whose labels are the
    %  evaluation target, so it trivially scored 1.0. It has been removed.
    %  The meaningful, leakage-free ablations are computed by dedicated
    %  modules: exogenous_ablation_eval.m (exogenous-only env inputs,
    %  end-to-end) and synthetic_fault_injection.m (non-circular diagnosis
    %  validation against known ground truth).
    fprintf('\n--- Ablation Bookkeeping ---\n');
    ablation = struct();
    ablation.primaryMethod  = anomResults.ae_method;
    ablation.classifierType = diagResults.classifierType;
    ablation.diagAccuracy   = diagResults.overallAccuracy;
    ablation.note = ['Circular with/without-normalization comparison removed; ', ...
        'see exogenous_ablation_eval and synthetic_fault_injection.'];
    evalResults.ablation = ablation;
    fprintf('  [INFO] Circular normalization ablation removed (see dedicated modules).\n');

    %% ---------------------------------------------------------------
    %  5. Save comprehensive results
    %  ---------------------------------------------------------------
    save(fullfile(resultsDir, 'evaluation_metrics.mat'), 'evalResults', '-v7.3');
    fprintf('\n[SAVED] evaluation_metrics.mat\n');

    % Print LaTeX-ready summary table
    fprintf('\n  === Summary Table (LaTeX-ready) ===\n');
    fprintf('  \\begin{tabular}{lcccc}\n');
    fprintf('  \\hline\n');
    fprintf('  Method & Precision & Recall & F1 & AUC \\\\\n');
    fprintf('  \\hline\n');
    for m = 1:numel(methods)
        met = anomEval.(methods{m});
        auc_val = NaN;
        if isfield(met, 'AUC'), auc_val = met.AUC; end
        fprintf('  %s & %.3f & %.3f & %.3f & %.3f \\\\\n', ...
            strrep(methodNames{m}, '_', '\_'), met.precision, met.recall, met.F1, auc_val);
    end
    fprintf('  \\hline\n');
    fprintf('  \\end{tabular}\n\n');

    fprintf('=== Evaluation metrics complete ===\n\n');
end

%% ===================================================================
function a = aucScore(scores, labels)
%AUCSCORE Area under the ROC curve via the Mann-Whitney rank statistic.
    labels = labels(:) > 0;
    scores = scores(:);
    np = sum(labels); nn = sum(~labels);
    if np == 0 || nn == 0, a = NaN; return; end
    [~, order] = sort(scores, 'ascend');
    ranks = zeros(numel(scores), 1);
    ranks(order) = 1:numel(scores);     % average-tie effect is negligible here
    a = (sum(ranks(labels)) - np * (np + 1) / 2) / (np * nn);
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
