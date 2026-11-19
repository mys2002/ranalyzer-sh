%% split_data.m — Stratified train/validation/test split
% Splits the dataset into 70/15/15 partitions with stratification by
% the degradation label to preserve class balance across splits.
%
% Usage:
%   [splits] = split_data(data)
%
% Inputs:
%   data — Struct from feature_engineering() with .T and .degradation
%
% Outputs:
%   splits — Struct with .train, .val, .test index vectors and tables

function splits = split_data(data)
%SPLIT_DATA Stratified 70/15/15 split preserving degradation class balance.
%   splits = SPLIT_DATA(data) returns a struct with train/val/test indices
%   and corresponding table subsets.

    fprintf('\n=== Data Splitting (70/15/15 stratified) ===\n');

    rng(42, 'twister');

    T = data.T;
    labels = data.degradation;
    n = height(T);

    % --- Stratified partition ---
    try
        % Use cvpartition for stratified split
        cv1 = cvpartition(labels, 'HoldOut', 0.30);
        idxTrain = training(cv1);
        idxRemain = test(cv1);

        % Split remaining 30% into val (15%) and test (15%) — 50/50 of remainder
        labelsRemain = labels(idxRemain);
        remainIndices = find(idxRemain);
        cv2 = cvpartition(labelsRemain, 'HoldOut', 0.50);
        valOfRemain = training(cv2);
        testOfRemain = test(cv2);

        idxVal = false(n, 1);
        idxTest = false(n, 1);
        idxVal(remainIndices(valOfRemain)) = true;
        idxTest(remainIndices(testOfRemain)) = true;

        fprintf('[INFO] Used cvpartition for stratified split\n');
    catch
        % Fallback: manual stratified split
        fprintf('[WARN] cvpartition unavailable, using manual stratified split\n');
        [idxTrain, idxVal, idxTest] = manualStratifiedSplit(labels, [0.70 0.15 0.15]);
    end

    % --- Build output struct ---
    splits = struct();
    splits.trainIdx = idxTrain;
    splits.valIdx   = idxVal;
    splits.testIdx  = idxTest;

    splits.train = struct();
    splits.train.T = T(idxTrain, :);
    splits.train.labels = labels(idxTrain);
    splits.train.rho = data.rho(idxTrain);

    splits.val = struct();
    splits.val.T = T(idxVal, :);
    splits.val.labels = labels(idxVal);
    splits.val.rho = data.rho(idxVal);

    splits.test = struct();
    splits.test.T = T(idxTest, :);
    splits.test.labels = labels(idxTest);
    splits.test.rho = data.rho(idxTest);

    % --- Print summary ---
    fprintf('\n  Stratified Random Split:\n');
    fprintf('  %-12s  %6s  %8s  %8s\n', 'Split', 'Total', 'Normal', 'Degraded');
    fprintf('  %-12s  %6s  %8s  %8s\n', '-----', '-----', '------', '--------');
    printSplitInfo('Train', splits.train.labels);
    printSplitInfo('Validation', splits.val.labels);
    printSplitInfo('Test', splits.test.labels);

    %% ---------------------------------------------------------------
    %  Temporal (release-ordered) split
    %  ---------------------------------------------------------------
    %  Train on first ~72% of releases (sorted chronologically),
    %  test on the remaining ~28%. This evaluates generalization to
    %  unseen future software releases — the operationally realistic
    %  scenario for CI/CD/CT deployment.
    fprintf('\n--- Temporal (Release-Ordered) Split ---\n');

    if ismember('git_hash', T.Properties.VariableNames)
        gitHashes = T.git_hash;
        if isnumeric(gitHashes)
            gitHashes = arrayfun(@num2str, gitHashes, 'UniformOutput', false);
        end
        [uniqueHashes, ~, hashIdx] = unique(gitHashes, 'stable');
        nReleases = numel(uniqueHashes);

        % Split at release 50 of 69 (approximately 72% for training)
        splitRelease = round(nReleases * 0.72);
        splitRelease = max(splitRelease, 1);

        % Carve a validation era from the LAST training releases so that
        % the AE threshold is tuned without seeing any test-era release.
        valRelease = max(round(nReleases * 0.60), 1);  % ~60% train / ~12% val
        valRelease = min(valRelease, splitRelease - 1);
        if valRelease < 1, valRelease = splitRelease; end

        tempTrainIdx = (hashIdx <= valRelease);
        tempValIdx   = (hashIdx > valRelease) & (hashIdx <= splitRelease);
        tempTestIdx  = (hashIdx > splitRelease);

        splits.temporal = struct();
        splits.temporal.available = true;
        splits.temporal.trainIdx = tempTrainIdx;
        splits.temporal.valIdx   = tempValIdx;
        splits.temporal.testIdx  = tempTestIdx;
        splits.temporal.splitRelease = splitRelease;
        splits.temporal.valRelease   = valRelease;
        splits.temporal.nTrainReleases = valRelease;
        splits.temporal.nValReleases   = splitRelease - valRelease;
        splits.temporal.nTestReleases  = nReleases - splitRelease;

        splits.temporal.train = struct('T', T(tempTrainIdx, :), ...
            'labels', labels(tempTrainIdx), 'rho', data.rho(tempTrainIdx));
        splits.temporal.val = struct('T', T(tempValIdx, :), ...
            'labels', labels(tempValIdx), 'rho', data.rho(tempValIdx));
        splits.temporal.test = struct('T', T(tempTestIdx, :), ...
            'labels', labels(tempTestIdx), 'rho', data.rho(tempTestIdx));

        fprintf('  Releases -> train: 1..%d | val: %d..%d | test: %d..%d (of %d)\n', ...
            valRelease, valRelease+1, splitRelease, splitRelease+1, nReleases, nReleases);
        fprintf('\n  Temporal (Release-Ordered) Split:\n');
        fprintf('  %-12s  %6s  %8s  %8s\n', 'Split', 'Total', 'Normal', 'Degraded');
        fprintf('  %-12s  %6s  %8s  %8s\n', '-----', '-----', '------', '--------');
        printSplitInfo('Train', splits.temporal.train.labels);
        printSplitInfo('Validation', splits.temporal.val.labels);
        printSplitInfo('Test', splits.temporal.test.labels);
    else
        fprintf('  [WARN] git_hash column not found; temporal split unavailable\n');
        splits.temporal = struct('available', false);
    end

    fprintf('\n=== Data splitting complete ===\n\n');
end

%% ===================================================================
function printSplitInfo(name, labels)
    nTotal = numel(labels);
    nDeg = sum(labels);
    nNorm = nTotal - nDeg;
    fprintf('  %-12s  %6d  %6d (%4.1f%%)  %6d (%4.1f%%)\n', ...
        name, nTotal, nNorm, 100*nNorm/nTotal, nDeg, 100*nDeg/nTotal);
end

%% ===================================================================
function [idxTrain, idxVal, idxTest] = manualStratifiedSplit(labels, ratios)
%MANUALSTRATIFIEDSPLIT Stratified split without cvpartition.
    n = numel(labels);
    idxTrain = false(n,1);
    idxVal   = false(n,1);
    idxTest  = false(n,1);

    classes = unique(labels);
    for c = 1:numel(classes)
        classIdx = find(labels == classes(c));
        classIdx = classIdx(randperm(numel(classIdx)));
        nc = numel(classIdx);

        nTr = round(nc * ratios(1));
        nVa = round(nc * ratios(2));
        % nTe = remainder

        idxTrain(classIdx(1:nTr)) = true;
        idxVal(classIdx(nTr+1 : min(nTr+nVa, nc))) = true;
        idxTest(classIdx(min(nTr+nVa+1, nc+1) : nc)) = true;
    end
end
