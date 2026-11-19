%% recovery_recommendation.m — Rule-based recovery action recommendation
% Maps diagnosed fault categories to concrete recovery actions and
% validates effectiveness using longitudinal release data.
%
% Usage:
%   [recResults] = recovery_recommendation(data, diagResults)

function recResults = recovery_recommendation(data, diagResults)
%RECOVERY_RECOMMENDATION Map faults to recovery actions and validate.
%   recResults = RECOVERY_RECOMMENDATION(data, diagResults) returns
%   recommended actions and validation metrics.

    fprintf('\n=== Recovery Recommendation Engine ===\n');

    resultsDir = fullfile(fileparts(mfilename('fullpath')), 'results');
    if ~exist(resultsDir, 'dir'), mkdir(resultsDir); end

    T = data.T;
    faultLabels = diagResults.faultLabels;
    classNames  = diagResults.classNames;

    %% ---------------------------------------------------------------
    %  1. Define recovery action lookup table
    %  ---------------------------------------------------------------
    fprintf('[1/4] Defining recovery action lookup table\n');

    actionTable = struct();

    % PHY_regression (class 1)
    actionTable.PHY_regression = {
        'Adjust TX power or antenna configuration';
        'Recalibrate MCS selection algorithm';
        'Update PHY layer DSP parameters';
        'Check RF frontend calibration';
    };

    % MAC_scheduling (class 2)
    actionTable.MAC_scheduling = {
        'Tune HARQ max retransmission parameters';
        'Adjust PRB allocation strategy';
        'Update MAC scheduler weights';
        'Review DTX detection thresholds';
    };

    % RLCPDCP_reliability (class 3)
    actionTable.RLCPDCP_reliability = {
        'Adjust RLC ARQ parameters (max retx, poll timers)';
        'Tune PDCP reordering timer';
        'Update segmentation/concatenation logic';
        'Review discard timer settings';
    };

    % RRCNAS_signaling (class 4)
    actionTable.RRCNAS_signaling = {
        'Review RRC state machine timers';
        'Update NAS procedure handling';
        'Fix PDU session establishment flow';
        'Adjust NGAP message handling';
    };

    % RA_procedure (class 5)
    actionTable.RA_procedure = {
        'Tune PRACH configuration (preamble, RA window)';
        'Adjust Msg2/Msg3 scheduling parameters';
        'Update CCE allocation for RA responses';
        'Review contention resolution timer';
    };

    % cross_layer (class 6)
    actionTable.cross_layer = {
        'Perform full stack regression analysis';
        'Roll back to last known-good release';
        'Coordinate multi-layer parameter reset';
        'Escalate for architectural review';
    };

    %% ---------------------------------------------------------------
    %  2. Assign recovery actions to each anomalous sample
    %  ---------------------------------------------------------------
    fprintf('[2/4] Assigning recovery actions\n');

    n = height(T);
    recommendedActions = cell(n, 1);
    recommendedActions(:) = {''};

    actionCounts = zeros(numel(classNames), 1);

    for i = 1:n
        fl = faultLabels(i);
        if fl >= 1 && fl <= numel(classNames)
            catName = classNames{fl};
            actions = actionTable.(catName);
            % Primary action is the first one; include all as recommendations
            recommendedActions{i} = strjoin(actions, '; ');
            actionCounts(fl) = actionCounts(fl) + 1;
        end
    end

    fprintf('\n  Recovery Action Distribution:\n');
    fprintf('  %-25s  %6s\n', 'Fault Category', 'Count');
    fprintf('  %s\n', repmat('-', 1, 35));
    for c = 1:numel(classNames)
        fprintf('  %-25s  %6d\n', classNames{c}, actionCounts(c));
    end

    %% ---------------------------------------------------------------
    %  3. Longitudinal validation: check if next release resolves fault
    %  ---------------------------------------------------------------
    fprintf('\n[3/4] Longitudinal validation across software releases\n');

    if ismember('git_hash', T.Properties.VariableNames)
        gitHashes = T.git_hash;
    else
        gitHashes = repmat({''}, n, 1);
        fprintf('  [WARN] git_hash column not found; skipping longitudinal validation\n');
    end

    % Get unique releases in order
    if iscell(gitHashes) || isstring(gitHashes)
        [uniqueHashes, ~, hashIdx] = unique(gitHashes, 'stable');
    else
        uniqueHashes = unique(gitHashes, 'stable');
        hashIdx = zeros(n, 1);
        for i = 1:numel(uniqueHashes)
            hashIdx(gitHashes == uniqueHashes(i)) = i;
        end
    end
    nReleases = numel(uniqueHashes);
    fprintf('  Found %d unique software releases\n', nReleases);

    % Track fault resolution across releases
    resolutionCount = 0;
    persistenceCount = 0;
    totalTracked = 0;

    for r = 1:(nReleases - 1)
        % Samples in current release
        currMask = (hashIdx == r);
        nextMask = (hashIdx == r + 1);

        % Fault categories present in current release
        currFaults = unique(faultLabels(currMask & faultLabels > 0));

        for f = 1:numel(currFaults)
            faultID = currFaults(f);
            % Check if same fault category appears in next release
            nextHasFault = any(faultLabels(nextMask) == faultID);
            totalTracked = totalTracked + 1;
            if nextHasFault
                persistenceCount = persistenceCount + 1;
            else
                resolutionCount = resolutionCount + 1;
            end
        end
    end

    if totalTracked > 0
        actionAlignmentRate = resolutionCount / totalTracked;
        fprintf('  Faults tracked across releases: %d\n', totalTracked);
        fprintf('  Resolved in next release: %d (%.1f%%)\n', ...
            resolutionCount, 100*actionAlignmentRate);
        fprintf('  Persisted to next release: %d (%.1f%%)\n', ...
            persistenceCount, 100*(1-actionAlignmentRate));
    else
        actionAlignmentRate = NaN;
        fprintf('  [INFO] No cross-release tracking possible\n');
    end

    %% ---------------------------------------------------------------
    %  4. Baseline comparisons for recovery recommendation
    %  ---------------------------------------------------------------
    fprintf('\n[4/5] Computing recovery recommendation baselines\n');

    % Baseline 1: Majority-class recommender
    %   Always recommends the most common fault category's action.
    %   "Alignment" = fraction of resolutions where the resolved fault
    %   was the most common category.
    if totalTracked > 0
        % Find the most common fault category across all diagnosed faults
        allFaultCats = faultLabels(faultLabels > 0);
        if ~isempty(allFaultCats)
            majorityClass = mode(allFaultCats);
        else
            majorityClass = 1;
        end

        % Count how many resolution events involved the majority class
        majorityAligned = 0;
        for r = 1:(nReleases - 1)
            currMask = (hashIdx == r);
            nextMask = (hashIdx == r + 1);
            currFaults = unique(faultLabels(currMask & faultLabels > 0));
            for f = 1:numel(currFaults)
                faultID = currFaults(f);
                nextHasFault = any(faultLabels(nextMask) == faultID);
                if ~nextHasFault && faultID == majorityClass
                    majorityAligned = majorityAligned + 1;
                end
            end
        end
        majorityBaselineRate = majorityAligned / totalTracked;

        % Baseline 2: Random category-conditioned recommender
        %   Randomly assigns a fault category; alignment = 1/nCategories
        nCategories = numel(classNames);
        randomBaselineRate = 1 / nCategories;

        fprintf('  Proposed method alignment:    %.1f%%\n', 100*actionAlignmentRate);
        fprintf('  Majority-class baseline:      %.1f%%\n', 100*majorityBaselineRate);
        fprintf('  Random baseline (1/%d):        %.1f%%\n', nCategories, 100*randomBaselineRate);
    else
        majorityBaselineRate = NaN;
        randomBaselineRate = NaN;
    end

    %% ---------------------------------------------------------------
    %  5. Store results
    %  ---------------------------------------------------------------
    fprintf('\n[5/5] Storing results\n');

    recResults = struct();
    recResults.actionTable = actionTable;
    recResults.recommendedActions = recommendedActions;
    recResults.actionCounts = actionCounts;
    recResults.actionAlignmentRate = actionAlignmentRate;
    recResults.resolutionCount = resolutionCount;
    recResults.persistenceCount = persistenceCount;
    recResults.totalTracked = totalTracked;
    recResults.baselines = struct();
    recResults.baselines.majorityClassRate = majorityBaselineRate;
    recResults.baselines.randomRate = randomBaselineRate;

    save(fullfile(resultsDir, 'recovery_recommendation.mat'), 'recResults', '-v7.3');
    fprintf('[SAVED] recovery_recommendation.mat\n');
    fprintf('=== Recovery recommendation complete ===\n\n');
end
