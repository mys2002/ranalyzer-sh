%% temporal_analysis.m — Longitudinal fault evolution across releases
% Analyzes fault persistence, introduction, and resolution patterns
% across software releases identified by git_hash.
%
% Usage:
%   [tempResults] = temporal_analysis(data, diagResults)

function tempResults = temporal_analysis(data, diagResults)
%TEMPORAL_ANALYSIS Analyze fault evolution across software releases.
%   tempResults = TEMPORAL_ANALYSIS(data, diagResults) returns MTTR,
%   fault introduction/resolution rates, and per-release summaries.

    fprintf('\n=== Temporal Fault Analysis ===\n');

    resultsDir = fullfile(fileparts(mfilename('fullpath')), 'results');
    if ~exist(resultsDir, 'dir'), mkdir(resultsDir); end

    T = data.T;
    faultLabels = diagResults.faultLabels;
    classNames  = diagResults.classNames;
    nClasses    = numel(classNames);

    %% ---------------------------------------------------------------
    %  1. Group by git_hash (software release)
    %  ---------------------------------------------------------------
    fprintf('[1/4] Grouping by software release (git_hash)\n');

    if ismember('git_hash', T.Properties.VariableNames)
        gitHashes = T.git_hash;
    else
        fprintf('  [WARN] git_hash not found. Generating synthetic release groups.\n');
        n = height(T);
        nGroups = 20;
        groupSize = ceil(n / nGroups);
        gitHashes = cell(n, 1);
        for i = 1:n
            gitHashes{i} = sprintf('release_%03d', ceil(i / groupSize));
        end
    end

    if isnumeric(gitHashes)
        gitHashes = arrayfun(@num2str, gitHashes, 'UniformOutput', false);
    elseif isstring(gitHashes)
        gitHashes = cellstr(gitHashes);
    end

    [uniqueReleases, ~, releaseIdx] = unique(gitHashes, 'stable');
    nReleases = numel(uniqueReleases);
    fprintf('  Found %d unique releases\n', nReleases);

    %% ---------------------------------------------------------------
    %  2. Per-release fault prevalence
    %  ---------------------------------------------------------------
    fprintf('[2/4] Computing per-release fault prevalence\n');

    % Matrix: nReleases x nClasses — count of each fault per release
    faultMatrix = zeros(nReleases, nClasses);
    sampleCount = zeros(nReleases, 1);
    anomalyRate = zeros(nReleases, 1);

    for r = 1:nReleases
        mask = (releaseIdx == r);
        sampleCount(r) = sum(mask);
        relLabels = faultLabels(mask);
        anomalyRate(r) = sum(relLabels > 0) / max(sampleCount(r), 1);

        for c = 1:nClasses
            faultMatrix(r, c) = sum(relLabels == c);
        end
    end

    % Normalized fault rate (per sample)
    faultRateMatrix = faultMatrix ./ max(sampleCount, 1);

    % Print summary
    fprintf('\n  Per-Release Summary (top 10):\n');
    fprintf('  %-15s  %6s  %8s', 'Release', 'N', 'AnoRate');
    for c = 1:nClasses
        fprintf('  %6s', classNames{c}(1:min(6, end)));
    end
    fprintf('\n  %s\n', repmat('-', 1, 60 + 8*nClasses));

    showN = min(nReleases, 10);
    for r = 1:showN
        relName = uniqueReleases{r};
        if numel(relName) > 12
            relName = [relName(1:5) '...' relName(end-3:end)];
        end
        fprintf('  %-15s  %6d  %7.1f%%', relName, sampleCount(r), 100*anomalyRate(r));
        for c = 1:nClasses
            fprintf('  %6d', faultMatrix(r, c));
        end
        fprintf('\n');
    end
    if nReleases > 10
        fprintf('  ... (%d more releases)\n', nReleases - 10);
    end

    %% ---------------------------------------------------------------
    %  3. Fault introduction and resolution tracking
    %  ---------------------------------------------------------------
    fprintf('\n[3/4] Tracking fault introduction and resolution\n');

    % For each fault class, track which releases have it
    faultPresence = faultMatrix > 0;  % nReleases x nClasses logical

    introductions = zeros(nClasses, 1);  % Number of times fault appears
    resolutions   = zeros(nClasses, 1);  % Number of times fault disappears
    totalSpans    = zeros(nClasses, 1);  % Total releases fault is present
    mttr          = zeros(nClasses, 1);  % Mean releases to resolution

    for c = 1:nClasses
        presence = faultPresence(:, c);
        totalSpans(c) = sum(presence);

        % Detect transitions
        for r = 2:nReleases
            if presence(r) && ~presence(r-1)
                introductions(c) = introductions(c) + 1;
            elseif ~presence(r) && presence(r-1)
                resolutions(c) = resolutions(c) + 1;
            end
        end
        if presence(1)
            introductions(c) = introductions(c) + 1;  % Count initial presence
        end

        % MTTR: average duration of fault spans (in releases)
        spans = [];
        inFault = false;
        spanStart = 0;
        for r = 1:nReleases
            if presence(r) && ~inFault
                inFault = true;
                spanStart = r;
            elseif ~presence(r) && inFault
                inFault = false;
                spans = [spans, r - spanStart]; %#ok<AGROW>
            end
        end
        if inFault
            spans = [spans, nReleases - spanStart + 1]; %#ok<AGROW>
        end
        if ~isempty(spans)
            mttr(c) = mean(spans);
        end
    end

    % Print MTTR table
    fprintf('\n  Fault Lifecycle Metrics:\n');
    fprintf('  %-25s  %8s  %8s  %10s  %6s\n', ...
        'Category', 'Intros', 'Resolvd', 'Releases', 'MTTR');
    fprintf('  %s\n', repmat('-', 1, 65));
    for c = 1:nClasses
        fprintf('  %-25s  %8d  %8d  %10d  %6.1f\n', ...
            classNames{c}, introductions(c), resolutions(c), totalSpans(c), mttr(c));
    end

    overallMTTR = mean(mttr(mttr > 0));
    fprintf('\n  Overall Mean MTTR: %.1f releases\n', overallMTTR);

    %% ---------------------------------------------------------------
    %  4. Detect regression patterns
    %  ---------------------------------------------------------------
    fprintf('\n[4/4] Detecting regression patterns\n');

    regressions = struct();
    regressions.reintroduced = 0;  % Faults that were resolved then reappeared

    for c = 1:nClasses
        presence = faultPresence(:, c);
        % Look for pattern: present -> absent -> present (regression)
        for r = 3:nReleases
            if presence(r) && ~presence(r-1) && any(presence(1:r-2))
                regressions.reintroduced = regressions.reintroduced + 1;
            end
        end
    end
    fprintf('  Fault regressions detected: %d\n', regressions.reintroduced);

    %% ---------------------------------------------------------------
    %  5. Store results
    %  ---------------------------------------------------------------
    tempResults = struct();
    tempResults.uniqueReleases = uniqueReleases;
    tempResults.releaseIdx = releaseIdx;
    tempResults.faultMatrix = faultMatrix;
    tempResults.faultRateMatrix = faultRateMatrix;
    tempResults.sampleCount = sampleCount;
    tempResults.anomalyRate = anomalyRate;
    tempResults.faultPresence = faultPresence;
    tempResults.introductions = introductions;
    tempResults.resolutions = resolutions;
    tempResults.totalSpans = totalSpans;
    tempResults.mttr = mttr;
    tempResults.overallMTTR = overallMTTR;
    tempResults.regressions = regressions;

    save(fullfile(resultsDir, 'temporal_analysis.mat'), 'tempResults', '-v7.3');
    fprintf('\n[SAVED] temporal_analysis.mat\n');
    fprintf('=== Temporal analysis complete ===\n\n');
end
