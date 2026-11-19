%% load_and_preprocess.m — Load and preprocess the RANalyzer dataset
% Loads processed-dataset.csv, handles missing values, defines feature
% groups, normalizes features, and generates degradation labels using an
% environmental baseline model.
%
% Usage:
%   data = load_and_preprocess(csvPath)
%
% Inputs:
%   csvPath — Path to processed-dataset.csv
%
% Outputs:
%   data — Struct containing processed tables, feature groups, labels
%
% Reference:
%   Youssef et al., "Closed-Loop Self-Healing for Software-Driven 5G
%   Open RAN," IEEE TNSM, 2026.

function data = load_and_preprocess(csvPath)
%LOAD_AND_PREPROCESS Load, clean, and label the RANalyzer dataset.
%   data = LOAD_AND_PREPROCESS(csvPath) returns a struct with fields:
%     .raw            — Original table as loaded
%     .T              — Cleaned and processed table
%     .T_norm         — Z-score normalized numeric table
%     .feature_groups — Struct of column-name cell arrays per category
%     .degradation    — Logical vector (true = degraded)
%     .rho            — Residual ratio vector
%     .numericCols    — Names of numeric columns used
%     .expected_eff   — Expected throughput efficiency from env model

    fprintf('\n=== Load and Preprocess ===\n');

    %% ---------------------------------------------------------------
    %  1. Load raw data
    %  ---------------------------------------------------------------
    fprintf('[1/6] Loading dataset from: %s\n', csvPath);
    opts = detectImportOptions(csvPath, 'VariableNamingRule', 'preserve');
    T = readtable(csvPath, opts);
    fprintf('       Loaded %d rows x %d columns\n', height(T), width(T));
    data.raw = T;

    %% ---------------------------------------------------------------
    %  2. Clean column names (make valid MATLAB identifiers)
    %  ---------------------------------------------------------------
    T.Properties.VariableNames = matlab.lang.makeValidName(T.Properties.VariableNames);

    %% ---------------------------------------------------------------
    %  3. Convert cell columns to numeric (CSV import issue)
    %  ---------------------------------------------------------------
    %  Some columns with empty cells (e.g., avg_snr, avg_dl_mcs0) are
    %  imported as cell arrays of character vectors instead of doubles.
    %  We force-convert every column that *should* be numeric.
    fprintf('[2/6] Handling missing and invalid values\n');

    % Columns that are genuinely non-numeric identifiers
    textIdentifiers = {'log_id', 'protocol_stack', 'git_hash', 'flow_type'};
    textIdentifiers = matlab.lang.makeValidName(textIdentifiers);

    for i = 1:width(T)
        col = T.Properties.VariableNames{i};
        if ismember(col, textIdentifiers)
            continue;  % Skip known text columns
        end
        if iscell(T.(col)) || iscategorical(T.(col)) || isstring(T.(col))
            % Attempt numeric conversion: empty / non-numeric -> NaN
            if iscategorical(T.(col))
                raw = cellstr(T.(col));
            elseif isstring(T.(col))
                raw = cellstr(T.(col));
            else
                raw = T.(col);
            end
            numVec = str2double(raw);   % '' or non-numeric -> NaN
            T.(col) = numVec;
        end
    end

    %% ---------------------------------------------------------------
    %  3b. Impute NaN / Inf in numeric columns
    %  ---------------------------------------------------------------
    numericVars = varfun(@isnumeric, T, 'OutputFormat', 'uniform');
    numericColNames = T.Properties.VariableNames(numericVars);

    nanCountBefore = 0;
    infCountBefore = 0;
    for i = 1:numel(numericColNames)
        col = numericColNames{i};
        vec = T.(col);
        nanCountBefore = nanCountBefore + sum(isnan(vec));
        infCountBefore = infCountBefore + sum(isinf(vec));

        % Replace Inf with NaN first, then impute
        vec(isinf(vec)) = NaN;

        % Replace NaN with column median
        medVal = median(vec, 'omitnan');
        if isnan(medVal)
            medVal = 0;  % If entire column is NaN, use 0
        end
        vec(isnan(vec)) = medVal;
        T.(col) = vec;
    end
    fprintf('       Replaced %d NaN and %d Inf values\n', nanCountBefore, infCountBefore);

    %% ---------------------------------------------------------------
    %  4. Define feature groups
    %  ---------------------------------------------------------------
    fprintf('[3/6] Defining feature groups\n');

    fg = struct();

    % Environmental / radio features (inputs to the environmental model)
    fg.environmental = intersectCols(T, {
        'avg_snr', 'min_snr', 'max_snr', ...
        'avg_rsrp', 'avg_rsrp_meas', ...
        'avg_dl_bler', 'min_dl_bler', 'max_dl_bler', ...
        'avg_ul_bler', 'min_ul_bler', 'max_ul_bler', ...
        'avg_nprb', 'target_rate_mbps'
    });

    % End-to-end KPIs (prediction targets / health indicators)
    fg.target_kpis = intersectCols(T, {
        'avg_throughput_mbps', 'avg_jitter_ms', 'avg_packet_loss_percent', ...
        'throughput_efficiency_percent', 'total_packets', 'total_lost_packets', ...
        'total_bytes', 'test_duration_seconds'
    });

    % Protocol / signaling events
    fg.protocol_events = intersectCols(T, {
        'msg1_found', 'gnb_preparing_msg2', 'msg2_sent', 'msg2_cce_failure', ...
        'failed_msg2_ra_window', 'msg3_scheduled', 'msg3_retransmission', ...
        'msg3_cce_failure_ULgrant', 'msg3_received', 'failed_msg3', ...
        'successful_msg3_decoding', 'gnb_preparing_msg4', 'successful_cbra', ...
        'rrc_setup', 'rrc_security_setup', 'ue_capability_exchange', ...
        'pdu_setup_initiat', 'pdu_setup_resp', 'successful_rrc', ...
        'ho_log', 'mac_ul_discard_events', 'rrc_ue_remove', ...
        'mac_ue_remove', 'rlc_ue_remove', ...
        'ngap_initial_context_setup_response', 'active_pdu_session'
    });

    % Transport / MAC layer features
    fg.transport = intersectCols(T, {
        'dlsch_errors', 'ulsch_errors', 'pucch0_dtx', 'ulsch_dtx', ...
        'mac_tx', 'mac_rx', ...
        'LCID1_tx', 'LCID1_rx', 'LCID2_tx', 'LCID2_rx', ...
        'LCID4_tx', 'LCID4_rx', ...
        'dlsch_round_0', 'dlsch_round_1', 'dlsch_round_2', 'dlsch_round_3', ...
        'ulsch_round_0', 'ulsch_round_1', 'ulsch_round_2', 'ulsch_round_3'
    });

    % MCS features
    fg.mcs = intersectCols(T, {
        'avg_dl_mcs0', 'avg_dl_mcs1', 'avg_ul_mcs0', 'avg_ul_mcs1', ...
        'min_dl_mcs0', 'min_dl_mcs1', 'max_dl_mcs0', 'max_dl_mcs1', ...
        'min_ul_mcs0', 'min_ul_mcs1', 'max_ul_mcs0', 'max_ul_mcs1'
    });

    data.feature_groups = fg;

    % Print summary of feature groups
    fnames = fieldnames(fg);
    for i = 1:numel(fnames)
        fprintf('       %-20s: %d features\n', fnames{i}, numel(fg.(fnames{i})));
    end

    %% ---------------------------------------------------------------
    %  5. Z-score normalize numeric features
    %  ---------------------------------------------------------------
    fprintf('[4/6] Z-score normalizing numeric features\n');

    % Identify all numeric columns excluding identifiers
    identifierCols = intersectCols(T, {'log_id', 'protocol_stack', 'git_hash', 'flow_type'});
    numericForNorm = setdiff(numericColNames, identifierCols);

    T_norm = T;
    normParams = struct();
    for i = 1:numel(numericForNorm)
        col = numericForNorm{i};
        mu = mean(T.(col), 'omitnan');
        sigma = std(T.(col), 0, 'omitnan');
        if sigma < eps
            sigma = 1;  % Avoid division by zero for constant columns
        end
        T_norm.(col) = (T.(col) - mu) / sigma;
        normParams.(matlab.lang.makeValidName(col)) = struct('mu', mu, 'sigma', sigma);
    end
    fprintf('       Normalized %d numeric features\n', numel(numericForNorm));

    %% ---------------------------------------------------------------
    %  6. Generate degradation labels via environmental baseline
    %  ---------------------------------------------------------------
    fprintf('[5/6] Building environmental baseline for degradation labeling\n');

    % Environmental model inputs
    envInputCols = intersectCols(T, {'avg_snr', 'avg_rsrp', 'target_rate_mbps', ...
                                      'avg_dl_bler', 'avg_ul_bler', 'avg_nprb'});
    targetCol = 'throughput_efficiency_percent';

    if ismember(targetCol, T.Properties.VariableNames) && numel(envInputCols) >= 3
        X_env = table2array(T(:, envInputCols));
        y_eff = T.(targetCol);

        % Train a quick Random Forest to get expected throughput efficiency
        try
            rng(42, 'twister');
            mdl_baseline = TreeBagger(100, X_env, y_eff, ...
                'Method', 'regression', ...
                'MinLeafSize', 5, ...
                'OOBPrediction', 'on', ...
                'Options', statset('UseParallel', false));
            y_expected = predict(mdl_baseline, X_env);
        catch
            % Fallback: use a simple linear regression
            fprintf('       [WARN] TreeBagger unavailable, using linear regression fallback\n');
            mdl_baseline = fitlm(X_env, y_eff);
            y_expected = predict(mdl_baseline, X_env);
        end

        % Compute residual ratio rho
        y_expected(y_expected < 1) = 1;  % Avoid division by near-zero
        rho = y_eff ./ y_expected;

        % Degradation label: rho < 0.9 AND expected efficiency >= 60%
        degradation = (rho < 0.9) & (y_expected >= 60);

        fprintf('       Degraded samples: %d / %d (%.1f%%)\n', ...
            sum(degradation), numel(degradation), 100*mean(degradation));
    else
        warning('Cannot build environmental baseline — missing columns. Using simple threshold.');
        if ismember(targetCol, T.Properties.VariableNames)
            y_eff = T.(targetCol);
            rho = y_eff / 100;
            degradation = rho < 0.5;
            y_expected = ones(height(T), 1) * 100;
        else
            rho = ones(height(T), 1);
            degradation = false(height(T), 1);
            y_expected = ones(height(T), 1) * 100;
        end
    end

    %% ---------------------------------------------------------------
    %  7. Assemble output struct
    %  ---------------------------------------------------------------
    fprintf('[6/6] Assembling output struct\n');

    data.T = T;
    data.T_norm = T_norm;
    data.numericCols = numericForNorm;
    data.normParams = normParams;
    data.degradation = degradation;
    data.rho = rho;
    data.expected_eff = y_expected;
    data.identifierCols = identifierCols;

    fprintf('=== Preprocessing complete ===\n\n');
end

%% ===================================================================
%  Helper: intersect requested column names with actual table columns
%  ===================================================================
function validCols = intersectCols(T, requestedCols)
%INTERSECTCOLS Return only the column names that exist in table T.
    requestedClean = matlab.lang.makeValidName(requestedCols);
    validCols = intersect(requestedClean, T.Properties.VariableNames, 'stable');
end
