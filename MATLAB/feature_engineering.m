%% feature_engineering.m — Derive features for fault taxonomy analysis
% Computes domain-specific derived features from raw KPIs, including
% HARQ retransmission ratios, RA success rates, and connection stability.
%
% Usage:
%   data = feature_engineering(data)
%
% Inputs:
%   data — Struct from load_and_preprocess()
%
% Outputs:
%   data — Same struct with added .T_enriched table and .fault_features

function data = feature_engineering(data)
%FEATURE_ENGINEERING Compute derived features for the fault taxonomy.
%   data = FEATURE_ENGINEERING(data) adds derived columns to the data
%   table and groups them into fault-taxonomy categories.

    fprintf('\n=== Feature Engineering ===\n');
    T = data.T;
    n = height(T);

    %% ---------------------------------------------------------------
    %  1. HARQ retransmission ratios (DL and UL)
    %  ---------------------------------------------------------------
    fprintf('[1/5] Computing HARQ retransmission ratios\n');

    T = addDerivedSafe(T, 'dl_harq_retx_ratio', ...
        {'dlsch_round_1', 'dlsch_round_2', 'dlsch_round_3', 'dlsch_round_0'}, ...
        @(c) safeRatio(c{1} + c{2} + c{3}, c{1} + c{2} + c{3} + c{4}));

    T = addDerivedSafe(T, 'ul_harq_retx_ratio', ...
        {'ulsch_round_1', 'ulsch_round_2', 'ulsch_round_3', 'ulsch_round_0'}, ...
        @(c) safeRatio(c{1} + c{2} + c{3}, c{1} + c{2} + c{3} + c{4}));

    %% ---------------------------------------------------------------
    %  2. Random Access (RA) success rate
    %  ---------------------------------------------------------------
    fprintf('[2/5] Computing RA success rate\n');

    T = addDerivedSafe(T, 'ra_success_rate', ...
        {'successful_cbra', 'msg1_found'}, ...
        @(c) safeRatio(c{1}, c{2}));

    T = addDerivedSafe(T, 'msg3_failure_rate', ...
        {'failed_msg3', 'msg3_scheduled'}, ...
        @(c) safeRatio(c{1}, c{2}));

    T = addDerivedSafe(T, 'msg2_cce_failure_rate', ...
        {'msg2_cce_failure', 'gnb_preparing_msg2'}, ...
        @(c) safeRatio(c{1}, c{2}));

    %% ---------------------------------------------------------------
    %  3. Connection stability score
    %  ---------------------------------------------------------------
    fprintf('[3/5] Computing connection stability score\n');

    % Stability = successful_rrc / (successful_rrc + rrc_ue_remove)
    T = addDerivedSafe(T, 'connection_stability', ...
        {'successful_rrc', 'rrc_ue_remove'}, ...
        @(c) safeRatio(c{1}, c{1} + c{2}));

    % RRC completion rate
    T = addDerivedSafe(T, 'rrc_completion_rate', ...
        {'successful_rrc', 'rrc_setup'}, ...
        @(c) safeRatio(c{1}, c{2}));

    % PDU session setup rate
    T = addDerivedSafe(T, 'pdu_setup_rate', ...
        {'pdu_setup_resp', 'pdu_setup_initiat'}, ...
        @(c) safeRatio(c{1}, c{2}));

    %% ---------------------------------------------------------------
    %  4. Transport-layer derived features
    %  ---------------------------------------------------------------
    fprintf('[4/5] Computing transport-layer features\n');

    % DL/UL error ratios
    T = addDerivedSafe(T, 'dl_error_rate', ...
        {'dlsch_errors', 'mac_tx'}, ...
        @(c) safeRatio(c{1}, c{2}));

    T = addDerivedSafe(T, 'ul_error_rate', ...
        {'ulsch_errors', 'mac_rx'}, ...
        @(c) safeRatio(c{1}, c{2}));

    % DTX ratio (scheduling waste)
    T = addDerivedSafe(T, 'ul_dtx_ratio', ...
        {'ulsch_dtx', 'mac_rx'}, ...
        @(c) safeRatio(c{1}, c{2}));

    % SNR range (variability indicator)
    T = addDerivedSafe(T, 'snr_range', ...
        {'max_snr', 'min_snr'}, ...
        @(c) c{1} - c{2});

    % BLER range
    T = addDerivedSafe(T, 'dl_bler_range', ...
        {'max_dl_bler', 'min_dl_bler'}, ...
        @(c) c{1} - c{2});

    %% ---------------------------------------------------------------
    %  5. Group features into fault taxonomy categories
    %  ---------------------------------------------------------------
    fprintf('[5/5] Defining fault taxonomy feature groups\n');

    ft = struct();

    % PHY regression: radio quality degradation
    ft.PHY_regression = intersectCols(T, {
        'avg_snr', 'avg_rsrp', 'avg_dl_bler', 'avg_ul_bler', ...
        'snr_range', 'dl_bler_range', ...
        'avg_dl_mcs0', 'avg_dl_mcs1', 'avg_ul_mcs0', 'avg_ul_mcs1'
    });

    % MAC scheduling: transport / scheduling issues
    ft.MAC_scheduling = intersectCols(T, {
        'dl_harq_retx_ratio', 'ul_harq_retx_ratio', ...
        'dl_error_rate', 'ul_error_rate', 'ul_dtx_ratio', ...
        'avg_nprb', 'pucch0_dtx', 'ulsch_dtx', ...
        'mac_ul_discard_events'
    });

    % RLC/PDCP reliability
    ft.RLCPDCP_reliability = intersectCols(T, {
        'avg_packet_loss_percent', 'total_lost_packets', ...
        'dlsch_errors', 'ulsch_errors', ...
        'LCID1_tx', 'LCID1_rx', 'LCID2_tx', 'LCID2_rx', ...
        'LCID4_tx', 'LCID4_rx'
    });

    % RRC/NAS signaling
    ft.RRCNAS_signaling = intersectCols(T, {
        'rrc_completion_rate', 'pdu_setup_rate', 'connection_stability', ...
        'rrc_setup', 'successful_rrc', 'rrc_ue_remove', ...
        'pdu_setup_initiat', 'pdu_setup_resp', ...
        'ngap_initial_context_setup_response', 'active_pdu_session'
    });

    % RA procedure
    ft.RA_procedure = intersectCols(T, {
        'ra_success_rate', 'msg3_failure_rate', 'msg2_cce_failure_rate', ...
        'msg1_found', 'msg2_sent', 'msg3_scheduled', 'msg3_received', ...
        'successful_cbra', 'msg3_retransmission'
    });

    data.fault_features = ft;

    % Print summary
    fnames = fieldnames(ft);
    for i = 1:numel(fnames)
        fprintf('       %-25s: %d features\n', fnames{i}, numel(ft.(fnames{i})));
    end

    data.T_enriched = T;
    data.T = T;  % Update main table too

    fprintf('=== Feature engineering complete ===\n\n');
end

%% ===================================================================
%  Helper: Safe ratio (avoid division by zero)
%  ===================================================================
function r = safeRatio(num, den)
    r = zeros(size(num));
    valid = den > 0;
    r(valid) = num(valid) ./ den(valid);
end

%% ===================================================================
%  Helper: Add a derived column safely (skip if source columns missing)
%  ===================================================================
function T = addDerivedSafe(T, newCol, srcCols, func)
    present = all(ismember(srcCols, T.Properties.VariableNames));
    if present
        cellVals = cellfun(@(c) T.(c), srcCols, 'UniformOutput', false);
        T.(newCol) = func(cellVals);
    else
        T.(newCol) = zeros(height(T), 1);
        missing = setdiff(srcCols, T.Properties.VariableNames);
        fprintf('       [WARN] Skipped %s — missing: %s\n', newCol, strjoin(missing, ', '));
    end
end

%% ===================================================================
%  Helper: intersect column names with table
%  ===================================================================
function validCols = intersectCols(T, requestedCols)
    validCols = intersect(requestedCols, T.Properties.VariableNames, 'stable');
end
