%% visualization.m — Generate all paper figures
% Creates publication-quality figures for all results. Saves each
% figure as both .fig (editable) and .png (300 DPI) in the figures/
% directory.
%
% Usage:
%   visualization(data, residuals, envModels, envMetrics, ...
%                 anomResults, diagResults, recResults, tempResults, evalResults)

function visualization(data, residuals, envModels, envMetrics, ...
    anomResults, diagResults, recResults, tempResults, evalResults)
%VISUALIZATION Generate all paper figures.

    fprintf('\n=== Generating Figures ===\n');

    figDir = fullfile(fileparts(mfilename('fullpath')), 'figures');
    if ~exist(figDir, 'dir'), mkdir(figDir); end

    T = data.T;
    classNames = diagResults.classNames;
    nClasses = numel(classNames);

    %% ---------------------------------------------------------------
    %  Fig 1: Framework Architecture Diagram (removed from paper — described in text)
    %  ---------------------------------------------------------------
    fprintf('[Fig 1] Framework architecture skipped (described in Section III text)\n');
    % Pipeline flow for reference (not saved as figure):
    %   RANalyzer Dataset -> Environmental Model -> Residual Computation
    %   -> Anomaly Detection -> Fault Diagnosis -> Recovery Recommendation
    %   (Feedback loop: recovery actions validated across software releases)
    colors = [0.2 0.6 0.9; 0.3 0.7 0.5; 0.9 0.6 0.2; ...
              0.8 0.3 0.3; 0.6 0.3 0.8; 0.4 0.8 0.6];

    %% ---------------------------------------------------------------
    %  Fig 2: Feature Correlation Heatmap (not included in paper — described in text)
    %  ---------------------------------------------------------------
    fprintf('[Fig 2] Feature correlation heatmap (supplementary only — skipped for paper)\n');
    fig2 = figure('Position', [100 100 900 800], 'Color', 'w', 'Visible', 'off');

    % Select key features for readability
    keyCols = intersectCols(T, {
        'avg_throughput_mbps', 'avg_jitter_ms', 'avg_packet_loss_percent', ...
        'throughput_efficiency_percent', 'avg_snr', 'avg_rsrp', ...
        'avg_dl_bler', 'avg_ul_bler', 'avg_nprb', ...
        'dl_harq_retx_ratio', 'ul_harq_retx_ratio', ...
        'ra_success_rate', 'connection_stability', ...
        'dlsch_errors', 'ulsch_errors'
    });

    if numel(keyCols) >= 3
        corrData = table2array(T(:, keyCols));
        C = corrcoef(corrData, 'Rows', 'pairwise');
        imagesc(C);
        colormap(redblue(256));
        colorbar;
        caxis([-1 1]);
        set(gca, 'XTick', 1:numel(keyCols), 'XTickLabel', shortenNames(keyCols), ...
            'YTick', 1:numel(keyCols), 'YTickLabel', shortenNames(keyCols));
        xtickangle(45);
        title('Feature Correlation Matrix', 'FontSize', 14);
        set(gca, 'FontSize', 8);
    else
        text(0.5, 0.5, 'Insufficient features for correlation', ...
            'HorizontalAlignment', 'center', 'FontSize', 14);
    end

    saveFigure(fig2, figDir, 'fig02_correlation_heatmap');

    %% ---------------------------------------------------------------
    %  Fig 3: Multi-KPI Anomaly Signatures — Heatmap
    %  Rows = KPI feature groups, Columns = Fault categories
    %  Each cell = mean absolute z-score for that group across alerts
    %  in that category, normalised row-wise to [0,1].
    %  ---------------------------------------------------------------
    fprintf('[Fig 3] Multi-KPI anomaly signatures (heatmap)\n');
    fig3 = figure('Position', [100 100 780 380], 'Color', 'w', 'Visible', 'off');

    catScores = diagResults.catScores;   % N x nClasses matrix
    faultLabels = diagResults.faultLabels;

    % Build heatmap matrix: rows = KPI groups, cols = fault categories
    heatData = zeros(nClasses, nClasses);  % (group x fault_category)
    nPerCat  = zeros(1, nClasses);
    for c = 1:nClasses
        mask = faultLabels == c;
        nPerCat(c) = sum(mask);
        if sum(mask) > 0
            heatData(:, c) = mean(catScores(mask, :), 1)';
        end
    end

    % Row-wise normalise to [0,1] so each KPI group is comparable
    for g = 1:nClasses
        rowMax = max(heatData(g, :)) + eps;
        heatData(g, :) = heatData(g, :) / rowMax;
    end

    % Short labels
    catShort = {'PHY Reg.','MAC Sched.','RLC/PDCP','RRC/NAS','RA Proc.','Cross-Layer'};
    groupShort = {'PHY','MAC','RLC/PDCP','RRC/NAS','RA','Cross'};

    imagesc(heatData);
    colormap(flipud(gray));   % dark = high anomaly
    clim([0 1]);
    cb = colorbar;
    cb.Label.String = 'Normalised mean |z-score| per group';
    cb.FontSize = 9;

    set(gca, ...
        'XTick', 1:nClasses, 'XTickLabel', catShort, 'XTickLabelRotation', 30, ...
        'YTick', 1:nClasses, 'YTickLabel', groupShort, ...
        'FontSize', 10, 'TickLength', [0 0]);

    xlabel('Fault Category', 'FontSize', 11);
    ylabel('KPI Feature Group', 'FontSize', 11);
    title('Multi-KPI Anomaly Signatures per Fault Category', 'FontSize', 12, 'FontWeight', 'bold');

    % Annotate cells with numeric values
    for r = 1:nClasses
        for c = 1:nClasses
            val = heatData(r, c);
            txtColor = 'w';
            if val < 0.5, txtColor = 'k'; end
            text(c, r, sprintf('%.2f', val), ...
                'HorizontalAlignment', 'center', 'VerticalAlignment', 'middle', ...
                'FontSize', 8, 'Color', txtColor, 'FontWeight', 'bold');
        end
    end

    % Add sample-count annotation below x-axis
    for c = 1:nClasses
        text(c, nClasses + 0.65, sprintf('n=%d', nPerCat(c)), ...
            'HorizontalAlignment', 'center', 'FontSize', 7.5, ...
            'Color', [0.3 0.3 0.3]);
    end

    saveFigure(fig3, figDir, 'fig03_anomaly_signatures');

    %% ---------------------------------------------------------------
    %  Fig 4 → Table: Environmental Model R²/RMSE/MAE Summary
    %  Scatter plots kept as supplementary; paper uses the table.
    %  ---------------------------------------------------------------
    fprintf('[Fig 4 → Table] Environmental model performance table\n');

    outputCols  = envModels.outputCols;
    predictions = envModels.predictions;
    resultsDir  = fullfile(fileparts(mfilename('fullpath')), 'results');

    nOut = numel(outputCols);

    % Collect metrics row by row
    colLabels  = cell(nOut, 1);
    rf_R2      = zeros(nOut, 1);
    rf_RMSE    = zeros(nOut, 1);
    rf_MAE     = zeros(nOut, 1);
    bst_R2     = zeros(nOut, 1);
    bst_RMSE   = zeros(nOut, 1);
    bst_MAE    = zeros(nOut, 1);

    for i = 1:nOut
        col      = outputCols{i};
        colClean = matlab.lang.makeValidName(col);
        colLabels{i} = strrep(col, '_', ' ');

        if isfield(envMetrics, colClean)
            m = envMetrics.(colClean);
            rf_R2(i)   = m.R2;
            rf_RMSE(i) = m.RMSE;
            rf_MAE(i)  = m.MAE;
            if isfield(m, 'boosted')
                bst_R2(i)   = m.boosted.R2;
                bst_RMSE(i) = m.boosted.RMSE;
                bst_MAE(i)  = m.boosted.MAE;
            else
                bst_R2(i) = NaN; bst_RMSE(i) = NaN; bst_MAE(i) = NaN;
            end
        end
    end

    % --- Print to console ---
    fprintf('\n  Environmental Model Performance (Test Set):\n');
    fprintf('  %-35s  %6s  %8s  %7s  %6s  %8s  %7s\n', ...
        'KPI Target', 'RF R²', 'RF RMSE', 'RF MAE', 'Bst R²', 'Bst RMSE', 'Bst MAE');
    fprintf('  %s\n', repmat('-', 1, 90));
    for i = 1:nOut
        fprintf('  %-35s  %6.3f  %8.4f  %7.4f  %6.3f  %8.4f  %7.4f\n', ...
            colLabels{i}, rf_R2(i), rf_RMSE(i), rf_MAE(i), ...
            bst_R2(i), bst_RMSE(i), bst_MAE(i));
    end
    fprintf('  %s\n', repmat('-', 1, 90));
    fprintf('  %-35s  %6.3f  %8.4f  %7.4f  %6.3f  %8.4f  %7.4f\n', ...
        'Mean', mean(rf_R2), mean(rf_RMSE), mean(rf_MAE), ...
        mean(bst_R2(~isnan(bst_R2))), mean(bst_RMSE(~isnan(bst_RMSE))), ...
        mean(bst_MAE(~isnan(bst_MAE))));

    % --- Save as CSV ---
    csvFile = fullfile(resultsDir, 'table_env_model_performance.csv');
    fid = fopen(csvFile, 'w');
    fprintf(fid, 'KPI_Target,RF_R2,RF_RMSE,RF_MAE,Boosted_R2,Boosted_RMSE,Boosted_MAE\n');
    for i = 1:nOut
        fprintf(fid, '%s,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f\n', ...
            colLabels{i}, rf_R2(i), rf_RMSE(i), rf_MAE(i), ...
            bst_R2(i), bst_RMSE(i), bst_MAE(i));
    end
    fclose(fid);
    fprintf('[SAVED] table_env_model_performance.csv\n');

    % --- Save as LaTeX snippet ---
    texFile = fullfile(resultsDir, 'table_env_model_performance.tex');
    fid = fopen(texFile, 'w');
    fprintf(fid, '\\begin{table}[t]\n');
    fprintf(fid, '\\centering\n');
    fprintf(fid, '\\caption{Environmental Baseline Model Performance (Test Set).}\n');
    fprintf(fid, '\\label{tab:env_model}\n');
    fprintf(fid, '\\begin{tabular}{lcccccc}\n');
    fprintf(fid, '\\toprule\n');
    fprintf(fid, ' & \\multicolumn{3}{c}{Random Forest} & \\multicolumn{3}{c}{Gradient Boosting} \\\\\n');
    fprintf(fid, '\\cmidrule(lr){2-4} \\cmidrule(lr){5-7}\n');
    fprintf(fid, 'KPI Target & $R^2$ & RMSE & MAE & $R^2$ & RMSE & MAE \\\\\n');
    fprintf(fid, '\\midrule\n');
    for i = 1:nOut
        label = strrep(colLabels{i}, '%', '\\%');
        fprintf(fid, '%s & %.3f & %.4f & %.4f & %.3f & %.4f & %.4f \\\\\n', ...
            label, rf_R2(i), rf_RMSE(i), rf_MAE(i), ...
            bst_R2(i), bst_RMSE(i), bst_MAE(i));
    end
    fprintf(fid, '\\midrule\n');
    fprintf(fid, 'Mean & %.3f & %.4f & %.4f & %.3f & %.4f & %.4f \\\\\n', ...
        mean(rf_R2), mean(rf_RMSE), mean(rf_MAE), ...
        mean(bst_R2(~isnan(bst_R2))), mean(bst_RMSE(~isnan(bst_RMSE))), ...
        mean(bst_MAE(~isnan(bst_MAE))));
    fprintf(fid, '\\bottomrule\n');
    fprintf(fid, '\\end{tabular}\n');
    fprintf(fid, '\\end{table}\n');
    fclose(fid);
    fprintf('[SAVED] table_env_model_performance.tex\n');

    % --- Supplementary scatter plot (not in paper) ---
    fig4 = figure('Position', [100 100 1200 400], 'Color', 'w', 'Visible', 'off');
    for i = 1:min(nOut, 4)
        subplot(1, min(nOut, 4), i);
        col      = outputCols{i};
        colClean = matlab.lang.makeValidName(col);
        if ismember(col, T.Properties.VariableNames) && isfield(predictions, colClean)
            observed  = T.(col);
            predicted = predictions.(colClean);
            scatter(observed, predicted, 8, [0.2 0.5 0.8], 'filled', 'MarkerFaceAlpha', 0.3);
            hold on;
            limVals = [min([observed; predicted]), max([observed; predicted])];
            plot(limVals, limVals, 'r--', 'LineWidth', 1.5);
            hold off;
            xlabel('Observed', 'FontSize', 9);
            ylabel('Predicted', 'FontSize', 9);
            title(strrep(col, '_', ' '), 'FontSize', 10);
            m = envMetrics.(colClean);
            text(0.05, 0.92, sprintf('R^2 = %.3f', m.R2), ...
                'Units', 'normalized', 'FontSize', 9, 'FontWeight', 'bold');
        end
        set(gca, 'FontSize', 8);
    end
    sgtitle('Environmental Model: Predicted vs. Observed (Supplementary)', 'FontSize', 13);
    saveFigure(fig4, figDir, 'fig04_env_model_scatter_supplementary');

    %% ---------------------------------------------------------------
    %  Fig 5: Anomaly Detection Analysis (3-panel: histogram + ROC + PR)
    %  (Combined from former fig05 and fig06)
    %  ---------------------------------------------------------------
    fprintf('[Fig 5] Anomaly detection analysis (histogram + ROC + PR — combined)\n');
    fig5 = figure('Position', [100 100 1400 440], 'Color', 'w', 'Visible', 'off');

    scores    = anomResults.ae_scores;
    labels    = data.degradation;
    threshold = anomResults.threshold;

    % --- Panel (a): Reconstruction Error Histogram ---
    subplot(1, 3, 1);
    nBins = 80;
    edges = linspace(min(scores), prctile(scores, 99), nBins+1);
    histogram(scores(~labels), edges, 'FaceColor', [0.3 0.7 0.4], ...
        'FaceAlpha', 0.6, 'EdgeColor', 'none', 'DisplayName', 'Normal');
    hold on;
    histogram(scores(labels), edges, 'FaceColor', [0.8 0.3 0.3], ...
        'FaceAlpha', 0.6, 'EdgeColor', 'none', 'DisplayName', 'Degraded');
    xline(threshold, 'k--', 'LineWidth', 2, 'DisplayName', ...
        sprintf('Threshold (%.2f)', threshold));
    hold off;
    xlabel('Reconstruction Error', 'FontSize', 11);
    ylabel('Count', 'FontSize', 11);
    title('(a) Anomaly Score Distribution', 'FontSize', 12, 'FontWeight', 'bold');
    legend('Location', 'northeast', 'FontSize', 9);
    grid on; set(gca, 'FontSize', 10);

    % --- Panel (b): ROC Curve ---
    subplot(1, 3, 2);
    if isfield(anomResults, 'roc') && isfield(anomResults.roc, 'ae')
        plot(anomResults.roc.ae.fpr, anomResults.roc.ae.tpr, 'b-', 'LineWidth', 2, ...
            'DisplayName', sprintf('Autoencoder (AUC=%.3f)', anomResults.roc.ae.auc));
        hold on;
        if isfield(anomResults.roc, 'if')
            plot(anomResults.roc.if.fpr, anomResults.roc.if.tpr, 'r-', 'LineWidth', 2, ...
                'DisplayName', sprintf('%s (AUC=%.3f)', ...
                strrep(anomResults.if_method,'_',' '), anomResults.roc.if.auc));
        end
        plot([0 1], [0 1], 'k--', 'LineWidth', 1, 'DisplayName', 'Random');
        hold off;
    end
    xlabel('False Positive Rate', 'FontSize', 11);
    ylabel('True Positive Rate', 'FontSize', 11);
    title('(b) ROC Curve', 'FontSize', 12, 'FontWeight', 'bold');
    legend('Location', 'southeast', 'FontSize', 9);
    grid on; set(gca, 'FontSize', 10);

    % --- Panel (c): Precision-Recall Curve ---
    subplot(1, 3, 3);
    [prec_ae, rec_ae] = computePR(anomResults.ae_scores, data.degradation);
    plot(rec_ae, prec_ae, 'b-', 'LineWidth', 2, 'DisplayName', 'Autoencoder');
    hold on;
    if isfield(anomResults, 'if_scores')
        [prec_if, rec_if] = computePR(anomResults.if_scores, data.degradation);
        plot(rec_if, prec_if, 'r-', 'LineWidth', 2, ...
            'DisplayName', strrep(anomResults.if_method, '_', ' '));
    end
    baseline_pr = sum(data.degradation) / numel(data.degradation);
    yline(baseline_pr, 'k--', 'LineWidth', 1, 'DisplayName', 'No-skill');
    hold off;
    xlabel('Recall', 'FontSize', 11);
    ylabel('Precision', 'FontSize', 11);
    title('(c) Precision-Recall Curve', 'FontSize', 12, 'FontWeight', 'bold');
    legend('Location', 'northeast', 'FontSize', 9);
    grid on; set(gca, 'FontSize', 10);

    sgtitle('Anomaly Detection Performance', 'FontSize', 14, 'FontWeight', 'bold');
    saveFigure(fig5, figDir, 'fig05_anomaly_detection_analysis');

    % Placeholder assignment to maintain downstream variable references
    fig6 = fig5;

    %% ---------------------------------------------------------------
    %  Fig 7: Fault Diagnosis Confusion Matrix
    %  ---------------------------------------------------------------
    fprintf('[Fig 7] Fault diagnosis confusion matrix\n');
    fig7 = figure('Position', [100 100 700 600], 'Color', 'w', 'Visible', 'off');

    confMat = diagResults.confusionMatrix;
    % Normalize per row (true class)
    confMatNorm = confMat ./ max(sum(confMat, 2), 1);

    imagesc(confMatNorm);
    colormap(flipud(bone(256)));
    colorbar;
    caxis([0 1]);

    shortNames = shortenNames(classNames);
    set(gca, 'XTick', 1:nClasses, 'XTickLabel', shortNames, ...
        'YTick', 1:nClasses, 'YTickLabel', shortNames);
    xtickangle(30);
    xlabel('Predicted category', 'FontSize', 12);
    ylabel('Weak label', 'FontSize', 12);
    title(sprintf('Weak-Label Agreement Matrix (%s)', diagResults.classifierType), ...
        'FontSize', 13);

    % Add text annotations
    for i = 1:nClasses
        for j = 1:nClasses
            val = confMatNorm(i,j);
            cnt = confMat(i,j);
            if val > 0.5
                txtColor = 'w';
            else
                txtColor = 'k';
            end
            text(j, i, sprintf('%.2f\n(%d)', val, cnt), ...
                'HorizontalAlignment', 'center', 'FontSize', 8, ...
                'Color', txtColor, 'FontWeight', 'bold');
        end
    end
    set(gca, 'FontSize', 9);

    saveFigure(fig7, figDir, 'fig07_confusion_matrix');

    %% ---------------------------------------------------------------
    %  Fig 8: Temporal Fault Evolution Timeline
    %  ---------------------------------------------------------------
    fprintf('[Fig 8] Temporal fault evolution timeline\n');
    fig8 = figure('Position', [100 100 1200 500], 'Color', 'w', 'Visible', 'off');

    nReleases    = numel(tempResults.uniqueReleases);
    faultRateMat = tempResults.faultRateMatrix;   % nReleases x nClasses

    hold on;
    for c = 1:nClasses
        plot(1:nReleases, faultRateMat(:, c), '-', ...
            'Color', colors(c, :), 'LineWidth', 1.8);
    end
    hold off;

    xlabel('Release Index', 'FontSize', 12);
    ylabel('Category Rate (per sample)', 'FontSize', 12);
    title('Predicted Category Prevalence Across Software Releases', 'FontSize', 13, 'FontWeight', 'bold');
    legend(strrep(classNames, '_', ' '), 'Location', 'northeastoutside', 'FontSize', 9);
    xlim([1 nReleases]);
    grid on; box off;
    set(gca, 'FontSize', 10);

    saveFigure(fig8, figDir, 'fig08_temporal_evolution');

    %% ---------------------------------------------------------------
    %  Fig 9: Cross-Release Fault Resolution Rate — Baseline Comparison
    %  Metric: fraction of tracked cross-release fault transitions that
    %  resulted in resolution in the subsequent release, for each
    %  diagnosis strategy (taxonomy-guided vs. baselines).
    %  ---------------------------------------------------------------
    fprintf('[Fig 9] Cross-release fault resolution rate comparison\n');
    fig9 = figure('Position', [100 100 820 500], 'Color', 'w', 'Visible', 'off');

    % Resolution rate values
    ourRate      = recResults.actionAlignmentRate * 100;   % 38/59
    majorityRate = recResults.baselines.majorityClassRate * 100;
    randomRate   = recResults.baselines.randomRate * 100;

    if isnan(ourRate),      ourRate      = 0; end
    if isnan(majorityRate), majorityRate = 0; end
    if isnan(randomRate),   randomRate   = 0; end

    % Approximate numerators (for annotation)
    totalTracked = recResults.totalTracked;
    ourN      = round(ourRate/100      * totalTracked);
    majN      = round(majorityRate/100 * totalTracked);
    randN     = round(randomRate/100   * totalTracked);

    barVals   = [randomRate, majorityRate, ourRate];
    barNums   = [randN,      majN,         ourN];
    barColors = [0.75 0.75 0.75; 0.55 0.70 0.85; 0.25 0.60 0.35];

    bh = bar(barVals, 'FaceColor', 'flat');
    bh.CData = barColors;
    set(gca, ...
        'XTickLabel', {'Random','Majority-class','Taxonomy-guided (Proposed)'}, ...
        'FontSize', 11);
    ylabel('Cross-Release Category Disappearance Rate (%)', 'FontSize', 12);
    title('Category Disappearance Rate by Strategy', ...
        'FontSize', 13, 'FontWeight', 'bold');
    ylim([0, min(max(barVals) * 1.4, 100)]);
    grid on; box off;

    % Annotate: percentage + numerator/denominator
    for bi = 1:3
        text(bi, barVals(bi) + 1.5, ...
            sprintf('%.1f%%\n(%d/%d)', barVals(bi), barNums(bi), totalTracked), ...
            'HorizontalAlignment', 'center', 'FontSize', 10, 'FontWeight', 'bold');
    end

    saveFigure(fig9, figDir, 'fig09_recovery_baseline_comparison');

    %% ---------------------------------------------------------------
    %  Fig 10: Feature Importance Bar Chart
    %  ---------------------------------------------------------------
    fprintf('[Fig 10] Feature importance bar chart\n');
    fig10 = figure('Position', [100 100 900 500], 'Color', 'w', 'Visible', 'off');

    % Use environmental model feature importance for the primary target
    outputCols = envModels.outputCols;
    if ~isempty(outputCols)
        colClean = matlab.lang.makeValidName(outputCols{1});
        if isfield(envMetrics, colClean) && isfield(envMetrics.(colClean), 'importance')
            imp = envMetrics.(colClean).importance;
            inputCols = envMetrics.(colClean).inputCols;

            [sortedImp, sortIdx] = sort(imp, 'descend');
            nShow = min(numel(sortIdx), 15);

            barh(sortedImp(nShow:-1:1), 'FaceColor', [0.2 0.5 0.8], 'FaceAlpha', 0.8);
            set(gca, 'YTick', 1:nShow, ...
                'YTickLabel', strrep(inputCols(sortIdx(nShow:-1:1)), '_', ' '));
            xlabel('Importance (OOB Delta Error)', 'FontSize', 11);
            title(sprintf('Feature Importance for %s', strrep(outputCols{1}, '_', ' ')), ...
                'FontSize', 13);
            set(gca, 'FontSize', 9);
        else
            text(0.5, 0.5, 'Feature importance data not available', ...
                'HorizontalAlignment', 'center', 'FontSize', 12);
        end
    end

    saveFigure(fig10, figDir, 'fig10_feature_importance');

    %% ---------------------------------------------------------------
    %  Fig 11: Ablation Study Results
    %  ---------------------------------------------------------------
    fprintf('[Fig 11] Ablation study results\n');
    fig11 = figure('Position', [100 100 800 500], 'Color', 'w', 'Visible', 'off');

    ablation = evalResults.ablation;

    % Compare metrics
    methodLabels = {'With Env.\nNorm.', 'Without Env.\nNorm. (Baseline)'};
    precVals = [ablation.withNormalization.precision, ablation.withoutNormalization.precision];
    recVals  = [ablation.withNormalization.recall, ablation.withoutNormalization.recall];
    f1Vals   = [ablation.withNormalization.F1, ablation.withoutNormalization.F1];

    groupData = [precVals; recVals; f1Vals]';
    b = bar(groupData, 'grouped');
    b(1).FaceColor = [0.2 0.6 0.9];
    b(2).FaceColor = [0.9 0.5 0.2];
    b(3).FaceColor = [0.3 0.8 0.4];

    set(gca, 'XTick', 1:2, 'XTickLabel', {'With Env. Norm.', 'Without (Baseline)'});
    ylabel('Score', 'FontSize', 12);
    title('Ablation Study: Effect of Environmental Normalization', 'FontSize', 13);
    legend({'Precision', 'Recall', 'F1'}, 'Location', 'southoutside', ...
        'Orientation', 'horizontal', 'FontSize', 10);
    ylim([0 1.1]);
    grid on;
    set(gca, 'FontSize', 10);

    % Add value labels
    for k = 1:3
        xData = b(k).XEndPoints;
        yData = b(k).YEndPoints;
        text(xData, yData + 0.02, arrayfun(@(v) sprintf('%.3f', v), yData, 'Uni', 0), ...
            'HorizontalAlignment', 'center', 'FontSize', 9, 'FontWeight', 'bold');
    end

    saveFigure(fig11, figDir, 'fig11_ablation_study');

    fprintf('\n=== All figures generated ===\n\n');
end

%% ===================================================================
%  Helper: Save figure as .fig and .png
%  ===================================================================
function saveFigure(fig, figDir, name)
    savefig(fig, fullfile(figDir, [name '.fig']));
    exportgraphics(fig, fullfile(figDir, [name '.png']), 'Resolution', 300);
    fprintf('       Saved: %s (.fig + .png)\n', name);
    close(fig);
end

%% ===================================================================
%  Helper: Shorten variable names for axis labels
%  ===================================================================
function short = shortenNames(names)
    short = strrep(names, '_percent', '%');
    short = strrep(short, '_', ' ');
    short = strrep(short, 'avg ', '');
    short = strrep(short, 'throughput efficiency', 'thru eff');
    for i = 1:numel(short)
        if numel(short{i}) > 18
            short{i} = [short{i}(1:15) '...'];
        end
    end
end

%% ===================================================================
%  Helper: intersect column names with table
%  ===================================================================
function validCols = intersectCols(T, requestedCols)
    validCols = intersect(requestedCols, T.Properties.VariableNames, 'stable');
end

%% ===================================================================
%  Helper: Compute Precision-Recall curve
%  ===================================================================
function [prec, rec] = computePR(scores, labels)
    labels = logical(labels);
    [sortedScores, sortIdx] = sort(scores, 'descend');
    sortedLabels = labels(sortIdx);
    tp = cumsum(sortedLabels);
    fp = cumsum(~sortedLabels);
    prec = tp ./ (tp + fp);
    rec  = tp / sum(labels);
end

%% ===================================================================
%  Helper: Red-blue diverging colormap
%  ===================================================================
function map = redblue(n)
    if nargin < 1, n = 256; end
    half = ceil(n/2);
    r = [linspace(0, 1, half), ones(1, n-half)];
    g = [linspace(0, 1, half), linspace(1, 0, n-half)];
    b = [ones(1, half), linspace(1, 0, n-half)];
    map = [r' g' b'];
end
