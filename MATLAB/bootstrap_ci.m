%% bootstrap_ci.m — Percentile bootstrap confidence interval for a metric
% Generic paired-resampling bootstrap. Works for any metric expressed as
% metricFn(a, b) where a and b are aligned per-observation vectors, e.g.
%   AUC:        metricFn = @(scores, labels) auc(scores, labels)
%   macro-F1:   metricFn = @(y_true, y_pred) macroF1(y_true, y_pred, 1:K)
%
% Usage:
%   [est, lo, hi] = bootstrap_ci(metricFn, a, b)
%   [est, lo, hi] = bootstrap_ci(metricFn, a, b, B, alpha)
%
% Returns the point estimate plus the (1-alpha) percentile interval.
% Author: M. Y. Selim, 2026.

function [est, lo, hi] = bootstrap_ci(metricFn, a, b, B, alpha)
    if nargin < 4 || isempty(B),     B = 2000;     end
    if nargin < 5 || isempty(alpha), alpha = 0.05; end

    a = a(:); b = b(:);
    n = numel(a);
    est = metricFn(a, b);

    if n < 3
        lo = NaN; hi = NaN; return;     % too few points for a meaningful CI
    end

    rng(42, 'twister');
    stats = nan(B, 1);
    for i = 1:B
        idx = randi(n, n, 1);           % resample observations with replacement
        try
            stats(i) = metricFn(a(idx), b(idx));
        catch
            stats(i) = NaN;             % degenerate resample (e.g. one class)
        end
    end
    stats = stats(~isnan(stats));
    if isempty(stats)
        lo = NaN; hi = NaN; return;
    end
    lo = prctile(stats, 100 * alpha / 2);
    hi = prctile(stats, 100 * (1 - alpha / 2));
end
