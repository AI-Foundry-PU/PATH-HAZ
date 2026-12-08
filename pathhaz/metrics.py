"""Evaluation metrics."""
import numpy as np
from scipy import stats
from typing import Any, Dict

def compute_expected_calibration_error(pmf: np.ndarray, targets: np.ndarray,
                                        time_grid: np.ndarray, n_bins: int = 10) -> float:
    """ECE of the predicted CDF (lower is better).

    For every grid time t, the predictions F_i(t) = P(T_i <= t) are grouped into n_bins
    equal-width probability bins; ECE is the count-weighted mean over all (t, bin) of
    |mean F_i(t) - fraction of samples with y_i <= t|.
    pmf [N, T], targets [N], time_grid [T] (bin centers).
    """
    cdf = np.cumsum(pmf, axis=1)

    total_ece = 0.0
    total_count = 0

    for t_idx, t in enumerate(time_grid):
        pred_probs = cdf[:, t_idx]
        actual_outcomes = (targets <= t).astype(float)

        bin_edges = np.linspace(0, 1, n_bins + 1)

        for bin_idx in range(n_bins):
            bin_mask = (pred_probs >= bin_edges[bin_idx]) & (pred_probs < bin_edges[bin_idx + 1])

            if bin_mask.sum() == 0:
                continue

            avg_pred = pred_probs[bin_mask].mean()

            avg_actual = actual_outcomes[bin_mask].mean()

            bin_error = abs(avg_pred - avg_actual)

            total_ece += bin_error * bin_mask.sum()
            total_count += bin_mask.sum()

    ece = total_ece / max(total_count, 1)

    return ece

def compute_mixed_style_ece(pmfs: np.ndarray, targets: np.ndarray,
                             time_grid: np.ndarray) -> float:
    """ECE_bin of the PMF (lower is better).

    Every PMF entry p_{i,t} falls in a probability decile j; hit_rate_j is the fraction of the
    entries in decile j that are the target's bin. ECE_bin = sum_j w_j |hit_rate_j - midpoint_j|,
    with w_j proportional to the number of samples whose true-bin probability lies in decile j.
    Top deciles holding fewer than 0.1% of samples (by true-bin probability) are dropped.
    pmfs [N, T], targets [N], time_grid [T] (centers) or [T+1] (edges).
    """
    n_samples = len(targets)
    if n_samples == 0:
        return 0.0

    n_time_bins = pmfs.shape[1]

    if len(time_grid) == n_time_bins + 1:
        target_bins = np.searchsorted(time_grid, targets, side='right') - 1
    else:
        # Centers: edges are the midpoints, the last edge extrapolated
        edges = np.zeros(n_time_bins + 1)
        edges[0] = 0
        edges[1:-1] = (time_grid[:-1] + time_grid[1:]) / 2
        edges[-1] = time_grid[-1] * 2 - edges[-2]
        target_bins = np.searchsorted(edges, targets, side='right') - 1

    target_bins = np.clip(target_bins, 0, n_time_bins - 1)

    prob_intervals = np.linspace(0, 1, 11)

    successes = np.zeros(10)
    totals = np.zeros(10)
    target_hits = np.zeros(10)

    p_true = pmfs[np.arange(n_samples), target_bins]
    p_true_interval_idx = np.clip((p_true * 10).astype(int), 0, 9)

    for j in range(10):
        target_hits[j] = np.sum(p_true_interval_idx == j)

    prob_interval_idx = np.clip((pmfs * 10).astype(int), 0, 9)

    is_target = np.zeros((n_samples, n_time_bins), dtype=int)
    is_target[np.arange(n_samples), target_bins] = 1

    for j in range(10):
        mask = (prob_interval_idx == j)
        totals[j] = np.sum(mask)
        successes[j] = np.sum(mask & (is_target == 1))

    sample_threshold = n_samples * 0.001

    last_valid_interval = 9
    for j in range(9, -1, -1):
        if target_hits[j] < sample_threshold:
            last_valid_interval = j - 1
        else:
            break

    last_valid_interval = max(0, last_valid_interval)
    n_valid = last_valid_interval + 1

    hit_rates = np.where(totals > 0, successes / totals, 0.0)

    optimal_values = np.array([0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95])

    abs_errors = np.abs(hit_rates[:n_valid] - optimal_values[:n_valid])

    valid_target_hits = target_hits[:n_valid]
    total_valid = valid_target_hits.sum()
    if total_valid > 0:
        weights = valid_target_hits / total_valid
    else:
        weights = np.ones(n_valid) / n_valid

    ece = np.sum(weights * abs_errors)
    return float(ece)

def compute_crps(pmf: np.ndarray, targets: np.ndarray,
                 time_grid: np.ndarray) -> float:
    """Mean CRPS (lower is better): CRPS_i = sum_t (F_i(t) - 1{y_i <= t})^2 * dt.

    dt is the (uniform) grid spacing. pmf [N, T], targets [N], time_grid [T] (bin centers).
    """
    cdf = np.cumsum(pmf, axis=1)

    if len(time_grid) > 1:
        delta_t = time_grid[1] - time_grid[0]
    else:
        delta_t = 1.0

    crps_scores = []

    for i in range(len(targets)):
        empirical_cdf = (time_grid >= targets[i]).astype(float)

        squared_diff = (cdf[i] - empirical_cdf) ** 2

        crps = np.sum(squared_diff) * delta_t
        crps_scores.append(crps)

    return np.mean(crps_scores)

def compute_d_calibration(pmf: np.ndarray, targets: np.ndarray,
                          time_grid: np.ndarray, n_bins: int = 10,
                          use_survival: bool = True) -> Dict[str, Any]:
    """D-calibration (Haider et al., JMLR 2020): under a calibrated model u_i = S_i(y_i) ~ Uniform(0, 1).

    F_i(y_i) is the CDF linearly interpolated on time_grid; u_i = 1 - F_i(y_i) (or F_i(y_i) if
    use_survival is False). The u_i are histogrammed into n_bins equal-width bins and tested
    against uniform counts with a chi-squared test (p > 0.05: D-calibrated).
    pmf [N, T], targets [N] and time_grid [T] in minutes.

    Returns d_cal_statistic (chi-squared), d_cal_normalized (chi-squared / n_bins), d_cal_p_value,
    is_d_calibrated, bin_counts, expected_count, n_bins, u_values, use_survival.
    """
    N = len(targets)

    cdf = np.cumsum(pmf, axis=1)

    f_values = np.zeros(N)
    for i in range(N):
        f_values[i] = np.interp(targets[i], time_grid, cdf[i])

    if use_survival:
        u_values = 1.0 - f_values
    else:
        u_values = f_values

    u_values = np.clip(u_values, 0.0, 1.0)

    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_counts, _ = np.histogram(u_values, bins=bin_edges)

    expected_count = N / n_bins

    chi2_stat, p_value = stats.chisquare(bin_counts, f_exp=[expected_count] * n_bins)

    normalized_stat = chi2_stat / n_bins

    return {
        'd_cal_statistic': float(chi2_stat),
        'd_cal_normalized': float(normalized_stat),
        'd_cal_p_value': float(p_value),
        'is_d_calibrated': p_value > 0.05,
        'bin_counts': bin_counts.tolist(),
        'expected_count': float(expected_count),
        'n_bins': n_bins,
        'u_values': u_values,
        'use_survival': use_survival
    }
