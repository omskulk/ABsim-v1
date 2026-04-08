"""
ab_simulation.py
Core A/B test simulation engine.
Runs multiple trials via Monte Carlo sampling to estimate the distribution
of test outcomes and statistical power.
"""

import numpy as np
from statistical_tests import welch_ttest, confidence_interval


def run_single_trial(control, treatment, feature_idx, alpha=0.05):
    """
    Run a single A/B test trial on one feature.

    Returns
    -------
    dict with p_value, mean_diff, ci_lower, ci_upper, significant
    """
    c = control[:, feature_idx]
    t = treatment[:, feature_idx]

    ttest = welch_ttest(
        control[:, feature_idx:feature_idx+1],
        treatment[:, feature_idx:feature_idx+1]
    )[0]

    mean_diff, ci_lo, ci_hi = confidence_interval(c, t, alpha)

    return {
        'p_value': ttest['p_value'],
        'mean_diff': mean_diff,
        'ci_lower': ci_lo,
        'ci_upper': ci_hi,
        'significant': ttest['p_value'] < alpha
    }


def monte_carlo_ab_test(control_full, treatment_full, feature_idx,
                         n_simulations=1000, sample_size=5000,
                         alpha=0.05, random_state=42):
    """
    Run Monte Carlo simulation of A/B tests by repeatedly subsampling.

    For each trial, draw a random subsample from control and treatment,
    then run the statistical test. This estimates statistical power and
    the distribution of p-values and effect sizes.

    Parameters
    ----------
    control_full : ndarray
        Full control dataset.
    treatment_full : ndarray
        Full treatment dataset.
    feature_idx : int
        Which feature column to test.
    n_simulations : int
        Number of Monte Carlo trials.
    sample_size : int
        Number of users to subsample per group per trial.
    alpha : float
        Significance level.

    Returns
    -------
    sim_results : dict with arrays of p_values, mean_diffs, significant flags,
                  and computed power.
    """
    rng = np.random.default_rng(random_state)

    p_values = np.zeros(n_simulations)
    mean_diffs = np.zeros(n_simulations)
    ci_lowers = np.zeros(n_simulations)
    ci_uppers = np.zeros(n_simulations)
    significant = np.zeros(n_simulations, dtype=bool)

    n_control = control_full.shape[0]
    n_treatment = treatment_full.shape[0]

    for i in range(n_simulations):
        c_idx = rng.choice(n_control, size=sample_size, replace=True)
        t_idx = rng.choice(n_treatment, size=sample_size, replace=True)

        c_sample = control_full[c_idx]
        t_sample = treatment_full[t_idx]

        result = run_single_trial(c_sample, t_sample, feature_idx, alpha)
        p_values[i] = result['p_value']
        mean_diffs[i] = result['mean_diff']
        ci_lowers[i] = result['ci_lower']
        ci_uppers[i] = result['ci_upper']
        significant[i] = result['significant']

    power = significant.mean()

    return {
        'p_values': p_values,
        'mean_diffs': mean_diffs,
        'ci_lowers': ci_lowers,
        'ci_uppers': ci_uppers,
        'significant': significant,
        'power': power,
        'alpha': alpha,
        'n_simulations': n_simulations,
        'sample_size': sample_size
    }


def power_analysis(control_full, treatment_full, feature_idx,
                    sample_sizes, n_simulations=500, alpha=0.05,
                    random_state=42):
    """
    Estimate statistical power across different sample sizes.

    Returns
    -------
    powers : list of (sample_size, power) tuples
    """
    powers = []
    for ss in sample_sizes:
        if ss > min(control_full.shape[0], treatment_full.shape[0]):
            continue
        result = monte_carlo_ab_test(
            control_full, treatment_full, feature_idx,
            n_simulations=n_simulations, sample_size=ss,
            alpha=alpha, random_state=random_state
        )
        powers.append((ss, result['power']))
        print(f"  Sample size {ss:>6d}: power = {result['power']:.3f}")

    return powers


if __name__ == '__main__':
    from generate_data import generate_ab_data

    control, treatment, names = generate_ab_data(n_users=50000)

    print("Running Monte Carlo A/B simulation on click_rate (feature 0)...")
    sim = monte_carlo_ab_test(control, treatment, feature_idx=0,
                               n_simulations=500, sample_size=3000)
    print(f"Power: {sim['power']:.3f}")
    print(f"Mean p-value: {sim['p_values'].mean():.4f}")
    print(f"Mean effect: {sim['mean_diffs'].mean():.4f}")

    print("\nPower analysis for conversion (feature 3):")
    sizes = [500, 1000, 2000, 5000, 10000, 25000]
    power_analysis(control, treatment, feature_idx=3, sample_sizes=sizes)
