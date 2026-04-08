"""
statistical_tests.py
Computes p-values, confidence intervals, effect sizes, and determines
statistical significance for A/B test results.
"""

import numpy as np
from scipy import stats


def welch_ttest(control, treatment):
    """
    Perform Welch's t-test (unequal variance) for each feature.

    Returns
    -------
    results : list of dict with keys: feature_idx, t_stat, p_value
    """
    n_features = control.shape[1]
    results = []
    for j in range(n_features):
        t_stat, p_val = stats.ttest_ind(
            control[:, j], treatment[:, j], equal_var=False
        )
        results.append({
            'feature_idx': j,
            't_stat': t_stat,
            'p_value': p_val
        })
    return results


def chi_squared_test(control_col, treatment_col):
    """
    Chi-squared test for binary features (e.g., conversion).

    Returns
    -------
    chi2 : float
    p_value : float
    """
    control_success = int(control_col.sum())
    control_fail = len(control_col) - control_success
    treatment_success = int(treatment_col.sum())
    treatment_fail = len(treatment_col) - treatment_success

    contingency = np.array([
        [control_success, control_fail],
        [treatment_success, treatment_fail]
    ])
    chi2, p_val, dof, expected = stats.chi2_contingency(contingency)
    return chi2, p_val


def confidence_interval(control_col, treatment_col, alpha=0.05):
    """
    Compute the confidence interval for the difference in means
    (treatment - control).

    Returns
    -------
    mean_diff : float
    ci_lower : float
    ci_upper : float
    """
    mean_diff = treatment_col.mean() - control_col.mean()

    se = np.sqrt(
        (control_col.var(ddof=1) / len(control_col)) +
        (treatment_col.var(ddof=1) / len(treatment_col))
    )

    z = stats.norm.ppf(1 - alpha / 2)
    ci_lower = mean_diff - z * se
    ci_upper = mean_diff + z * se

    return mean_diff, ci_lower, ci_upper


def cohens_d(control_col, treatment_col):
    """
    Compute Cohen's d effect size for the difference between groups.
    """
    n1, n2 = len(control_col), len(treatment_col)
    var1, var2 = control_col.var(ddof=1), treatment_col.var(ddof=1)

    pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))

    if pooled_std == 0:
        return 0.0

    return (treatment_col.mean() - control_col.mean()) / pooled_std


def run_all_tests(control, treatment, feature_names, alpha=0.05):
    """
    Run the full suite of statistical tests on all features.

    Returns
    -------
    results : list of dict, one per feature, containing:
        name, t_stat, p_value, mean_diff, ci_lower, ci_upper,
        cohens_d, significant
    """
    ttest_results = welch_ttest(control, treatment)
    results = []

    for j, tt in enumerate(ttest_results):
        mean_diff, ci_lo, ci_hi = confidence_interval(
            control[:, j], treatment[:, j], alpha=alpha
        )
        d = cohens_d(control[:, j], treatment[:, j])

        # Use chi-squared for binary conversion feature
        if feature_names[j] == 'conversion':
            _, p_val = chi_squared_test(control[:, j], treatment[:, j])
        else:
            p_val = tt['p_value']

        results.append({
            'name': feature_names[j],
            't_stat': tt['t_stat'],
            'p_value': p_val,
            'mean_diff': mean_diff,
            'ci_lower': ci_lo,
            'ci_upper': ci_hi,
            'cohens_d': d,
            'significant': p_val < alpha
        })

    return results


def print_results(results, alpha=0.05):
    """Pretty-print statistical test results."""
    print(f"\n{'='*80}")
    print(f"A/B Test Results (alpha = {alpha})")
    print(f"{'='*80}")
    print(f"{'Feature':<22} {'Mean Diff':>10} {'95% CI':>22} "
          f"{'p-value':>12} {'Cohen d':>10} {'Sig?':>6}")
    print(f"{'-'*80}")

    for r in results:
        ci_str = f"[{r['ci_lower']:+.4f}, {r['ci_upper']:+.4f}]"
        sig_str = "YES ***" if r['significant'] else "no"
        print(f"{r['name']:<22} {r['mean_diff']:>+10.4f} {ci_str:>22} "
              f"{r['p_value']:>12.6f} {r['cohens_d']:>+10.4f} {sig_str:>6}")

    sig_count = sum(1 for r in results if r['significant'])
    print(f"\n{sig_count}/{len(results)} features show statistically "
          f"significant differences at alpha={alpha}")


if __name__ == '__main__':
    from generate_data import generate_ab_data

    control, treatment, feature_names = generate_ab_data(n_users=50000)
    results = run_all_tests(control, treatment, feature_names)
    print_results(results)
