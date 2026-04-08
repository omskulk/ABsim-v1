"""
run_experiment.py
Main script that orchestrates the full A/B testing simulation pipeline:
    1. Generate synthetic user data (with interpolation expansion)
    2. Run PCA analysis on user behavior
    3. Run statistical significance tests
    4. Run Monte Carlo A/B simulation
    5. Produce visualizations

Usage:
    python run_experiment.py
    python run_experiment.py --n_users 100000 --n_sims 2000 --save_plots
"""

import argparse
import os
import numpy as np

from generate_data import generate_ab_data
from pca_analysis import run_pca, get_pca_summary, compute_pca_separation
from statistical_tests import run_all_tests, print_results
from ab_simulation import monte_carlo_ab_test, power_analysis
from visualize import (
    plot_pca_scatter,
    plot_p_value_distribution,
    plot_confidence_intervals,
    plot_power_curve,
    plot_feature_comparison,
)


def main():
    parser = argparse.ArgumentParser(
        description='A/B Testing and Significance Simulation'
    )
    parser.add_argument('--n_users', type=int, default=50000,
                        help='Total users (split evenly between groups)')
    parser.add_argument('--n_sims', type=int, default=1000,
                        help='Number of Monte Carlo simulations')
    parser.add_argument('--sample_size', type=int, default=3000,
                        help='Subsample size per group per MC trial')
    parser.add_argument('--alpha', type=float, default=0.05,
                        help='Significance level')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--save_plots', action='store_true',
                        help='Save plots to plots/ directory')
    parser.add_argument('--no_show', action='store_true',
                        help='Do not display plots (useful for headless)')
    args = parser.parse_args()

    if args.save_plots:
        os.makedirs('plots', exist_ok=True)

    def save(name):
        return f'plots/{name}' if args.save_plots else None

    # ── Step 1: Generate Data ──
    print("=" * 60)
    print("STEP 1: Generating synthetic A/B test data")
    print("=" * 60)
    control, treatment, feature_names = generate_ab_data(
        n_users=args.n_users, random_state=args.seed
    )
    print(f"Control group:   {control.shape[0]:,} users x {control.shape[1]} features")
    print(f"Treatment group: {treatment.shape[0]:,} users x {treatment.shape[1]} features")
    print(f"Features: {feature_names}")
    print(f"\nControl means:   {np.round(control.mean(axis=0), 4)}")
    print(f"Treatment means: {np.round(treatment.mean(axis=0), 4)}")

    # ── Step 2: PCA Analysis ──
    print(f"\n{'=' * 60}")
    print("STEP 2: PCA Analysis")
    print("=" * 60)
    control_pca, treatment_pca, pca, scaler = run_pca(control, treatment)
    summary = get_pca_summary(pca, feature_names)

    print(f"Variance explained: {summary['variance_explained'].round(4)}")
    print(f"Cumulative:         {summary['cumulative_variance'].round(4)}")
    for pc, loadings in summary['loadings'].items():
        top3 = loadings[:3]
        print(f"  {pc}: {', '.join(f'{n}({w:+.3f})' for n, w in top3)}")

    dist, cc, ct = compute_pca_separation(control_pca, treatment_pca)
    print(f"\nCentroid distance in PCA space: {dist:.4f}")

    plot_pca_scatter(control_pca, treatment_pca, save_path=save('pca_scatter.png'))

    # ── Step 3: Statistical Tests ──
    print(f"\n{'=' * 60}")
    print("STEP 3: Statistical Significance Tests")
    print("=" * 60)
    results = run_all_tests(control, treatment, feature_names, alpha=args.alpha)
    print_results(results, alpha=args.alpha)

    plot_confidence_intervals(results, save_path=save('confidence_intervals.png'))
    plot_feature_comparison(control, treatment, feature_names,
                            save_path=save('feature_distributions.png'))

    # ── Step 4: Monte Carlo Simulation ──
    print(f"\n{'=' * 60}")
    print("STEP 4: Monte Carlo A/B Simulation")
    print("=" * 60)

    # Run MC simulation on each feature
    for j, name in enumerate(feature_names):
        print(f"\n--- {name} ---")
        sim = monte_carlo_ab_test(
            control, treatment, feature_idx=j,
            n_simulations=args.n_sims, sample_size=args.sample_size,
            alpha=args.alpha, random_state=args.seed
        )
        print(f"  Power:        {sim['power']:.3f}")
        print(f"  Mean p-value: {sim['p_values'].mean():.4f}")
        print(f"  Mean effect:  {sim['mean_diffs'].mean():.4f}")

        plot_p_value_distribution(
            sim['p_values'], alpha=args.alpha, feature_name=name,
            save_path=save(f'pvalues_{name}.png')
        )

    # ── Step 5: Power Analysis ──
    print(f"\n{'=' * 60}")
    print("STEP 5: Power Analysis (conversion rate)")
    print("=" * 60)
    sample_sizes = [250, 500, 1000, 2000, 5000, 10000, 25000]
    powers = power_analysis(
        control, treatment, feature_idx=3,
        sample_sizes=sample_sizes, n_simulations=300,
        alpha=args.alpha, random_state=args.seed
    )
    plot_power_curve(powers, feature_name='conversion',
                     save_path=save('power_curve.png'))

    # ── Summary ──
    print(f"\n{'=' * 60}")
    print("EXPERIMENT COMPLETE")
    print("=" * 60)
    sig_features = [r['name'] for r in results if r['significant']]
    nonsig_features = [r['name'] for r in results if not r['significant']]
    print(f"Significant features:     {sig_features}")
    print(f"Non-significant features: {nonsig_features}")
    print(f"PCA centroid separation:  {dist:.4f}")

    if args.save_plots:
        print(f"\nPlots saved to: plots/")

    if not args.no_show:
        print("\nDisplaying plots... (close windows to exit)")
        import matplotlib
        if matplotlib.get_backend() != 'agg':
            import matplotlib.pyplot as plt
            plt.show()


if __name__ == '__main__':
    main()
