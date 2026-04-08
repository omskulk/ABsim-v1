"""
visualize.py
Matplotlib visualizations for A/B test results:
PCA scatter plots, p-value distributions, confidence intervals, power curves.
"""

import numpy as np
import matplotlib.pyplot as plt


def plot_pca_scatter(control_pca, treatment_pca, save_path=None):
    """Scatter plot of control vs treatment in PCA space."""
    fig, ax = plt.subplots(figsize=(10, 7))

    ax.scatter(control_pca[:, 0], control_pca[:, 1],
               alpha=0.15, s=8, c='steelblue', label='Control')
    ax.scatter(treatment_pca[:, 0], treatment_pca[:, 1],
               alpha=0.15, s=8, c='coral', label='Treatment')

    # Plot centroids
    cc = control_pca.mean(axis=0)
    ct = treatment_pca.mean(axis=0)
    ax.scatter(*cc, c='navy', s=200, marker='X', edgecolors='white',
               linewidths=2, zorder=5, label='Control centroid')
    ax.scatter(*ct, c='darkred', s=200, marker='X', edgecolors='white',
               linewidths=2, zorder=5, label='Treatment centroid')

    ax.set_xlabel('PC1', fontsize=12)
    ax.set_ylabel('PC2', fontsize=12)
    ax.set_title('PCA: Control vs Treatment User Behavior', fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
        print(f"Saved: {save_path}")
    return fig


def plot_p_value_distribution(p_values, alpha=0.05, feature_name='',
                               save_path=None):
    """Histogram of p-values from Monte Carlo simulation."""
    fig, ax = plt.subplots(figsize=(9, 6))

    ax.hist(p_values, bins=50, color='steelblue', edgecolor='white',
            alpha=0.8, density=True)
    ax.axvline(alpha, color='red', linestyle='--', linewidth=2,
               label=f'alpha = {alpha}')

    power = (p_values < alpha).mean()
    ax.fill_betweenx([0, ax.get_ylim()[1] if ax.get_ylim()[1] > 0 else 5],
                      0, alpha, color='red', alpha=0.1)

    ax.set_xlabel('p-value', fontsize=12)
    ax.set_ylabel('Density', fontsize=12)
    ax.set_title(f'P-value Distribution — {feature_name}\n'
                 f'Power = {power:.1%} ({(p_values < alpha).sum()}/{len(p_values)} '
                 f'significant at α={alpha})', fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
        print(f"Saved: {save_path}")
    return fig


def plot_confidence_intervals(results, save_path=None):
    """
    Forest plot of confidence intervals for each feature's mean difference.
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    names = [r['name'] for r in results]
    mean_diffs = [r['mean_diff'] for r in results]
    ci_lowers = [r['ci_lower'] for r in results]
    ci_uppers = [r['ci_upper'] for r in results]
    significant = [r['significant'] for r in results]

    y_pos = np.arange(len(names))
    colors = ['coral' if s else 'steelblue' for s in significant]

    for i in range(len(names)):
        ax.plot([ci_lowers[i], ci_uppers[i]], [y_pos[i], y_pos[i]],
                color=colors[i], linewidth=2.5)
        ax.scatter(mean_diffs[i], y_pos[i], color=colors[i],
                   s=80, zorder=5, edgecolors='white', linewidths=1)

    ax.axvline(0, color='black', linestyle='-', linewidth=1, alpha=0.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=11)
    ax.set_xlabel('Difference (Treatment - Control)', fontsize=12)
    ax.set_title('95% Confidence Intervals for Treatment Effect', fontsize=14)
    ax.grid(True, axis='x', alpha=0.3)

    # Legend
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], color='coral', lw=2, label='Significant'),
        Line2D([0], [0], color='steelblue', lw=2, label='Not significant'),
    ]
    ax.legend(handles=legend_elements, fontsize=10)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
        print(f"Saved: {save_path}")
    return fig


def plot_power_curve(powers, feature_name='', save_path=None):
    """Plot statistical power as a function of sample size."""
    fig, ax = plt.subplots(figsize=(9, 6))

    sizes, pows = zip(*powers)
    ax.plot(sizes, pows, 'o-', color='steelblue', linewidth=2, markersize=8)
    ax.axhline(0.8, color='red', linestyle='--', linewidth=1.5,
               label='80% power threshold')

    ax.set_xlabel('Sample Size (per group)', fontsize=12)
    ax.set_ylabel('Statistical Power', fontsize=12)
    ax.set_title(f'Power Analysis — {feature_name}', fontsize=14)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
        print(f"Saved: {save_path}")
    return fig


def plot_feature_comparison(control, treatment, feature_names, save_path=None):
    """Side-by-side histograms for each feature."""
    n_features = len(feature_names)
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes = axes.flatten()

    for j in range(n_features):
        ax = axes[j]
        ax.hist(control[:, j], bins=40, alpha=0.6, color='steelblue',
                label='Control', density=True)
        ax.hist(treatment[:, j], bins=40, alpha=0.6, color='coral',
                label='Treatment', density=True)
        ax.set_title(feature_names[j], fontsize=12)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    plt.suptitle('Feature Distributions: Control vs Treatment', fontsize=14, y=1.01)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    return fig
