"""
generate_data.py
Synthesizes fake user behavior data for A/B testing simulation.
Uses interpolation to expand small seed datasets into larger representative samples.
"""

import numpy as np
from scipy.interpolate import interp1d


def create_seed_data(n_seed=500, n_features=6, random_state=None):
    """
    Create a small seed dataset of user behavior metrics.

    Features represent:
        0: click_rate (0-1)
        1: session_duration_minutes (0-60)
        2: pages_visited (1-20)
        3: conversion (0 or 1)
        4: bounce_rate (0-1)
        5: time_on_page_seconds (5-300)
    """
    rng = np.random.default_rng(random_state)

    seed = np.column_stack([
        rng.beta(2, 5, size=n_seed),                    # click_rate
        rng.gamma(3, 4, size=n_seed).clip(0, 60),       # session_duration
        rng.poisson(5, size=n_seed).clip(1, 20),         # pages_visited
        rng.binomial(1, 0.12, size=n_seed),              # conversion
        rng.beta(5, 2, size=n_seed),                     # bounce_rate
        rng.lognormal(4, 0.8, size=n_seed).clip(5, 300), # time_on_page
    ])
    return seed


def interpolate_expand(seed_data, target_n, random_state=None):
    """
    Expand seed data to target_n samples using interpolation and jittering.

    Sorts each feature, fits a cubic interpolation over the empirical CDF,
    then samples new quantiles and adds small Gaussian noise for realism.
    """
    rng = np.random.default_rng(random_state)
    n_seed, n_features = seed_data.shape
    expanded = np.zeros((target_n, n_features))

    for j in range(n_features):
        col_sorted = np.sort(seed_data[:, j])
        quantiles = np.linspace(0, 1, n_seed)

        interp_func = interp1d(
            quantiles, col_sorted,
            kind='cubic', fill_value='extrapolate'
        )

        new_quantiles = rng.uniform(0, 1, size=target_n)
        interpolated_values = interp_func(new_quantiles)

        # Add small jitter proportional to feature std
        std = np.std(seed_data[:, j])
        jitter = rng.normal(0, std * 0.05, size=target_n)
        expanded[:, j] = interpolated_values + jitter

    # Enforce realistic bounds
    expanded[:, 0] = np.clip(expanded[:, 0], 0, 1)       # click_rate
    expanded[:, 1] = np.clip(expanded[:, 1], 0, 60)      # session_duration
    expanded[:, 2] = np.clip(np.round(expanded[:, 2]), 1, 20)  # pages_visited
    expanded[:, 3] = (expanded[:, 3] > 0.5).astype(float)      # conversion binary
    expanded[:, 4] = np.clip(expanded[:, 4], 0, 1)       # bounce_rate
    expanded[:, 5] = np.clip(expanded[:, 5], 5, 300)     # time_on_page

    return expanded


def generate_ab_data(n_users=50000, treatment_effect=None, random_state=42):
    """
    Generate control and treatment group data.

    Parameters
    ----------
    n_users : int
        Total number of users (split evenly between groups).
    treatment_effect : dict or None
        Dict mapping feature index to (additive_shift, multiplicative_scale).
        Example: {0: (0.03, 1.0), 3: (0.05, 1.0)} boosts click_rate by 0.03
        and conversion by 0.05 in the treatment group.
    random_state : int
        Random seed for reproducibility.

    Returns
    -------
    control : ndarray of shape (n_users//2, 6)
    treatment : ndarray of shape (n_users//2, 6)
    feature_names : list of str
    """
    if treatment_effect is None:
        treatment_effect = {
            0: (0.02, 1.0),   # small click_rate boost
            1: (1.5, 1.0),    # slightly longer sessions
            3: (0.04, 1.0),   # conversion rate lift
            4: (-0.03, 1.0),  # lower bounce rate
        }

    feature_names = [
        'click_rate', 'session_duration', 'pages_visited',
        'conversion', 'bounce_rate', 'time_on_page'
    ]

    half = n_users // 2

    seed_control = create_seed_data(n_seed=500, random_state=random_state)
    control = interpolate_expand(seed_control, half, random_state=random_state)

    seed_treatment = create_seed_data(n_seed=500, random_state=random_state + 1)
    treatment = interpolate_expand(seed_treatment, half, random_state=random_state + 1)

    # Apply treatment effects
    for feat_idx, (shift, scale) in treatment_effect.items():
        treatment[:, feat_idx] = treatment[:, feat_idx] * scale + shift

    # Re-enforce bounds after treatment
    treatment[:, 0] = np.clip(treatment[:, 0], 0, 1)
    treatment[:, 2] = np.clip(np.round(treatment[:, 2]), 1, 20)
    treatment[:, 3] = (treatment[:, 3] > 0.5).astype(float)
    treatment[:, 4] = np.clip(treatment[:, 4], 0, 1)
    treatment[:, 5] = np.clip(treatment[:, 5], 5, 300)

    return control, treatment, feature_names


if __name__ == '__main__':
    control, treatment, names = generate_ab_data(n_users=50000)
    print(f"Control shape: {control.shape}")
    print(f"Treatment shape: {treatment.shape}")
    print(f"Features: {names}")
    print(f"\nControl means:   {control.mean(axis=0).round(4)}")
    print(f"Treatment means: {treatment.mean(axis=0).round(4)}")
