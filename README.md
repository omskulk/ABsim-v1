# A/B Testing and Significance Simulation

A statistical simulation that generates synthetic user behavior data, applies PCA analysis, and uses Monte Carlo methods to evaluate A/B test significance.

## Features

- **Synthetic Data Generation**: Creates realistic user behavior data using interpolation-based expansion from seed datasets
- **PCA Analysis**: Reduces multi-dimensional user behavior into principal components to visualize group separation
- **Statistical Testing**: Welch's t-test, chi-squared test, confidence intervals, and Cohen's d effect sizes
- **Monte Carlo Simulation**: Repeatedly subsamples and tests to estimate statistical power and p-value distributions
- **Power Analysis**: Determines minimum sample sizes needed to detect treatment effects
- **Visualizations**: PCA scatter plots, p-value histograms, confidence interval forest plots, power curves

## User Behavior Features

| Feature | Description | Range |
|---------|-------------|-------|
| click_rate | Proportion of clicks per session | 0–1 |
| session_duration | Minutes spent per session | 0–60 |
| pages_visited | Number of pages viewed | 1–20 |
| conversion | Whether user converted (binary) | 0 or 1 |
| bounce_rate | Proportion of single-page sessions | 0–1 |
| time_on_page | Seconds spent on page | 5–300 |

## Quick Start

```bash
pip3 install -r requirements.txt

# Run full experiment
python3 run_experiment.py

# Run with custom settings and save plots
python3 run_experiment.py --n_users 100000 --n_sims 2000 --save_plots

# Headless mode (no plot windows)
python3 run_experiment.py --save_plots --no_show
```

## CLI Options

| Flag | Default | Description |
|------|---------|-------------|
| `--n_users` | 50000 | Total users (split evenly between groups) |
| `--n_sims` | 1000 | Number of Monte Carlo simulations |
| `--sample_size` | 3000 | Subsample size per group per MC trial |
| `--alpha` | 0.05 | Significance level |
| `--seed` | 42 | Random seed for reproducibility |
| `--save_plots` | off | Save plots to `plots/` directory |
| `--no_show` | off | Don't display plot windows |

## Project Structure

```
fakeABsim/
├── generate_data.py      # Synthetic data with interpolation expansion
├── pca_analysis.py       # PCA dimensionality reduction
├── statistical_tests.py  # Significance tests and effect sizes
├── ab_simulation.py      # Monte Carlo A/B test engine
├── visualize.py          # All matplotlib visualizations
├── run_experiment.py     # Main pipeline script
├── requirements.txt      # Dependencies
└── README.md
```

## Tech Stack

Python, NumPy, SciPy, Matplotlib, scikit-learn
