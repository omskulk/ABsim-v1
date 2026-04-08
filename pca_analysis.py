"""
pca_analysis.py
Applies PCA to user behavior data to reduce dimensionality and identify
which behavioral dimensions differ most between control and treatment groups.
"""

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def run_pca(control, treatment, n_components=2):
    """
    Fit PCA on combined control+treatment data and transform both groups.

    Parameters
    ----------
    control : ndarray of shape (n, d)
    treatment : ndarray of shape (m, d)
    n_components : int
        Number of principal components to keep.

    Returns
    -------
    control_pca : ndarray of shape (n, n_components)
    treatment_pca : ndarray of shape (m, n_components)
    pca : fitted PCA object
    scaler : fitted StandardScaler
    """
    combined = np.vstack([control, treatment])

    scaler = StandardScaler()
    combined_scaled = scaler.fit_transform(combined)

    pca = PCA(n_components=n_components)
    combined_pca = pca.fit_transform(combined_scaled)

    n = control.shape[0]
    control_pca = combined_pca[:n]
    treatment_pca = combined_pca[n:]

    return control_pca, treatment_pca, pca, scaler


def get_pca_summary(pca, feature_names):
    """
    Summarize PCA results: variance explained and top feature loadings per component.

    Returns
    -------
    summary : dict with keys 'variance_explained', 'cumulative_variance', 'loadings'
    """
    loadings = pca.components_  # shape: (n_components, n_features)

    summary = {
        'variance_explained': pca.explained_variance_ratio_,
        'cumulative_variance': np.cumsum(pca.explained_variance_ratio_),
        'loadings': {}
    }

    for i in range(loadings.shape[0]):
        ranked_indices = np.argsort(np.abs(loadings[i]))[::-1]
        summary['loadings'][f'PC{i+1}'] = [
            (feature_names[idx], round(loadings[i, idx], 4))
            for idx in ranked_indices
        ]

    return summary


def compute_pca_separation(control_pca, treatment_pca):
    """
    Compute the centroid distance between control and treatment in PCA space.
    A larger distance suggests the treatment had a measurable behavioral effect.
    """
    centroid_c = control_pca.mean(axis=0)
    centroid_t = treatment_pca.mean(axis=0)
    distance = np.linalg.norm(centroid_t - centroid_c)
    return distance, centroid_c, centroid_t


if __name__ == '__main__':
    from generate_data import generate_ab_data

    control, treatment, feature_names = generate_ab_data(n_users=20000)
    control_pca, treatment_pca, pca, scaler = run_pca(control, treatment)

    summary = get_pca_summary(pca, feature_names)
    print("Variance explained:", summary['variance_explained'].round(4))
    print("Cumulative variance:", summary['cumulative_variance'].round(4))

    for pc, loadings in summary['loadings'].items():
        print(f"\n{pc} loadings:")
        for feat, weight in loadings:
            print(f"  {feat}: {weight}")

    dist, cc, ct = compute_pca_separation(control_pca, treatment_pca)
    print(f"\nPCA centroid distance: {dist:.4f}")
