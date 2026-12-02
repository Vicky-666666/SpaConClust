"""Predeclared GMM rule for SpaConClust's known-K benchmark.

Reference labels are deliberately absent from the fitting API. They may supply
the known class count outside this function and be used for final evaluation.
"""
import numpy as np
from sklearn.mixture import GaussianMixture

GMM_COVARIANCE_TYPE = 'full'
GMM_PROTOCOL_ID = 'fixed_full_known_k_v1'
GMM_REG_COVAR = 1e-3


def get_protocol_metadata():
    return {
        'protocol_id': GMM_PROTOCOL_ID,
        'covariance_type': GMM_COVARIANCE_TYPE,
        'covariance_selection': 'fixed_before_evaluation',
        'reference_ARI_selection': False,
        'K_source': 'number_of_nonmissing_reference_classes',
        'reg_covar': GMM_REG_COVAR,
        'deep_gmm_n_init': 20,
        'baseline_gmm_n_init': 30,
        'multi_feature_PCA_random_state': 42,
    }


def validate_protocol_config(args):
    """Reject an explicit contradictory setting rather than silently ignoring it."""
    if args.get('gmm_covariance_type', GMM_COVARIANCE_TYPE) != GMM_COVARIANCE_TYPE:
        raise ValueError('This experiment fixes gmm_covariance_type to full for every sample and seed.')
    if args.get('gmm_protocol_id', GMM_PROTOCOL_ID) != GMM_PROTOCOL_ID:
        raise ValueError('The requested GMM protocol does not match the fixed-full implementation.')


def fit_fixed_gmm(Z, n_clusters, seed=42, n_init=20):
    """Fit one fixed-full GMM and return labels, without reference-label access.

    Numerical failures propagate to the caller. No covariance search, ARI-based
    replacement, fabricated all-zero labels, or alternate clustering is used.
    """
    features = np.asarray(Z)
    if features.ndim != 2 or features.shape[0] < 2 or features.shape[1] < 1:
        raise ValueError('GMM input must be a 2D matrix with at least two samples and one feature.')
    if not np.isfinite(features).all():
        raise ValueError('GMM input contains non-finite values.')
    if isinstance(n_clusters, (bool, np.bool_)) or int(n_clusters) != n_clusters:
        raise ValueError('Known K must be an integer.')
    n_clusters = int(n_clusters)
    if not 1 <= n_clusters <= features.shape[0]:
        raise ValueError('Known K must lie between one and the number of samples.')
    if int(n_init) != n_init or n_init < 1:
        raise ValueError('GMM n_init must be a positive integer.')
    model = GaussianMixture(
        n_components=n_clusters, covariance_type=GMM_COVARIANCE_TYPE,
        n_init=int(n_init), random_state=int(seed), reg_covar=GMM_REG_COVAR,
    )
    labels = np.asarray(model.fit_predict(features))
    if labels.ndim != 1 or len(labels) != features.shape[0] or not np.isfinite(labels).all():
        raise RuntimeError('Fixed-full GMM did not return one finite label per input sample.')
    return labels.astype(np.int64)
