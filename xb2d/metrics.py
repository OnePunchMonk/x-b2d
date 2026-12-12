"""Representational similarity and identification metrics (numpy/scipy only)."""

import numpy as np
from scipy.linalg import orthogonal_procrustes
from scipy.stats import spearmanr


def _zscore_rows(M: np.ndarray) -> np.ndarray:
    """Z-score each row over features (constant rows are left at zero)."""
    mu = M.mean(axis=1, keepdims=True)
    sd = M.std(axis=1, keepdims=True)
    sd[sd == 0.0] = 1.0
    return (M - mu) / sd


def identification_accuracy(templates: np.ndarray, trials: np.ndarray) -> float:
    """Top-1 identification accuracy by Pearson correlation.

    templates: (n_cls, d); trials: (n_cls, n_trials, d). Each trial is
    assigned to the template with the highest Pearson correlation (rows
    z-scored over features). Returns the fraction correct, averaged over
    classes and trials. Chance level is 1 / n_cls.
    """
    n_cls, d = templates.shape
    T = _zscore_rows(templates)
    correct = 0
    total = 0
    for c in range(n_cls):
        Z = _zscore_rows(trials[c])
        sims = (Z @ T.T) / d  # Pearson r between z-scored rows
        pred = sims.argmax(axis=1)
        correct += int((pred == c).sum())
        total += Z.shape[0]
    return correct / total


def split_half_identification(X: np.ndarray, seed: int = 0) -> float:
    """Split-half identification reliability.

    X: (n_cls, n_reps, d). Reps are randomly split into two halves; class
    templates are the mean of half A and accuracy is evaluated on half B.
    Repeated over 10 seeded random splits; returns the mean accuracy.
    """
    rng = np.random.default_rng(seed)
    n_cls, n_reps, _ = X.shape
    half = n_reps // 2
    accs = []
    for _ in range(10):
        perm = rng.permutation(n_reps)
        a, b = perm[:half], perm[half:2 * half]
        templates = X[:, a, :].mean(axis=1)
        accs.append(identification_accuracy(templates, X[:, b, :]))
    return float(np.mean(accs))


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """Linear CKA (Kornblith et al., 2019), dual form.

    X: (n, d1), Y: (n, d2), same n. Columns are centred. With the n x n Gram
    matrices K = Xc Xc^T and L = Yc Yc^T, CKA = <K, L>_F / (||K||_F ||L||_F).
    This equals ||Yc^T Xc||_F^2 / (||Xc^T Xc||_F ||Yc^T Yc||_F) but never forms a
    d x d matrix, so it is cheap when d is large (e.g. 96,768 features).
    Computed in float64. Always lies in [-1, 1].
    """
    Xc = X.astype(np.float64) - X.astype(np.float64).mean(axis=0, keepdims=True)
    Yc = Y.astype(np.float64) - Y.astype(np.float64).mean(axis=0, keepdims=True)
    K = Xc @ Xc.T
    L = Yc @ Yc.T
    denom = np.linalg.norm(K, "fro") * np.linalg.norm(L, "fro")
    if denom == 0.0:  # a constant input has no variance to compare
        return 0.0
    return float(np.clip(np.sum(K * L) / denom, -1.0, 1.0))


def rdm(X: np.ndarray) -> np.ndarray:
    """Correlation distance matrix: 1 - Pearson r between rows of X.

    X: (n, d); returns (n, n).
    """
    n, d = X.shape
    Z = _zscore_rows(X)
    corr = np.clip((Z @ Z.T) / d, -1.0, 1.0)
    return 1.0 - corr


def rsa(X: np.ndarray, Y: np.ndarray) -> float:
    """Spearman correlation between upper-triangle RDM entries of X and Y."""
    iu = np.triu_indices(X.shape[0], k=1)
    return float(spearmanr(rdm(X)[iu], rdm(Y)[iu]).statistic)


def procrustes_map(Z_src: np.ndarray, Z_tgt: np.ndarray) -> np.ndarray:
    """Orthogonal Procrustes map R minimising ||Z_src R - Z_tgt||_F.

    Both inputs are centred and scaled to unit Frobenius norm first.
    Returns R of shape (d, d).
    """
    Zs = Z_src - Z_src.mean(axis=0, keepdims=True)
    Zt = Z_tgt - Z_tgt.mean(axis=0, keepdims=True)
    Zs = Zs / np.linalg.norm(Zs, "fro")
    Zt = Zt / np.linalg.norm(Zt, "fro")
    R, _ = orthogonal_procrustes(Zs, Zt)
    return R


def coral_map(Z_src: np.ndarray, Z_tgt: np.ndarray, eps: float = 1e-5) -> tuple:
    """CORAL alignment map between two sets of embeddings.

    Returns (A, mu_s, mu_t) with A = Cov_s^{-1/2} Cov_t^{1/2}, covariances
    regularised by eps * I and inverted/square-rooted via eigendecomposition.
    Apply the map as (Z - mu_s) @ A + mu_t.
    """
    d = Z_src.shape[1]
    mu_s = Z_src.mean(axis=0)
    mu_t = Z_tgt.mean(axis=0)
    Cs = np.cov(Z_src, rowvar=False) + eps * np.eye(d)
    Ct = np.cov(Z_tgt, rowvar=False) + eps * np.eye(d)
    es, Us = np.linalg.eigh(Cs)
    et, Ut = np.linalg.eigh(Ct)
    Cs_inv_half = (Us * (1.0 / np.sqrt(es))) @ Us.T
    Ct_half = (Ut * np.sqrt(et)) @ Ut.T
    A = Cs_inv_half @ Ct_half
    return A, mu_s, mu_t
