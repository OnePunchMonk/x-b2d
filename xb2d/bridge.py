"""Cross-session bridges on EEG features (Phase 2 proxy, see docs/PHASE_PLAN.md).

Source = sessions 1-2, target = sessions 3-4 (same 200 test concepts). Each domain is
centred on its own mean, then projected onto a PCA basis fitted on the source.
Procrustes is calibrated on a random half of the concepts (paired class means) and
evaluated on the other half, so the reported numbers are on unseen concepts.
CORAL is unsupervised (trial-level moments, no labels).
"""

from __future__ import annotations

import numpy as np

from .metrics import coral_map, identification_accuracy, procrustes_map


def pca_basis(X: np.ndarray, k: int) -> np.ndarray:
    """Top-k principal axes of centred X (n, F) -> (F, k), via SVD of the small Gram."""
    Xc = X - X.mean(axis=0, keepdims=True)
    gram = Xc @ Xc.T  # (n, n), cheap when n << F
    vals, vecs = np.linalg.eigh(gram)
    order = np.argsort(vals)[::-1][:k]
    vals, vecs = vals[order], vecs[:, order]
    basis = Xc.T @ vecs / np.sqrt(np.maximum(vals, 1e-12))
    return basis.astype(np.float32)


def class_means(F: np.ndarray, y: np.ndarray, classes: np.ndarray) -> np.ndarray:
    return np.stack([F[y == c].mean(axis=0) for c in classes])


def bridge_report(F_src, y_src, F_tgt, y_tgt, k: int = 64, seed: int = 0) -> dict:
    classes = np.intersect1d(np.unique(y_src), np.unique(y_tgt))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(classes))
    calib, held = classes[perm[: len(classes) // 2]], classes[perm[len(classes) // 2 :]]

    mu_s = F_src.mean(axis=0, keepdims=True)
    mu_t = F_tgt.mean(axis=0, keepdims=True)
    Xs = (F_src - mu_s).astype(np.float32)  # float32: features can be ~1e5 wide
    Xt = (F_tgt - mu_t).astype(np.float32)
    basis = pca_basis(Xs, k)
    Ps = (Xs @ basis).astype(np.float64)
    Pt = (Xt @ basis).astype(np.float64)
    del Xs, Xt

    def grouped(P, y, cls):
        """(n_cls, n_reps, k), truncated to the smallest rep count so classes stack."""
        groups = [P[y == c] for c in cls]
        n = min(len(g) for g in groups)
        return np.stack([g[:n] for g in groups])

    templ_src = class_means(Ps, y_src, held)
    tgt_held = grouped(Pt, y_tgt, held)
    out = {"n_classes_held_out": int(len(held)), "n_classes_calibration": int(len(calib)), "k": k}
    out["no_bridge"] = identification_accuracy(templ_src, tgt_held)

    # Procrustes: fitted on calibration concepts, applied to held-out target trials
    R = procrustes_map(class_means(Ps, y_src, calib), class_means(Pt, y_tgt, calib))
    out["procrustes"] = identification_accuracy(templ_src, tgt_held @ R.T)

    # CORAL: moments of the whole source and target clouds, no labels used
    A, m_s, m_t = coral_map(Ps, Pt)
    coral_back = np.linalg.inv(A)
    tgt_coral = (tgt_held - m_t) @ coral_back + m_s
    out["coral"] = identification_accuracy(templ_src, tgt_coral)
    out["chance"] = 1.0 / len(held)
    return out
