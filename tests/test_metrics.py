import numpy as np
import pytest

from xb2d.metrics import (
    coral_map,
    identification_accuracy,
    linear_cka,
    procrustes_map,
    rsa,
    split_half_identification,
)


def test_identification_perfect_when_trials_equal_templates():
    rng = np.random.default_rng(0)
    templates = rng.standard_normal((20, 64))
    trials = np.repeat(templates[:, None, :], 5, axis=1)
    assert identification_accuracy(templates, trials) == 1.0


def test_identification_near_chance_for_random_data():
    rng = np.random.default_rng(1)
    templates = rng.standard_normal((50, 128))
    trials = rng.standard_normal((50, 20, 128))
    assert identification_accuracy(templates, trials) < 0.05


def test_split_half_high_for_clean_signal():
    rng = np.random.default_rng(2)
    signal = rng.standard_normal((30, 1, 64))
    X = signal + 0.1 * rng.standard_normal((30, 16, 64))
    assert split_half_identification(X, seed=0) > 0.9


def test_cka_is_one_for_identical_and_rotated_inputs():
    rng = np.random.default_rng(3)
    X = rng.standard_normal((100, 16))
    Q, _ = np.linalg.qr(rng.standard_normal((16, 16)))
    assert linear_cka(X, X) == pytest.approx(1.0, abs=1e-6)
    assert linear_cka(X, X @ Q) == pytest.approx(1.0, abs=1e-6)


def test_rsa_is_one_for_identical_inputs():
    rng = np.random.default_rng(4)
    X = rng.standard_normal((40, 32))
    assert rsa(X, X) == pytest.approx(1.0, abs=1e-9)


def test_procrustes_recovers_known_rotation():
    rng = np.random.default_rng(5)
    Zs = rng.standard_normal((200, 12))
    Q, _ = np.linalg.qr(rng.standard_normal((12, 12)))
    Zt = Zs @ Q
    R = procrustes_map(Zs, Zt)
    Zs_c = Zs - Zs.mean(axis=0)
    Zt_c = Zt - Zt.mean(axis=0)
    Zs_c /= np.linalg.norm(Zs_c)
    Zt_c /= np.linalg.norm(Zt_c)
    assert np.allclose(Zs_c @ R, Zt_c, atol=1e-6)


def test_coral_matches_target_moments():
    rng = np.random.default_rng(6)
    src = rng.standard_normal((5000, 8)) * np.array([1, 2, 3, 1, 1, 0.5, 1, 2]) + 1.0
    tgt = rng.standard_normal((5000, 8)) * 4.0 - 2.0
    A, mu_s, mu_t = coral_map(src, tgt)
    aligned = (src - mu_s) @ A + mu_t
    assert np.allclose(aligned.mean(axis=0), tgt.mean(axis=0), atol=1e-6)
    assert np.allclose(np.cov(aligned, rowvar=False), np.cov(tgt, rowvar=False), atol=0.05)


def test_cka_dual_form_matches_primal_and_is_bounded():
    rng = np.random.default_rng(7)
    X = rng.standard_normal((30, 12))
    Y = rng.standard_normal((30, 9))
    Xc = X - X.mean(axis=0)
    Yc = Y - Y.mean(axis=0)
    primal = np.linalg.norm(Yc.T @ Xc, "fro") ** 2 / (
        np.linalg.norm(Xc.T @ Xc, "fro") * np.linalg.norm(Yc.T @ Yc, "fro")
    )
    assert linear_cka(X, Y) == pytest.approx(primal, abs=1e-9)
    for _ in range(20):
        A = rng.standard_normal((20, 5)) * rng.uniform(0.1, 10)
        B = rng.standard_normal((20, 300))
        assert -1e-9 <= linear_cka(A, B) <= 1 + 1e-9
