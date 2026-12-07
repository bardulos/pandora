"""Test di lib/search/shortlist.py — dimensionamento della rosa (PCS).

Funzioni pure: pooled_sigma e smallest_K sono deterministiche; pcs_curve usa un RNG
passato esplicitamente (riproducibile a parità di seme).
"""
import math

import numpy as np
import pytest

from lib.search.shortlist import (pcs_curve, pcs_curve_bayes, pcs_curve_paired,
                                  pooled_sigma, seeds_for_target_K, smallest_K,
                                  variance_homogeneity)


def test_pooled_sigma_formula():
    stds = [0.01, 0.02, 0.03]
    sigma, se, nu = pooled_sigma(stds, n_seed=6)
    var_mle = float(np.mean(np.asarray(stds) ** 2))
    exp_sigma = math.sqrt((6 / 5) * var_mle)        # correzione ddof n/(n-1)
    assert sigma == pytest.approx(exp_sigma)
    assert se == pytest.approx(exp_sigma / math.sqrt(6))
    assert nu == 3 * 5                               # N*(n_seed-1)


def test_pooled_sigma_unbiased_vs_mle():
    # sigma combinata > sigma MLE del fattore sqrt(n/(n-1))
    stds = [0.015] * 10
    sigma, _, _ = pooled_sigma(stds, n_seed=6)
    sigma_mle = math.sqrt(float(np.mean(np.asarray(stds) ** 2)))
    assert sigma == pytest.approx(sigma_mle * math.sqrt(6 / 5))


def test_pooled_sigma_rejects_bad_input():
    with pytest.raises(ValueError):
        pooled_sigma([], 6)
    with pytest.raises(ValueError):
        pooled_sigma([0.01], 1)


def test_smallest_K_basic():
    curve = {3: 0.20, 4: 0.50, 5: 0.95, 6: 0.99}
    assert smallest_K(curve, 0.95) == 5
    assert smallest_K(curve, 0.99) == 6
    assert smallest_K(curve, 0.40) == 4
    assert smallest_K(curve, 0.999) == 6   # nessuno raggiunge -> max(K)


def test_pcs_curve_full_set_is_certain():
    # con K=N le vere top-t sono sempre contenute -> PCS=1
    rng = np.random.default_rng(0)
    means = np.array([0.95, 0.94, 0.93, 0.90, 0.80])
    curve = pcs_curve(means, se=0.01, t=3, draws=2000, rng=rng)
    assert curve[5] == 1.0
    assert set(curve) == {3, 4, 5}


def test_pcs_curve_monotone_and_bounded():
    rng = np.random.default_rng(1)
    means = np.sort(rng.uniform(0.80, 0.95, size=12))[::-1]
    curve = pcs_curve(means, se=0.02, t=3, draws=5000, rng=rng)
    vals = [curve[K] for K in sorted(curve)]
    assert all(0.0 <= v <= 1.0 for v in vals)
    assert all(b >= a - 1e-9 for a, b in zip(vals, vals[1:]))   # non decrescente in K


def test_pcs_curve_reproducible_with_seed():
    means = np.array([0.95, 0.94, 0.93, 0.90, 0.80, 0.70])
    c1 = pcs_curve(means, 0.01, 3, 3000, np.random.default_rng(42))
    c2 = pcs_curve(means, 0.01, 3, 3000, np.random.default_rng(42))
    assert c1 == c2


def test_pcs_higher_se_needs_larger_K():
    # più rumore -> per la stessa confidenza serve una rosa più grande
    means = np.linspace(0.95, 0.80, 15)
    lo = pcs_curve(means, se=0.005, t=3, draws=8000, rng=np.random.default_rng(7))
    hi = pcs_curve(means, se=0.03, t=3, draws=8000, rng=np.random.default_rng(7))
    assert smallest_K(hi, 0.95) >= smallest_K(lo, 0.95)


def _matrix(n_cfg, n_seed, seed, spread=0.05, seed_noise=0.02):
    rng = np.random.default_rng(seed)
    true = np.linspace(0.95, 0.95 - spread, n_cfg)[:, None]
    return true + seed_noise * rng.standard_normal((n_cfg, n_seed))


def test_pcs_paired_full_set_and_monotone():
    A = _matrix(12, 6, seed=3)
    curve = pcs_curve_paired(A, t=3, draws=5000, rng=np.random.default_rng(0))
    assert set(curve) == set(range(3, 13))
    assert curve[12] == 1.0                         # K=N contiene sempre
    vals = [curve[K] for K in sorted(curve)]
    assert all(0.0 <= v <= 1.0 for v in vals)
    assert all(b >= a - 1e-9 for a, b in zip(vals, vals[1:]))


def test_pcs_paired_reproducible():
    A = _matrix(10, 6, seed=5)
    c1 = pcs_curve_paired(A, 3, 4000, np.random.default_rng(1))
    c2 = pcs_curve_paired(A, 3, 4000, np.random.default_rng(1))
    assert c1 == c2


def test_pcs_paired_chunking_invariant():
    # il chunking non deve cambiare il risultato (stesso seme, stesse estrazioni)
    A = _matrix(9, 6, seed=8)
    c_small = pcs_curve_paired(A, 3, 6000, np.random.default_rng(2), chunk=1000)
    c_big = pcs_curve_paired(A, 3, 6000, np.random.default_rng(2), chunk=6000)
    assert c_small == c_big


def test_pcs_bayes_full_set_monotone_reproducible():
    A = _matrix(11, 6, seed=4)
    c1 = pcs_curve_bayes(A, t=3, draws=5000, rng=np.random.default_rng(0))
    c2 = pcs_curve_bayes(A, t=3, draws=5000, rng=np.random.default_rng(0))
    assert c1 == c2                                  # riproducibile a seme fisso
    assert c1[11] == 1.0                             # K=N contiene sempre
    vals = [c1[K] for K in sorted(c1)]
    assert all(0.0 <= v <= 1.0 for v in vals)
    assert all(b >= a - 1e-9 for a, b in zip(vals, vals[1:]))


def test_bayes_variance_underdispersed():
    # la varianza della media del bootstrap bayesiano è s^2/(n+1), sotto-dispersa di
    # (n+1)/(n-1) rispetto alla varianza frequentista s^2/(n-1) (verifica empirica)
    rng = np.random.default_rng(0)
    x = rng.normal(0.9, 0.03, size=6)
    n = 6
    W = rng.dirichlet(np.ones(n), size=200000)
    var_emp = (x @ W.T).var()
    assert var_emp == pytest.approx(x.var() / (n + 1), rel=0.05)


def test_seeds_for_target_K_monotone_and_reproducible():
    means = np.linspace(0.95, 0.80, 20)
    sigma = 0.02
    # target = N (sempre contenuto) -> 1 seme basta
    assert seeds_for_target_K(means, sigma, 3, 0.95, len(means), 6000, seed=0) == 1
    # un K_target più stretto richiede più semi di uno più largo
    n_tight = seeds_for_target_K(means, sigma, 3, 0.95, 5, 8000, seed=1)
    n_loose = seeds_for_target_K(means, sigma, 3, 0.95, 10, 8000, seed=1)
    assert n_tight >= n_loose
    # riproducibile a seme fisso
    assert (seeds_for_target_K(means, sigma, 3, 0.95, 6, 6000, seed=2)
            == seeds_for_target_K(means, sigma, 3, 0.95, 6, 6000, seed=2))


def test_seeds_for_target_K_unreachable():
    # con medie tutte uguali (nessun segnale) nessun n riduce la shortlist sotto N
    means = np.full(12, 0.9)
    assert seeds_for_target_K(means, 0.02, 3, 0.95, 5, 4000, seed=0, n_max=50) is None


def test_variance_homogeneity_detects_heterogeneity():
    rng = np.random.default_rng(11)
    homo = rng.normal(0.9, 0.02, size=(20, 6))
    _, p_homo = variance_homogeneity(homo)
    hetero = np.vstack([rng.normal(0.9, 0.005, size=(10, 6)),
                        rng.normal(0.9, 0.08, size=(10, 6))])
    _, p_het = variance_homogeneity(hetero)
    assert p_homo > 0.05            # varianze uguali -> non rifiuta
    assert p_het < 0.05             # varianze diverse -> rifiuta
