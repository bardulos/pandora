"""Test WP-3a — statistiche latenti pure di tools/dae_latent_history.py (no TF).

Pattern repo: sys.path.insert(tools) + import delle sole funzioni pure numpy."""
import sys
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
_TOOL = Path(__file__).resolve().parent.parent / "tools" / "dae_latent_history.py"
if not _TOOL.exists():
    pytest.skip(f"fuori dal perimetro pubblicato: {_TOOL.name}", allow_module_level=True)

from dae_latent_history import (  # noqa: E402
    build_probes,
    column_permute,
    dist_ratio,
    fisher_and_auc,
    participation_ratio_and_pca95,
)


# ---------------------------------------------------------------- fisher_and_auc
def test_nuvole_identiche_auc_mezzo_fisher_zero():
    rng = np.random.default_rng(0)
    z = rng.normal(size=(2000, 16))
    fisher, auc = fisher_and_auc(z, z.copy())
    assert fisher < 1e-6
    assert abs(auc - 0.5) < 0.05


def test_nuvole_separate_auc_uno():
    rng = np.random.default_rng(0)
    z0 = rng.normal(0.0, 1.0, size=(1000, 8))
    z1 = rng.normal(20.0, 1.0, size=(1000, 8))
    fisher, auc = fisher_and_auc(z0, z1)
    assert fisher > 10.0
    assert auc > 0.999


def test_centroidi_coincidenti_degeneri():
    # centroidi identici (w=0): il fallback dichiarato è (0, 0.5), niente NaN
    z0 = np.zeros((10, 4))
    z1 = np.zeros((12, 4))
    fisher, auc = fisher_and_auc(z0, z1)
    assert (fisher, auc) == (0.0, 0.5)


@settings(max_examples=100, deadline=None)
@given(st.integers(min_value=2, max_value=64), st.integers(min_value=2, max_value=12),
       st.integers(min_value=0, max_value=10_000))
def test_fuzz_fisher_auc_finiti_e_limitati(n, d, seed):
    rng = np.random.default_rng(seed)
    z0 = rng.normal(size=(n, d))
    z1 = rng.normal(size=(n, d)) + rng.normal(0, 2)
    fisher, auc = fisher_and_auc(z0, z1)
    assert np.isfinite(fisher) and fisher >= 0.0
    assert 0.0 <= auc <= 1.0


# ---------------------------------------------------------------- participation ratio / PCA95
def test_pr_isotropo_vale_d():
    rng = np.random.default_rng(0)
    z = rng.normal(size=(20000, 6))
    pr, k95 = participation_ratio_and_pca95(z)
    assert 5.5 < pr <= 6.05     # gaussiana isotropa: PR ~ d
    assert k95 == 6             # varianza uniforme: servono tutte le componenti


def test_pr_una_direzione_vale_uno():
    rng = np.random.default_rng(0)
    base = rng.normal(size=(5000, 1))
    z = np.repeat(base, 8, axis=1)  # rango 1
    pr, k95 = participation_ratio_and_pca95(z)
    assert pr < 1.05
    assert k95 == 1


def test_pr_degenerato_zero():
    pr, k95 = participation_ratio_and_pca95(np.zeros((100, 5)))
    assert (pr, k95) == (0.0, 0)


@settings(max_examples=100, deadline=None)
@given(st.integers(min_value=3, max_value=200), st.integers(min_value=1, max_value=16),
       st.integers(min_value=0, max_value=10_000))
def test_fuzz_pr_fra_1_e_d(n, d, seed):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n, d))
    pr, k95 = participation_ratio_and_pca95(z)
    assert 0.999 <= pr <= d + 1e-6
    assert 1 <= k95 <= d


# ---------------------------------------------------------------- dist_ratio / column_permute
def test_dist_ratio_identita_vale_uno():
    rng = np.random.default_rng(0)
    z = rng.normal(size=(1000, 4))
    assert abs(dist_ratio(z, z.copy()) - 1.0) < 1e-9


def test_dist_ratio_perturbati_lontani_maggiore_di_uno():
    rng = np.random.default_rng(0)
    z = rng.normal(size=(1000, 4))
    assert dist_ratio(z, z + 10.0) > 2.0


def test_column_permute_preserva_le_marginali():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(500, 7)).astype(np.float32)
    xp = column_permute(x, np.random.default_rng(1))
    for j in range(x.shape[1]):
        assert np.array_equal(np.sort(x[:, j]), np.sort(xp[:, j]))
    assert not np.array_equal(x, xp)


# ---------------------------------------------------------------- build_probes (determinismo)
def test_build_probes_deterministico_e_forme():
    rng = np.random.default_rng(3)
    val_x = rng.normal(size=(5000, 91)).astype(np.float32)
    val_y = (rng.random(5000) < 0.3).astype(np.int8)
    p1 = build_probes(val_x, val_y, probe_size=200, sigma=0.15)
    p2 = build_probes(val_x, val_y, probe_size=200, sigma=0.15)
    assert sorted(p1.keys()) == ["ben", "n05", "n10", "n20", "open"]
    for k in p1:
        assert p1[k].shape == (200, 91)
        assert p1[k].dtype == np.float32
        assert np.array_equal(p1[k], p2[k])    # stesso PROBE_SEED → probe identici
    # i probe benigni provengono SOLO da righe con y==0
    ben_rows = val_x[val_y == 0]
    for row in p1["ben"][:20]:
        assert (ben_rows == row).all(axis=1).any()
