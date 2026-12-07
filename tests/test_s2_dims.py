"""Propagazione delle dimensioni phi nel pilastro secondo_stadio: PHI_DIM=107 (16+91)
attraversa costanti, generatori e builder MLP senza hardcoding residui (il legacy era
a 97=6+91: ogni dimensione passa da constants)."""
import numpy as np

from lib.secondo_stadio import constants as C
from lib.secondo_stadio.generators import generate_fakes_typed, make_radial, make_swap
from lib.utils import N_FEATURES


def test_phi_dim_is_16_plus_91():
    assert C.Z_DIM == 16
    assert C.R_DIM == N_FEATURES == 91
    assert C.PHI_DIM == 107


def test_prevalence_reference_constants():
    # prevalenza di RIFERIMENTO (nativa del val): N_A = n_val - n_benign_val (cache 569)
    assert C.N_B == 1_775_098
    assert C.N_A == 1_046_755
    assert abs(C.PI_REF - C.N_A / (C.N_A + C.N_B)) < 1e-12


def test_seeds_pa_no_collision_with_dae_extra():
    from lib.dae.constants import SEEDS, SEEDS_EXTRA
    assert len(C.SEEDS_PA) == 8
    assert C.SEEDS_PA[:6] == list(SEEDS)
    assert not set(C.SEEDS_PA[6:]) & set(SEEDS_EXTRA)
    assert not set(C.SEEDS_PA_EXTRA) & set(C.SEEDS_PA)
    assert not set(C.SEEDS_PA_EXTRA) & set(SEEDS_EXTRA)


def _pool(n=6, rng=None):
    rng = rng or np.random.default_rng(0)
    Zs = rng.normal(size=(n, C.Z_DIM)).astype(np.float32)
    Rw = rng.normal(size=(n, C.R_DIM)).astype(np.float32)
    return Zs, Rw


def test_generators_emit_phi_dim():
    Zs, Rw = _pool()
    rng = np.random.default_rng(1)
    assert make_swap(0, Zs, Rw, rng).shape == (C.PHI_DIM,)
    assert make_radial(0, Zs, Rw, rng, 1.5, 2.5).shape == (C.PHI_DIM,)
    out, is_radial = generate_fakes_typed(Zs, Rw, rng, 0.5, 1.5, 2.5)
    assert out.shape == (len(Zs), C.PHI_DIM)
    assert is_radial.shape == (len(Zs),)
