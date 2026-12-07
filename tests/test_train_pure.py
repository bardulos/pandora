"""A5 — pure functions of the label-free chain of train.py (without TensorFlow: TF is lazy in the
training functions, so `import train` does not load it). They cover EntropyStop, pseudo
generation, 3-pool split with clamps and guard-rail, BCE, mining auto-stop."""
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import train


# ---- EntropyStop (pure functions) ----

def test_compute_loss_entropy_scale_invariant_and_nonneg():
    v = np.array([1.0, 2.0, 3.0, 4.0])
    h = train.compute_loss_entropy(v)
    assert h >= 0.0
    assert train.compute_loss_entropy(v * 1000.0) == pytest.approx(h)   # scale invariant
    assert train.compute_loss_entropy(np.zeros(5)) == 0.0


def test_entropystop_select_stops_on_patience():
    # entropy that goes down and then up again: the stop is at the minimum, not at the end
    hist = [10.0, 8.0, 6.0, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0]
    ep = train.entropystop_select(hist, k=3, r_down=0.01)
    assert 0 <= ep < len(hist)
    assert hist[ep] == min(hist)


# ---- pseudo-anomaly generation ----

def test_generate_fakes_shape_dtype_determinism():
    rng = lambda: np.random.default_rng(0)
    Zs = np.random.default_rng(1).standard_normal((50, 16)).astype(np.float32)
    R = np.random.default_rng(2).standard_normal((50, 91)).astype(np.float32)
    a = train.generate_fakes_typed(Zs, R, rng(), **train.PA_GEN_TRAIN)
    b = train.generate_fakes_typed(Zs, R, rng(), **train.PA_GEN_TRAIN)
    assert a.shape == (50, 107) and a.dtype == np.float32
    assert np.array_equal(a, b)                                             # determinism given the seed


def test_radial_never_shrinks_residual():
    """alpha_lo >= 1 -> the radial branch INFLATES the residual (never inside the support): with delta=1
    all radial, ||fake_r|| >= alpha_lo * ||R||."""
    Zs = np.random.default_rng(1).standard_normal((100, 16)).astype(np.float32)
    R = np.random.default_rng(2).standard_normal((100, 91)).astype(np.float32) + 2.0
    out = train.generate_fakes_typed(Zs, R, np.random.default_rng(0),
                                     delta=1.0, alpha_lo=1.5, alpha_hi=2.0)
    assert np.allclose(out[:, :16], Zs)                                     # latent preserved
    nr_fake = np.linalg.norm(out[:, 16:], axis=1)
    nr_orig = np.linalg.norm(R, axis=1)
    assert np.all(nr_fake >= 1.5 * nr_orig - 1e-4)


def test_swap_takes_another_residual():
    """delta=0 -> all swaps: latent preserved, residual = that of another row."""
    Zs = np.arange(20 * 16, dtype=np.float32).reshape(20, 16)
    R = (np.arange(20 * 91, dtype=np.float32).reshape(20, 91)) * 1000.0
    out = train.generate_fakes_typed(Zs, R, np.random.default_rng(3), delta=0.0,
                                     alpha_lo=1.5, alpha_hi=2.0)
    assert np.allclose(out[:, :16], Zs)
    for i in range(20):
        assert any(np.allclose(out[i, 16:], R[j]) for j in range(20) if j != i)


# ---- 3-pool split (N1) ----

def test_partition_disjoint_and_covers():
    idx_g, idx_m, idx_s = train.partition_pools(150_000, np.random.default_rng(0))
    assert len(idx_g) + len(idx_m) + len(idx_s) == 150_000
    all_idx = np.concatenate([idx_g, idx_m, idx_s])
    assert len(np.unique(all_idx)) == 150_000                               # disjoint, cover everything
    # at 150k the minimum clamps bite: monitor 30k, select 50k, gradient 70k
    assert len(idx_m) == 30_000 and len(idx_s) == 50_000 and len(idx_g) == 70_000


def test_partition_clamps_max_on_large_dataset():
    idx_g, idx_m, idx_s = train.partition_pools(3_000_000, np.random.default_rng(0))
    assert len(idx_m) == 200_000 and len(idx_s) == 355_000                  # canonical CSE MAX clamps
    assert len(idx_g) == 3_000_000 - 200_000 - 355_000


def test_partition_guardrail_small_dataset():
    """Below threshold (--force): the guard-rail guarantees a gradient pool >= 10% of the total."""
    idx_g, idx_m, idx_s = train.partition_pools(80_000, np.random.default_rng(0))
    assert len(idx_g) >= 8_000                                              # non-degenerate gradient pool
    assert len(idx_g) + len(idx_m) + len(idx_s) == 80_000


# ---- BCE + mining auto-stop ----

def test_bce_known_value():
    assert train.bce([1, 0], [0.5, 0.5]) == pytest.approx(-np.log(0.5))


def test_should_stop_mining():
    assert train.should_stop_mining(0.9005, 0.9000)                        # gain < k_min
    assert not train.should_stop_mining(0.95, 0.90)                        # large gain
    assert train.should_stop_mining(0.88, 0.90)                            # degradation


def test_n2_select_best_seed(tmp_path):
    """N2 — the production seed selection picks the minimum monitor FPR Mod A (tie-break B)."""
    import json
    import main as menu
    data = {"lan_seed42": (0.020, 0.05), "lan_seed43": (0.008, 0.06), "lan_seed44": (0.008, 0.04)}
    dirs = []
    for name, (a, b) in data.items():
        d = tmp_path / name
        d.mkdir()
        (d / "train_report.json").write_text(json.dumps({"fpr_monitor": {"A": a, "B": b}}))
        dirs.append(d)
    # seed43 and seed44 tie on A (0.008); seed44 wins for the lower B (tie-break)
    assert menu._select_best_seed(dirs) == "lan_seed44"


def _prepara_semi(tmp_path, nomi):
    import main as menu
    modelli = tmp_path / "models"
    (modelli / "experimental").mkdir(parents=True)
    (modelli / "production").mkdir(parents=True)
    outs = []
    for name in nomi:
        d = modelli / "experimental" / name
        d.mkdir()
        (d / "dae.npz").write_text("x")          # dummy content
        outs.append(d)
    return menu, modelli, outs


def test_promuovi_sposta_vincitore_e_pulisce_su_si(tmp_path, monkeypatch):
    """The promotion ALWAYS moves the winner to production/<name>; with ask_yesno=YES the losing
    seeds are deleted."""
    menu, modelli, outs = _prepara_semi(tmp_path, ("lan_seed42", "lan_seed43", "lan_seed44"))
    monkeypatch.setattr(menu, "MODELLI", modelli)
    monkeypatch.setattr(menu, "ask_yesno", lambda *a, **k: True)
    menu._promuovi_e_pulisci("lan_seed44", "lan", outs)
    assert (modelli / "production" / "lan" / "dae.npz").exists()          # promoted with the base name
    assert not (modelli / "experimental" / "lan_seed44").exists()         # moved, not copied
    assert not (modelli / "experimental" / "lan_seed42").exists()         # losers deleted
    assert not (modelli / "experimental" / "lan_seed43").exists()


def test_promuovi_conserva_i_perdenti_su_no(tmp_path, monkeypatch):
    """With ask_yesno=NO the losing seeds stay; the winner is promoted anyway."""
    menu, modelli, outs = _prepara_semi(tmp_path, ("lan_seed42", "lan_seed44"))
    monkeypatch.setattr(menu, "MODELLI", modelli)
    monkeypatch.setattr(menu, "ask_yesno", lambda *a, **k: False)
    menu._promuovi_e_pulisci("lan_seed44", "lan", outs)
    assert (modelli / "production" / "lan" / "dae.npz").exists()          # promoted anyway
    assert (modelli / "experimental" / "lan_seed42").exists()             # loser kept


@settings(max_examples=40, deadline=None)
@given(st.integers(120_000, 5_000_000))
def test_fuzz_partition_always_valid(n):
    idx_g, idx_m, idx_s = train.partition_pools(n, np.random.default_rng(n))
    assert len(idx_g) + len(idx_m) + len(idx_s) == n
    assert len(idx_g) > 0 and len(idx_m) > 0 and len(idx_s) > 0
    assert len(np.unique(np.concatenate([idx_g, idx_m, idx_s]))) == n


# ---- subsample_rows (--max-rows: cap rows at the deploy scale) ----

def test_subsample_rows_deterministic_sorted_seed_independent():
    X = np.arange(1000 * 3).reshape(1000, 3).astype(np.float32)
    out = train.subsample_rows(X, 100)
    assert out.shape == (100, 3)
    assert np.array_equal(out, train.subsample_rows(X, 100))            # deterministic
    idx = np.sort(np.random.default_rng(0).choice(1000, 100, replace=False))
    assert np.array_equal(out, X[idx])                                  # recipe = sort(rng(0).choice)
    assert np.all(np.diff(out[:, 0]) > 0)                              # order preserved (sort)


def test_subsample_rows_no_cap():
    X = np.arange(50 * 3).reshape(50, 3).astype(np.float32)
    assert train.subsample_rows(X, 100) is X                           # n <= max_rows -> unchanged
    assert train.subsample_rows(X, 0) is X                             # 0 = no cap
