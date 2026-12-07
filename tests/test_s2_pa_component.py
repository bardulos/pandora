"""Componente PA (lib/secondo_stadio/pa_search.py) — parti pure + micro-training. REDESIGN
2026-07-03: spazio 8-dim (architettura cercata exp/n_layers/ratio/dropout + lr ristretto +
generazione delta/alpha), h1 derivato da exp (h1_from_config), mlp_fixed OPZIONALE (config-first
con fallback retro-compat), aggregate (mean−std su MCC_bal, sentinella), setup (niente
attack_split), dataset PA (2*batch pseudo 1:1), picklabilita', micro-training end-to-end."""
import math
import pickle

import numpy as np
import pytest

from lib.secondo_stadio import constants as C
from lib.secondo_stadio.pa_search import (REPORT_EXTRA_KEYS, aggregate,
                                          build_parent_args, define_space,
                                          make_pa_component, setup, train_one_seed)

MLP_FIXED = {"ratio": 0.9, "lr": 1e-3, "dropout": 0.1, "l2_reg": 1e-6}


class FakeTrial:
    def __init__(self, mode):
        self.mode = mode
        self.ranges = {}

    def _pick(self, low, high):
        return low if self.mode == "low" else (high if self.mode == "high" else (low + high) / 2)

    def suggest_int(self, name, low, high, **kw):
        self.ranges[name] = (low, high)
        return int(self._pick(low, high))

    def suggest_float(self, name, low, high, **kw):
        self.ranges[name] = (low, high)
        return float(self._pick(low, high))

    def suggest_categorical(self, name, choices):
        self.ranges[name] = tuple(choices)
        return choices[0] if self.mode == "low" else choices[-1]


@pytest.mark.parametrize("mode", ["low", "high", "mid"])
def test_define_space_bounds(mode):
    t = FakeTrial(mode)
    cfg = define_space(t)
    # 8 dim: architettura (exp/n_layers/ratio/dropout, intervalli di P1) + lr RISTRETTO + gen (delta/alpha)
    assert "h1" not in cfg                                            # h1 DERIVATO da exp, non campionato
    assert C.SUP_EXPANSION_LOW <= cfg["exp"] <= C.SUP_EXPANSION_HIGH
    assert cfg["n_layers"] in C.SUP_N_LAYERS
    assert C.SUP_RATIO_LOW <= cfg["ratio"] <= C.SUP_RATIO_HIGH
    assert C.SUP_DROPOUT_LOW <= cfg["dropout"] <= C.SUP_DROPOUT_HIGH
    assert C.PA_LR_LOW <= cfg["lr"] <= C.PA_LR_HIGH                   # lr ristretto (unico narrowing)
    assert 0.0 <= cfg["delta"] <= 1.0
    assert 1.0 <= cfg["alpha_lo"] <= 2.0      # mai pseudo-benigni
    assert 2.0 <= cfg["alpha_hi"] <= 5.0      # confine non banale
    assert t.ranges["exp"] == (C.SUP_EXPANSION_LOW, C.SUP_EXPANSION_HIGH)
    assert t.ranges["lr"] == (C.PA_LR_LOW, C.PA_LR_HIGH)
    assert t.ranges["alpha_lo"] == (C.ALPHA_LO_LOW, C.ALPHA_LO_HIGH)


def test_h1_from_config_exp_and_legacy():
    from lib.secondo_stadio.model import h1_from_config
    assert h1_from_config({"exp": 2.0}) == round(2.0 * C.PHI_DIM)     # 214: exp -> larghezza derivata
    assert h1_from_config({"h1": 200}) == 200                          # legacy/P1: h1 diretto


def test_build_parent_args_mlp_fixed_optional():
    # REDESIGN: la PA cerca ratio/lr/dropout -> mlp_fixed NON obbligatorio (nessun SystemExit)
    pa = build_parent_args({"cache_dir": "cd", "labels_val": "lv"})
    assert "mlp_fixed" not in pa
    assert pa["max_epochs"] == 100 and pa["patience"] == 15 and pa["batch"] == 512
    # se presente, fa da fallback (retro-compat loao/fp_mining)
    pa2 = build_parent_args({"cache_dir": "cd", "labels_val": "lv", "mlp_fixed": MLP_FIXED})
    assert pa2["mlp_fixed"]["lr"] == pytest.approx(1e-3)


def _row(seed, mccbal, filter_reason=None):
    return {"seed": seed, "mcc_bal": mccbal, "p_star": 99.0, "tau_clf": 0.5,
            "fpr": 0.01, "recall": 0.8, "auc_roc": 0.95, "mcc_fpr1": 0.7,
            "best_ap": 0.9, "best_epoch": 5, "n_epochs": 20,
            "filter_reason": filter_reason, "weights_path": None}


def test_aggregate_mean_minus_std_on_mccbal():
    rows = [_row(42, 0.90), _row(123, 0.94), _row(7, 0.86)]
    agg = aggregate(rows, {})
    arr = np.array([0.90, 0.94, 0.86])
    assert agg["objective"] == pytest.approx(arr.mean() - arr.std(ddof=0))
    assert agg["mccbal_mean"] == pytest.approx(arr.mean())
    assert agg["seed_last"] == 7
    assert agg["mccbal_last"] == pytest.approx(0.86)
    for k in REPORT_EXTRA_KEYS:
        assert k in agg, k


def test_aggregate_sentinel_and_filter():
    rows = [_row(42, float("nan"), filter_reason="non_learning")]
    agg = aggregate(rows, {})
    assert agg["objective"] == -1.0
    assert agg["n_genuine"] == 0
    assert math.isnan(agg["mccbal_mean"])
    mixed = [_row(42, 0.9), _row(123, 0.2, filter_reason="non_learning")]
    assert aggregate(mixed, {})["n_genuine"] == 1


def test_component_picklable_8_seeds_max_t_8():
    comp = make_pa_component()
    assert comp.seeds == list(C.SEEDS_PA)
    assert comp.resolved_max_t() == 8
    pickle.dumps(comp)


def test_setup_no_attack_split(phi_cache_dir):
    pa = build_parent_args({"cache_dir": str(phi_cache_dir),
                            "labels_val": str(phi_cache_dir / "val_Attack.npy"),
                            "mlp_fixed": MLP_FIXED, "es_n_attacks": 15})
    shared = setup(pa)
    assert "att_train" not in shared            # il PA non spartisce gli attacchi
    assert len(shared["ben_train_abs"]) == 160
    assert len(shared["ben_sel_abs"]) == 40
    assert len(shared["att_es"]) == 15
    assert len(shared["att_pos"]) == 100        # attacchi COMPLETI per la valutazione finale
    assert shared["prevalence_sel"] == pytest.approx(15 / 55)


def test_pa_train_ds_shapes_and_determinism(phi_cache_dir):
    from lib.secondo_stadio.pa_search import _make_pa_train_ds
    pa = build_parent_args({"cache_dir": str(phi_cache_dir),
                            "labels_val": str(phi_cache_dir / "val_Attack.npy"),
                            "mlp_fixed": MLP_FIXED})
    shared = setup(pa)
    ds1, steps = _make_pa_train_ds(shared["Zs"], shared["R"], shared["ben_train_abs"],
                                   batch=32, seed=42, delta=0.5, alpha_lo=1.2, alpha_hi=3.0)
    ds2, _ = _make_pa_train_ds(shared["Zs"], shared["R"], shared["ben_train_abs"],
                               batch=32, seed=42, delta=0.5, alpha_lo=1.2, alpha_hi=3.0)
    assert steps == len(shared["ben_train_abs"]) // 32
    x1, y1 = next(iter(ds1.take(1).as_numpy_iterator()))
    x2, y2 = next(iter(ds2.take(1).as_numpy_iterator()))
    assert x1.shape == (64, C.PHI_DIM)          # batch effettivo 2x: 32 reali + 32 pseudo
    assert y1.sum() == 32                        # rapporto 1:1
    np.testing.assert_array_equal(x1, x2)        # determinismo dato il seme
    np.testing.assert_array_equal(y1, y2)


def test_train_one_seed_micro_end_to_end(phi_cache_dir, tmp_path):
    """Micro-training reale del PA (TF, 2 epoche): struttura del risultato, non i valori."""
    pa = build_parent_args({"cache_dir": str(phi_cache_dir),
                            "labels_val": str(phi_cache_dir / "val_Attack.npy"),
                            "mlp_fixed": MLP_FIXED, "es_n_attacks": 15,
                            "max_epochs": 2, "batch": 32})
    shared = setup(pa)
    config = {"h1": 8, "n_layers": 2, "delta": 0.5, "alpha_lo": 1.2, "alpha_hi": 3.0}
    res = train_one_seed(config, 42, shared, pa, tmp_path / "w")
    assert -1.0 <= res["mcc_bal"] <= 1.0
    assert res["p_star"] in C.P_GRID
    assert 0.0 <= res["auc_roc"] <= 1.0
    assert res["n_epochs"] == 2
    assert res["filter_reason"] is None          # min_epochs default > 2
    assert res["weights_path"] is None           # save_weights off di default


def test_train_one_seed_config_first_no_mlp_fixed(phi_cache_dir, tmp_path):
    """Nuovo path CONFIG-FIRST (redesign): la PA porta ratio/lr/dropout nel config, exp deriva h1,
    NESSUN mlp_fixed. Micro-training reale (2 epoche): struttura del risultato."""
    pa = build_parent_args({"cache_dir": str(phi_cache_dir),
                            "labels_val": str(phi_cache_dir / "val_Attack.npy"),
                            "es_n_attacks": 15, "max_epochs": 2, "batch": 32})
    assert "mlp_fixed" not in pa
    shared = setup(pa)
    config = {"exp": 1.5, "n_layers": 2, "ratio": 0.6, "dropout": 0.1, "lr": 5e-4,
              "delta": 0.5, "alpha_lo": 1.2, "alpha_hi": 3.0}
    res = train_one_seed(config, 42, shared, pa, tmp_path / "w")
    assert -1.0 <= res["mcc_bal"] <= 1.0
    assert res["n_epochs"] == 2
