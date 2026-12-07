"""Componente ceiling (lib/secondo_stadio/sup_search.py) — parti PURE, senza training TF:
spazio 5-dim (bounds/tipi), aggregate (mean−std ddof=0, filtro non-apprendimento, sentinella
−1, chiavi extra complete), build_parent_args (default GATE A), setup su cache sintetica,
_make_train_ds (determinismo e forma dei batch), picklabilita' del componente."""
import math
import pickle

import numpy as np
import pytest

from lib.secondo_stadio import constants as C
from lib.secondo_stadio.sup_search import (REPORT_EXTRA_KEYS, aggregate,
                                           build_parent_args, define_space,
                                           make_sup_component, setup)


class FakeTrial:
    """Trial Optuna fittizio: low/high/midpoint + registrazione dei range richiesti."""
    def __init__(self, mode):
        self.mode = mode
        self.ranges = {}
        self.kwargs = {}

    def _pick(self, low, high):
        if self.mode == "low":
            return low
        if self.mode == "high":
            return high
        return (low + high) / 2

    def suggest_int(self, name, low, high, **kw):
        self.ranges[name] = (low, high)
        self.kwargs[name] = kw
        return int(self._pick(low, high))

    def suggest_float(self, name, low, high, **kw):
        self.ranges[name] = (low, high)
        self.kwargs[name] = kw
        return float(self._pick(low, high))

    def suggest_categorical(self, name, choices):
        self.ranges[name] = tuple(choices)
        return choices[0] if self.mode == "low" else choices[-1]


@pytest.mark.parametrize("mode", ["low", "high", "mid"])
def test_define_space_bounds(mode):
    t = FakeTrial(mode)
    cfg = define_space(t)
    assert cfg["n_layers"] in C.SUP_N_LAYERS
    assert C.SUP_H1_LOW <= cfg["h1"] <= C.SUP_H1_HIGH
    assert C.SUP_RATIO_LOW <= cfg["ratio"] <= C.SUP_RATIO_HIGH
    assert C.SUP_LR_LOW <= cfg["lr"] <= C.SUP_LR_HIGH
    assert C.SUP_DROPOUT_LOW <= cfg["dropout"] <= C.SUP_DROPOUT_HIGH


def test_define_space_log_scales_and_ranges():
    t = FakeTrial("low")
    define_space(t)
    assert t.ranges["h1"] == (C.SUP_H1_LOW, C.SUP_H1_HIGH)
    assert t.kwargs["h1"].get("log") is True
    assert t.ranges["lr"] == (2e-4, 5e-3)
    assert t.kwargs["lr"].get("log") is True
    assert t.ranges["n_layers"] == (2, 3, 4)
    assert t.ranges["dropout"] == (0.0, 0.3)
    # geometria imbuto (revisione 2026-07-02): il PRIMO hidden ESPANDE (h1 = e*N_in, e in [1,5;3]),
    # mai sotto le N_in feature di phi; ratio = lambda di compressione (letteratura 0,5-0,7).
    assert C.SUP_H1_LOW == round(1.5 * C.PHI_DIM) and C.SUP_H1_HIGH == round(4.0 * C.PHI_DIM)
    assert C.SUP_H1_LOW >= C.PHI_DIM                              # primo layer: mai compressione
    assert (C.SUP_RATIO_LOW, C.SUP_RATIO_HIGH) == (0.5, 0.7)


def _row(seed, ap, mcc_fpr1=0.7, mcc_bal=0.8, filter_reason=None):
    return {"seed": seed, "best_ap": ap, "best_epoch": 5, "filter_reason": filter_reason,
            "n_epochs": 20, "mcc_fpr1": mcc_fpr1, "mcc_bal": mcc_bal, "weights_path": None}


def test_aggregate_mean_minus_std_ddof0():
    rows = [_row(42, 0.90), _row(123, 0.94), _row(7, 0.92)]
    agg = aggregate(rows, {})
    aps = np.array([0.90, 0.94, 0.92])
    assert agg["objective"] == pytest.approx(aps.mean() - aps.std(ddof=0))
    assert agg["n_genuine"] == 3
    assert agg["ap_mean"] == pytest.approx(aps.mean())


def test_aggregate_excludes_non_learning():
    rows = [_row(42, 0.90), _row(123, 0.10, filter_reason="non_learning")]
    agg = aggregate(rows, {})
    assert agg["n_genuine"] == 1
    assert agg["objective"] == pytest.approx(0.90)  # un solo genuino: std=0


def test_aggregate_sentinel_when_all_filtered():
    rows = [_row(42, float("nan"), filter_reason="non_learning")]
    agg = aggregate(rows, {})
    assert agg["objective"] == -1.0
    assert agg["n_genuine"] == 0
    assert math.isnan(agg["ap_mean"])


def test_aggregate_last_seed_scalars_and_extra_keys():
    rows = [_row(42, 0.90, mcc_fpr1=0.70, mcc_bal=0.81),
            _row(123, 0.94, mcc_fpr1=0.74, mcc_bal=0.85)]
    agg = aggregate(rows, {})
    assert agg["seed_last"] == 123
    assert agg["ap_last"] == pytest.approx(0.94)
    assert agg["mcc_fpr1_last"] == pytest.approx(0.74)
    assert agg["mcc_bal_last"] == pytest.approx(0.85)
    assert agg["mcc_fpr1_mean"] == pytest.approx(0.72)
    # ogni chiave dichiarata in report_extra_keys DEVE uscire da aggregate (engine le copia)
    for k in REPORT_EXTRA_KEYS:
        assert k in agg, k


def test_build_parent_args_gate_a_defaults():
    pa = build_parent_args({"cache_dir": "cd", "labels_val": "lv"})
    assert pa["max_epochs"] == 100          # D10
    assert pa["patience"] == 15             # D1
    assert pa["batch"] == 512               # D3
    assert pa["l2_reg"] == pytest.approx(1.0819231482664046e-06)  # D3
    assert pa["es_n_attacks"] == 50_000     # D7
    assert pa["split_seed"] == 0            # D2
    assert pa["val_frac"] == pytest.approx(0.20)
    assert pa["save_weights"] is False
    assert "weights_home" in pa             # engine la legge da parent_args


def test_component_picklable_and_seeds():
    comp = make_sup_component()
    assert comp.seeds == list(C.SEEDS)
    assert comp.resolved_max_t() == 6
    assert comp.metric_name == "objective"
    pickle.dumps(comp)  # callable a livello modulo: requisito Ray


def test_setup_on_synthetic_cache(phi_cache_dir):
    pa = build_parent_args({"cache_dir": str(phi_cache_dir),
                            "labels_val": str(phi_cache_dir / "val_Attack.npy"),
                            "es_n_attacks": 15})
    shared = setup(pa)
    # 200 benigni -> 160 train / 40 select; 100 attacchi -> 80 train / 20 select
    assert len(shared["train_idx"]) == 160 + 80
    assert shared["train_y"].sum() == 80
    assert len(shared["ben_sel_abs"]) == 40
    assert len(shared["att_select"]) == 20
    assert len(shared["att_es"]) == 15
    assert shared["prevalence_sel"] == pytest.approx(15 / (40 + 15))
    # nessun indice di training compare nel selection set (leak-free)
    assert not set(shared["train_idx"]) & set(shared["ben_sel_abs"])
    assert not set(shared["train_idx"]) & set(shared["att_select"])


def test_make_train_ds_deterministic_batches(phi_cache_dir):
    from lib.secondo_stadio.sup_search import _make_train_ds
    pa = build_parent_args({"cache_dir": str(phi_cache_dir),
                            "labels_val": str(phi_cache_dir / "val_Attack.npy")})
    shared = setup(pa)
    ds1, steps1 = _make_train_ds(shared["Zs"], shared["R"], shared["train_idx"],
                                 shared["train_y"], batch=64, seed=42)
    ds2, steps2 = _make_train_ds(shared["Zs"], shared["R"], shared["train_idx"],
                                 shared["train_y"], batch=64, seed=42)
    assert steps1 == steps2 == len(shared["train_idx"]) // 64
    x1, y1 = next(iter(ds1.take(1).as_numpy_iterator()))
    x2, y2 = next(iter(ds2.take(1).as_numpy_iterator()))
    assert x1.shape == (64, C.PHI_DIM)
    assert y1.shape == (64,)
    np.testing.assert_array_equal(x1, x2)   # stesso seme -> stesso primo batch
    np.testing.assert_array_equal(y1, y2)
    ds3, _ = _make_train_ds(shared["Zs"], shared["R"], shared["train_idx"],
                            shared["train_y"], batch=64, seed=7)
    x3, _ = next(iter(ds3.take(1).as_numpy_iterator()))
    assert not np.array_equal(x1, x3)       # seme diverso -> ordine diverso
