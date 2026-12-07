"""fp-mining del PA (lib/secondo_stadio/fp_mining.py): helper puri (pool cumulativo,
molteplicita' x(K+1), auto-stop, invariante leak-free) e traiettoria con training
monkeypatched (round-argmax, break su should_stop, test interrogato UNA volta e solo
con tctx)."""
import numpy as np
import pytest

import lib.secondo_stadio.fp_mining as fpm
from lib.secondo_stadio.fp_mining import (assert_pool_subset, augment_train,
                                          grow_pool, run_trajectory, should_stop)


def test_grow_pool_cumulative_and_unique():
    pool = grow_pool(np.array([], dtype=np.int64), np.array([3, 1, 3]))
    np.testing.assert_array_equal(pool, [1, 3])
    pool = grow_pool(pool, np.array([2, 3]))
    np.testing.assert_array_equal(pool, [1, 2, 3])   # mai droppare


def test_augment_train_multiplicity_k_plus_1():
    idx = np.array([10, 11, 12])
    aug = augment_train(idx, np.array([11]), K=4)
    assert (aug == 11).sum() == 5                    # 1 originale + 4 copie extra
    np.testing.assert_array_equal(augment_train(idx, np.array([], dtype=np.int64), 4), idx)
    np.testing.assert_array_equal(augment_train(idx, np.array([11]), 0), idx)


def test_should_stop_threshold():
    assert should_stop(0.900, 0.899, k_min=0.002)    # gain trascurabile
    assert should_stop(0.80, 0.90, k_min=0.002)      # degrado
    assert not should_stop(0.905, 0.90, k_min=0.002)  # gain sopra soglia


def test_assert_pool_subset():
    assert_pool_subset(np.array([1, 2]), np.array([1, 2, 3]))
    with pytest.raises(AssertionError):
        assert_pool_subset(np.array([9]), np.array([1, 2, 3]))


def _fake_shared():
    return {"ben_train_abs": np.arange(100), "ben_sel_abs": np.arange(100, 120),
            "att_pos": np.arange(120, 140), "Zs": None, "R": None}


def _run_traj(monkeypatch, pauc_by_round, stop_threshold=0.002, n_max=5, tctx=None):
    """Traiettoria con round monkeypatched: pauc_by_round[r] = pAUC_MCC del round r (la metrica
    di stop/best-round del protocollo v6; il legacy MCC_bal non pilota piu')."""
    calls = {"confirm": 0}

    def fake_eval(base_w, config, fixed, shared, dn, dp, tau_dae):
        return {"round": 0, "pauc_mcc": pauc_by_round[0], "mcc_bal": 0.9, "mcc_fpr1": 0.8,
                "tau_clf": 0.5, "fpr": 0.01, "recall": 0.6, "and_fpr": 0.005, "and_dr": 0.55,
                "pool_size": 0, "n_new_fps": 0, "best_epoch": -1}

    def fake_round(r, prev_w, prev_tau, shared, config, pa, pool, K, seed, dn, dp,
                   tau_dae, wdir):
        m = {"round": r, "pauc_mcc": pauc_by_round[r], "mcc_bal": 0.9, "mcc_fpr1": 0.8,
             "tau_clf": 0.5, "fpr": 0.01, "recall": 0.6, "and_fpr": 0.005, "and_dr": 0.55,
             "pool_size": 10 * r, "n_new_fps": 5, "best_epoch": 3}
        return f"w_round_{r}.h5", np.arange(r), m

    def fake_confirm(w, config, fixed, tau_clf, tctx_, tau_dae):
        calls["confirm"] += 1
        return {"test_mcc_bal": 0.9, "confirmed_weights": w}

    monkeypatch.setattr(fpm, "eval_weights", fake_eval)
    monkeypatch.setattr(fpm, "fp_mining_round", fake_round)
    monkeypatch.setattr(fpm, "confirm_on_test", fake_confirm)
    out = run_trajectory(seed=42, config={}, shared=_fake_shared(), dae_neg=None,
                         dae_pos=None, tau_dae=0.5,
                         parent_args={"mlp_fixed": {"ratio": 0.9, "lr": 1e-3,
                                                    "dropout": 0.0, "l2_reg": 1e-6}},
                         K=4, stop_threshold=stop_threshold, n_max=n_max, traj_dir="/tmp/unused",
                         tctx=tctx, base_weights="base.h5")
    return out, calls


def test_trajectory_stops_and_picks_argmax(monkeypatch):
    # round 3 degrada -> stop dopo il 3; best = round 2 (argmax)
    out, calls = _run_traj(monkeypatch, {0: 0.80, 1: 0.85, 2: 0.90, 3: 0.70})
    assert out["best_round"] == 2
    assert len(out["rounds"]) == 4                    # 0..3 (lo stop e' DOPO il round degradato)
    assert calls["confirm"] == 0                      # tctx=None: test MAI toccato


def test_trajectory_baseline_can_win(monkeypatch):
    out, _ = _run_traj(monkeypatch, {0: 0.90, 1: 0.85})
    assert out["best_round"] == 0                     # hardening inutile: resta la baseline
    assert out["weights_by_round"][0] == "base.h5"


def test_trajectory_confirms_test_once_on_best(monkeypatch):
    out, calls = _run_traj(monkeypatch, {0: 0.80, 1: 0.86, 2: 0.85}, tctx={"sentinel": 1})
    assert calls["confirm"] == 1                      # UNA volta sola
    assert out["test"]["confirmed_weights"] == "w_round_1.h5"   # sul best-round


def test_trajectory_runs_full_when_improving(monkeypatch):
    out, _ = _run_traj(monkeypatch, {0: 0.5, 1: 0.6, 2: 0.7, 3: 0.8, 4: 0.9, 5: 0.95},
                       n_max=5)
    assert out["best_round"] == 5
    assert len(out["rounds"]) == 6
