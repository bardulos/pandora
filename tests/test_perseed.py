"""Test di lib/search/perseed.py — ricostruzione AP per-seme + mapping al seme fisico.

Il test del MAPPING è il cardine: un errore lì è silenzioso (apparierebbe semi diversi nel
bootstrap appaiato). Si verifica che l'allineamento sia per SEME FISICO e non per posizione.
Gli ordini-seme attesi sono verità a runtime del motore (validati 9/9 contro seed_order.json).
"""
import numpy as np
import pytest

from lib.search.perseed import (hex_from_trial_dir, map_to_physical_seeds,
                                 reconstruct_seed_aps, reconstruct_seed_values)
from lib.search.selection import seed_order_from_trial_id

SEEDS = [42, 123, 2024, 7, 99, 1337]   # ordine-motore (C.SEEDS)


def test_reconstruct_bitexact():
    # medie cumulative di AP noti -> ricostruzione esatta
    aps_true = [0.90, 0.94, 0.88, 0.91, 0.95, 0.89]
    recs = []
    for k in range(1, 7):
        recs.append({"n_genuine": k, "ap_mean": float(np.mean(aps_true[:k]))})
    aps, clean = reconstruct_seed_aps(recs)
    assert clean is True
    assert np.allclose(aps, aps_true, atol=1e-12)


def test_reconstruct_flags_filtered_seed():
    # n_genuine salta (un seme filtrato non-apprendente) -> clean=False
    recs = [{"n_genuine": 1, "ap_mean": 0.9}, {"n_genuine": 1, "ap_mean": 0.9},
            {"n_genuine": 2, "ap_mean": 0.91}]
    _, clean = reconstruct_seed_aps(recs)
    assert clean is False


def test_reconstruct_seed_values_generic_mean_key_bit_exact():
    # stessa telescopia di reconstruct_seed_aps, ma su una media diversa (es. mcc_fpr1_mean
    # del secondo stadio): deve essere bit-exact quanto reconstruct_seed_aps su ap_mean.
    vals_true = [0.60, 0.72, 0.55, 0.81, 0.69, 0.77]
    recs = [{"n_genuine": k, "mcc_fpr1_mean": float(np.mean(vals_true[:k]))}
            for k in range(1, 7)]
    values, clean = reconstruct_seed_values(recs, mean_key="mcc_fpr1_mean")
    assert clean is True
    assert np.allclose(values, vals_true, atol=1e-12)


def test_reconstruct_seed_aps_delegates_to_generic():
    aps_true = [0.90, 0.94, 0.88]
    recs = [{"n_genuine": k, "ap_mean": float(np.mean(aps_true[:k]))} for k in range(1, 4)]
    a1, c1 = reconstruct_seed_aps(recs)
    a2, c2 = reconstruct_seed_values(recs, mean_key="ap_mean")
    assert a1 == a2 and c1 == c2


def test_hex_from_trial_dir():
    name = "_run_trainable_01182fb0_106_btl=8,exp=126,lr=0.0054_2026-06-27_09-35-10"
    assert hex_from_trial_dir(name) == "01182fb0"


def test_mapping_aligns_physical_seed_not_position():
    # 84454b90 -> [123,2024,99,1337,7,42] (seme 42 in posizione 5)
    # 254bea22 -> [42,99,2024,123,1337,7] (seme 42 in posizione 0)
    aps_A = [10, 11, 12, 13, 14, 15]
    aps_B = [20, 21, 22, 23, 24, 25]
    pa = map_to_physical_seeds(aps_A, "84454b90", SEEDS)
    pb = map_to_physical_seeds(aps_B, "254bea22", SEEDS)
    assert pa[42] == 15      # aps_A alla posizione di esecuzione del seme 42 (=5)
    assert pb[42] == 20      # aps_B alla posizione di esecuzione del seme 42 (=0)
    # la posizione del seme 42 differisce tra i due trial -> appaiare per posizione sbaglierebbe
    oa = list(seed_order_from_trial_id("84454b90", SEEDS))
    ob = list(seed_order_from_trial_id("254bea22", SEEDS))
    assert oa.index(42) != ob.index(42)
    # tutti i semi presenti, una sola volta
    assert set(pa) == set(SEEDS) and set(pb) == set(SEEDS)


def test_mapping_requires_engine_seed_order():
    # l'ordine dipende dall'ordine d'ingresso: passare SEEDS ordinati cambia il mapping
    # (guard contro il bug silenzioso di usare sorted(seeds) invece di C.SEEDS)
    a = seed_order_from_trial_id("84454b90", SEEDS)
    b = seed_order_from_trial_id("84454b90", sorted(SEEDS))
    assert tuple(a) != tuple(b)


def test_pruned_partial_map():
    # PRUNED: solo i primi 4 semi del rung -> mapping su 4 semi
    aps = [1, 2, 3, 4]
    pm = map_to_physical_seeds(aps, "84454b90", SEEDS)
    order = list(seed_order_from_trial_id("84454b90", SEEDS))
    assert len(pm) == 4
    assert pm[order[0]] == 1 and pm[order[3]] == 4
