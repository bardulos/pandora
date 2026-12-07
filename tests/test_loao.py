"""Test di lib/dae/loao.py — metriche LOAO per-classe (parte PURA, senza TF).

loao_metrics: dato lo score di anomalia per ogni flusso + l'etichetta di classe (Attack),
calcola la soglia p99 sui benigni, il detection-rate per classe d'attacco a soglia fissa,
lo Z-DR (media dei DR sulle classi) e il Cohen's d per classe. Casi deterministici.
"""
import numpy as np
import pytest

from lib.dae.loao import loao_metrics


def test_loao_metrics_perfect_coverage():
    # benigni a 0, due attacchi ben sopra soglia → DR=1 su entrambe le classi
    scores = np.array([0.0, 0.0, 0.0, 0.0, 10.0, 10.0, 20.0, 20.0])
    attack = np.array(["Benign"] * 4 + ["A", "A", "B", "B"])
    r = loao_metrics(scores, attack, fpr_target=0.25)
    assert "Benign" not in r["dr_by_class"]
    assert r["dr_by_class"]["A"] == 1.0 and r["dr_by_class"]["B"] == 1.0
    assert r["z_dr"] == 1.0


def test_loao_metrics_z_dr_is_mean_over_classes():
    # A tutta sopra soglia (DR 1), B tutta sotto (DR 0) → Z-DR = 0.5
    scores = np.array([0.0] * 10 + [100.0, 100.0] + [0.0, 0.0])
    attack = np.array(["Benign"] * 10 + ["A", "A", "B", "B"])
    r = loao_metrics(scores, attack, fpr_target=0.01)
    assert r["dr_by_class"]["A"] == 1.0
    assert r["dr_by_class"]["B"] == 0.0
    assert r["z_dr"] == pytest.approx(0.5)
    assert r["n_by_class"]["A"] == 2 and r["n_by_class"]["B"] == 2


def test_loao_metrics_threshold_is_p99_benign():
    rng = np.random.default_rng(0)
    benign = rng.uniform(0, 1, size=10000)
    scores = np.concatenate([benign, np.array([5.0, 5.0])])
    attack = np.array(["Benign"] * 10000 + ["X", "X"])
    r = loao_metrics(scores, attack, fpr_target=0.01)
    assert r["threshold"] == pytest.approx(np.percentile(benign, 99))


def test_loao_metrics_cohens_d_positive_for_separated_class():
    scores = np.array([0.0, 0.1, 0.2, 0.05] + [9.0, 10.0, 11.0])
    attack = np.array(["Benign"] * 4 + ["A", "A", "A"])
    r = loao_metrics(scores, attack, fpr_target=0.01)
    assert r["cohens_d_by_class"]["A"] > 1.0          # forte separazione


def test_loao_metrics_custom_benign_name():
    scores = np.array([0.0, 0.0, 5.0])
    attack = np.array(["Normal", "Normal", "A"])
    r = loao_metrics(scores, attack, fpr_target=0.4, benign_name="Normal")
    assert "Normal" not in r["dr_by_class"] and "A" in r["dr_by_class"]


def test_loao_metrics_overall_dr_perfect():
    # tutti gli attacchi sopra soglia → overall_dr (recall micro su tutto) = 1.0
    scores = np.array([0.0, 0.0, 0.0, 0.0, 10.0, 10.0, 20.0, 20.0])
    attack = np.array(["Benign"] * 4 + ["A", "A", "B", "B"])
    r = loao_metrics(scores, attack, fpr_target=0.25)
    assert r["overall_dr"] == 1.0


def test_loao_metrics_overall_dr_is_micro_not_macro():
    """overall_dr = recall MICRO (tutti gli attacchi uniti), distinto dallo Z-DR macro.
    A: 8 flussi tutti sopra (DR 1.0), B: 2 flussi tutti sotto (DR 0.0).
    macro Z-DR = 0.5 ; micro overall_dr = 8/10 = 0.8."""
    scores = np.array([0.0] * 10 + [100.0] * 8 + [0.0, 0.0])
    attack = np.array(["Benign"] * 10 + ["A"] * 8 + ["B", "B"])
    r = loao_metrics(scores, attack, fpr_target=0.01)
    assert r["z_dr"] == pytest.approx(0.5)            # macro: media dei DR per-classe
    assert r["overall_dr"] == pytest.approx(0.8)      # micro: frazione su tutti gli attacchi


def test_loao_metrics_overall_dr_no_attacks_is_nan():
    import math
    scores = np.array([0.0, 0.1, 0.2])
    attack = np.array(["Benign", "Benign", "Benign"])
    r = loao_metrics(scores, attack, fpr_target=0.4)
    assert math.isnan(r["overall_dr"])
