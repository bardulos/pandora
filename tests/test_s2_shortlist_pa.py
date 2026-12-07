"""Parti pure di pa_shortlist/pa_compress (P4): pre-cull (gate max_t + soglia MCC_bal),
mappa per-seme dai report cumulativi (mccbal_last riga-per-riga -> semi fisici via
seed_last), matrice base+extra con esclusione dei trial incompleti, ri-verifica delle
assunzioni PCS, ripartenza incrementale del CSV di compressione."""
import csv
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

_TOOLS = [Path(__file__).resolve().parent.parent / "tools" / _n
          for _n in ("pa_compress.py", "pa_shortlist.py")]
for _t in _TOOLS:
    if not _t.exists():
        pytest.skip(f"fuori dal perimetro pubblicato: {_t.name}", allow_module_level=True)

from pa_compress import already_done  # noqa: E402
from pa_shortlist import (build_matrix, check_assumptions, perseed_from_lines,  # noqa: E402
                          precull_rows)


def _rec(tid, mccbal_mean, obj, seeds_trial, per_seed_vals, seeds_completed=None):
    """seeds_completed sovrascrive SOLO il conteggio dell'ultima riga (per simulare il gate
    max_t di precull); default = numero reale di semi (mappa per-seme coerente)."""
    lines = [{"seeds_completed": k + 1, "seed_last": seeds_trial[k], "mccbal_last": v,
              "objective": obj, "mccbal_mean": mccbal_mean, "mccbal_std": 0.01,
              "n_genuine": k + 1}
             for k, v in enumerate(per_seed_vals)]
    if seeds_completed is not None:
        lines[-1]["seeds_completed"] = seeds_completed
    return {"trial_id": tid, "config": {"exp": 2.9, "n_layers": 3, "ratio": 0.6,
                                        "dropout": 0.1, "lr": 0.0005, "delta": 0.5,
                                        "alpha_lo": 1.5, "alpha_hi": 3.0},
            "lines": lines}


def test_precull_filters_max_t_and_threshold():
    seeds = [42, 123, 2024, 7, 99, 1337, 2036, 2037]
    recs = [
        _rec("a", 0.90, 0.89, seeds, [0.9] * 8),
        _rec("b", 0.50, 0.49, seeds, [0.5] * 8),           # sotto soglia
        _rec("c", 0.95, 0.94, seeds, [0.95] * 4, seeds_completed=4),  # potato al rung
    ]
    rows = precull_rows(recs, min_mccbal=0.80, max_t=8)
    assert [r["trial_id"] for r in rows] == ["a"]
    assert set(rows[0]["config"]) == {"exp", "n_layers", "ratio", "dropout", "lr",
                                      "delta", "alpha_lo", "alpha_hi"}


def test_perseed_mapping_respects_seed_order():
    # seme fisico letto direttamente da seed_last (ordine di esecuzione permutato)
    lines = [{"seeds_completed": 1, "seed_last": 99, "mccbal_last": 0.1},
             {"seeds_completed": 2, "seed_last": 42, "mccbal_last": 0.2},
             {"seeds_completed": 3, "seed_last": 7, "mccbal_last": 0.3}]
    out = perseed_from_lines(lines)
    assert out == {99: 0.1, 42: 0.2, 7: 0.3}   # seme FISICO da seed_last, non posizione


def test_build_matrix_base_plus_extra_and_completeness():
    base_seeds = [42, 123]
    extra_seeds = [2038, 2039]
    recs = [_rec("a", 0.9, 0.9, base_seeds, [0.90, 0.92]),
            _rec("b", 0.8, 0.8, base_seeds, [0.80, 0.82])]
    extra = [{"trial_id": "a", "seed": "2038", "mcc_bal": "0.91"},
             {"trial_id": "a", "seed": "2039", "mcc_bal": "0.89"},
             {"trial_id": "b", "seed": "2038", "mcc_bal": "0.81"}]  # b: manca 2039
    m, kept = build_matrix(recs, extra, base_seeds, extra_seeds, ["a", "b"])
    assert kept == ["a"]                       # b escluso: matrice solo righe complete
    np.testing.assert_allclose(m[0], [0.90, 0.92, 0.91, 0.89])


def test_check_assumptions_keys_and_sane_values():
    rng = np.random.default_rng(0)
    m = 0.9 + 0.01 * rng.standard_normal((6, 10))
    out = check_assumptions(m)
    assert set(out) >= {"levene_stat", "levene_p", "mean_interconfig_corr",
                        "spearman_mean_vs_meanstd", "n_trials", "n_seeds"}
    assert out["n_trials"] == 6 and out["n_seeds"] == 10
    assert 0.0 <= out["levene_p"] <= 1.0
    assert -1.0 <= out["mean_interconfig_corr"] <= 1.0
    # con std quasi-uguali l'indice di ricerca segue la media: rho alto
    assert out["spearman_mean_vs_meanstd"] > 0.5


def test_already_done_resume(tmp_path):
    p = tmp_path / "pa_compress.csv"
    assert already_done(p) == set()
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["trial_id", "seed", "mcc_bal"])
        w.writeheader()
        w.writerow({"trial_id": "a", "seed": 2038, "mcc_bal": 0.9})
    assert already_done(p) == {("a", 2038)}


def test_pcs_wiring_on_synthetic_matrix():
    """La catena pooled_sigma -> pcs_curve -> smallest_K sul pool MCC_bal sintetico:
    con un leader staccato di 10 SE, K@0.9 deve essere piccolo."""
    from lib.search.shortlist import pcs_curve, pooled_sigma, smallest_K
    rng = np.random.default_rng(1)
    n_seed = 19
    means = np.array([0.95, 0.90, 0.89, 0.888, 0.887, 0.885])
    m = means[:, None] + 0.004 * rng.standard_normal((6, n_seed))
    sigma, se, _ = pooled_sigma(m.std(axis=1, ddof=0).tolist(), n_seed)
    curve = pcs_curve(np.sort(m.mean(axis=1))[::-1], se, t=1, draws=20_000,
                      rng=np.random.default_rng(2))
    assert smallest_K(curve, 0.9) <= 2
