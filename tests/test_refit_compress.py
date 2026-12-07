"""Test TDD per la logica pura di tools/refit_compress.py.

Copre:
  - merge_ap_and_mcc: fusione AUC-PR base (6 semi da result.json) con extra (compressione);
  - check_pipeline_homogeneity: verifica che i parametri search↔compressione combacino;
  - compress_summary: tabella riassuntiva per finalista.

NON copre il driver Ray (stocastico, testato in dry-run) né il training TF.
"""
import sys
import math
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
_TOOL = Path(__file__).resolve().parent.parent / "tools" / "refit_compress.py"
if not _TOOL.exists():
    pytest.skip(f"fuori dal perimetro pubblicato: {_TOOL.name}", allow_module_level=True)

from lib.dae.constants import SEEDS, SEEDS_EXTRA  # noqa: E402
from refit_compress import (  # noqa: E402
    check_pipeline_homogeneity,
    compress_summary,
    merge_ap_and_mcc,
)

N_EXTRA = len(SEEDS_EXTRA)   # 10 semi extra (7°…16°)


# ---- fixture ----

def _base_aps():
    """Tre finalisti, 6 semi base ciascuno (AUC-PR simulati)."""
    return {
        "t42":  [0.90, 0.91, 0.89, 0.92, 0.90, 0.91],
        "t186": [0.85, 0.84, 0.86, 0.85, 0.85, 0.84],
        "t301": [0.80, 0.82, 0.81, 0.83, 0.80, 0.82],
    }


def _extra_rows():
    """N_EXTRA semi extra (SEEDS_EXTRA, distinti dai base) per ciascun finalista."""
    rows = []
    rng = np.random.default_rng(0)
    for tid in ["t42", "t186", "t301"]:
        for seed in SEEDS_EXTRA:    # 10 semi extra (mai collidono coi base)
            rows.append({
                "trial_id": tid,
                "seed": seed,
                "ap": float(rng.uniform(0.83, 0.93)),
                "mcc": float(rng.uniform(0.45, 0.75)),
            })
    return rows


# ---- SEEDS_EXTRA (costante congelata) ----

def test_seeds_extra_length_eleven():
    assert len(SEEDS_EXTRA) == 11        # n'=6+11=17 (taratura canonica K'=25 @0.80)


def test_seeds_extra_distinct():
    assert len(set(SEEDS_EXTRA)) == len(SEEDS_EXTRA)


def test_seeds_extra_disjoint_from_base():
    assert set(SEEDS_EXTRA).isdisjoint(set(SEEDS)), "semi extra collidono coi base"


# ---- merge_ap_and_mcc ----

def test_merge_returns_all_trials():
    merged = merge_ap_and_mcc(_base_aps(), _extra_rows())
    assert set(merged.keys()) == {"t42", "t186", "t301"}


def test_merge_ap_count_is_base_plus_extra():
    merged = merge_ap_and_mcc(_base_aps(), _extra_rows())
    for tid, info in merged.items():
        assert len(info["ap_all"]) == 6 + N_EXTRA, f"trial {tid}: {len(info['ap_all'])} APs"


def test_merge_mcc_count_is_extra_only():
    """MCC solo sui semi extra (N-6), mai sui base (i cui pesi non esistono in FASE 2)."""
    merged = merge_ap_and_mcc(_base_aps(), _extra_rows())
    for tid, info in merged.items():
        assert len(info["mcc_extra"]) == N_EXTRA, f"trial {tid}: {len(info['mcc_extra'])} MCC"


def test_merge_ap_mean_and_std_finite():
    merged = merge_ap_and_mcc(_base_aps(), _extra_rows())
    for tid, info in merged.items():
        assert math.isfinite(info["ap_mean"]), f"{tid} ap_mean NaN"
        assert math.isfinite(info["ap_std"]),  f"{tid} ap_std NaN"
        assert info["ap_std"] >= 0


def test_merge_mcc_mean_and_std_finite():
    merged = merge_ap_and_mcc(_base_aps(), _extra_rows())
    for tid, info in merged.items():
        assert math.isfinite(info["mcc_mean"]), f"{tid} mcc_mean NaN"
        assert math.isfinite(info["mcc_std"]),  f"{tid} mcc_std NaN"


def test_merge_without_base_aps_uses_extra_only():
    """Finalista-da-400 senza pesi base: base_aps={} → ap_all = solo extra, mcc = solo extra."""
    base = {}   # nessun seme base
    extra = [{"trial_id": "t42", "seed": s, "ap": 0.88, "mcc": 0.55} for s in range(7, 13)]
    merged = merge_ap_and_mcc(base, extra)
    assert len(merged["t42"]["ap_all"]) == 6
    assert len(merged["t42"]["mcc_extra"]) == 6


def test_merge_trial_not_in_base_handled_gracefully():
    """Un trial presente solo negli extra (non nei base) non solleva eccezioni."""
    base = {"t42": [0.90] * 6}
    extra = [{"trial_id": "t99", "seed": s, "ap": 0.88, "mcc": 0.55} for s in range(7, 13)]
    merged = merge_ap_and_mcc(base, extra)
    assert "t99" in merged
    assert "t42" in merged


# ---- check_pipeline_homogeneity ----

def _cfg_base():
    return {"patience": 18, "batch": 512, "shard_dir": "<HOME>/dae_data_91",
            "val_X": "<HOME>/dae_data_91/val_X.npy", "max_epochs": 100}


def test_homogeneity_identical_cfgs():
    assert check_pipeline_homogeneity(_cfg_base(), _cfg_base()) is True


def test_homogeneity_different_patience_fails():
    bad = dict(_cfg_base()); bad["patience"] = 10
    assert check_pipeline_homogeneity(_cfg_base(), bad) is False


def test_homogeneity_different_batch_fails():
    bad = dict(_cfg_base()); bad["batch"] = 256
    assert check_pipeline_homogeneity(_cfg_base(), bad) is False


def test_homogeneity_different_shard_dir_fails():
    bad = dict(_cfg_base()); bad["shard_dir"] = "/other/path"
    assert check_pipeline_homogeneity(_cfg_base(), bad) is False


def test_homogeneity_extra_keys_ignored():
    """Chiavi non critiche (es. n_new_trials) non bloccano l'omogeneità."""
    extra = dict(_cfg_base()); extra["n_new_trials"] = 200
    assert check_pipeline_homogeneity(_cfg_base(), extra) is True


# ---- compress_summary ----

def test_compress_summary_has_required_fields():
    merged = merge_ap_and_mcc(_base_aps(), _extra_rows())
    rows = compress_summary(merged)
    assert len(rows) == 3
    for row in rows:
        assert "trial_id" in row
        assert "ap_mean" in row
        assert "ap_std" in row
        assert "mcc_mean" in row
        assert "mcc_std" in row
        assert "n_seeds_ap" in row
        assert "n_seeds_mcc" in row


def test_compress_summary_sorted_by_ap_desc():
    merged = merge_ap_and_mcc(_base_aps(), _extra_rows())
    rows = compress_summary(merged)
    ap_means = [r["ap_mean"] for r in rows]
    assert ap_means == sorted(ap_means, reverse=True)
