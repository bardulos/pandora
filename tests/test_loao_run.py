"""Test TDD per la logica pura di tools/loao_run.py.

Copre:
  - aggregate_loao_over_seeds: aggregazione DR/Cohen's d per classe su più semi;
  - load_trial_config: lettura config da params.json (nel trial_dir Ray).

NON copre il driver Ray né il forward TF (run_loao già testato in test_loao.py).
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
_TOOL = Path(__file__).resolve().parent.parent / "tools" / "loao_run.py"
if not _TOOL.exists():
    pytest.skip(f"fuori dal perimetro pubblicato: {_TOOL.name}", allow_module_level=True)

from loao_run import aggregate_loao_over_seeds, load_trial_config  # noqa: E402


# ---- fixture ----

def _make_per_seed_loao(n_seeds: int = 6, bistable: bool = False) -> list[dict]:
    """Simula n_seeds risultati di loao_metrics per 3 classi."""
    rng = np.random.default_rng(1)
    results = []
    for s in range(n_seeds):
        dr_by_class = {
            "DDoS":      float(rng.uniform(0.85, 0.99)),   # classe stabile
            "SQLi":      0.0 if bistable else float(rng.uniform(0.0, 0.5)),  # bistabile
            "Infiltrate": float(rng.uniform(0.1, 0.6)),
        }
        cohens_d_by_class = {
            "DDoS":      float(rng.uniform(1.5, 3.0)),
            "SQLi":      float(rng.uniform(0.0, 0.5)),
            "Infiltrate": float(rng.uniform(0.3, 1.0)),
        }
        results.append({
            "threshold":         float(rng.uniform(0.01, 0.05)),
            "dr_by_class":       dr_by_class,
            "z_dr":              float(np.mean(list(dr_by_class.values()))),
            "cohens_d_by_class": cohens_d_by_class,
            "n_by_class":        {"DDoS": 5000, "SQLi": 300, "Infiltrate": 200},
        })
    return results


# ---- aggregate_loao_over_seeds ----

def test_aggregate_returns_classes():
    agg = aggregate_loao_over_seeds(_make_per_seed_loao())
    assert "by_class" in agg
    assert set(agg["by_class"].keys()) == {"DDoS", "SQLi", "Infiltrate"}


def test_aggregate_dr_mean_in_unit_interval():
    agg = aggregate_loao_over_seeds(_make_per_seed_loao())
    for cls, info in agg["by_class"].items():
        assert 0.0 <= info["dr_mean"] <= 1.0, f"{cls}: dr_mean={info['dr_mean']}"


def test_aggregate_dr_std_nonnegative():
    agg = aggregate_loao_over_seeds(_make_per_seed_loao())
    for cls, info in agg["by_class"].items():
        assert info["dr_std"] >= 0


def test_aggregate_fraction_covered_bistable():
    """Classe bistabile (sempre 0.0): fraction_covered dovrebbe essere 0."""
    results = _make_per_seed_loao(n_seeds=6, bistable=True)
    agg = aggregate_loao_over_seeds(results)
    # SQLi è bistabile (sempre 0) — fraction covered = 0
    frac = agg["by_class"]["SQLi"]["fraction_covered"]
    assert frac == 0.0, f"fraction_covered per SQLi bistabile = {frac}"


def test_aggregate_fraction_covered_always_detected():
    """DDoS con DR sempre >0: fraction_covered deve essere 1.0."""
    agg = aggregate_loao_over_seeds(_make_per_seed_loao(n_seeds=6, bistable=False))
    frac = agg["by_class"]["DDoS"]["fraction_covered"]
    assert frac == 1.0, f"DDoS fraction_covered={frac} (atteso 1.0)"


def test_aggregate_z_dr_mean_finite():
    agg = aggregate_loao_over_seeds(_make_per_seed_loao())
    assert math.isfinite(agg["z_dr_mean"])
    assert math.isfinite(agg["z_dr_std"])


def test_aggregate_single_seed_std_is_zero():
    """Con un solo seme lo std è 0 (o NaN — entrambi accettabili, ma non deve crashare)."""
    agg = aggregate_loao_over_seeds(_make_per_seed_loao(n_seeds=1))
    for cls, info in agg["by_class"].items():
        # std con n=1: np.std([x]) = 0.0 — ok
        assert info["dr_std"] >= 0 or math.isnan(info["dr_std"])


def test_aggregate_cohens_d_present():
    agg = aggregate_loao_over_seeds(_make_per_seed_loao())
    for cls, info in agg["by_class"].items():
        assert "cohens_d_mean" in info
        assert math.isfinite(info["cohens_d_mean"]) or math.isnan(info["cohens_d_mean"])


# ---- load_trial_config ----

def test_load_trial_config_reads_params(tmp_path):
    trial_dir = tmp_path / "_run_trainable_0001"
    trial_dir.mkdir()
    params = {"exp": 128, "mid": 40, "btl": 12, "sigma": 0.05, "lr": 0.003}
    (trial_dir / "params.json").write_text(json.dumps(params))
    cfg = load_trial_config(trial_dir)
    assert cfg["exp"] == 128
    assert cfg["btl"] == 12


def test_load_trial_config_missing_raises():
    with pytest.raises((FileNotFoundError, SystemExit)):
        load_trial_config(Path("/non/esiste/trial_dir"))
