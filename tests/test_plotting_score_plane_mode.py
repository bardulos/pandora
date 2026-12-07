"""plot_score_plane_mode (revisione report 2026-09-07): soglie esplicite, riferimento, punti."""
from pathlib import Path

import numpy as np
import pytest

_PLOT_MOD = Path(__file__).resolve().parent.parent / "lib" / "plotting" / "secondo_stadio_plots.py"
if not _PLOT_MOD.exists():
    pytest.skip(f"fuori dal perimetro pubblicato: lib/plotting/{_PLOT_MOD.name}",
                allow_module_level=True)


def _fake_scores(n=500, seed=0):
    rng = np.random.default_rng(seed)
    s_b = 10 ** rng.normal(-9.0, 1.5, n)
    s_a = 10 ** rng.normal(-5.0, 1.5, n)
    lg_b = rng.normal(-7.0, 2.0, n)
    lg_a = rng.normal(0.0, 2.0, n)
    return {"sdae_tr": s_b, "lg_tr": lg_b, "sdae_sel": s_b, "lg_sel": lg_b,
            "sdae_bt": s_b, "lg_bt": lg_b, "sdae_at": s_a, "lg_at": lg_a}


def test_plot_score_plane_mode_scrive_png_e_coordinate(tmp_path):
    from lib.plotting.secondo_stadio_plots import plot_score_plane_mode
    from lib.secondo_stadio import fusione as F
    sc = _fake_scores()
    out = tmp_path / "plane.png"
    res = plot_score_plane_mode(sc, out, tau_dae=1e-8, theta_z=3.0, tau_hi=1e-4,
                                ref_thresholds={"tau_dae": 1e-7, "theta_z": 1.5, "label": "rif"},
                                points=[{"s_dae": 5e-7, "logit": -2.0, "label": "p"}])
    assert out.exists() and out.stat().st_size > 1000
    mu, sd = F.fit_standardizer(F.to_u(sc["sdae_tr"], sc["lg_tr"]))
    assert abs(res["theta_raw"] - (mu[1] + 3.0 * sd[1])) < 1e-12
    assert abs(res["ref"]["theta_raw"] - (mu[1] + 1.5 * sd[1])) < 1e-12
    assert res["tau_x"] == np.log10(1e-8) and res["tau_hi_x"] == np.log10(1e-4)
    assert res["points"][0]["label"] == "p" and abs(res["points"][0]["x"] - np.log10(5e-7)) < 1e-12


def test_plot_score_plane_invariata_firma():
    """La funzione storica non cambia firma (additivita')."""
    import inspect
    from lib.plotting.secondo_stadio_plots import plot_score_plane
    params = list(inspect.signature(plot_score_plane).parameters)
    assert params[:3] == ["scores", "presets", "out_path"]
