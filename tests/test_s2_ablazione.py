"""Ablazione delle regole di fusione (lib/secondo_stadio/ablazione.py): sweep leak-free
delle 4 regole su score sintetici separabili, interpolazione alle ancore (NaN fuori
bracket), Wilson, gate di fedelta' (OK sul canonico riprodotto, FAIL su canonico alterato),
knob obbligatori dello stage."""
import json

import numpy as np
import pytest

from lib.secondo_stadio import fusione as F
from lib.secondo_stadio.ablazione import (_gate, _interp_at, _sweep_rule, _wilson,
                                          run_ablazione_stage)


def _z_scores(rng, n=4000):
    """Piano z sintetico: benigni ~ N(0,I), attacchi spostati in alto a destra."""
    z_ben = rng.normal(size=(n, 2))
    z_att = rng.normal(size=(n // 2, 2)) + np.array([2.5, 2.5])
    return z_ben, z_att


def test_sweep_rules_shapes_and_orderings():
    rng = np.random.default_rng(0)
    z_sel, _ = _z_scores(rng)
    z_bt, z_at = _z_scores(np.random.default_rng(1))
    cls_at = np.array(["A"] * len(z_at))
    tau_z = 1.0
    theta_z_and, _ = F.and_theta_z(z_sel, tau_z, 0.005)
    grid = [0.005, 0.01, 0.02, 0.05]
    for rule in ("DAE-solo", "logit-solo", "AND-solo", "AND∪logit"):
        pts = _sweep_rule(rule, z_sel, z_bt, z_at, cls_at, tau_z, theta_z_and, grid)
        assert len(pts) == len(grid)
        for p in pts:
            assert 0.0 <= p["fpr_test"] <= 1.0
            assert 0.0 <= p["recall"] <= 1.0
            assert "A" in p["perclass_dr"]
    with pytest.raises(ValueError):
        _sweep_rule("regola-inesistente", z_sel, z_bt, z_at, cls_at, tau_z,
                    theta_z_and, grid)


def test_and_solo_fpr_capped_by_dae_gate():
    # l'FPR-test dell'AND-solo non puo' superare quello del solo gate DAE (z0>tau_z):
    # l'AND e' un sottoinsieme del GATE (non del DAE-solo ricalibrato, che usa una soglia
    # z0 piu' alta e puo' quindi perdere attacchi che l'AND prende)
    z_sel, _ = _z_scores(np.random.default_rng(2))
    z_bt, z_at = _z_scores(np.random.default_rng(3))
    cls_at = np.array(["A"] * len(z_at))
    tau_z = 1.0
    theta_z_and, _ = F.and_theta_z(z_sel, tau_z, 0.005)
    and_cap = float((z_bt[:, 0] > tau_z).mean())
    ands = _sweep_rule("AND-solo", z_sel, z_bt, z_at, cls_at, tau_z, theta_z_and,
                       [0.005, 0.02, 0.05])
    for p in ands:
        assert p["fpr_test"] <= and_cap + 1e-12


def test_interp_at_nan_outside_bracket():
    pts = [{"fpr_test": 0.01, "recall": 0.5, "capped": False, "fpr_target_val": 0.01,
            "theta_val": 0.0, "perclass_dr": {}},
           {"fpr_test": 0.02, "recall": 0.7, "capped": False, "fpr_target_val": 0.02,
            "theta_val": 0.0, "perclass_dr": {}}]
    v, brk = _interp_at(pts, "recall", 0.015)
    assert brk and v == pytest.approx(0.6)
    v, brk = _interp_at(pts, "recall", 0.5)     # fuori bracket: NaN, mai estrapolare
    assert not brk and np.isnan(v)


def test_wilson_bounds():
    lo, hi = _wilson(0.5, 100)
    assert 0.0 <= lo < 0.5 < hi <= 1.0
    lo, hi = _wilson(0.5, 0)
    assert np.isnan(lo) and np.isnan(hi)


def _synthetic_scores(rng):
    n = 3000
    return {
        "sdae_tr": rng.uniform(1e-4, 1e-2, n), "lg_tr": rng.normal(size=n),
        "sdae_sel": rng.uniform(1e-4, 1e-2, n), "lg_sel": rng.normal(size=n),
        "sdae_bt": rng.uniform(1e-4, 1e-2, n), "lg_bt": rng.normal(size=n),
        "sdae_at": rng.uniform(5e-3, 5e-2, n // 2),
        "lg_at": rng.normal(loc=2.0, size=n // 2),
        "cls_at": np.array(["DDOS_attack-HOIC"] * (n // 4) + ["Infilteration"] * (n // 4)),
    }


def _canon_from_scores(s, tau_dae=0.01, alpha_and=0.005):
    canon = {"presets": {}}
    for name, ft in F.FUSION_PRESETS.items():
        p = F.build_fusion(s["sdae_tr"], s["lg_tr"], s["sdae_sel"], s["lg_sel"],
                           tau_dae, ft, alpha_and)
        f_bt = F.apply_fusion(p, s["sdae_bt"], s["lg_bt"])
        f_at = F.apply_fusion(p, s["sdae_at"], s["lg_at"])
        canon["presets"][name] = {
            "fused_fpr_test": float(f_bt.mean()),
            "fused_recall_test": float(f_at.mean()),
            "theta_union": (None if not np.isfinite(p["theta_union"])
                            else float(p["theta_union"])),
            "perclass_dr_fused": F.perclass_dr(f_at, s["cls_at"]),
        }
    return canon


def test_gate_ok_on_reproduced_canon_and_fail_on_altered():
    s = _synthetic_scores(np.random.default_rng(7))
    canon = _canon_from_scores(s)
    checks = _gate(canon, s["sdae_tr"], s["lg_tr"], s["sdae_sel"], s["lg_sel"],
                   s["sdae_bt"], s["lg_bt"], s["sdae_at"], s["lg_at"], s["cls_at"],
                   tau_dae=0.01, alpha_and=0.005)
    assert all(c["ok"] for c in checks)
    bad = json.loads(json.dumps(canon))
    bad["presets"]["rec"]["fused_recall_test"] += 0.01   # canonico alterato
    checks_bad = _gate(bad, s["sdae_tr"], s["lg_tr"], s["sdae_sel"], s["lg_sel"],
                       s["sdae_bt"], s["lg_bt"], s["sdae_at"], s["lg_at"], s["cls_at"],
                       tau_dae=0.01, alpha_and=0.005)
    assert not all(c["ok"] for c in checks_bad)


def test_stage_requires_mandatory_knobs(tmp_path):
    (tmp_path / "scores.npz").write_bytes(b"")
    np.savez(tmp_path / "scores.npz", dummy=[1])
    (tmp_path / "canon.json").write_text("{}")
    cfg = {"out_dir": str(tmp_path), "scores_npz": str(tmp_path / "scores.npz"),
           "canonico": str(tmp_path / "canon.json")}
    with pytest.raises(SystemExit, match="obbligatorie"):
        run_ablazione_stage(cfg)


def test_run_ablazione_end_to_end_synthetic(tmp_path):
    """Ablazione COMPLETA su score sintetici: gate riprodotto, sweep 4 regole, ancore,
    verdetto, artefatti scritti."""
    from lib.secondo_stadio.ablazione import run_ablazione
    s = _synthetic_scores(np.random.default_rng(11))
    canon = _canon_from_scores(s)
    np.savez(tmp_path / "scores.npz", **{k: v for k, v in s.items()},
             tau_dae=np.float64(0.01), alpha_and=np.float64(0.005))
    (tmp_path / "canon.json").write_text(json.dumps(canon))
    out = tmp_path / "out"
    out.mkdir()
    run_ablazione(tmp_path / "scores.npz", tmp_path / "canon.json", out,
                  grid=[0.005, 0.01, 0.02, 0.05], anchors=[0.01, 0.03],
                  delta_op=0.005, criteri={"A": "a", "B": "b"})
    res = json.loads((out / "results.json").read_text())
    assert set(res["sweep"]) == {"DAE-solo", "logit-solo", "AND-solo", "AND∪logit"}
    assert len(res["tabella_fpr_appaiato"]) == 2
    assert "verdetto" in res and "sintesi" in res["verdetto"]
    assert (out / "frontiera.csv").exists()
