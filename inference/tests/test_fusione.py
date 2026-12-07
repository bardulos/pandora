"""A4 / GATE 3 — fusione a tre rami inline (infer.py).

- GATE 3 (fedelta' fusione): la regola inline, applicata agli score cachati di CSE (scores.npz),
  riproduce BIT-EXACT i numeri congelati di results_v2.json (Mod A e B: fpr/recall/mcc_bal) —
  stesso principio del gate della Parte B, ora attraverso il pacchetto. Skippato se gli artefatti
  reali (pesanti, non in git) non sono presenti. Autocontenuto: l'oracolo e' l'artefatto congelato,
  non lib/.
- Property (replica di tests/test_s2_fusione.py sulla copia INLINE, cosi' non puo' divergere dal
  riferimento lib/): tre rami superset di due, monotonia in ogni soglia, caso degenere == AND puro.
- N8: dtype uniforme (float64) nel piano di fusione.
"""
import json
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

import infer

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_SCORES = _REPO_ROOT / "runs" / "secondo_stadio" / "fusione" / "scores.npz"
_CANON = _REPO_ROOT / "runs" / "secondo_stadio" / "fusione" / "results_v2.json"


# ============================================================ GATE 3 (bit-exact vs results_v2.json)

@pytest.mark.skipif(not (_SCORES.exists() and _CANON.exists()),
                    reason="gate 3: artefatti reali (scores.npz/results_v2.json) non presenti")
def test_gate3_fusione_riproduce_results_v2():
    """GATE 3 del mandato: fusione inline su scores.npz CSE == results_v2.json (Mod A/B), abs=1e-9."""
    # allow_pickle: scores.npz e' un artefatto INTERNO fidato (dump della nostra pipeline
    # fusione_eval; cls_at = array object di etichette-stringa), non input esterno. Stesso pattern
    # di lib/secondo_stadio/ablazione.py e tests/test_s2_fusione_canonica.py.
    d = np.load(_SCORES, allow_pickle=True)
    canon = json.loads(_CANON.read_text())
    mod = canon.get("modalita", canon)
    for name, spec in infer.FUSION_MODES.items():
        tau_dae = float(np.percentile(d["sdae_sel"], spec["tau_dae_pct"]))
        tau_hi = float(np.percentile(d["sdae_sel"], spec["tau_hi_pct"]))
        p = infer.build_fusion(d["sdae_tr"], d["lg_tr"], d["sdae_sel"], d["lg_sel"],
                               tau_dae, spec["fpr_target"], spec["alpha_and"], tau_hi=tau_hi)
        fpr = infer.fpr_of(infer.apply_fusion(p, d["sdae_bt"], d["lg_bt"]))
        recall = infer.recall_of(infer.apply_fusion(p, d["sdae_at"], d["lg_at"]))
        mcc = infer.mcc_bal(fpr, recall)
        o = mod[name] if name in mod else mod[f"modalita_{name}"]
        assert fpr == pytest.approx(o["fpr_test"], abs=1e-9), f"Mod {name} fpr"
        assert recall == pytest.approx(o["recall_test"], abs=1e-9), f"Mod {name} recall"
        assert mcc == pytest.approx(o["mcc_bal_test"], abs=1e-9), f"Mod {name} mcc_bal"


# ============================================================ property su fuse_predict (autocontenuto)

def _z(rng, n=400):
    return rng.standard_normal((n, 2))


def test_and_subset_of_two_subset_of_three():
    rng = np.random.default_rng(0)
    z = _z(rng)
    tau_z, theta_z, theta_u, tau_hi = 0.0, 0.0, 1.0, 1.5
    a = infer.and_predict(z, tau_z, theta_z)
    f2 = infer.fuse_predict(z, tau_z, theta_z, theta_u)
    f3 = infer.fuse_predict(z, tau_z, theta_z, theta_u, tau_hi)
    assert np.all(a <= f2) and np.all(f2 <= f3)


def test_andonly_equals_and_degenerate():
    """Caso degenere theta_union=tau_hi_z=+inf == AND puro (implicito ed esplicito)."""
    rng = np.random.default_rng(1)
    z = _z(rng)
    a = infer.and_predict(z, 0.2, -0.1)
    assert np.array_equal(a, infer.fuse_predict(z, 0.2, -0.1))
    assert np.array_equal(a, infer.fuse_predict(z, 0.2, -0.1, float("inf"), float("inf")))


@settings(max_examples=50, deadline=None)
@given(arrays(np.float64, (200, 2), elements=st.floats(-4, 4, allow_nan=False)),
       st.floats(-2, 2), st.floats(-2, 2), st.floats(-2, 2), st.floats(-2, 2))
def test_fuzz_three_branches_superset_of_two(z, tau_z, theta_z, theta_u, tau_hi):
    f2 = infer.fuse_predict(z, tau_z, theta_z, theta_u)
    f3 = infer.fuse_predict(z, tau_z, theta_z, theta_u, tau_hi)
    assert np.all(f2 <= f3)                       # il terzo ramo e' additivo, mai restrittivo


@settings(max_examples=40, deadline=None)
@given(arrays(np.float64, (150, 2), elements=st.floats(-4, 4, allow_nan=False)),
       st.floats(-2, 2), st.floats(-2, 2), st.floats(-1, 1))
def test_fuzz_monotone_in_tau_hi(z, tau_z, theta_z, tau_hi_lo):
    """Soglia DAE-alto piu' bassa -> conteggio detection non-decrescente (monotonia del ramo)."""
    n_lo = infer.fuse_predict(z, tau_z, theta_z, float("inf"), tau_hi_lo).sum()
    n_hi = infer.fuse_predict(z, tau_z, theta_z, float("inf"), tau_hi_lo + 1.0).sum()
    assert n_lo >= n_hi


# ============================================================ N8: dtype uniforme nel piano fusione

def test_n8_fusion_plane_is_float64():
    """Il piano di fusione promuove tutto a float64 (policy N8), qualunque sia il dtype d'ingresso."""
    s_dae = np.array([1e-3, 5e-2], dtype=np.float32)      # score DAE f32 (dal forward)
    logit = np.array([2.0, -1.0], dtype=np.float32)       # logit f32 (dal forward)
    u = infer.to_u(s_dae, logit)
    assert u.dtype == np.float64
    p = infer.build_fusion(s_dae, logit, s_dae, logit, 1e-3, 0.01, 0.005, tau_hi=5e-2)
    z = infer.to_z(infer.to_u(s_dae, logit), p["mu"], p["sd"])
    assert z.dtype == np.float64
