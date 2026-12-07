"""A4 / GATE 3 — inline three-branch fusion (infer.py).

- GATE 3 (fusion fidelity): the inline rule, applied to the cached CSE scores (scores.npz),
  reproduces BIT-EXACT the frozen numbers of results_v2.json (Mod A and B: fpr/recall/mcc_bal) —
  same principle as the Part B gate, now through the package. Skipped if the real artefacts
  (heavy, not in git) are not present. Self-contained: the oracle is the frozen artefact,
  not lib/.
- Property (replica of tests/test_s2_fusione.py on the INLINE copy, so it cannot diverge from the
  lib/ reference): three branches superset of two, monotonicity in every threshold, degenerate case == pure AND.
- N8: uniform dtype (float64) in the fusion plane.
"""
import json
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

import infer

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SCORES = _REPO_ROOT / "runs" / "secondo_stadio" / "fusione" / "scores.npz"
_CANON = _REPO_ROOT / "runs" / "secondo_stadio" / "fusione" / "results_v2.json"


# ============================================================ GATE 3 (bit-exact vs results_v2.json)

@pytest.mark.skipif(not (_SCORES.exists() and _CANON.exists()),
                    reason="gate 3: artefatti reali (scores.npz/results_v2.json) non presenti")
def test_gate3_fusione_riproduce_results_v2():
    """GATE 3 of the mandate: inline fusion on CSE scores.npz == results_v2.json (Mod A/B), abs=1e-9."""
    # allow_pickle: scores.npz is a trusted INTERNAL artefact (dump of our fusione_eval
    # pipeline; cls_at = object array of string labels), not external input. Same pattern
    # as lib/secondo_stadio/ablazione.py and tests/test_s2_fusione_canonica.py.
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


# ============================================================ property on fuse_predict (self-contained)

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
    """Degenerate case theta_union=tau_hi_z=+inf == pure AND (implicit and explicit)."""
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
    assert np.all(f2 <= f3)                       # the third branch is additive, never restrictive


@settings(max_examples=40, deadline=None)
@given(arrays(np.float64, (150, 2), elements=st.floats(-4, 4, allow_nan=False)),
       st.floats(-2, 2), st.floats(-2, 2), st.floats(-1, 1))
def test_fuzz_monotone_in_tau_hi(z, tau_z, theta_z, tau_hi_lo):
    """Lower high-DAE threshold -> non-decreasing detection count (monotonicity of the branch)."""
    n_lo = infer.fuse_predict(z, tau_z, theta_z, float("inf"), tau_hi_lo).sum()
    n_hi = infer.fuse_predict(z, tau_z, theta_z, float("inf"), tau_hi_lo + 1.0).sum()
    assert n_lo >= n_hi


# ============================================================ N8: uniform dtype in the fusion plane

def test_n8_fusion_plane_is_float64():
    """The fusion plane promotes everything to float64 (N8 policy), whatever the input dtype."""
    s_dae = np.array([1e-3, 5e-2], dtype=np.float32)      # f32 DAE score (from the forward pass)
    logit = np.array([2.0, -1.0], dtype=np.float32)       # f32 logit (from the forward pass)
    u = infer.to_u(s_dae, logit)
    assert u.dtype == np.float64
    p = infer.build_fusion(s_dae, logit, s_dae, logit, 1e-3, 0.01, 0.005, tau_hi=5e-2)
    z = infer.to_z(infer.to_u(s_dae, logit), p["mu"], p["sd"])
    assert z.dtype == np.float64
