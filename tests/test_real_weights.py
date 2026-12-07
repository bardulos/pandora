"""N7 — fidelity of the converted canonical CSE weights (h5 -> npz) and of the calibrated thresholds.

All skippable if the real artefacts (npz weights in models/production/cse, val cache, scores.npz) are not
present (numpy-only deploy or machine without data). VERIFIED on 2026-07-12 on the workstation:
- the package DAE forward reproduces dae_score_val (lib cache) at max|diff|~2e-7, corr 1.0;
- the logit via fold (from X) reproduces the PA on the cached phi, corr 1.0, 0 sign flips over 20k;
- thresholds.json reproduces results_v2.json (fpr/recall/mcc, Mod A/B)."""
import json
from pathlib import Path

import numpy as np
import pytest

import infer

_W = Path(__file__).resolve().parent.parent / "models" / "production" / "cse"
_REPO = Path(__file__).resolve().parent.parent
_DAE_NPZ = _W / "dae.npz"
_PA_NPZ = _W / "pa.npz"
_SOGLIE = _W / "thresholds.json"
_VALX = Path.home() / "dae_data_91/val_X.npy"
_DAE_SCORE = _REPO / "runs/dae/output_569/dae_score_val.npy"
_ZS = _REPO / "runs/dae/output_569/z_s_val.npy"
_RW = _REPO / "runs/dae/output_569/r_val_w.npy"
_SCORES = _REPO / "runs/secondo_stadio/fusione/scores.npz"
_CANON = _REPO / "runs/secondo_stadio/fusione/results_v2.json"


def _load_w():
    return {**dict(np.load(_DAE_NPZ)), **dict(np.load(_PA_NPZ))}


@pytest.mark.skipif(not (_DAE_NPZ.exists() and _PA_NPZ.exists()), reason="pesi npz non presenti")
def test_fold_reale_le_1e6():
    w = _load_w()
    infer.compute_fold(w)
    rng = np.random.default_rng(0)
    X = rng.standard_normal((512, 91)).astype(np.float32)
    assert infer._verify_fold(w, X) <= 1e-6


@pytest.mark.skipif(not (_DAE_NPZ.exists() and _PA_NPZ.exists()), reason="pesi npz non presenti")
def test_parametri_e_chiavi():
    dae, pa = dict(np.load(_DAE_NPZ)), dict(np.load(_PA_NPZ))
    n_dae = sum(v.size for k, v in dae.items())
    n_pa = sum(pa[k].size for k in ("pa_W0", "pa_b0", "pa_W1", "pa_b1", "pa_W_out", "pa_b_out"))
    assert n_dae == 41355, n_dae
    assert n_pa == 154237, n_pa
    for k in ("mu_R", "W", "sigma_R", "mu_z", "sigma_z"):
        assert k in pa, f"manca {k} in pa.npz"


@pytest.mark.skipif(not (_VALX.exists() and _DAE_NPZ.exists() and _DAE_SCORE.exists()
                         and _SOGLIE.exists()),
                    reason="val_X / cache / soglie non presenti")
def test_forward_reale_fedelta():
    """Package s_dae == dae_score_val; logit via fold == PA on the cached phi; 0 sign flips."""
    K = 5000
    w = _load_w()
    infer.compute_fold(w)
    valX = np.load(_VALX, mmap_mode="r")[:K].astype(np.float32)
    dae_score = np.load(_DAE_SCORE, mmap_mode="r")[:K]
    z_s = np.load(_ZS, mmap_mode="r")[:K].astype(np.float32)
    r_w = np.load(_RW, mmap_mode="r")[:K].astype(np.float32)

    z, Y_hat = infer.forward_dae(valX, w)
    s_dae, _, logit_fold = infer.compute_scores_fused(valX, Y_hat, z, w)
    # 1e-6: more than 2 orders below the DAE-only decision threshold (~3.07e-4); the measured
    # gap is ~2.4e-7 (the old 1e-3 was 3 TIMES the threshold: it would have tolerated flips)
    assert np.abs(s_dae.astype(np.float64) - dae_score.astype(np.float64)).max() < 1e-6
    # zero flips on the decision mask of the DAE-only branch, mirroring the PA assert below
    sb = json.loads(_SOGLIE.read_text())["B"]      # tau_dae@p99 lives in soglie["B"] (see load_weights)
    tau_dae = 10.0 ** (float(sb["tau_z"]) * float(sb["sd"][0]) + float(sb["mu"][0]))
    assert int(((s_dae > tau_dae) != (dae_score > tau_dae)).sum()) == 0

    phi = np.concatenate([z_s, r_w], axis=1)
    h = np.maximum(0, phi @ w["pa_W0"] + w["pa_b0"])
    h = np.maximum(0, h @ w["pa_W1"] + w["pa_b1"])
    logit_phi = (h @ w["pa_W_out"] + w["pa_b_out"]).ravel().astype(np.float32)
    assert np.abs(logit_fold.astype(np.float64) - logit_phi.astype(np.float64)).max() < 1e-2
    assert int(((logit_fold > 0) != (logit_phi > 0)).sum()) == 0     # zero decision flips


@pytest.mark.skipif(not (_SOGLIE.exists() and _SCORES.exists() and _CANON.exists()),
                    reason="thresholds.json / scores.npz / results_v2 non presenti")
def test_soglie_json_riproduce_results_v2():
    """The serialised thresholds (thresholds.json), applied to the cached scores, reproduce results_v2.json."""
    soglie = json.loads(_SOGLIE.read_text())
    # scores.npz: trusted internal artefact (fusione_eval dump), not external input.
    d = np.load(_SCORES, allow_pickle=True)
    canon = json.loads(_CANON.read_text())
    mod = canon.get("modalita", canon)
    for name in ("A", "B"):
        s = soglie[name]
        params = {"mu": np.array(s["mu"]), "sd": np.array(s["sd"]),
                  "tau_z": s["tau_z"], "theta_z": s["theta_z"],
                  "theta_union": np.inf if s["theta_union"] is None else s["theta_union"],
                  "tau_hi_z": np.inf if s["tau_hi_z"] is None else s["tau_hi_z"]}
        fpr = infer.fpr_of(infer.apply_fusion(params, d["sdae_bt"], d["lg_bt"]))
        recall = infer.recall_of(infer.apply_fusion(params, d["sdae_at"], d["lg_at"]))
        o = mod[name] if name in mod else mod[f"modalita_{name}"]
        assert fpr == pytest.approx(o["fpr_test"], abs=1e-9)
        assert recall == pytest.approx(o["recall_test"], abs=1e-9)
