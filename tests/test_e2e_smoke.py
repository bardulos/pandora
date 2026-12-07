"""Test end-to-end "da zero" della codebase (smoke, un solo file).

Percorre l'intera catena sui campioni leggeri di data/samples/, senza toccare runs/:
gira quindi anche su un clone pulito del repository (es. il futuro repo GitHub).

  RAW NF-v3 (690 flussi) --encode(schema canonico)--> 95 feature
        --reduce--> 91 (34 continue + 57 binarie)
        --transform--> split cluster-aware + scaler/log/clip -> NPZ
        --DAE canary (btl=16, 3 epoche)--> score MSE-binarie + soglia p99
        --phi = [z standardizzato | residui sbiancati] (107)--> pseudo-anomalie
        --classificatore PA canary (3 epoche)--> logit
        --fusione a 3 rami (AND / union / DAE-alto)--> decisione + MCC_bal

Il canary segue la regola di progetto (epoche minime): verifica MECCANICA e
invarianti della catena, non la qualita' del modello. btl=16 e' vincolato:
i generatori di pseudo-anomalie sono cablati a PHI_DIM = 16 + 91 = 107.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from lib.preprocessing import encode as enc
from lib.preprocessing import transform as tr
from lib.dae.model import build_dae, make_dae_loss
from lib.dae.threshold import compute_threshold
from lib.dae.evaluate import (compute_scores_and_residuals, derive_whitening,
                              whiten_residuals)
from lib.secondo_stadio.generators import generate_fakes
from lib.secondo_stadio.model import build_mlp
from lib.secondo_stadio import fusione as fus
from lib.secondo_stadio.metrics import mcc_bal

tf = pytest.importorskip("tensorflow")

SAMPLES = Path(__file__).resolve().parent.parent / "data" / "samples"
BTL = 16          # vincolato da PHI_DIM (generators)
N_FEAT_ATTESE = 91


@pytest.fixture(scope="module")
def e2e_dirs(tmp_path_factory):
    root = tmp_path_factory.mktemp("e2e")
    dirs = {k: root / k for k in ("enc", "red", "tra")}
    for d in dirs.values():
        d.mkdir()
    return dirs


def test_e2e_smoke_pipeline(e2e_dirs, raw_diverse):
    # ---------------- 1. preprocessing: encode -> reduce -> transform ----------------
    primary = e2e_dirs["enc"].parent / "raw.parquet"
    raw_diverse.to_parquet(primary, index=False)

    enc.run_encode_stage({"primary": str(primary), "out_dir": str(e2e_dirs["enc"]),
                          "schema_from": str(SAMPLES / "feature_types_v6.json")})
    encoded = next(e2e_dirs["enc"].glob("*_encoded.parquet"))

    enc.run_reduce_stage({"primary": str(encoded),
                          "schema_from": str(e2e_dirs["enc"] / "feature_types.json"),
                          "out_dir": str(e2e_dirs["red"])})
    post_audit = next(e2e_dirs["red"].glob("*post_audit*.parquet"))
    types_post = next(e2e_dirs["red"].glob("feature_types_post_audit.json"))

    tr.run_transform_stage({"primary": str(post_audit), "schema_from": str(types_post),
                            "out_dir": str(e2e_dirs["tra"]), "seed": 42})

    order = json.loads((e2e_dirs["tra"] / "feature_order.json").read_text())
    feature_order = order["order"] if isinstance(order, dict) and "order" in order else order
    assert len(feature_order) == N_FEAT_ATTESE, (
        f"schema finale atteso a {N_FEAT_ATTESE} feature, trovato {len(feature_order)}")
    types = json.loads(types_post.read_text())
    n_cont = sum(1 for c in feature_order if types[c] == "continuous")
    n_bin = len(feature_order) - n_cont
    assert (n_cont, n_bin) == (34, 57)

    def load_split(name):
        X = np.load(e2e_dirs["tra"] / f"{name}.npz")["X"]
        # allow_pickle: necessario per l'array Attack (dtype object) e SICURO qui --
        # il file e' stato scritto poche righe sopra da run_transform_stage in tmp_path
        # (dato auto-prodotto dal test, non input esterno; stesso formato della pipeline).
        lab = np.load(e2e_dirs["tra"] / f"{name}_labels.npz", allow_pickle=True)
        return X, lab["Label"], lab["Attack"]

    X_tr, y_tr, _ = load_split("train")
    X_val, y_val, att_val = load_split("val")
    assert (y_tr == 0).all(), "il train semi-supervisionato deve essere solo-benigni"
    assert X_tr.shape[1] == N_FEAT_ATTESE and X_val.shape[1] == N_FEAT_ATTESE
    assert np.isfinite(X_tr).all() and np.isfinite(X_val).all()
    assert (y_val == 1).any(), "il sample deve portare attacchi in validazione"

    # ---------------- 2. DAE canary: 3 epoche, score, soglia p99 ----------------
    tf.keras.utils.set_random_seed(42)
    cont_idx = list(range(n_cont))
    bin_idx = list(range(n_cont, N_FEAT_ATTESE))
    dae, dae_encoder = build_dae(n_features=N_FEAT_ATTESE, btl=BTL, exp=48,
                                 n_continuous=n_cont, n_binary=n_bin,
                                 continuous_idx=cont_idx, binary_idx=bin_idx,
                                 mid=32)
    dae.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                loss=make_dae_loss(cont_idx, bin_idx))
    dae.fit(X_tr, X_tr, epochs=3, batch_size=64, verbose=0)

    predict_fn = tf.function(lambda x: dae(x, training=False))
    s_val, R_val = compute_scores_and_residuals(predict_fn, X_val,
                                                n_cont=n_cont, n_bin=n_bin)
    assert s_val.shape == (len(X_val),) and R_val.shape == (len(X_val), N_FEAT_ATTESE)
    assert np.isfinite(s_val).all() and (s_val >= 0).all()

    ben = (y_val == 0)
    tau = compute_threshold(s_val[ben])
    assert np.isfinite(tau) and tau > 0
    fpr_p99 = float((s_val[ben] > tau).mean())
    assert fpr_p99 <= 0.05, f"p99 sui benigni-val: FPR empirica anomala ({fpr_p99:.3f})"

    # determinismo del forward (stesso input -> stesso score, stessa sessione)
    s_bis, _ = compute_scores_and_residuals(predict_fn, X_val, n_cont=n_cont, n_bin=n_bin)
    np.testing.assert_array_equal(s_val, s_bis)

    # ---------------- 3. phi = [Zs | R_w], pseudo-anomalie, PA canary ----------------
    z_val = dae_encoder.predict(X_val, verbose=0)
    assert z_val.shape == (len(X_val), BTL)
    mu_z = z_val[ben].mean(0)
    sd_z = z_val[ben].std(0)
    sd_z[sd_z < 1e-9] = 1.0
    Zs = ((z_val - mu_z) / sd_z).astype(np.float32)

    mu_w, L, _, _, _ = derive_whitening(R_val, att_val)
    R_w = whiten_residuals(R_val, mu_w, L)
    phi = np.hstack([Zs, R_w]).astype(np.float32)
    assert phi.shape == (len(X_val), BTL + N_FEAT_ATTESE)

    rng = np.random.default_rng(0)
    pseudo = generate_fakes(Zs[ben], R_w[ben], rng,
                            delta=0.2, alpha_lo=1.3, alpha_hi=3.2)
    assert pseudo.shape == (int(ben.sum()), BTL + N_FEAT_ATTESE)
    assert np.isfinite(pseudo).all()

    tf.keras.utils.set_random_seed(43)
    pa = build_mlp({"h1": 32, "n_layers": 2, "ratio": 0.6,
                    "dropout": 0.1, "l2_reg": 1e-6}, input_dim=BTL + N_FEAT_ATTESE)
    pa.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="binary_crossentropy")
    X_pa = np.vstack([phi[ben], pseudo])
    y_pa = np.concatenate([np.zeros(int(ben.sum())), np.ones(len(pseudo))])
    pa.fit(X_pa, y_pa, epochs=3, batch_size=64, verbose=0)

    p_val = pa.predict(phi, verbose=0).ravel()
    logit_val = fus.logit(p_val)
    assert np.isfinite(logit_val).all()

    # ---------------- 4. fusione canonica a 3 rami + metrica finale ----------------
    u = fus.to_u(s_val, logit_val)
    mu_u, sd_u = fus.fit_standardizer(u[ben])
    z2 = fus.to_z(u, mu_u, sd_u)
    tau_z = fus.tau_z_from_dae(tau, mu_u, sd_u)
    theta_z, capped = fus.and_theta_z(z2[ben], tau_z, alpha=0.01)
    theta_union = fus.calibrate_union_theta(z2[ben], tau_z, theta_z, fpr_target=0.02)
    tau_hi_z = float(np.quantile(z2[ben, 0], 0.998))

    pred_and = fus.and_predict(z2, tau_z, theta_z)
    pred_fus = fus.fuse_predict(z2, tau_z, theta_z,
                                theta_union=theta_union, tau_hi_z=tau_hi_z)
    assert pred_fus.dtype == bool and len(pred_fus) == len(X_val)
    assert (pred_and <= pred_fus).all(), "il ramo AND deve essere sottoinsieme del fuso"

    fpr = float(pred_fus[ben].mean())
    recall = float(pred_fus[~ben].mean())
    m = mcc_bal(fpr, recall)
    assert 0.0 <= fpr <= 1.0 and 0.0 <= recall <= 1.0
    assert np.isfinite(m) and -1.0 <= m <= 1.0
    # sanita' operativa: il sistema fuso non puo' allarmare tutto ne' restare muto
    # sul budget concesso quando l'AND non e' degenere
    assert fpr <= 0.25, f"FPR fuso fuori controllo sul canary ({fpr:.3f})"
