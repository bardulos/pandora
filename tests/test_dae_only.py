"""B1 — --dae-only flag: train.py trains only the DAE (step 2) + whitening (step 3), saves dae.npz +
whitening.npz and exits before the PA. Checks that dae.npz can be loaded by infer.forward_dae with
finite output (the B3 path depends exactly on this)."""
from pathlib import Path

import numpy as np
import pytest

import infer
import train

try:
    import tensorflow  # noqa: F401
    _HAVE_TF = True
except Exception:
    _HAVE_TF = False

_WD = Path(__file__).resolve().parent.parent / "models"
_HAVE_META = (_WD / "production" / "cse" / "feature_order.json").exists()


@pytest.mark.skipif(not (_HAVE_TF and _HAVE_META), reason="TF o metadati weights/cse assenti")
def test_dae_only_saves_loadable_dae(tmp_path):
    # non-degenerate synthetic input (>SIZE_BLOCK, select pool>0): 120k rows in [0,1)
    n = 120_000
    X = np.random.default_rng(0).random((n, 91)).astype(np.float32)
    npy = tmp_path / "benign.npy"
    np.save(npy, X)
    out = tmp_path / "dae_only_model"
    out.mkdir()

    train.main(["--dae-only", "--benign-npy", str(npy), "--out-dir", str(out),
                "--seed", "42", "--max-epochs-dae", "2", "--max-rows", "0",
                "--weights-src", str(_WD / "production" / "cse")])

    # PARTIAL model: dae.npz + whitening.npz present, PA/thresholds absent
    assert (out / "dae.npz").exists() and (out / "whitening.npz").exists()
    assert not (out / "pa.npz").exists() and not (out / "thresholds.json").exists()
    assert (out / "dae_report.json").exists()

    # dae.npz loadable by infer.forward_dae with finite output
    w = dict(np.load(out / "dae.npz"))
    z, Y_hat = infer.forward_dae(X[:512], w)
    assert np.isfinite(z).all() and np.isfinite(Y_hat).all()

    # s_dae (binary MSE of the residual) finite and >= 0 — exactly what the DAE-only of B3 uses
    R = (Y_hat - X[:512]).astype(np.float32)
    s_dae = np.mean(R[:, infer.BIN_SLICE] ** 2, axis=1)
    assert np.isfinite(s_dae).all() and (s_dae >= 0).all()

    # whitening.npz with the expected keys, all finite
    wh = dict(np.load(out / "whitening.npz"))
    for k in ("mu_R", "L", "sigma_R", "mu_z", "sigma_z"):
        assert k in wh and np.isfinite(wh[k]).all()


@pytest.mark.parametrize("modello", ["cse", "unsw"])
def test_dae_npz_to_keras_matches_infer_forward(modello):
    """dae_npz_to_keras rebuilds the PRODUCTION DAEs (cse, unsw): the Keras forward matches
    infer.forward_dae within the f32 precision of the matmuls. It used to point at two experimental seeds (cse_seed42/47,
    removed with the backup of the diagnostic models): the coverage now rests on the models actually delivered."""
    path = _WD / "production" / modello / "dae.npz"
    if not (_HAVE_TF and path.exists()):
        pytest.skip(f"TF o {path} assenti")
    npz = dict(np.load(path))
    model, encoder = train.dae_npz_to_keras(npz)
    X = np.random.default_rng(2).random((300, 91)).astype(np.float32)
    Yk = model(X, training=False).numpy()
    zk = encoder(X, training=False).numpy()
    z_np, Y_np = infer.forward_dae(X, npz)
    assert np.max(np.abs(Yk - Y_np)) < 1e-4
    assert np.max(np.abs(zk - z_np)) < 1e-4
    assert np.isfinite(Yk).all() and np.isfinite(zk).all()


def test_ingest_a_chunk_bit_identico_al_full_load():
    """The CHUNKED ingest of train.py (--dataset, OOM fix 2026-07-19) must produce the SAME feature
    array as loading in one block: csv_to_features is per-row (independent of the block
    size) and np.concatenate preserves its order. Covers ALL rows (no cap)."""
    import csv
    import json
    src = _WD / "production" / "cse"
    sample = _WD.parent / "data" / "samples" / "cse_raw_diverse.csv"
    if not ((src / "feature_order.json").exists() and sample.exists()):
        pytest.skip("metadati cse o campione CSV assenti")
    fo = json.loads((src / "feature_order.json").read_text())["order"]
    scaler = json.loads((src / "scaler_params.json").read_text())
    logf = json.loads((src / "transform_meta.json").read_text())["log_features"]
    with infer._open_csv(str(sample)) as f:
        rows = list(csv.DictReader(f))
    X_full = infer.csv_to_features(rows, fo, scaler, logf)
    parti = [infer.csv_to_features(rows[i:i + 250], fo, scaler, logf)
             for i in range(0, len(rows), 250)]
    X_chunk = np.concatenate(parti)
    assert X_chunk.shape == X_full.shape == (len(rows), len(fo))   # all rows
    assert np.array_equal(X_chunk, X_full)                         # bit-identical
