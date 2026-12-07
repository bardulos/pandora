"""B1 — flag --dae-only: train.py allena solo DAE (passo 2) + whitening (passo 3), salva dae.npz +
whitening.npz ed esce prima del PA. Verifica che dae.npz sia caricabile da infer.forward_dae con
output finito (il percorso B3 dipende esattamente da questo)."""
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

_WD = Path(__file__).resolve().parent.parent / "modelli"
_HAVE_META = (_WD / "produzione" / "cse" / "feature_order.json").exists()


@pytest.mark.skipif(not (_HAVE_TF and _HAVE_META), reason="TF o metadati weights/cse assenti")
def test_dae_only_saves_loadable_dae(tmp_path):
    # input sintetico non-degenere (>SIZE_BLOCK, pool select>0): 120k righe in [0,1)
    n = 120_000
    X = np.random.default_rng(0).random((n, 91)).astype(np.float32)
    npy = tmp_path / "benign.npy"
    np.save(npy, X)
    out = tmp_path / "dae_only_model"
    out.mkdir()

    train.main(["--dae-only", "--benign-npy", str(npy), "--out-dir", str(out),
                "--seed", "42", "--max-epochs-dae", "2", "--max-rows", "0",
                "--weights-src", str(_WD / "produzione" / "cse")])

    # modello PARZIALE: dae.npz + whitening.npz presenti, PA/soglie assenti
    assert (out / "dae.npz").exists() and (out / "whitening.npz").exists()
    assert not (out / "pa.npz").exists() and not (out / "soglie.json").exists()
    assert (out / "dae_report.json").exists()

    # dae.npz caricabile da infer.forward_dae con output finito
    w = dict(np.load(out / "dae.npz"))
    z, Y_hat = infer.forward_dae(X[:512], w)
    assert np.isfinite(z).all() and np.isfinite(Y_hat).all()

    # s_dae (MSE binarie del residuo) finito e >= 0 — esattamente ciò che usa il DAE-solo di B3
    R = (Y_hat - X[:512]).astype(np.float32)
    s_dae = np.mean(R[:, infer.BIN_SLICE] ** 2, axis=1)
    assert np.isfinite(s_dae).all() and (s_dae >= 0).all()

    # whitening.npz con le chiavi attese, tutte finite
    wh = dict(np.load(out / "whitening.npz"))
    for k in ("mu_R", "L", "sigma_R", "mu_z", "sigma_z"):
        assert k in wh and np.isfinite(wh[k]).all()


@pytest.mark.parametrize("modello", ["cse", "unsw"])
def test_dae_npz_to_keras_matches_infer_forward(modello):
    """dae_npz_to_keras ricostruisce i DAE di PRODUZIONE (cse, unsw): il forward Keras coincide con
    infer.forward_dae entro la precisione f32 dei matmul. Prima puntava a due semi sperimentali (cse_seed42/47,
    rimossi col backup dei modelli diagnostici): la copertura ora insiste sui modelli davvero consegnati."""
    path = _WD / "produzione" / modello / "dae.npz"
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
    """L'ingest a CHUNK di train.py (--dataset, fix OOM 2026-07-19) deve produrre lo STESSO array di
    feature del caricamento in blocco: csv_to_features e' per-riga (indipendente dalla dimensione del
    blocco) e np.concatenate ne preserva l'ordine. Copre TUTTE le righe (nessun cap)."""
    import csv
    import json
    src = _WD / "produzione" / "cse"
    sample = _WD.parent.parent / "data" / "samples" / "cse_raw_diverse.csv"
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
    assert X_chunk.shape == X_full.shape == (len(rows), len(fo))   # tutte le righe
    assert np.array_equal(X_chunk, X_full)                         # bit-identico
