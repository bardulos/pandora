"""Test TDD per tools/materialize_test_npy.py.

Verifica:
  - materialize() produce test_X.npy (float32, shape [N,91]) e test_y.npy (int8)
    e test_Attack.npy (str, shape [N]) a partire da NPZ sintetici;
  - val_gate() accetta un val_X.npy di riferimento identico a quello rigenerato
    e rifiuta (ritorna False) se diverso;
  - val_y derivata coincide bit-exact con (Attack!='Benign') cast int8.
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest

# --- import dal tool (da sys.path) ---
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from materialize_test_npy import materialize, val_gate  # noqa: E402


N = 200   # righe sintetiche
F = 91    # feature


def _make_oracle(tmp_path: Path) -> Path:
    """Costruisce un oracle_dir sintetico con val.npz, val_labels.npz, test.npz, test_labels.npz."""
    oracle = tmp_path / "oracle"
    oracle.mkdir()
    rng = np.random.default_rng(0)
    attacks = np.array(["Benign", "DDoS", "Benign", "SQLi"] * (N // 4))[:N]

    # val
    X_val = rng.random((N, F), dtype=np.float64).astype(np.float32)
    np.savez(oracle / "val.npz", X=X_val)
    Label_val = (attacks != "Benign").astype(np.int8)
    np.savez(oracle / "val_labels.npz", Label=Label_val, Attack=attacks)

    # test (shapes diverse per distinguerle)
    X_test = rng.random((N + 10, F), dtype=np.float64).astype(np.float32)
    attacks_test = np.concatenate([attacks, attacks[:10]])
    Label_test = (attacks_test != "Benign").astype(np.int8)
    np.savez(oracle / "test.npz", X=X_test)
    np.savez(oracle / "test_labels.npz", Label=Label_test, Attack=attacks_test)
    return oracle


def test_materialize_creates_test_npy(tmp_path):
    oracle = _make_oracle(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    info = materialize(oracle, out)
    assert (out / "test_X.npy").exists()
    assert (out / "test_y.npy").exists()
    assert (out / "test_Attack.npy").exists()
    X = np.load(out / "test_X.npy")
    y = np.load(out / "test_y.npy")
    Attack = np.load(out / "test_Attack.npy", allow_pickle=True)
    assert X.dtype == np.float32
    assert y.dtype == np.int8
    assert X.shape == (N + 10, F)
    assert y.shape == (N + 10,)
    assert Attack.shape == (N + 10,)


def test_materialize_y_matches_attack(tmp_path):
    oracle = _make_oracle(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    materialize(oracle, out)
    y = np.load(out / "test_y.npy")
    # allow_pickle: dtype=object (stringhe nostre, pipeline controllata)
    Attack = np.load(out / "test_Attack.npy", allow_pickle=True)
    expected = (Attack != "Benign").astype(np.int8)
    assert np.array_equal(y, expected), "test_y non coincide con (Attack!='Benign') int8"


def test_materialize_returns_sha256(tmp_path):
    oracle = _make_oracle(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    info = materialize(oracle, out)
    # info deve contenere sha256 di test_X, test_y
    assert "sha256_test_X" in info
    assert len(info["sha256_test_X"]) == 64           # sha256 hex
    assert "sha256_test_y" in info


def test_val_gate_passes_when_identical(tmp_path):
    oracle = _make_oracle(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    # Genera val_X.npy di riferimento con la stessa ricetta
    X_val = np.load(oracle / "val.npz")["X"].astype(np.float32)
    ref = out / "val_X_ref.npy"
    np.save(ref, X_val)
    # Il gate deve passare (bit-exact)
    assert val_gate(oracle, ref) is True


def test_val_gate_fails_when_different(tmp_path):
    oracle = _make_oracle(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    # File di riferimento sbagliato (valori diversi)
    wrong = out / "val_X_wrong.npy"
    rng = np.random.default_rng(42)
    np.save(wrong, rng.random((N, F), dtype=np.float32))
    assert val_gate(oracle, wrong) is False
