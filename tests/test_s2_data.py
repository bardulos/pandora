"""Punto d'ingresso unico alla cache phi (lib/secondo_stadio/data.py): split leak-free
deterministico e disgiunto, z_s MAI ristandardizzato (bit-identico alla cache), stream RNG
compatibile col legacy per il PA, split attacchi per il ceiling, assemble_phi, load_tau_dae."""
import numpy as np
import pytest

from lib.secondo_stadio import constants as C
from lib.secondo_stadio.data import (assemble_phi, load_phi_cache, load_tau_dae,
                                     load_test_context)


@pytest.fixture(scope="module")
def cache(phi_cache_dir):
    return load_phi_cache(phi_cache_dir, phi_cache_dir / "val_Attack.npy",
                          es_n_attacks=40)


def test_split_disjoint_and_deterministic(phi_cache_dir, cache):
    again = load_phi_cache(phi_cache_dir, phi_cache_dir / "val_Attack.npy",
                           es_n_attacks=40)
    np.testing.assert_array_equal(cache["idx_train"], again["idx_train"])
    np.testing.assert_array_equal(cache["idx_select"], again["idx_select"])
    np.testing.assert_array_equal(cache["att_es"], again["att_es"])
    assert not set(cache["idx_train"]) & set(cache["idx_select"])
    n_ben = len(cache["ben_pos"])
    assert len(cache["idx_train"]) == int(n_ben * 0.8)
    assert len(cache["idx_train"]) + len(cache["idx_select"]) == n_ben


def test_zs_never_restandardized(phi_cache_dir, cache):
    # invariante anti-doppia-standardizzazione: z_s in uscita == contenuto file, bit-exact
    raw = np.load(phi_cache_dir / "z_s_val.npy")
    np.testing.assert_array_equal(cache["Zs"], raw)
    raw_r = np.load(phi_cache_dir / "r_val_w.npy")
    np.testing.assert_array_equal(np.asarray(cache["R"]), raw_r)


def test_pa_rng_stream_matches_legacy(phi_cache_dir, cache):
    # attack_split=False: lo stream RNG replica il legacy (permutation -> choice att_es)
    rng = np.random.default_rng(C.SPLIT_SEED)
    rng.permutation(len(cache["ben_pos"]))
    expected_es = np.sort(rng.choice(cache["att_pos"], size=40, replace=False))
    np.testing.assert_array_equal(cache["att_es"], expected_es)


def test_att_es_subset_and_full_when_large(phi_cache_dir, cache):
    assert set(cache["att_es"]) <= set(cache["att_pos"])
    full = load_phi_cache(phi_cache_dir, phi_cache_dir / "val_Attack.npy",
                          es_n_attacks=10_000)  # pool piu' piccolo del subsample
    np.testing.assert_array_equal(full["att_es"], full["att_pos"])


def test_attack_split_for_ceiling(phi_cache_dir):
    d = load_phi_cache(phi_cache_dir, phi_cache_dir / "val_Attack.npy",
                       es_n_attacks=15, attack_split=True)
    att_train, att_select = d["att_train"], d["att_select"]
    assert not set(att_train) & set(att_select)
    assert set(att_train) | set(att_select) == set(d["att_pos"])
    assert len(att_train) == int(len(d["att_pos"]) * 0.8)
    # att_es campionato dal SOLO att_select (leak-free: l'80% e' nel training del ceiling)
    assert set(d["att_es"]) <= set(att_select)


def test_benign_positions_are_benign(phi_cache_dir, cache):
    labs = cache["val_attack"]
    assert (labs[cache["ben_pos"]] == "Benign").all()
    assert (labs[cache["att_pos"]] != "Benign").all()


def test_assemble_phi_shape_and_order(cache):
    idx = cache["ben_pos"][cache["idx_select"][:7]]
    phi = assemble_phi(cache["Zs"], cache["R"], idx)
    assert phi.shape == (7, C.PHI_DIM)
    assert phi.dtype == np.float32
    np.testing.assert_array_equal(phi[:, :C.Z_DIM], cache["Zs"][idx])
    np.testing.assert_array_equal(phi[:, C.Z_DIM:], np.asarray(cache["R"][idx]))


def test_load_tau_dae(phi_cache_dir):
    assert load_tau_dae(phi_cache_dir / "l1l2_table.csv") == pytest.approx(0.5)
    with pytest.raises(ValueError):
        load_tau_dae(phi_cache_dir / "l1l2_table.csv", metric="inesistente")


def test_load_test_context(phi_cache_dir):
    t = load_test_context(phi_cache_dir, phi_cache_dir / "test_Attack.npy")
    assert t["Zs"].shape[1] == C.Z_DIM
    assert t["R"].shape[1] == C.R_DIM
    assert len(t["ben_pos"]) + len(t["att_pos"]) == len(t["test_attack"])
    assert len(t["dae_score"]) == len(t["test_attack"])


def test_incoherent_cache_raises(phi_cache_dir, tmp_path):
    # etichette di lunghezza sbagliata -> errore esplicito, non silenzio
    bad = tmp_path / "bad_Attack.npy"
    np.save(bad, np.array(["Benign"] * 10, dtype=object), allow_pickle=True)
    with pytest.raises(ValueError):
        load_phi_cache(phi_cache_dir, bad)
