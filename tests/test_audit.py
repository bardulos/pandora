"""PT-audit — le 8 analisi dello stage audit (lib/preprocessing/data.py).

I sette helper storici erano privi di test: qui vengono coperti per invarianti strutturali
(soglie, ordinamenti, chiavi, determinismo), non per valori assoluti — i valori assoluti sono
il referto di runs/preprocessing/, non materia di unit test. L'ottava analisi
(compute_information_cost) e' superficie nuova e ha in piu' i casi limite: copia esatta,
indipendenza, NaN, colonna costante, target assente.
"""
import json

import numpy as np
import pandas as pd
import pytest

from lib import utils as common
from lib.preprocessing import data


# ---------------------------------------------------------------------------
# 8. compute_information_cost — superficie nuova
# ---------------------------------------------------------------------------

def test_information_cost_chiavi_e_invarianti(encoded_1k, feature_types_encoded):
    res = data.compute_information_cost(encoded_1k, ["TCP_WIN_MAX_IN"],
                                        feature_types_encoded, n_bins=50, top_n=5)
    assert len(res) == 1
    r = res[0]
    assert set(r) == {"feature", "H", "n_bins_effettivi", "n_rows", "n_confrontate",
                      "argmax", "quota_max_pct", "unica_pct", "top"}
    assert r["feature"] == "TCP_WIN_MAX_IN"
    assert r["H"] > 0
    assert len(r["top"]) <= 5
    mis = [e["MI"] for e in r["top"]]
    assert mis == sorted(mis, reverse=True)
    assert set(r["top"][0]) == {"other", "MI", "quota_pct", "n_rows_comuni"}
    assert r["argmax"] == r["top"][0]["other"]
    assert r["quota_max_pct"] == pytest.approx(r["top"][0]["quota_pct"])
    assert r["quota_max_pct"] + r["unica_pct"] == pytest.approx(100.0)
    assert 0 < r["n_confrontate"] <= len(feature_types_encoded) - 1


def test_information_cost_copia_esatta_cattura_tutto():
    """b e' una copia identica di a: la MI satura l'entropia, quota = 100%."""
    a = np.arange(500, dtype=float)
    df = pd.DataFrame({"a": a, "b": a.copy()})
    types = {"a": "continuous", "b": "continuous"}
    r = data.compute_information_cost(df, ["a"], types, n_bins=10)[0]
    assert r["top"][0]["other"] == "b"
    assert r["top"][0]["MI"] == pytest.approx(r["H"])
    assert r["top"][0]["quota_pct"] == pytest.approx(100.0)
    assert r["unica_pct"] == pytest.approx(0.0)


def test_information_cost_indipendenti_quota_bassa():
    """Colonne indipendenti: quota vicina a zero. Soglia lasca, la MI ha bias positivo
    su campione finito (~(b_a-1)(b_b-1)/(2N) nat)."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"a": rng.uniform(size=4000), "b": rng.uniform(size=4000)})
    types = {"a": "continuous", "b": "continuous"}
    r = data.compute_information_cost(df, ["a"], types, n_bins=5)[0]
    assert r["quota_max_pct"] < 5.0
    assert r["unica_pct"] > 95.0


def test_information_cost_esclude_colonne_costanti():
    """Una colonna costante ha MI nulla per definizione: non entra fra le confrontate,
    ne' binaria ne' continua (il controllo nunique e' simmetrico sui due rami)."""
    rng = np.random.default_rng(3)
    n = 300
    df = pd.DataFrame({"target": rng.uniform(size=n),
                       "utile": rng.uniform(size=n),
                       "bin_costante": np.zeros(n, dtype=np.uint8),
                       "cont_costante": np.full(n, 7.0)})
    types = {"target": "continuous", "utile": "continuous",
             "bin_costante": "binary", "cont_costante": "continuous"}
    r = data.compute_information_cost(df, ["target"], types, n_bins=5)[0]
    assert r["n_confrontate"] == 1
    assert [e["other"] for e in r["top"]] == ["utile"]


def test_information_cost_target_assente(encoded_1k, feature_types_encoded):
    assert data.compute_information_cost(encoded_1k, ["NON_ESISTE"],
                                         feature_types_encoded) == []


def test_information_cost_target_costante():
    """Target costante: nunique < 2, saltato senza eccezione."""
    df = pd.DataFrame({"a": np.zeros(100), "b": np.arange(100, dtype=float)})
    types = {"a": "continuous", "b": "continuous"}
    assert data.compute_information_cost(df, ["a"], types, n_bins=5) == []


def test_information_cost_nan_allineamento():
    """NaN nella colonna confrontata: la MI si calcola sull'intersezione delle righe valide."""
    a = np.arange(200, dtype=float)
    b = a.copy()
    b[100:] = np.nan
    df = pd.DataFrame({"a": a, "b": b, "c": a.copy()})
    types = {"a": "continuous", "b": "continuous", "c": "continuous"}
    r = data.compute_information_cost(df, ["a"], types, n_bins=5)[0]
    per_other = {e["other"]: e for e in r["top"]}
    assert r["n_rows"] == 200
    assert per_other["b"]["n_rows_comuni"] == 100
    assert per_other["c"]["n_rows_comuni"] == 200


def test_information_cost_target_binario():
    """Target binario: ramo diretto, nessun qcut, due soli bin."""
    rng = np.random.default_rng(1)
    flag = (rng.uniform(size=300) > 0.5).astype(np.uint8)
    df = pd.DataFrame({"flag": flag, "x": rng.uniform(size=300)})
    types = {"flag": "binary", "x": "continuous"}
    r = data.compute_information_cost(df, ["flag"], types, n_bins=5)[0]
    assert r["n_bins_effettivi"] == 2
    assert r["H"] == pytest.approx(float(np.log(2)), rel=0.05)


def test_information_cost_deterministica(encoded_1k, feature_types_encoded):
    kw = dict(n_bins=50, top_n=5)
    a = data.compute_information_cost(encoded_1k, ["TCP_WIN_MAX_IN"], feature_types_encoded, **kw)
    b = data.compute_information_cost(encoded_1k, ["TCP_WIN_MAX_IN"], feature_types_encoded, **kw)
    assert a == b


def test_information_cost_tcp_win_max_in_ordinamento(encoded_1k, feature_types_encoded):
    """LONGEST_FLOW_PKT e MAX_IP_PKT_LEN sono a rho=1,0 fra loro: stessa MI, in testa a pari
    merito; TCP_FLAGS segue. Stesso ordinamento osservato sul dataset intero."""
    r = data.compute_information_cost(encoded_1k, ["TCP_WIN_MAX_IN"],
                                      feature_types_encoded, n_bins=50, top_n=5)[0]
    primi_due = {e["other"] for e in r["top"][:2]}
    assert primi_due == {"LONGEST_FLOW_PKT", "MAX_IP_PKT_LEN"}
    assert r["top"][0]["MI"] == pytest.approx(r["top"][1]["MI"])
    assert "TCP_FLAGS" in [e["other"] for e in r["top"][:4]]


# ---------------------------------------------------------------------------
# 1-7. gli helper storici, finora scoperti
# ---------------------------------------------------------------------------

def _continue(types):
    return [c for c, t in types.items() if t == "continuous"]


def test_spearman_ff_soglia_e_ordine(encoded_1k, feature_types_encoded):
    cont = _continue(feature_types_encoded)
    pairs = data.compute_spearman_ff(encoded_1k, cont, threshold=0.90)
    assert pairs, "il campione contiene coppie note a rho=1,0"
    assert all(abs(rho) >= 0.90 for _, _, rho in pairs)
    assert [abs(rho) for _, _, rho in pairs] == sorted((abs(r) for _, _, r in pairs), reverse=True)
    assert all(a != b for a, b, _ in pairs)
    viste = {(a, b) for a, b, _ in pairs}
    assert not any((b, a) in viste for a, b in viste), "triangolo superiore: mai la simmetrica"


def test_spearman_fl_salta_rank_costante():
    rng = np.random.default_rng(2)
    n = 400
    label = np.repeat([0, 1], n // 2)
    df = pd.DataFrame({"costante": np.ones(n),
                       "forte": label + rng.normal(0, 0.05, n),
                       "debole": rng.normal(0, 1, n),
                       "Label": label})
    res = data.compute_spearman_fl(df, ["costante", "forte", "debole"], threshold=0.10)
    nomi = [f for f, _ in res]
    assert "costante" not in nomi
    assert nomi[0] == "forte"
    assert all(abs(rho) >= 0.10 for _, rho in res)
    assert [abs(r) for _, r in res] == sorted((abs(r) for _, r in res), reverse=True)


def test_mi_label_top_n_e_dominio(encoded_1k, feature_types_encoded):
    res = data.compute_mi_label(encoded_1k, feature_types_encoded, top_n=10)
    assert len(res) == 10
    vals = [v for _, v in res]
    assert vals == sorted(vals, reverse=True)
    assert all(0.0 <= v <= 1.0 for v in vals)
    tipi = {feature_types_encoded[f] for f, _ in res}
    assert tipi <= {"binary", "continuous"}


def test_rf_importance_deterministica_e_normalizzata(encoded_1k, feature_types_encoded):
    cols = list(feature_types_encoded)
    kw = dict(n_sample=1_000, n_folds=3, random_state=42)
    a = data.compute_rf_importance(encoded_1k, cols, top_n=len(cols), **kw)
    b = data.compute_rf_importance(encoded_1k, cols, top_n=len(cols), **kw)
    assert a == b
    assert sum(v for _, v in a) == pytest.approx(1.0, abs=1e-6)
    assert [v for _, v in a] == sorted((v for _, v in a), reverse=True)
    assert len(data.compute_rf_importance(encoded_1k, cols, top_n=5, **kw)) == 5


def test_distributional_shift_chiavi_dinamiche(encoded_1k, samples_dir, feature_types_encoded):
    unsw = pd.read_parquet(samples_dir / "unsw_encoded_1k.parquet")
    cont = _continue(feature_types_encoded) + ["COLONNA_SOLO_NEL_PRIMARY"]
    primary = encoded_1k[encoded_1k["Label"] == 0].copy()
    primary["COLONNA_SOLO_NEL_PRIMARY"] = 1.0
    res = data.compute_distributional_shift(primary, ("unsw", unsw[unsw["Label"] == 0]),
                                            cont, sample_size=500, top_n=10)
    assert res
    assert all(set(r) == {"feature", "w_unsw", "ks_unsw"} for r in res)
    assert all(0.0 <= r["ks_unsw"] <= 1.0 for r in res)
    assert [r["w_unsw"] for r in res] == sorted((r["w_unsw"] for r in res), reverse=True)
    assert "COLONNA_SOLO_NEL_PRIMARY" not in [r["feature"] for r in res]


def test_variance_decomposition_split_keep(encoded_1k, feature_types_encoded):
    cont = _continue(feature_types_encoded)
    flags = {"MAX_TTL": "has_ttl"}
    res = data.compute_variance_decomposition(encoded_1k, cont, existing_flags=flags,
                                              threshold=0.5)
    assert len(res) == len(cont)
    assert [r["rapporto"] for r in res] == sorted((r["rapporto"] for r in res), reverse=True)
    for r in res:
        assert 0.0 <= r["pct_zero"] <= 100.0
        atteso = "SPLIT" if r["rapporto"] > 0.5 else "KEEP"
        assert r["nota"].startswith(atteso)
        if r["feature"] == "MAX_TTL":
            assert "flag esistente: has_ttl" in r["nota"]


def test_conditional_entropy_identita():
    a = np.arange(500, dtype=float)
    df = pd.DataFrame({"a": a, "b": a.copy(), "c": np.concatenate([a[:250], a[:250]])})
    res = data.compute_conditional_entropy_pairs(df, [("a", "b", 1.0), ("a", "c", 0.99)],
                                                 n_bins=10)
    identita = res[0]
    assert identita["H_a_given_b"] == pytest.approx(0.0)
    assert identita["H_b_given_a"] == pytest.approx(0.0)
    assert identita["MI"] == pytest.approx(identita["H_a"])
    assert identita["keep"] == "a"
    misto = res[1]
    assert misto["keep"] == ("a" if misto["H_a"] >= misto["H_b"] else "b")


# ---------------------------------------------------------------------------
# run_audit_stage — integrazione
# ---------------------------------------------------------------------------

CHIAVI_ATTESE = ["primary", "n_continuous", "n_binary",
                 "spearman_ff", "spearman_fl", "mi_label", "rf_importance",
                 "distributional_shift", "variance_decomposition", "conditional_entropy",
                 "information_cost"]


def test_run_audit_stage_otto_chiavi(tmp_path, samples_dir):
    out = tmp_path / "audit"
    out.mkdir()
    data.run_audit_stage({"primary": str(samples_dir / "cse_encoded_1k.parquet"),
                          "schema_from": str(samples_dir / "feature_types.json"),
                          "compare": str(samples_dir / "unsw_encoded_1k.parquet"),
                          "out_dir": str(out)})
    res = json.loads((out / "audit_results.json").read_text())
    assert list(res) == CHIAVI_ATTESE, "le 7 chiavi storiche invariate in forma E in ordine"
    assert res["n_continuous"] + res["n_binary"] == 91
    assert isinstance(res["information_cost"], list)
    assert res["information_cost"][0]["feature"] == common.INFORMATION_COST_TARGETS[0]
    testo = (out / "log.txt").read_text(encoding="utf-8")
    assert "--- 8. Costo informativo" in testo
    assert "quota massima" in testo


def test_run_audit_stage_out_dir_mancante(tmp_path, samples_dir):
    with pytest.raises(FileNotFoundError):
        data.run_audit_stage({"primary": str(samples_dir / "cse_encoded_1k.parquet"),
                              "schema_from": str(samples_dir / "feature_types.json"),
                              "compare": str(samples_dir / "unsw_encoded_1k.parquet"),
                              "out_dir": str(tmp_path / "inesistente")})
