"""Test della codifica ICMP a 7 bucket one-hot gated (esperimento v5).

Copre: gating (non-ICMP -> tutti 0, anche con campo type contaminato), esclusivita'
one-hot, mapping per (type,code) secondo lo schema semantico, nonstandard (code non
valido per il type, tabella RFC), e l'encode completo su un sample RAW (i 7 bucket
in types, is_icmp_flow non emesso, nessuna continua ICMP). I volumi esatti su CSE
(tot 30084) si verificano sul dataset pieno in preprocessing, non qui.

Import di `lib` risolto al braccio 91 (v5_icmp/code/lib) dal conftest.
"""
import json

import numpy as np
import pandas as pd
import pytest

from lib.preprocessing import encode
from lib.preprocessing.encode import ICMP_BUCKETS, ICMP_VALID_CODES


def _raw(proto, t, code):
    """Riga grezza NF-v3: ICMP_IPV4_TYPE = type t; ICMP_TYPE = code + t*256."""
    return {"PROTOCOL": proto, "ICMP_IPV4_TYPE": t, "ICMP_TYPE": code + t * 256}


def _encode(rows):
    df = pd.DataFrame(rows)
    types = {}
    df = encode.encode_protocol(df, types)   # crea is_icmp_flow (gate interno, NON in types)
    df = encode.derive_icmp(df, types)        # 7 bucket; droppa raw ICMP + gate
    return df, types


# --- mapping (type, code) -> bucket atteso ---------------------------------
MAPPING_CASES = [
    ((8, 0), "icmp_echo"), ((0, 0), "icmp_echo"),
    ((3, 3), "icmp_unreach_port"),
    ((3, 9), "icmp_unreach_admin"), ((3, 10), "icmp_unreach_admin"), ((3, 13), "icmp_unreach_admin"),
    ((3, 0), "icmp_unreach_other"), ((3, 1), "icmp_unreach_other"), ((3, 2), "icmp_unreach_other"),
    ((3, 4), "icmp_unreach_other"), ((3, 15), "icmp_unreach_other"),
    ((11, 0), "icmp_time_exceeded"), ((11, 1), "icmp_time_exceeded"),
    ((8, 9), "icmp_nonstandard"), ((0, 8), "icmp_nonstandard"), ((11, 5), "icmp_nonstandard"),
    ((13, 1), "icmp_nonstandard"), ((3, 99), "icmp_nonstandard"),
    ((5, 1), "icmp_other"), ((12, 0), "icmp_other"), ((13, 0), "icmp_other"),
    ((17, 0), "icmp_other"), ((66, 0), "icmp_other"),
]


@pytest.mark.parametrize("tc,expected", MAPPING_CASES)
def test_mapping(tc, expected):
    t, code = tc
    df, _ = _encode([_raw(1, t, code)])
    B = df[ICMP_BUCKETS].to_numpy()[0]
    assert int(B.sum()) == 1, f"({t},{code}): non one-hot, somma={int(B.sum())}"
    got = ICMP_BUCKETS[int(B.argmax())]
    assert got == expected, f"({t},{code}) -> {got}, atteso {expected}"


def test_gating_non_icmp_all_zero():
    """Flussi non-ICMP -> tutti i bucket 0, anche con ICMP_TYPE/ICMP_IPV4_TYPE contaminati
    (decontaminazione: ~7.76% dei non-ICMP su CSE ha ICMP_IPV4_TYPE != 0)."""
    rows = [
        {"PROTOCOL": 6,  "ICMP_IPV4_TYPE": 8,  "ICMP_TYPE": 2048},  # TCP, sembrerebbe echo
        {"PROTOCOL": 17, "ICMP_IPV4_TYPE": 3,  "ICMP_TYPE": 771},   # UDP, sembrerebbe unreach_port
        {"PROTOCOL": 0,  "ICMP_IPV4_TYPE": 11, "ICMP_TYPE": 2816},  # other, sembrerebbe time_exceeded
        {"PROTOCOL": 1,  "ICMP_IPV4_TYPE": 8,  "ICMP_TYPE": 2048},  # ICMP vero (controllo positivo)
    ]
    df, _ = _encode(rows)
    B = df[ICMP_BUCKETS].to_numpy()
    assert int(B[:3].sum()) == 0, f"non-ICMP contaminati non azzerati: {B[:3]}"
    assert int(B[3].sum()) == 1, "il flusso ICMP vero deve accendere un bucket"


def test_one_hot_exclusivity():
    """Ogni flusso ICMP accende esattamente un bucket, su (type,code) arbitrari."""
    rng = np.random.default_rng(0)
    ts = rng.integers(0, 20, 500)
    cs = rng.integers(0, 20, 500)
    df, _ = _encode([_raw(1, int(t), int(c)) for t, c in zip(ts, cs)])
    sums = df[ICMP_BUCKETS].to_numpy().sum(axis=1)
    assert (sums == 1).all(), f"violazione one-hot: valori somma osservati {set(sums.tolist())}"


def test_nonstandard_vs_valid():
    """Code non valido per il type -> nonstandard; la coppia valida corrispondente no."""
    df, _ = _encode([_raw(1, 8, 9), _raw(1, 0, 8), _raw(1, 8, 0), _raw(1, 0, 0)])
    B = df[ICMP_BUCKETS].to_numpy()
    ns = ICMP_BUCKETS.index("icmp_nonstandard")
    echo = ICMP_BUCKETS.index("icmp_echo")
    assert int(B[0].argmax()) == ns and int(B[1].argmax()) == ns
    assert int(B[2].argmax()) == echo and int(B[3].argmax()) == echo


def test_rfc_valid_codes_table():
    """La tabella di validita' RFC e' quella dello schema (§5.6)."""
    assert ICMP_VALID_CODES == {
        0: {0}, 3: set(range(16)), 5: {0, 1, 2, 3}, 8: {0},
        11: {0, 1}, 12: {0, 1, 2}, 13: {0}, 17: {0},
    }
    assert ICMP_BUCKETS == [
        "icmp_echo", "icmp_unreach_port", "icmp_unreach_admin", "icmp_unreach_other",
        "icmp_time_exceeded", "icmp_nonstandard", "icmp_other",
    ]


def test_is_icmp_flow_internal_gate_not_emitted():
    """is_icmp_flow resta gate interno: non in df finale, non in types, nessuna continua ICMP."""
    df, types = _encode([_raw(1, 8, 0), {"PROTOCOL": 6, "ICMP_IPV4_TYPE": 0, "ICMP_TYPE": 0}])
    assert "is_icmp_flow" not in df.columns and "is_icmp_flow" not in types
    assert "ICMP_TYPE" not in df.columns and "ICMP_IPV4_TYPE" not in df.columns
    assert "ICMP_CODE_DECODED" not in types and "ICMP_TYPE_DECODED" not in types
    for b in ICMP_BUCKETS:
        assert types[b] == "binary", b


def test_encode_sample_buckets(raw_diverse, tmp_path):
    """Encode completo (no schema) su sample RAW: 7 bucket binari in types, is_icmp_flow
    non emesso, nessuna continua ICMP, one-hot per riga in {0,1}."""
    primary = tmp_path / "cse_raw.parquet"
    raw_diverse.to_parquet(primary, index=False)
    out_dir = tmp_path / "enc"
    out_dir.mkdir()
    encode.run_encode_stage({"primary": str(primary), "out_dir": str(out_dir)})
    types = json.loads((out_dir / "feature_types.json").read_text())
    for b in ICMP_BUCKETS:
        assert types.get(b) == "binary", b
    assert "is_icmp_flow" not in types
    assert "ICMP_CODE_DECODED" not in types and "ICMP_TYPE_DECODED" not in types
    df = pd.read_parquet(out_dir / "cse_encoded.parquet")
    s = df[ICMP_BUCKETS].sum(axis=1)
    assert s.isin([0, 1]).all(), "one-hot violato nell'encode completo"


# ── FZ: partizione one-hot dei bucket ICMP su (type,code) casuali (Hypothesis) ──
from hypothesis import given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402


@settings(max_examples=80, deadline=None)
@given(st.lists(st.tuples(st.booleans(), st.integers(0, 40), st.integers(0, 40)),
                min_size=1, max_size=200))
def test_fuzz_icmp_buckets_partition(rows):
    """derive_icmp su (is_icmp_flow, type, code) casuali: i 7 bucket sono binari,
    senza NaN; ogni flusso ICMP cade in ESATTAMENTE un bucket, i non-ICMP in NESSUNO;
    colonne grezze + gate droppate."""
    icmp = np.array([r[0] for r in rows], dtype=bool)
    t = np.array([r[1] for r in rows], dtype=np.int64)
    c = np.array([r[2] for r in rows], dtype=np.int64)
    df = pd.DataFrame({"is_icmp_flow": icmp, "ICMP_IPV4_TYPE": t, "ICMP_TYPE": t * 256 + c})
    types = {"is_icmp_flow": "binary", "ICMP_TYPE": "continuous", "ICMP_IPV4_TYPE": "continuous"}
    out = encode.derive_icmp(df, types)
    b = out[ICMP_BUCKETS].to_numpy()
    assert set(np.unique(b)).issubset({0, 1})
    assert not np.isnan(b.astype(float)).any()
    assert np.array_equal(b.sum(axis=1), icmp.astype(int))   # ICMP→1 bucket, non-ICMP→0
    for col in ("is_icmp_flow", "ICMP_TYPE", "ICMP_IPV4_TYPE"):
        assert col not in out.columns
    assert "is_icmp_flow" not in types
