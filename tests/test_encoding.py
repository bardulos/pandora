"""A2 — CSV->91 encoding of the package (infer.csv_to_features).

- GATE 1 (bit-exact): the output matches bit for bit the canonical lib/preprocessing pipeline
  (schema-driven encode + reduce + transform-apply) on a real RAW sample. Skipped if
  lib/pandas are not present (numpy-only infer_venv deploy) — VERIFIED bit-exact on 2026-07-12
  on 690 rows of data/samples/cse_raw_diverse.csv.
- ICMP characterisation (7 gated one-hot buckets) and Hypothesis property/fuzz (never crashes, finite
  (N,91) shape, ICMP one-hot consistent with the is_icmp_flow gate): self-contained (numpy+infer only).
"""
import csv as _csv
import json
import logging
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import infer

_INFER_DIR = Path(__file__).resolve().parent.parent
_REPO_ROOT = _INFER_DIR
_W = _INFER_DIR / "models" / "production" / "cse"
_SAMPLE = _REPO_ROOT / "data" / "samples" / "cse_raw_diverse.csv"

_FO = json.loads((_W / "feature_order.json").read_text())
FEATURE_ORDER = _FO["order"]
SCALER = json.loads((_W / "scaler_params.json").read_text())
LOG_FEATURES = json.loads((_W / "transform_meta.json").read_text())["log_features"]


# ============================================================ GATE 1 (bit-exact vs lib)

def _lib_available():
    try:
        import pandas  # noqa: F401
        from lib.preprocessing import encode  # noqa: F401
        from lib import utils  # noqa: F401
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _lib_available(),
                    reason="gate bit-exact: lib/preprocessing+pandas non disponibili (deploy numpy-only)")
@pytest.mark.skipif(not _SAMPLE.exists(), reason="campione data/samples/cse_raw_diverse.csv assente")
def test_gate1_encoding_bit_exact_vs_lib():
    """GATE 1 of the WP-6 mandate: csv_to_features == canonical lib pipeline, bit-exact, real sample."""
    import pandas as pd
    from lib.preprocessing import encode
    from lib import utils as common
    logging.disable(logging.CRITICAL)

    binary = _FO["binary"]
    l7_values = [int(n.split("_", 1)[1]) for n in binary if n.startswith("l7_") and n != "l7_other"]
    client_bits = [n.split("_", 1)[1] for n in binary if n.startswith("client_")]
    server_bits = [n.split("_", 1)[1] for n in binary if n.startswith("server_")]

    def lib_pipeline(df):
        df = df.copy()
        types = {}
        df = encode.clean_dirty_dns(df)
        df = encode.drop_apriori(df)
        df = encode.encode_protocol(df, types)
        df = encode.encode_l4_dst_port(df, types)
        df = encode.encode_l7_proto(df, types, schema_l7_values=l7_values)
        df = encode.encode_dns_query_type(df, types)
        df = encode.encode_tcp_flags(df, "CLIENT_TCP_FLAGS", "client", types, schema_bits=client_bits)
        df = encode.encode_tcp_flags(df, "SERVER_TCP_FLAGS", "server", types, schema_bits=server_bits)
        df = encode.derive_icmp(df, types)
        df = df.drop(columns=[c for c in ("IPV4_SRC_ADDR", "IPV4_DST_ADDR") if c in df.columns])
        df = encode.normalize_second_bytes(df)
        encode.tag_continuous(df, types)
        df, types = encode.reduce_features(df, types)
        continuous_cols = [c for c in types if types[c] == "continuous"]
        for col in LOG_FEATURES:
            df[col] = np.log1p(df[col].astype(np.float64)).astype(np.float32)
        for col, p in SCALER.items():
            df[col] = ((df[col].astype(np.float64) - p["mean"]) / p["std"]).astype(np.float32)
        for col in continuous_cols:
            df[col] = df[col].clip(*common.TRUNCATE_RANGE)
        return df[FEATURE_ORDER].to_numpy(dtype=np.float32)

    with open(_SAMPLE, newline="") as f:
        rows = list(_csv.DictReader(f))
    X_pkg = infer.csv_to_features(rows, FEATURE_ORDER, SCALER, LOG_FEATURES)
    X_lib = lib_pipeline(pd.read_csv(_SAMPLE, low_memory=False))
    assert X_pkg.shape == X_lib.shape == (len(rows), 91)
    assert np.array_equal(X_pkg, X_lib), (
        f"encoding non bit-exact: max|diff|={np.abs(X_pkg.astype(float)-X_lib.astype(float)).max():.3e}")


# ============================================================ ICMP characterisation (self-contained)

def _icmp_idx():
    return [FEATURE_ORDER.index(n) for n in infer.ICMP_BUCKETS]


@pytest.mark.parametrize("t,code,bucket", [
    (8, 0, "icmp_echo"), (0, 0, "icmp_echo"),
    (3, 3, "icmp_unreach_port"),
    (3, 9, "icmp_unreach_admin"), (3, 13, "icmp_unreach_admin"),
    (3, 0, "icmp_unreach_other"), (3, 15, "icmp_unreach_other"),
    (11, 0, "icmp_time_exceeded"), (11, 1, "icmp_time_exceeded"),
    (8, 9, "icmp_nonstandard"), (13, 1, "icmp_nonstandard"),
    (5, 1, "icmp_other"), (66, 0, "icmp_other"),
])
def test_icmp_mapping(t, code, bucket):
    rows = [{"PROTOCOL": "1", "ICMP_IPV4_TYPE": str(t), "ICMP_TYPE": str(code + t * 256)}]
    X = infer.csv_to_features(rows, FEATURE_ORDER, SCALER, LOG_FEATURES)
    block = X[0, _icmp_idx()]
    assert int(block.sum()) == 1
    assert infer.ICMP_BUCKETS[int(block.argmax())] == bucket


def test_icmp_gating_non_icmp_all_zero():
    """Non-ICMP flows with a contaminated type field -> all buckets at 0 (is_icmp_flow gate)."""
    rows = [
        {"PROTOCOL": "6",  "ICMP_IPV4_TYPE": "8",  "ICMP_TYPE": "2048"},   # TCP disguised as echo
        {"PROTOCOL": "17", "ICMP_IPV4_TYPE": "3",  "ICMP_TYPE": "771"},    # UDP disguised
        {"PROTOCOL": "1",  "ICMP_IPV4_TYPE": "8",  "ICMP_TYPE": "2048"},   # real ICMP
    ]
    X = infer.csv_to_features(rows, FEATURE_ORDER, SCALER, LOG_FEATURES)
    block = X[:, _icmp_idx()]
    assert int(block[:2].sum()) == 0
    assert int(block[2].sum()) == 1


# ============================================================ property/fuzz (Hypothesis, self-contained)

_val = st.one_of(
    st.integers(-2, 70).map(str),                    # plausible type/code/proto + negatives
    st.integers(0, 65535).map(str),                  # ports
    st.floats(allow_nan=False, allow_infinity=False, width=32).map(lambda x: repr(x)),
    st.just(""), st.just("garbage"), st.just("1e9999"),
)
_cols = ["PROTOCOL", "L4_SRC_PORT", "L4_DST_PORT", "L7_PROTO", "DNS_QUERY_TYPE",
         "CLIENT_TCP_FLAGS", "SERVER_TCP_FLAGS", "ICMP_TYPE", "ICMP_IPV4_TYPE",
         "IN_BYTES", "MAX_TTL", "TCP_WIN_MAX_OUT", "SRC_TO_DST_SECOND_BYTES"]


@settings(max_examples=120, deadline=None)
@given(st.lists(st.dictionaries(st.sampled_from(_cols), _val), min_size=0, max_size=40))
def test_fuzz_csv_to_features_never_crashes_and_wellformed(rows):
    """csv_to_features on arbitrary/malformed rows: never crashes, finite float32 (N,91) shape,
    ICMP one-hot consistent with the gate (sum<=1, ==1 only if PROTOCOL parses to 1)."""
    X = infer.csv_to_features(rows, FEATURE_ORDER, SCALER, LOG_FEATURES)
    assert X.shape == (len(rows), 91)
    assert X.dtype == np.float32
    assert np.isfinite(X).all()
    if len(rows):
        icmp = X[:, _icmp_idx()]
        s = icmp.sum(axis=1)
        assert (s <= 1).all()
        for i, r in enumerate(rows):
            is_icmp = infer._to_int(r.get("PROTOCOL", "")) == 1
            assert s[i] == (1 if is_icmp else 0)


@settings(max_examples=40, deadline=None)
@given(st.integers(0, 40), st.integers(0, 40), st.booleans())
def test_fuzz_icmp_onehot_partition(t, c, is_icmp):
    proto = "1" if is_icmp else "6"
    rows = [{"PROTOCOL": proto, "ICMP_IPV4_TYPE": str(t), "ICMP_TYPE": str(t * 256 + c)}]
    X = infer.csv_to_features(rows, FEATURE_ORDER, SCALER, LOG_FEATURES)
    assert int(X[0, _icmp_idx()].sum()) == (1 if is_icmp else 0)
