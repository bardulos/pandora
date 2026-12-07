"""FZ1 — robustezza ingestione/codifica: round-trip parquet + fuzzing dei codificatori
con strategie Hypothesis vincolate al dominio NF-v3 (protocolli, porte, flag, DNS)."""

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from lib.preprocessing import encode


def test_parquet_roundtrip_identico():
    """Lo snapshot parquet snappy ricostruisce un dataframe identico (md5-equivalence intent)."""
    df = pd.DataFrame({
        "L4_DST_PORT": [53, 443, 22],
        "IN_BYTES": [100, 200, 300],
        "Label": [0, 1, 0],
        "Attack": ["Benign", "AttackA", "Benign"],
    })
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "x.parquet"
        df.to_parquet(p, compression="snappy", index=False)
        back = pd.read_parquet(p)
    pd.testing.assert_frame_equal(df, back)


# ---- fuzzing codificatori: dominio NF-v3 ----

_n = st.integers(min_value=5, max_value=200)


@settings(max_examples=60, deadline=None)
@given(protos=st.lists(st.sampled_from([1, 6, 17, 47, 99]), min_size=5, max_size=200))
def test_fuzz_encode_protocol_onehot_partition(protos):
    df = pd.DataFrame({"PROTOCOL": protos})
    out = encode.encode_protocol(df, {})
    onehot = out[["proto_tcp", "proto_udp", "proto_other"]].to_numpy()
    # esattamente uno tra tcp/udp/other attivo per riga
    assert (onehot.sum(axis=1) == 1).all()
    for col in ("proto_tcp", "proto_udp", "proto_other", "is_icmp_flow"):
        assert set(np.unique(out[col])) <= {0, 1}


@settings(max_examples=60, deadline=None)
@given(ports=st.lists(st.integers(min_value=0, max_value=65535), min_size=5, max_size=200))
def test_fuzz_encode_l4_buckets_binary_and_no_nan(ports):
    df = pd.DataFrame({"L4_DST_PORT": ports})
    out = encode.encode_l4_dst_port(df, {})
    bucket_cols = [name for name, _ in encode.common.L4_PORT_BUCKETS] + ["port_other_low", "port_high"]
    sub = out[bucket_cols].to_numpy()
    assert not np.isnan(sub).any()
    assert set(np.unique(sub)) <= {0, 1}
    # ogni porta cade in al piu' un bucket-nominale + (other_low|high); somma >=1
    assert (sub.sum(axis=1) >= 1).all()


@settings(max_examples=50, deadline=None)
@given(flags=st.lists(st.integers(min_value=0, max_value=255), min_size=5, max_size=300))
def test_fuzz_encode_tcp_flags_binary(flags):
    df = pd.DataFrame({"SERVER_TCP_FLAGS": flags})
    out = encode.encode_tcp_flags(df, "SERVER_TCP_FLAGS", "server", {})
    assert "SERVER_TCP_FLAGS" not in out.columns
    for col in out.columns:
        if col.startswith("server_"):
            assert set(np.unique(out[col])) <= {0, 1}


@settings(max_examples=50, deadline=None)
@given(q=st.lists(st.integers(min_value=0, max_value=300), min_size=5, max_size=200))
def test_fuzz_encode_dns_query_type_consistency(q):
    df = pd.DataFrame({"DNS_QUERY_TYPE": q})
    out = encode.encode_dns_query_type(df, {})
    # is_dns = (q>0); a/aaaa/other sono sottoinsiemi disgiunti di is_dns
    is_dns = (np.array(q) > 0).astype(int)
    np.testing.assert_array_equal(out["is_dns_flow"].to_numpy(), is_dns)
    subtypes = out[["dns_type_a", "dns_type_aaaa", "dns_type_other"]].to_numpy()
    assert (subtypes.sum(axis=1) == is_dns).all()
