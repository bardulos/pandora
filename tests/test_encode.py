"""PT2 — codifica feature (protocollo, porte L4, flag TCP, DNS) e reduce (drop audit + flag)."""

import numpy as np
import pandas as pd

from lib import utils as common
from lib.preprocessing import encode


def test_encode_protocol_one_hot():
    df = pd.DataFrame({"PROTOCOL": [6, 17, 1, 99]})
    types = {}
    out = encode.encode_protocol(df.copy(), types)
    assert "PROTOCOL" not in out.columns
    assert out["proto_tcp"].tolist() == [1, 0, 0, 0]
    assert out["proto_udp"].tolist() == [0, 1, 0, 0]
    assert out["is_icmp_flow"].tolist() == [0, 0, 1, 0]
    # proto_other = NOT in {6,17}: ICMP (1) e 99 entrambi "other"; is_icmp_flow e' ortogonale
    assert out["proto_other"].tolist() == [0, 0, 1, 1]
    assert types["proto_tcp"] == "binary"


def test_encode_l4_dst_port_buckets_and_continuity():
    df = pd.DataFrame({"L4_DST_PORT": [53, 443, 22, 80, 50000, 99]})
    types = {}
    out = encode.encode_l4_dst_port(df.copy(), types)
    assert out["port_dns"].tolist() == [1, 0, 0, 0, 0, 0]
    assert out["port_https"].tolist() == [0, 1, 0, 0, 0, 0]
    assert out["port_ssh"].tolist() == [0, 0, 1, 0, 0, 0]
    assert out["port_high"].tolist() == [0, 0, 0, 0, 1, 0]   # 50000 >=1024 non assegnato
    assert out["port_other_low"].tolist() == [0, 0, 0, 0, 0, 1]  # 99 <1024 non assegnato
    # L4_DST_PORT resta continua (non droppata)
    assert "L4_DST_PORT" in out.columns


def test_encode_tcp_flags_bit_decomposition():
    # bit syn=1 (val 2), ack=4 (val 16): costruisco una colonna con entrambi attivi spesso
    vals = [2 | 16] * 500 + [0] * 500  # syn+ack su meta'
    df = pd.DataFrame({"CLIENT_TCP_FLAGS": vals})
    types = {}
    out = encode.encode_tcp_flags(df.copy(), "CLIENT_TCP_FLAGS", "client", types)
    assert "CLIENT_TCP_FLAGS" not in out.columns
    # syn e ack superano la soglia (>=100 set, <= n-100): generati
    assert out["client_syn"].sum() == 500
    assert out["client_ack"].sum() == 500
    # fin (bit0) mai attivo: costante 0 -> SKIPPED
    assert "client_fin" not in out.columns


def test_encode_dns_query_type():
    df = pd.DataFrame({"DNS_QUERY_TYPE": [0, 1, 28, 5]})
    types = {}
    out = encode.encode_dns_query_type(df.copy(), types)
    assert out["is_dns_flow"].tolist() == [0, 1, 1, 1]
    assert out["dns_type_a"].tolist() == [0, 1, 0, 0]
    assert out["dns_type_aaaa"].tolist() == [0, 0, 1, 0]
    assert out["dns_type_other"].tolist() == [0, 0, 0, 1]


def test_reduce_drops_audit_and_adds_sparse_flags(encoded_1k, feature_types_encoded):
    df_out, types_out = encode.reduce_features(encoded_1k, feature_types_encoded)
    for dropped in common.AUDIT_DROP_FEATURES:
        assert dropped not in df_out.columns
        assert dropped not in types_out
    for src, flag in common.SPARSE_SPLIT_FLAGS.items():
        assert flag in df_out.columns
        assert types_out[flag] == "binary"
        # flag = (src > 0)
        np.testing.assert_array_equal(
            df_out[flag].to_numpy(), (encoded_1k[src] > 0).astype(np.uint8).to_numpy())


def test_reduce_does_not_mutate_caller_types(encoded_1k, feature_types_encoded):
    before = dict(feature_types_encoded)
    encode.reduce_features(encoded_1k, feature_types_encoded)
    assert feature_types_encoded == before  # reduce lavora su copia
