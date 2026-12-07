#!/usr/bin/env python3
# TAG: ONE-SHOT | 2026-07-17 | Fase 2 riverifica lib<->infer | modulo condiviso del differential | vedi docs/refactoring_censimento.md
"""Modulo condiviso del differential lib <-> infer (NON standalone: importato dai tool f2_*).

`lib_pipeline` replica il wiring canonico di inference/tests/test_encoding.py:60-83 (GATE 1),
UNICA altra copia nel repo: la coerenza fra le due e' asserita dal test permanente
(inference/tests/test_diff_lib_infer.py) sullo stesso campione del GATE 1 — se una delle due
copie deriva, uno dei due test se ne accorge.

Differenze dichiarate rispetto al GATE 1:
 * restituisce ANCHE gli indici di riga sopravvissuti a `clean_dirty_dns` (lib DROPPA le righe
   con DNS_QUERY_TYPE>255; infer non droppa mai: divergenza STRUTTURALE, contabilizzata a
   parte, non skew di encoding);
 * `coerce_num` porta le colonne numeriche a float64 con `pd.to_numeric(errors="coerce")`
   (vuoto/illeggibile -> NaN): e' la semantica della colonna float64 di `pd.read_csv` sul
   file intero. Con `chunksize` pandas puo' inferire dtype DIVERSI per chunk (un chunk tutto
   interi -> int64), quindi la coercizione esplicita e' l'unico modo di avere l'oracolo
   stabile a blocchi. Equivale al full-file quando le colonne numeriche sono pulite
   (riscontro nel censimento f2_0).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))                      # lib/
sys.path.insert(0, str(REPO / "inference"))        # infer

from lib import utils as common                    # noqa: E402
from lib.preprocessing import encode               # noqa: E402
import infer                                       # noqa: E402

_W = REPO / "inference" / "modelli" / "produzione" / "cse"
_FO = json.loads((_W / "feature_order.json").read_text())
FEATURE_ORDER = _FO["order"]
SCALER = json.loads((_W / "scaler_params.json").read_text())
LOG_FEATURES = json.loads((_W / "transform_meta.json").read_text())["log_features"]

L7_VALUES = [int(n.split("_", 1)[1]) for n in _FO["binary"]
             if n.startswith("l7_") and n != "l7_other"]
CLIENT_BITS = [n.split("_", 1)[1] for n in _FO["binary"] if n.startswith("client_")]
SERVER_BITS = [n.split("_", 1)[1] for n in _FO["binary"] if n.startswith("server_")]

# colonne NON numeriche dell'header nProbe (mai coercite)
_COLONNE_TESTO = {"IPV4_SRC_ADDR", "IPV4_DST_ADDR", "Attack"}


def coerce_num(df):
    """Colonne numeriche -> float64 (vuoto/illeggibile -> NaN). V. docstring del modulo."""
    df = df.copy()
    for c in df.columns:
        if c not in _COLONNE_TESTO:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def lib_pipeline(df):
    """Catena lib canonica (replica di test_encoding.py:60-83). Ritorna (X, indici_superstiti)."""
    df = df.copy()
    types = {}
    df = encode.clean_dirty_dns(df)
    idx = df.index.tolist()                        # righe sopravvissute al drop DNS>255
    df = encode.drop_apriori(df)
    df = encode.encode_protocol(df, types)
    df = encode.encode_l4_dst_port(df, types)
    df = encode.encode_l7_proto(df, types, schema_l7_values=L7_VALUES)
    df = encode.encode_dns_query_type(df, types)
    df = encode.encode_tcp_flags(df, "CLIENT_TCP_FLAGS", "client", types, schema_bits=CLIENT_BITS)
    df = encode.encode_tcp_flags(df, "SERVER_TCP_FLAGS", "server", types, schema_bits=SERVER_BITS)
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
    return df[FEATURE_ORDER].to_numpy(dtype=np.float32), idx


def infer_pipeline(rows):
    """Il percorso di deploy VERO (nessuna replica)."""
    return infer.csv_to_features(rows, FEATURE_ORDER, SCALER, LOG_FEATURES)


def compare_chunk(rows, df):
    """Differential su un chunk allineato. `df` gia' coercito o grezzo (coerce qui).

    Ritorna dict con X di entrambi (righe allineate post-drop), indici droppati da lib, e
    la matrice booleana di divergenza bit-exact."""
    df = df.reset_index(drop=True)     # read_csv(chunksize) porta l'indice GLOBALE del file
    X_lib, idx = lib_pipeline(coerce_num(df))
    rows_allineate = [rows[i] for i in idx]
    X_inf = infer_pipeline(rows_allineate)
    assert X_lib.shape == X_inf.shape
    return {
        "X_lib": X_lib,
        "X_inf": X_inf,
        "righe_droppate_da_lib": [i for i in range(len(rows)) if i not in set(idx)],
        "diff": X_lib != X_inf,
        "idx": idx,
    }
