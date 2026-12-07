"""lib <-> infer equivalence on the CSV->91 encoding — GATE 1 done properly (2026-07-17).

History: GATE 1 (test_encoding.py) asserts lib == infer bit-exact, but on the 690-row sample
WITHOUT fractional L7_PROTO values — it passed "by luck", blind to the L7 training/serving skew
(infer truncated the nDPI sub-protocol: 7.37 -> l7_7; the lib-encoded training had
7.37 -> l7_other). Skew measured on the UNSW test set: 4,437/285,366 rows, DAE-only FPR inflated
from 0.955% to 1.801%. Fix of 2026-07-17: `_to_l7` (exact float, NaN on empty/unreadable).

This suite pins down the equivalence WITH the critical cases inside:
  * the real GATE 1 sample + rows with the REAL fractional values of the censuses
    (runs/diff_lib_infer/censimento_*.json: 7.37/10.16 from UNSW, 91.x from the LAN);
  * Hypothesis differential fuzz (lib = oracle) with strategies anchored to the real values;
  * the KNOWN and ACCEPTED divergence (empty fields in the CONTINUOUS columns: lib->NaN propagated,
    infer->0.0) is pinned down by an xfail(strict=True): if one day it became an equivalence,
    the test reports that the contract has changed. It is not to be fixed: the frozen models
    have never seen empty continuous values (census: CSE 0, UNSW only SECOND_BYTES, which
    both pipelines zero). The "10-12% of empty values" that this note attributed to the LAN
    was an artefact of the shifted parsing, not a property of the capture: with the correct
    reader (infer._flussi, 2026-07-22) the empty values on the features are ZERO — see the detailed
    reason of the corresponding xfail. The underlying motive still holds: the deploy path is
    self-consistent, train.py and infer.py use the same csv_to_features and the same reader.

The lib-dependent tests are skipped where pandas/lib are missing (numpy-only deploy), like GATE 1.
"""
import csv as _csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

import infer

_INFER_DIR = Path(__file__).resolve().parent.parent
_REPO = _INFER_DIR
_SAMPLE = _REPO / "data" / "samples" / "cse_raw_diverse.csv"
_SHARED = _REPO / "tools" / "diff_lib_infer" / "pipeline_shared.py"

_W = _INFER_DIR / "models" / "production" / "cse"
_FO = json.loads((_W / "feature_order.json").read_text())
FEATURE_ORDER = _FO["order"]
SCALER = json.loads((_W / "scaler_params.json").read_text())
LOG_FEATURES = json.loads((_W / "transform_meta.json").read_text())["log_features"]

# REAL fractional L7 values from the censuses (unsw: 7.37/10.16/...; lan: 91.x/188.x/...).
L7_FRAZIONARI_REALI = ["7.37", "10.16", "7.253", "7.376", "10.41", "7.5",
                       "91.196", "91.239", "188.211", "7.147", "51.21", "78.45"]


def _lib_ok():
    try:
        import pandas  # noqa: F401
        from lib.preprocessing import encode  # noqa: F401
        return _SHARED.exists()
    except Exception:
        return False


def _shared():
    spec = importlib.util.spec_from_file_location("pipeline_shared", _SHARED)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_richiede_lib = pytest.mark.skipif(not _lib_ok(),
                                   reason="lib/pandas o pipeline_shared non disponibili (deploy numpy-only)")


# ---------------------------------------------------------- the fix, without dependencies (ALWAYS runs)

def test_l7_frazionario_va_in_l7_other_mai_troncato():
    """The fix of 2026-07-17: training semantics (exact match), no truncation."""
    a = np.array([infer._to_l7(v) for v in
                  ["7", "7.0", "7.37", "10.16", "", "garbage", "9999", "0"]])
    out = infer.encode_l7_proto_np(a)
    assert list(out["l7_7"]) == [1, 1, 0, 0, 0, 0, 0, 0]
    assert list(out["l7_10"]) == [0, 0, 0, 0, 0, 0, 0, 0]
    assert list(out["l7_0"]) == [0, 0, 0, 0, 0, 0, 0, 1]
    assert list(out["l7_other"]) == [0, 0, 1, 1, 1, 1, 1, 0]


# ---------------------------------------------------------- equivalence on the real critical cases

def _righe_campione():
    with open(_SAMPLE, newline="") as f:
        return list(_csv.DictReader(f))


@_richiede_lib
@pytest.mark.skipif(not _SAMPLE.exists(), reason="campione assente")
def test_equivalenza_bit_exact_con_l7_frazionari():
    """Real GATE 1 sample + the real L7 fractional values grafted in: lib == infer bit-exact.
    This is the case GATE 1 did not cover (0 fractional values in 690 rows: it passed by luck)."""
    import pandas as pd
    ps = _shared()
    rows = _righe_campione()
    # graft the real fractional values onto copies of existing rows (one per value)
    for k, v in enumerate(L7_FRAZIONARI_REALI):
        r = dict(rows[k % len(rows)])
        r["L7_PROTO"] = v
        rows.append(r)
    df = pd.DataFrame(rows)
    r = ps.compare_chunk(rows, df)
    assert not r["righe_droppate_da_lib"], "clean_dirty_dns ha droppato righe del campione"
    assert r["diff"].sum() == 0, (
        f"lib != infer su {int(r['diff'].any(axis=1).sum())} righe; feature: "
        f"{[FEATURE_ORDER[j] for j in np.nonzero(r['diff'].any(axis=0))[0]][:8]}")


# ---------------------------------------------------------- differential fuzz (lib = oracle)

# PER-COLUMN strategies faithful to the censuses (runs/diff_lib_infer/censimento_*.json):
# every column receives the values it can really take on real data, plus the edges.
# NO empty continuous values and NO flags>255 here: they are the two known divergences,
# pinned down below by dedicated xfails (over the 8.0M flows surveyed (8,007,884, sum of the censimento_*.json): flags max 223,
# empty values only in the LAN captures).
_VAL_CATEGORICI = st.sampled_from(   # VALID numeric values (empty/unreadable = known divergence, xfail)
    ["0", "1", "5", "6", "7", "10", "17", "28", "41", "53", "80", "88", "91", "100",
     "255", "443", "3389", "65535"] + L7_FRAZIONARI_REALI)
_VAL_FLAGS = st.sampled_from(     # REAL range of the TCP flags (census: max 223)
    ["0", "1", "2", "16", "24", "27", "31", "219", "223", "255"])
_VAL_CONTINUI = st.sampled_from(   # generic continuous: NO inf (census: never, except SECOND_BYTES)
    ["0", "1", "52", "1024", "64992", "23862132", "0.5", "1.4395393474088292"])
_VAL_SECOND_BYTES = st.sampled_from(   # SECOND_BYTES: REAL inf, capped by both -> must match
    ["0", "1", "1000", "46938", "2015", "1e12", "inf"])
_COLS_CAT = ["PROTOCOL", "L4_DST_PORT", "L7_PROTO", "DNS_QUERY_TYPE",
             "ICMP_TYPE", "ICMP_IPV4_TYPE"]
_COLS_FLAGS = ["CLIENT_TCP_FLAGS", "SERVER_TCP_FLAGS"]
_COLS_SECOND = ["SRC_TO_DST_SECOND_BYTES", "DST_TO_SRC_SECOND_BYTES"]
_COLS_CONT = ["IN_BYTES", "OUT_BYTES", "FLOW_DURATION_MILLISECONDS", "MAX_TTL",
              "TCP_WIN_MAX_OUT", "SRC_TO_DST_IAT_AVG"]


def _riga_template():
    """A complete REAL row (55 columns) of the sample: the fuzz overwrites only the fields
    of the strategy, so lib always receives the full schema (with missing columns lib raises
    KeyError while infer tolerates them: a lib fragility noted in the review, not a reachable
    skew — the real CSVs always have the full header)."""
    with open(_SAMPLE, newline="") as f:
        return next(_csv.DictReader(f))


@_richiede_lib
@settings(max_examples=150, deadline=None)
@given(st.lists(st.fixed_dictionaries(
    {c: _VAL_CATEGORICI for c in _COLS_CAT} | {c: _VAL_FLAGS for c in _COLS_FLAGS}
    | {c: _VAL_SECOND_BYTES for c in _COLS_SECOND} | {c: _VAL_CONTINUI for c in _COLS_CONT}),
    min_size=1, max_size=24))
def test_fuzz_differenziale_lib_oracolo(patch):
    """Any combination of real/edge values: lib == infer bit-exact.
    (Hypothesis shrinks to the minimal counterexample in case of divergence.)"""
    import pandas as pd
    ps = _shared()
    base = _riga_template()
    righe = [dict(base) | p for p in patch]
    # guard: if EVERY row is dirty-DNS (>255) lib empties the chunk and crashes on a log with n=0
    # (a lib fragility noted in the review; it does not happen on real 50k chunks)
    def _dirty(r):
        try:
            return float(r.get("DNS_QUERY_TYPE", "0") or "0") > 255
        except ValueError:
            return False
    assume(not all(_dirty(r) for r in righe))
    df = pd.DataFrame(righe)
    r = ps.compare_chunk(righe, df)
    interessanti = [i for i in range(len(righe)) if i not in set(r["righe_droppate_da_lib"])]
    assert r["diff"].sum() == 0, (
        f"divergenza su feature "
        f"{[FEATURE_ORDER[j] for j in np.nonzero(r['diff'].any(axis=0))[0]]}; "
        f"prima riga: {righe[interessanti[int(np.argmax(r['diff'].any(axis=1)))]]}")


@_richiede_lib
@pytest.mark.parametrize("col", ["IN_BYTES", "L4_DST_PORT"])
@pytest.mark.parametrize("val", ["", "garbage"])   # empty AND unreadable: same root (free fuzz)
@pytest.mark.xfail(strict=True, reason=(
    "DIVERGENZA NOTA E ACCETTATA (riverifica 2026-07-17): campo VUOTO o ILLEGGIBILE "
    "(''/'garbage'/'null'/'true') -> infer lo azzera (_to_int/_to_float=0), lib lo coerce a NaN "
    "(pd.to_numeric). Diverge dove 0 e NaN danno risultati diversi: continue (IN_BYTES, NaN "
    "propagato in X) e L4_DST_PORT (NaN cambia il bucket porta). NON diverge dove i confronti "
    "col NaN collassano sugli stessi 0 (DNS/ICMP one-hot, '==k' falsi come per 0). Su CSE/UNSW "
    "zero vuoti/illeggibili nelle feature (censimento: non_num=0 ovunque). AGGIORNAMENTO "
    "2026-07-22: la vecchia reason diceva 'la LAN ha ~10-12% vuoti'; era una sottostima di un "
    "artefatto, non una proprieta' del dato. Quei vuoti nascevano dal parsing sfalsato (i due "
    "campi per-secondo nProbe sono array non quotati: il 72% delle righe aveva arita' diversa "
    "dall'header e DictReader riempiva di None le colonne slittate). Col lettore corretto "
    "(_flussi) la cattura LAN ha ZERO vuoti sulle feature: il confronto diretto da' "
    "RETRANSMITTED_IN_BYTES 66,80% -> 0%, DST_TO_SRC_SECOND_BYTES 62,59% -> 0%, "
    "NUM_PKTS_UP_TO_128_BYTES 12,80% -> 0%; restano 17 righe (0,01%) con FLOW_START/"
    "END_MILLISECONDS vuoti, che sono un dato reale della cattura. La divergenza resta comunque "
    "irraggiungibile in esercizio, e per la ragione gia' detta: train.py e infer.py usano LA "
    "STESSA csv_to_features e LO STESSO lettore, quindi nessuno skew. Se diventa verde: "
    "contratto cambiato."))
def test_vuoto_su_colonna_numerica_divergenza_nota(col, val):
    import pandas as pd
    ps = _shared()
    base = _riga_template()
    righe = [dict(base) | {col: val}]
    r = ps.compare_chunk(righe, pd.DataFrame(righe))
    assert r["diff"].sum() == 0          # must FAIL: infer=0, lib=NaN


@_richiede_lib
@pytest.mark.xfail(strict=True, reason=(
    "DIVERGENZA NOTA e INNOCUA (fuzz 2026-07-17, controesempio minimale SERVER_TCP_FLAGS="
    "'443'): flags FUORI [0,255] -> infer azzera (guardia esplicita), lib tiene i bit alti "
    "(fillna+astype int64). Irraggiungibile sui dati reali: max censito 223 (CSE) / 31 "
    "(UNSW, LAN) su 8,0M flussi. Se diventasse verde: contratto cambiato, ridiscutere."))
def test_flags_oltre_255_divergenza_nota():
    import pandas as pd
    ps = _shared()
    base = _riga_template()
    righe = [dict(base) | {"SERVER_TCP_FLAGS": "443"}]
    r = ps.compare_chunk(righe, pd.DataFrame(righe))
    assert r["diff"].sum() == 0          # must FAIL: infer=0 bit, lib=bit of 443


@_richiede_lib
@pytest.mark.xfail(strict=True, reason=(
    "DIVERGENZA NOTA e INNOCUA (fuzz 2026-07-17, controesempio minimale SRC_TO_DST_IAT_AVG="
    "'inf'): inf in una continua GENERICA -> infer lo normalizza a 0 (nan_to_num posinf=0), "
    "lib lo propaga in log1p/z-score e lo clippa a +/-10. Irraggiungibile: il censimento "
    "trova inf SOLO in SRC/DST_TO_SRC_SECOND_BYTES (UNSW), che entrambe cappano allo stesso "
    "valore (normalize_second_bytes) -> li' il fuzz verifica che coincidano. Ridiscutere se "
    "diventa verde."))
def test_inf_su_continua_generica_divergenza_nota():
    import pandas as pd
    ps = _shared()
    base = _riga_template()
    righe = [dict(base) | {"SRC_TO_DST_IAT_AVG": "inf"}]
    r = ps.compare_chunk(righe, pd.DataFrame(righe))
    assert r["diff"].sum() == 0          # must FAIL: infer=0, lib=clip(inf)


# ---- divergences found by the FREE-GENERATION fuzz (f2_2_fuzz_libero.py, 240k rows) ----
# None is reachable: over 8.0M real flows the census finds 0 negatives, 0 unreadable values,
# 0 fractional values on categoricals != L7/SECOND_BYTES. I pin them down anyway because they MAP the
# contract and because the first one (D) is the CLASS of which the L7 skew was the only reachable instance.

@_richiede_lib
@pytest.mark.parametrize("col,val", [("DNS_QUERY_TYPE", "0.999"), ("PROTOCOL", "6.5"),
                                     ("L4_DST_PORT", "443.5")])
@pytest.mark.xfail(strict=True, reason=(
    "FRATELLO LATENTE DELLO SKEW L7 (fuzz libero 2026-07-17): _col_int TRONCA il frazionario su "
    "TUTTE le categoriche, non solo L7. 0.999->0 (infer, cambia is_dns), 6.5->6 (proto_tcp), "
    "443.5->443 (port_https); lib matcha il float esatto -> bucket diverso. STESSA CLASSE del "
    "bug L7 corretto oggi, ma su DNS/PROTO/porta. IRRAGGIUNGIBILE: 0 frazionari reali su queste "
    "colonne (censimento; solo L7 e SECOND_BYTES ne hanno). Se un domani nDPI mettesse un "
    "sotto-protocollo qui, si aprirebbe un nuovo skew: estendere _to_l7 a queste colonne (Fase 3)."))
def test_frazionario_su_categorica_non_l7_divergenza_nota(col, val):
    import pandas as pd
    ps = _shared()
    base = _riga_template()
    righe = [dict(base) | {col: val}]
    r = ps.compare_chunk(righe, pd.DataFrame(righe))
    assert r["diff"].sum() == 0          # must FAIL: infer truncates, lib exact


@_richiede_lib
@pytest.mark.xfail(strict=True, reason=(
    "NEGATIVO su LOG-FEATURE (fuzz libero 2026-07-17): infer fa np.maximum(arr,0) prima di log1p "
    "(floor a 0), lib passa il negativo a log1p -> NaN (o -inf->clip-10 per <=-1). "
    "IRRAGGIUNGIBILE: 0 valori negativi su 8,0M flussi reali (censimento, tutte le colonne). "
    "Se diventa verde: contratto cambiato."))
def test_negativo_su_log_feature_divergenza_nota():
    import pandas as pd
    ps = _shared()
    base = _riga_template()
    righe = [dict(base) | {"IN_BYTES": "-5"}]
    r = ps.compare_chunk(righe, pd.DataFrame(righe))
    assert r["diff"].sum() == 0          # must FAIL: infer floor-0, lib NaN
