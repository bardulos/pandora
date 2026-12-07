"""Equivalenza lib <-> infer sull'encoding CSV->91 — il GATE 1 fatto bene (2026-07-17).

Storia: il GATE 1 (test_encoding.py) asserisce lib == infer bit-exact ma sul campione da 690
righe SENZA L7_PROTO frazionari — passava "per fortuna", cieco al training/serving skew L7
(infer troncava il sotto-protocollo nDPI: 7.37 -> l7_7; il training lib-encoded aveva
7.37 -> l7_other). Skew misurato sul test UNSW: 4.437/285.366 righe, DAE-solo FPR gonfiato
da 0,955% a 1,801%. Fix del 2026-07-17: `_to_l7` (float esatto, NaN su vuoto/illeggibile).

Questa suite inchioda l'equivalenza CON i casi critici dentro:
  * campione reale del GATE 1 + righe coi valori frazionari REALI dei censimenti
    (runs/diff_lib_infer/censimento_*.json: 7.37/10.16 da UNSW, 91.x dalla LAN);
  * fuzz differenziale Hypothesis (lib = oracolo) con strategie ancorate ai valori reali;
  * la divergenza NOTA e ACCETTATA (campi vuoti nelle colonne CONTINUE: lib->NaN propagato,
    infer->0.0) e' inchiodata da un xfail(strict=True): se un giorno diventasse equivalenza,
    il test segnala che il contratto e' cambiato. Non e' oggetto di fix: i modelli congelati
    non hanno mai visto vuoti nelle continue (censimento: CSE 0, UNSW solo SECOND_BYTES che
    entrambe le pipeline azzerano). Il «10-12% di vuoti» che questa nota attribuiva alla LAN
    era un artefatto del parsing sfalsato, non una proprieta' della cattura: col lettore
    corretto (infer._flussi, 2026-07-22) i vuoti sulle feature sono ZERO — v. la reason
    dettagliata del relativo xfail. Resta valido il motivo di fondo: il percorso di deploy e'
    auto-coerente, train.py e infer.py usano la stessa csv_to_features e lo stesso lettore.

I test lib-dipendenti sono skippati dove pandas/lib mancano (deploy numpy-only), come GATE 1.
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
_REPO = _INFER_DIR.parent
_SAMPLE = _REPO / "data" / "samples" / "cse_raw_diverse.csv"
_SHARED = _REPO / "tools" / "diff_lib_infer" / "pipeline_shared.py"

_W = _INFER_DIR / "modelli" / "produzione" / "cse"
_FO = json.loads((_W / "feature_order.json").read_text())
FEATURE_ORDER = _FO["order"]
SCALER = json.loads((_W / "scaler_params.json").read_text())
LOG_FEATURES = json.loads((_W / "transform_meta.json").read_text())["log_features"]

# Valori L7 frazionari REALI dai censimenti (unsw: 7.37/10.16/...; lan: 91.x/188.x/...).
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


# ---------------------------------------------------------- il fix, senza dipendenze (gira SEMPRE)

def test_l7_frazionario_va_in_l7_other_mai_troncato():
    """Il fix del 2026-07-17: semantica di training (match esatto), niente troncamento."""
    a = np.array([infer._to_l7(v) for v in
                  ["7", "7.0", "7.37", "10.16", "", "garbage", "9999", "0"]])
    out = infer.encode_l7_proto_np(a)
    assert list(out["l7_7"]) == [1, 1, 0, 0, 0, 0, 0, 0]
    assert list(out["l7_10"]) == [0, 0, 0, 0, 0, 0, 0, 0]
    assert list(out["l7_0"]) == [0, 0, 0, 0, 0, 0, 0, 1]
    assert list(out["l7_other"]) == [0, 0, 1, 1, 1, 1, 1, 0]


# ---------------------------------------------------------- equivalenza sui casi critici reali

def _righe_campione():
    with open(_SAMPLE, newline="") as f:
        return list(_csv.DictReader(f))


@_richiede_lib
@pytest.mark.skipif(not _SAMPLE.exists(), reason="campione assente")
def test_equivalenza_bit_exact_con_l7_frazionari():
    """Campione reale del GATE 1 + i frazionari L7 reali innestati: lib == infer bit-exact.
    E' il caso che il GATE 1 non copriva (0 frazionari su 690 righe: passava per fortuna)."""
    import pandas as pd
    ps = _shared()
    rows = _righe_campione()
    # innesta i frazionari reali su copie di righe esistenti (una per valore)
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


# ---------------------------------------------------------- fuzz differenziale (lib = oracolo)

# Strategie PER-COLONNA fedeli ai censimenti (runs/diff_lib_infer/censimento_*.json):
# ogni colonna riceve i valori che sui dati reali puo' davvero assumere, piu' i bordi.
# NIENTE vuoti sulle continue e NIENTE flags>255 qui: sono le due divergenze note,
# inchiodate sotto da xfail dedicati (sugli 8,0M di flussi censiti (8.007.884, somma dei censimento_*.json): flags max 223,
# vuoti solo nelle catture LAN).
_VAL_CATEGORICI = st.sampled_from(   # valori numerici VALIDI (vuoto/illeggibile = divergenza nota, xfail)
    ["0", "1", "5", "6", "7", "10", "17", "28", "41", "53", "80", "88", "91", "100",
     "255", "443", "3389", "65535"] + L7_FRAZIONARI_REALI)
_VAL_FLAGS = st.sampled_from(     # range REALE dei TCP flags (censimento: max 223)
    ["0", "1", "2", "16", "24", "27", "31", "219", "223", "255"])
_VAL_CONTINUI = st.sampled_from(   # continue generiche: NIENTE inf (censimento: mai, tranne SECOND_BYTES)
    ["0", "1", "52", "1024", "64992", "23862132", "0.5", "1.4395393474088292"])
_VAL_SECOND_BYTES = st.sampled_from(   # SECOND_BYTES: inf REALE, cappato da entrambe -> deve coincidere
    ["0", "1", "1000", "46938", "2015", "1e12", "inf"])
_COLS_CAT = ["PROTOCOL", "L4_DST_PORT", "L7_PROTO", "DNS_QUERY_TYPE",
             "ICMP_TYPE", "ICMP_IPV4_TYPE"]
_COLS_FLAGS = ["CLIENT_TCP_FLAGS", "SERVER_TCP_FLAGS"]
_COLS_SECOND = ["SRC_TO_DST_SECOND_BYTES", "DST_TO_SRC_SECOND_BYTES"]
_COLS_CONT = ["IN_BYTES", "OUT_BYTES", "FLOW_DURATION_MILLISECONDS", "MAX_TTL",
              "TCP_WIN_MAX_OUT", "SRC_TO_DST_IAT_AVG"]


def _riga_template():
    """Una riga REALE completa (55 colonne) del campione: il fuzz sovrascrive solo i campi
    della strategia, cosi' lib riceve sempre lo schema intero (a colonne mancanti lib va in
    KeyError mentre infer le tollera: fragilita' di lib annotata nella review, non uno skew
    raggiungibile — i CSV reali hanno sempre l'header completo)."""
    with open(_SAMPLE, newline="") as f:
        return next(_csv.DictReader(f))


@_richiede_lib
@settings(max_examples=150, deadline=None)
@given(st.lists(st.fixed_dictionaries(
    {c: _VAL_CATEGORICI for c in _COLS_CAT} | {c: _VAL_FLAGS for c in _COLS_FLAGS}
    | {c: _VAL_SECOND_BYTES for c in _COLS_SECOND} | {c: _VAL_CONTINUI for c in _COLS_CONT}),
    min_size=1, max_size=24))
def test_fuzz_differenziale_lib_oracolo(patch):
    """Qualunque combinazione di valori reali/di bordo: lib == infer bit-exact.
    (Hypothesis restringe al controesempio minimale in caso di divergenza.)"""
    import pandas as pd
    ps = _shared()
    base = _riga_template()
    righe = [dict(base) | p for p in patch]
    # guardia: se OGNI riga e' dirty-DNS (>255) lib svuota il chunk e crasha su un log a n=0
    # (fragilita' di lib annotata nella review; sui chunk reali da 50k non accade)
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
@pytest.mark.parametrize("val", ["", "garbage"])   # vuoto E illeggibile: stessa radice (fuzz libero)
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
    assert r["diff"].sum() == 0          # deve FALLIRE: infer=0, lib=NaN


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
    assert r["diff"].sum() == 0          # deve FALLIRE: infer=0 bit, lib=bit di 443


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
    assert r["diff"].sum() == 0          # deve FALLIRE: infer=0, lib=clip(inf)


# ---- divergenze stanate dal fuzz a GENERAZIONE LIBERA (f2_2_fuzz_libero.py, 240k righe) ----
# Nessuna raggiungibile: su 8,0M flussi reali il censimento trova 0 negativi, 0 illeggibili,
# 0 frazionari su categoriche != L7/SECOND_BYTES. Le inchiodo comunque perche' MAPPANO il
# contratto e perche' la prima (D) e' la CLASSE di cui lo skew L7 era l'unica istanza raggiungibile.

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
    assert r["diff"].sum() == 0          # deve FALLIRE: infer tronca, lib esatto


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
    assert r["diff"].sum() == 0          # deve FALLIRE: infer floor-0, lib NaN
