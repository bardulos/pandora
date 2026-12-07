"""Gate of the CSV parser `_flussi` on malformed rows (nProbe delimiter collision).

Three synthetic rows on a header that contains the anchors, one per parser branch:
  1. well-formed -> passes unchanged (no rewrite of the fields);
  2. expanded (arity > header) -> rebuilt from the anchors: the SECOND_BYTES scalars
     equal IN_BYTES/OUT_BYTES, the tail is preserved (branch `_ripara_riga`);
  3. truncated (arity < header) -> NOT rebuilt and never fabricated: counted in `corte`,
     reported on stderr, emitted with only the fields present (the tail columns stay
     absent from the dict -> coercion to 0 observable downstream, in csv_to_features).

Case 3 fixes the guard-rail contract: a short row (partial append, full disk)
must never be "repaired" by copying values from the anchors — that would be fabricating data.
"""
import io

import pytest

import infer

# Minimal header with the real anchors of the parser: SRC/DST_TO_DST_SECOND_BYTES adjacent
# (`riparabile` condition), IN_BYTES/OUT_BYTES preceding them, one tail column.
_HEADER = "A,IN_BYTES,OUT_BYTES,SRC_TO_DST_SECOND_BYTES,DST_TO_SRC_SECOND_BYTES,Z"


@pytest.fixture()
def stats_puliti():
    """Reset the parser's global counters for the test and restore them at the end."""
    prima = dict(infer._MALFORMED_STATS)
    infer._MALFORMED_STATS.update({"riparate": 0, "corte": 0,
                                   "non_ricostruibili": 0, "avvisato": False})
    yield
    infer._MALFORMED_STATS.update(prima)


def _leggi(righe):
    return list(infer._flussi(io.StringIO(_HEADER + "\n" + "\n".join(righe) + "\n")))


def test_ben_formata_espansa_troncata(stats_puliti, capsys):
    out = _leggi([
        "a,100,200,7,8,z1",          # well-formed (6 fields)
        "b,300,400,1,2,3,4,z2",      # expanded (8 fields: unquoted per-second series)
        "c,500,600,9",               # truncated (4 fields)
    ])
    assert len(out) == 3

    # 1. well-formed: unchanged, in particular the SECOND_BYTES are NOT rewritten
    assert out[0] == {"A": "a", "IN_BYTES": "100", "OUT_BYTES": "200",
                      "SRC_TO_DST_SECOND_BYTES": "7", "DST_TO_SRC_SECOND_BYTES": "8",
                      "Z": "z1"}

    # 2. expanded: rebuilt from the anchors (scalars = directional totals), tail preserved
    assert out[1] == {"A": "b", "IN_BYTES": "300", "OUT_BYTES": "400",
                      "SRC_TO_DST_SECOND_BYTES": "300", "DST_TO_SRC_SECOND_BYTES": "400",
                      "Z": "z2"}

    # 3. truncated: NOT rebuilt, no fabricated value — the fields beyond the break
    #    are ABSENT from the dict (neither None nor copies of the anchors), those present intact
    assert out[2] == {"A": "c", "IN_BYTES": "500", "OUT_BYTES": "600",
                      "SRC_TO_DST_SECOND_BYTES": "9"}
    assert "DST_TO_SRC_SECOND_BYTES" not in out[2] and "Z" not in out[2]

    # counters and reporting: 1 repaired, 1 short, 0 not rebuildable, warning emitted
    assert infer.riepilogo_righe_malformate() == {"riparate": 1, "corte": 1,
                                                  "non_ricostruibili": 0, "avvisato": True}
    assert "campi contro i" in capsys.readouterr().err


def test_solo_righe_ben_formate_nessun_contatore(stats_puliti, capsys):
    out = _leggi(["a,1,2,3,4,z", "b,5,6,7,8,w"])
    assert len(out) == 2 and all(len(r) == 6 for r in out)
    assert infer.riepilogo_righe_malformate() == {"riparate": 0, "corte": 0,
                                                  "non_ricostruibili": 0, "avvisato": False}
    assert capsys.readouterr().err == ""
