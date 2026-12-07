"""Gate del parser CSV `_flussi` sulle righe malformate (collisione di delimitatore nProbe).

Tre righe sintetiche su un header che contiene le ancore, una per ramo del parser:
  1. ben formata  -> passa invariata (nessuna riscrittura dei campi);
  2. espansa (arita' > header) -> ricostruita dalle ancore: gli scalari SECOND_BYTES
     valgono IN_BYTES/OUT_BYTES, la coda e' preservata (ramo `_ripara_riga`);
  3. troncata (arita' < header) -> NON ricostruita e mai fabbricata: contata in `corte`,
     segnalata su stderr, emessa coi soli campi presenti (le colonne di coda restano
     assenti dal dict -> coercizione a 0 osservabile a valle, in csv_to_features).

Il caso 3 fissa il contratto del guard-rail: una riga corta (append parziale, disco pieno)
non deve mai essere "riparata" copiando valori dalle ancore — sarebbe fabbricare dati.
"""
import io

import pytest

import infer

# Header minimo con le ancore reali del parser: SRC/DST_TO_DST_SECOND_BYTES adiacenti
# (condizione `riparabile`), IN_BYTES/OUT_BYTES che le precedono, una colonna di coda.
_HEADER = "A,IN_BYTES,OUT_BYTES,SRC_TO_DST_SECOND_BYTES,DST_TO_SRC_SECOND_BYTES,Z"


@pytest.fixture()
def stats_puliti():
    """Azzera i contatori globali del parser per il test e li ripristina alla fine."""
    prima = dict(infer._MALFORMED_STATS)
    infer._MALFORMED_STATS.update({"riparate": 0, "corte": 0,
                                   "non_ricostruibili": 0, "avvisato": False})
    yield
    infer._MALFORMED_STATS.update(prima)


def _leggi(righe):
    return list(infer._flussi(io.StringIO(_HEADER + "\n" + "\n".join(righe) + "\n")))


def test_ben_formata_espansa_troncata(stats_puliti, capsys):
    out = _leggi([
        "a,100,200,7,8,z1",          # ben formata (6 campi)
        "b,300,400,1,2,3,4,z2",      # espansa (8 campi: serie per-secondo non quotate)
        "c,500,600,9",               # troncata (4 campi)
    ])
    assert len(out) == 3

    # 1. ben formata: invariata, in particolare le SECOND_BYTES NON sono riscritte
    assert out[0] == {"A": "a", "IN_BYTES": "100", "OUT_BYTES": "200",
                      "SRC_TO_DST_SECOND_BYTES": "7", "DST_TO_SRC_SECOND_BYTES": "8",
                      "Z": "z1"}

    # 2. espansa: ricostruita dalle ancore (scalari = totali direzionali), coda preservata
    assert out[1] == {"A": "b", "IN_BYTES": "300", "OUT_BYTES": "400",
                      "SRC_TO_DST_SECOND_BYTES": "300", "DST_TO_SRC_SECOND_BYTES": "400",
                      "Z": "z2"}

    # 3. troncata: NON ricostruita, nessun valore fabbricato — i campi oltre la rottura
    #    sono ASSENTI dal dict (ne' None ne' copie delle ancore), quelli presenti intatti
    assert out[2] == {"A": "c", "IN_BYTES": "500", "OUT_BYTES": "600",
                      "SRC_TO_DST_SECOND_BYTES": "9"}
    assert "DST_TO_SRC_SECOND_BYTES" not in out[2] and "Z" not in out[2]

    # contatori e segnalazione: 1 riparata, 1 corta, 0 non ricostruibili, warning emesso
    assert infer.riepilogo_righe_malformate() == {"riparate": 1, "corte": 1,
                                                  "non_ricostruibili": 0, "avvisato": True}
    assert "campi contro i" in capsys.readouterr().err


def test_solo_righe_ben_formate_nessun_contatore(stats_puliti, capsys):
    out = _leggi(["a,1,2,3,4,z", "b,5,6,7,8,w"])
    assert len(out) == 2 and all(len(r) == 6 for r in out)
    assert infer.riepilogo_righe_malformate() == {"riparate": 0, "corte": 0,
                                                  "non_ricostruibili": 0, "avvisato": False}
    assert capsys.readouterr().err == ""
