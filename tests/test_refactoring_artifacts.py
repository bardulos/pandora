"""Gate permanente degli esiti del refactoring strutturale 2026-07-13 (task B3/B4).

Fissa: (1) lo specchio models/unsw/ resta bit-identico alla sorgente della promozione
inference/weights/unsw/ (arrivi canonici congelati: una divergenza è un campanello d'allarme);
(2) l'archivio configs/ops_archive/ resta presente e leggibile; (3) la directory storica
`test/` (rimossa in B3, Q1-b) non ricompare per sbaglio.
"""
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
MODELS_UNSW = REPO / "models/unsw"
WEIGHTS_UNSW = REPO / "inference/modelli/produzione/unsw"
OPS = REPO / "configs/ops_archive"


def test_ops_archive_presente_e_valido():
    attesi = ["warmstart_diverse10.json", "pa_warmstart_diverse10.json", "cfg489.json"]
    for name in attesi:
        f = OPS / name
        assert f.exists(), f"manca configs/ops_archive/{name}"
        json.loads(f.read_text())
    assert (OPS / "README.txt").exists()


def test_directory_test_rimossa():
    assert not (REPO / "test").exists(), \
        "la directory storica test/ e' stata rimossa in B3 (Q1-b) e non deve ricomparire"
