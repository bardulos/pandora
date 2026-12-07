"""lib/plotting/base.py — nucleo matplotlib condiviso (repov6).

SORGENTE UNICA DI STILE: backend headless Agg, stile, palette colori-metodo, helper di salvataggio.
Ogni figura importa da qui → coerenza visiva per costruzione. Confina matplotlib nel sottopacchetto
lib/plotting/ → l'intero plotting è RIMOVIBILE in blocco. Importare questo modulo configura Agg + stile.
"""
import matplotlib

matplotlib.use("Agg")                                   # backend non interattivo (CLI/headless)

import matplotlib.pyplot as plt  # noqa: E402

try:
    plt.style.use("seaborn-v0_8-whitegrid")             # stile condiviso (best-effort)
except Exception:  # noqa: BLE001
    pass

# Tabella condivisa colori-metodo (CLAUDE.md): un solo posto definisce il colore di ogni "metodo".
METHOD_COLORS = {
    "DAE":     "#1f77b4",   # blu (1o stadio, ricostruzione)
    "PA":      "#ff7f0e",   # arancio (2o stadio, pseudo-anomalie)
    "AND":     "black",     # regola AND (DAE & PA)
    "fused":   "#d62728",   # rosso (R_AND ∪ {logit>θ})
    "ceiling": "#2ca02c",   # verde (ceiling supervisionato)
    "benign":  "#4c72b0",
    "attack":  "#c44e52",
}
BOX_FACE, BOX_EDGE = "#cfe0f3", "#33567a"               # stile box LOAO (azzurro tenue)
DPI_FINAL = 600   # default dei generatori (testo nitido nel PDF); non tutte le figure consegnate sono a 600: una parte e' a <=300
DPI_DIAG = 600    # allineata a DPI_FINAL (le diagnostiche non sono più a bassa risoluzione)

# Mapping display dei nomi-classe: typo del dataset (CSE-CIC-IDS2018) → grafia corretta SOLO in figura.
# NON tocca il DATO: le chiavi canoniche (loao_records.jsonl/.csv/.npy) restano "Infilteration" per non
# rompere i join per chiave; solo il RENDER usa il nome corretto. Un solo posto, vale per DAE e PA.
CLASS_DISPLAY = {"Infilteration": "Infiltration"}


def class_display(name: str) -> str:
    """Nome-classe da MOSTRARE in figura (identità se non mappato); il dato canonico resta invariato."""
    return CLASS_DISPLAY.get(name, name)


def method_color(name: str, fallback: str = "#7f7f7f") -> str:
    """Colore del metodo `name` dalla tabella condivisa (fallback grigio se assente)."""
    return METHOD_COLORS.get(name, fallback)


def savefig_close(fig, path, dpi: int = DPI_FINAL) -> None:
    """Salva la figura (bbox tight) e la chiude (libera RAM nei loop)."""
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
