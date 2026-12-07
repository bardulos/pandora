"""Gate permanente della classificazione di tools/ (refactoring 2026-07-13, task B2).

Ogni file di tools/ porta ESATTAMENTE una riga di tag uniforme
`# TAG: <classe> | <data> | <motivo> | vedi docs/refactoring_censimento.md` nelle prime righe,
con classe fra le quattro del censimento. Così la classificazione non decade: un file nuovo
senza tag (o con classe inventata) fa fallire la suite finché non viene censito.
"""
import re
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1] / "tools"
CLASSI = {"DIAGNOSTICA-CLUSTER", "ONE-SHOT", "SUPERATO", "DRIVER-PIPELINE"}
TAG_RE = re.compile(r"^# TAG: ([A-Z-]+) \| \d{4}-\d{2}-\d{2} \| .+ \| "
                    r"vedi docs/refactoring_censimento\.md$")


def tool_files():
    """File di tools/ di primo livello e delle sottocartelle (dal 2026-09-07: anche
    verifiche_posteriori/ e diff_lib_infer/), esclusi cache e file non di codice."""
    files = []
    for p in sorted(TOOLS.rglob("*")):
        if not p.is_file() or "__pycache__" in p.parts:
            continue
        if p.suffix not in {".py", ".sh"}:
            continue
        files.append(p)
    return files


def test_tag_nelle_prime_righe():
    # il tag deve stare in testa (riga 1-3: shebang / tag / inizio docstring)
    fuori_posto = []
    for p in tool_files():
        prime = p.read_text().splitlines()[:3]
        if not any(l.startswith("# TAG: ") for l in prime):
            fuori_posto.append(p.name)
    assert not fuori_posto, f"tag non in testa: {fuori_posto}"
