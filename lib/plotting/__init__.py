"""lib/plotting — disegno confinato e RIMOVIBILE (repov6).

Tutto il codice matplotlib vive qui. I moduli di calcolo lo importano SOLO con guard
(try/except + fallback no-op) e non trascinano matplotlib: il calcolo gira anche senza plotting.

INVARIANTE (verificato da audit 2026-07-01): si può CANCELLARE l'intera cartella lib/plotting/ e la
pipeline di CALCOLO (preprocessing → search → compressione → LOAO) continua a funzionare; le figure
diventano no-op. Nessun modulo sotto lib/dae, lib/search, lib/preprocessing importa matplotlib o
lib.plotting a livello di modulo; i driver che generano figure (tools/loao_ray, tools/loao_run, …)
importano lib.plotting SOLO dentro un try/except al call-site. NB: alcuni tool di sola reportistica
(tools/update_latex_macros, tools/shortlist_sizing) importano matplotlib DENTRO la loro sezione-figura
(non lib.plotting) — non intaccano l'invariante (dipendenza legittima del tool, non del calcolo).
"""
