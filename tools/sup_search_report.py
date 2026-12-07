# TAG: DRIVER-PIPELINE | 2026-07-13 | reporting ricerca P1 (testato; hub dei monitor) | vedi docs/refactoring_censimento.md
"""tools/sup_search_report.py — reporting della ricerca ceiling (P1, cap3). DELIVERABLE.

Dalla run della search (ray_results + DB Optuna) produce:
  1. tabella dei top per AUC-PR (objective mean−std) con iperparametri completi e n_par;
  2. tabella dei top per MCC@FPR1% (media informativa sui semi genuini);
  3. intersezione dei top-10 delle due tabelle (candidati robusti su entrambi gli assi);
  4. importanza degli iperparametri (fANOVA, optuna.importance) -> informa lo spazio P3.

Solo i trial a max_t semi (default 6) entrano nelle tabelle (stesso gate di select_winner).
Le funzioni di parsing/costruzione sono pure e testate (tests/test_s2_report.py); il main
e' il driver (out-dir creata dalla shell, pattern shell-first).

Uso:
  python tools/sup_search_report.py --search-dir runs/secondo_stadio/sup_search \
      --out-dir runs/secondo_stadio/sup_search/report [--top 10] [--max-t 6]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lib.secondo_stadio.model import count_mlp_params, funnel_widths  # noqa: E402

HP_KEYS = ("n_layers", "h1", "ratio", "lr", "dropout")


# ------------------------------------------------------------- parti pure ----

def rows_from_records(records: list[dict], max_t: int = 6) -> list[dict]:
    """Da (config, ultima riga di result.json) alle righe-tabella: filtra i trial a max_t
    semi, aggiunge n_par in forma chiusa. `records` = [{"trial_id", "config", "last"}]."""
    rows = []
    for rec in records:
        last = rec["last"]
        if int(last.get("seeds_completed", 0)) != int(max_t):
            continue
        cfg = rec["config"]
        rows.append({
            "trial_id": rec["trial_id"],
            **{k: cfg[k] for k in HP_KEYS},
            "n_par": count_mlp_params(cfg["h1"], cfg["n_layers"], cfg["ratio"]),
            "objective": float(last["objective"]),
            "ap_mean": float(last.get("ap_mean", float("nan"))),
            "ap_std": float(last.get("ap_std", float("nan"))),
            "mcc_fpr1_mean": float(last.get("mcc_fpr1_mean", float("nan"))),
            "mcc_bal_mean": float(last.get("mcc_bal_mean", float("nan"))),
            "n_genuine": int(last.get("n_genuine", 0)),
        })
    return rows


def architecture_collisions(rows: list[dict]) -> list[dict]:
    """Trial che condividono la STESSA architettura (tupla di larghezze derivata da h1,
    n_layers, ratio). La parametrizzazione a imbuto e' MANY-TO-ONE: `int(h1*ratio**k)` ha
    plateau in ratio, quindi due trial con ratio diverse possono collassare sulla stessa rete.
    E' INNOCUO — lr/dropout restano distinti (continui): reti diverse, non ridondanti; nessun
    duplicato bit-identico (config identica ha misura nulla) — ma qui e' reso VISIBILE, cosi'
    la collisione (rara: ~0,2 gruppi su 200 trial, molteplicita' <=2 nella simulazione, spazio
    architetture ~3e5) e' misurata sul run reale invece che ipotizzata. Un gruppo per architettura
    condivisa da >=2 trial, con i membri e i loro (ratio, lr, dropout) per mostrare che differiscono.
    Diagnostica report-side: NON altera la search ne' lo schema di result.json."""
    groups: dict = {}
    for r in rows:
        key = (int(r["n_layers"]),) + tuple(funnel_widths(r["h1"], r["n_layers"], r["ratio"]))
        groups.setdefault(key, []).append(r)
    out = []
    for key, members in groups.items():
        if len(members) < 2:
            continue
        train_cfgs = {(float(m["lr"]), float(m["dropout"])) for m in members}
        out.append({
            "n_layers": key[0],
            "widths": list(key[1:]),
            "n_par": int(members[0]["n_par"]),
            "n_trials": len(members),
            # True se ogni membro ha un (lr, dropout) distinto => nessuna rete ridondante.
            "all_train_configs_distinct": len(train_cfgs) == len(members),
            "members": [{"trial_id": m["trial_id"], "ratio": float(m["ratio"]),
                         "lr": float(m["lr"]), "dropout": float(m["dropout"]),
                         "objective": float(m["objective"])} for m in members],
        })
    out.sort(key=lambda g: -g["n_trials"])
    return out


def build_tables(rows: list[dict], top: int = 10) -> dict:
    """Le tre tabelle del piano P1: per objective (AUC-PR), per MCC@FPR1% (informativa),
    intersezione dei top-`top` di entrambe (ordinata per objective)."""
    by_ap = sorted(rows, key=lambda r: -r["objective"])
    by_mcc = sorted(rows, key=lambda r: -r["mcc_fpr1_mean"])
    ids_ap = {r["trial_id"] for r in by_ap[:top]}
    ids_mcc = {r["trial_id"] for r in by_mcc[:top]}
    inter = [r for r in by_ap if r["trial_id"] in (ids_ap & ids_mcc)]
    return {"by_ap": by_ap, "by_mcc": by_mcc, "intersection": inter}


# ----------------------------------------------------------------- driver ----

def load_records(search_dir: Path) -> list[dict]:
    """Scansiona ray_results/*/: params.json (config) + result.json. `last` = ultima riga
    (retrocompatibile); `history` = TUTTE le righe (una per seme, in ordine), per la
    ricostruzione per-seme di metriche loggate solo come media cumulativa (v. lib.search.perseed
    e tools/monitor_search3.py: σ_mcc)."""
    records = []
    for exp_dir in sorted((search_dir / "ray_results").glob("*")):
        for tdir in sorted(exp_dir.glob("*_*")):
            pj, rj = tdir / "params.json", tdir / "result.json"
            if not (pj.exists() and rj.exists()):
                continue
            lines = [ln for ln in rj.read_text().splitlines() if ln.strip()]
            if not lines:
                continue
            history = [json.loads(ln) for ln in lines]
            records.append({"trial_id": tdir.name,
                            "config": json.loads(pj.read_text()),
                            "last": history[-1], "history": history})
    return records


def write_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        path.write_text("")
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def fanova_importance(db_path: Path, study_name: str) -> list[tuple[str, float]]:
    """Importanza fANOVA dal DB Optuna (analisi offline, sklearn-based)."""
    import optuna
    study = optuna.load_study(study_name=study_name,
                              storage=f"sqlite:///{db_path.resolve()}")
    ev = optuna.importance.FanovaImportanceEvaluator(seed=42)
    imp = optuna.importance.get_param_importances(study, evaluator=ev)
    return list(imp.items())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--search-dir", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path,
                    help="directory ESISTENTE (creata dalla shell)")
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--max-t", type=int, default=6)
    ap.add_argument("--study-name", default="mlp_sup_search")
    args = ap.parse_args()
    if not args.out_dir.is_dir():
        raise SystemExit(f"out-dir inesistente (shell-first): {args.out_dir}")

    records = load_records(args.search_dir)
    rows = rows_from_records(records, max_t=args.max_t)
    tables = build_tables(rows, top=args.top)
    print(f"trial totali={len(records)}  a {args.max_t} semi={len(rows)}  "
          f"intersezione top-{args.top}={len(tables['intersection'])}")

    write_csv(tables["by_ap"], args.out_dir / "top_by_aucpr.csv")
    write_csv(tables["by_mcc"], args.out_dir / "top_by_mcc.csv")
    write_csv(tables["intersection"], args.out_dir / "intersection_top.csv")

    # Diagnostica collisioni d'architettura (imbuto many-to-one: v. architecture_collisions).
    coll = architecture_collisions(rows)
    n_coll_trials = sum(g["n_trials"] for g in coll)
    all_distinct = all(g["all_train_configs_distinct"] for g in coll)
    if not coll:
        print("collisioni d'architettura: 0 gruppi (nessuna rete condivisa fra trial)")
    else:
        print(f"collisioni d'architettura: {len(coll)} gruppi ({n_coll_trials} trial)"
              + ("; tutte con lr/dropout distinti (nessuna rete ridondante)" if all_distinct
                 else "; ATTENZIONE: qualche gruppo ha lr/dropout ripetuti (rete potenzialmente ridondante)"))
        flat = []
        for gi, g in enumerate(coll):
            for m in g["members"]:
                flat.append({"group": gi, "n_layers": g["n_layers"],
                             "widths": "-".join(map(str, g["widths"])), "n_par": g["n_par"],
                             "all_train_configs_distinct": g["all_train_configs_distinct"], **m})
        write_csv(flat, args.out_dir / "architecture_collisions.csv")

    db = args.search_dir / "optuna_study.db"
    try:
        imp = fanova_importance(db, args.study_name)
        with open(args.out_dir / "fanova_importance.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["param", "importance"])
            w.writerows(imp)
        print("fANOVA:", ", ".join(f"{k}={v:.3f}" for k, v in imp))
        # Sentinella D3 (GATE A): pressione al bordo del dropout a 0.3 => regolarizzazione
        # da rivedere. Il controllo del bordo si fa sulle tabelle (dropout dei top).
    except Exception as exc:  # noqa: BLE001 - la fANOVA non deve bloccare le tabelle
        print(f"fANOVA saltata: {exc}")


if __name__ == "__main__":
    main()
