# TAG: ONE-SHOT | 2026-07-13 | ablazione n_layers finalisti (testato; config companion) | vedi docs/refactoring_censimento.md
# ONE-SHOT (ablazione post-hoc del numero di layer sui finalisti PA) — vedi docs/INVENTARIO.md
"""tools/pa_nlayers_ablation.py — ablazione del NUMERO DI LAYER sui finalisti della search PA (cap3).

MOTIVAZIONE (decisione GATE A/GATE C): la search P3 NON porta una penalita' di complessita'
nell'objective (resta mean(MCC_bal)-std). Il costo dei layer si giudica DOPO, post-hoc: per ogni
config vincente con n_layers = L si generano le varianti PIU' BASSE (n_layers in {2..L-1}) tenendo
IDENTICI exp/ratio/dropout/lr/delta/alpha_lo/alpha_hi, le si ri-addestra sugli 8 semi PA e le si mette
nella STESSA tabella di ranking dei finalisti. Cosi' si vede se i layer extra "guadagnano il posto"
(Occam + latenza) o se la variante piu' bassa e' equivalente all'originale entro l'errore standard.

RIUSO (zero duplicazione della logica di training): l'ablazione = (a) generare varianti +
(b) DELEGARE al MEDESIMO percorso di ri-addestramento della PA. Il core stocastico e' invariato:
lib.secondo_stadio.pa_search.{build_parent_args, setup, train_one_seed} + aggregate (objective
MCC_bal mean-std), lib.secondo_stadio.model.{h1_from_config, count_mlp_params}. L'orchestrazione
riusa la finestra mobile di sottoprocessi di tools/sup_loao_run.py (run_window/sanitize), come fa
gia' pa_loao_run.py. L'UNICA logica NUOVA e testabile qui e' pura: depth_variants + merge/ranking.

ORCHESTRAZIONE SHELL-FIRST: fan-out via subprocess con self-invocazione `--one <item_id> <seme>`
(MAI multiprocessing Python); setup_blas_env(1) PRIMA di numpy/TF anche nei job `--one`; determinismo
per-seme dentro train_one_seed (tf.keras.utils.set_random_seed). out_dir ricevuta GIA' esistente.

ESECUZIONE GATED (GATE C): si esegue solo quando i finalisti della search PA esistono. Due vie per
i finalisti (v. main):
  - esplicita:  --finalists <json>  (lista di config PA, oppure [{trial_id, config}]);
  - automatica: --search-dir <run> --top-k K  (top-K per MCC_bal fra i trial a 8 semi, come il gate
    di monitor_search4/select_winner: seeds_completed == len(SEEDS_PA)).

Uso (orchestratore, al GATE C):
  python tools/pa_nlayers_ablation.py --finalists <finalisti.json> --out-dir <dir esistente> \
      --cache-dir runs/dae/output_569 --labels-val runs/preprocessing/val_attack_npy/val_Attack.npy \
      --weights-home <HOME>/repov6_weights_s2 --workers 8
  # oppure auto-selezione:
  python tools/pa_nlayers_ablation.py --search-dir runs/secondo_stadio/pa_search --top-k 5 \
      --out-dir <dir esistente> --cache-dir ... --labels-val ... --workers 8
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))

from lib.utils import setup_blas_env  # noqa: E402

setup_blas_env(1, deterministic=True)  # PRIMA di numpy/TF (anche nei job --one)

import argparse    # noqa: E402
import csv         # noqa: E402
import json        # noqa: E402
import math        # noqa: E402

from lib.secondo_stadio import constants as C          # noqa: E402
from lib.secondo_stadio.model import (count_mlp_params,  # noqa: E402
                                      h1_from_config)
from sup_loao_run import run_window, sanitize           # noqa: E402 (riuso: zero duplicazione)
from sup_search_report import load_records              # noqa: E402 (riuso: zero duplicazione)

# Iperparametri che identificano la config PA (tenuti IDENTICI fra parent e varianti; solo n_layers
# cambia). exp e' il fattore di espansione (h1 = round(exp*N_in) via h1_from_config).
HP_KEYS = ("exp", "ratio", "dropout", "lr", "delta", "alpha_lo", "alpha_hi")

RANK_FIELDS = ["id", "parent_id", "kind", "n_layers", "nl_orig", "exp", "ratio", "lr", "dropout",
               "delta", "alpha_lo", "alpha_hi", "n_par", "objective", "mccbal_mean", "mccbal_std",
               "mcc_fpr1_mean", "aucroc_mean", "n_genuine"]

EQUIV_FIELDS = ["parent_id", "nl_orig", "n_layers_var", "is_lowest", "n_par_orig", "n_par_var",
                "par_saved_frac", "mccbal_orig", "mccbal_var", "std_orig", "std_var",
                "delta", "se", "delta_over_se", "equivalent_within_1se"]


# ============================================================ LOGICA PURA ====

def depth_variants(config: dict, parent_id=None) -> list[dict]:
    """Varianti a MENO layer di una config PA: n_layers da L-1 GIU' fino a 2, con TUTTI gli altri
    iperparametri IDENTICI (exp/ratio/dropout/lr/delta/alpha_lo/alpha_hi). Ogni variante porta i campi
    extra `parent_id` (link al finalista) e `nl_orig` (= L). L=2 -> lista VUOTA (nessuna variante piu'
    bassa possibile: il minimo del funnel e' 2). PURA: nessun I/O, nessun training.

    Nota architetturale (verificata dal test): poiche' exp e ratio restano identici, il funnel della
    variante e' il PREFISSO troncato di quello del parent — funnel_widths(h1, k, ratio) ==
    funnel_widths(h1, L, ratio)[:k] — quindi la variante e' letteralmente il parent "tagliato" agli
    ultimi layer, non una rete ricampionata."""
    L = int(config["n_layers"])
    pid = parent_id if parent_id is not None else config.get("parent_id", config.get("trial_id"))
    variants = []
    for nl in range(L - 1, 1, -1):          # L-1, L-2, ..., 2 (vuoto se L <= 2)
        v = dict(config)                    # copia integrale: ogni HP resta identico al parent
        v["n_layers"] = int(nl)
        v["parent_id"] = pid
        v["nl_orig"] = L
        variants.append(v)
    return variants


def normalize_finalists(raw: list) -> list[dict]:
    """Accetta [{trial_id/id, config}] OPPURE [config, ...] (config = dict con exp/n_layers/...);
    ritorna la forma canonica [{"id", "config"}]. id preso da trial_id/id se presente, altrimenti
    indice posizionale 'f<i>'."""
    out = []
    for i, e in enumerate(raw):
        if isinstance(e, dict) and "config" in e:
            cfg, tid = e["config"], e.get("trial_id", e.get("id", f"f{i}"))
        else:
            cfg, tid = e, e.get("trial_id", e.get("id", f"f{i}"))
        out.append({"id": str(tid), "config": cfg})
    return out


def build_items(finalists: list[dict]) -> list[dict]:
    """Da [{id, config}] all'insieme di lavoro: ORIGINALI (kind='original') + VARIANTI a meno layer
    (kind='variant'), sullo STESSO piano. Ogni item = {id, config, parent_id, nl_orig, kind}. id della
    variante = '<parent_id>_nl<k>' (filename-safe via sanitize a valle)."""
    items = []
    for f in finalists:
        cfg, pid = f["config"], str(f["id"])
        L = int(cfg["n_layers"])
        items.append({"id": pid, "config": cfg, "parent_id": pid, "nl_orig": L, "kind": "original"})
        for v in depth_variants(cfg, parent_id=pid):
            k = int(v["n_layers"])
            items.append({"id": f"{pid}_nl{k}", "config": v, "parent_id": pid,
                          "nl_orig": L, "kind": "variant"})
    return items


def build_row(item: dict, agg: dict) -> dict:
    """Riga-tabella di ranking da (item, aggregate() del PA). n_par in forma chiusa dal funnel
    (h1 derivato da exp)."""
    cfg = item["config"]
    n_par = count_mlp_params(h1_from_config(cfg), int(cfg["n_layers"]), float(cfg["ratio"]))

    def _f(key):
        return float(agg.get(key, float("nan")))

    return {
        "id": item["id"], "parent_id": item["parent_id"], "kind": item["kind"],
        "n_layers": int(cfg["n_layers"]), "nl_orig": int(item["nl_orig"]),
        "exp": float(cfg["exp"]), "ratio": float(cfg["ratio"]), "lr": float(cfg["lr"]),
        "dropout": float(cfg["dropout"]), "delta": float(cfg["delta"]),
        "alpha_lo": float(cfg["alpha_lo"]), "alpha_hi": float(cfg["alpha_hi"]),
        "n_par": int(n_par), "objective": _f("objective"),
        "mccbal_mean": _f("mccbal_mean"), "mccbal_std": _f("mccbal_std"),
        "mcc_fpr1_mean": _f("mcc_fpr1_mean"), "aucroc_mean": _f("aucroc_mean"),
        "n_genuine": int(agg.get("n_genuine", 0)),
    }


def rank_rows(rows: list[dict]) -> list[dict]:
    """Ordina originali+varianti sullo STESSO piano per MCC_bal (mccbal_mean) DECRESCENTE; i NaN in
    coda. Ordinamento stabile (parita' -> ordine d'ingresso)."""
    def key(r):
        m = r.get("mccbal_mean")
        return m if (m is not None and math.isfinite(m)) else float("-inf")
    return sorted(rows, key=key, reverse=True)


def paired_se(s1: float, s2: float, n_seeds: int) -> float:
    """Errore standard della differenza fra due medie stimate ciascuna su n_seeds:
    SE = sqrt((s1^2 + s2^2)/n_seeds). NaN se una delle due deviazioni non e' finita."""
    if not (math.isfinite(s1) and math.isfinite(s2)) or n_seeds <= 0:
        return float("nan")
    return math.sqrt((s1 * s1 + s2 * s2) / float(n_seeds))


def equivalence_report(rows: list[dict], n_seeds: int = len(C.SEEDS_PA)) -> list[dict]:
    """Per ogni gruppo parent confronta l'ORIGINALE (kind='original') con OGNI variante, evidenziando
    la variante PIU' BASSA (is_lowest). Per la coppia (orig, var):
      delta = MCC_bal(orig) - MCC_bal(var);  SE = sqrt((s_orig^2 + s_var^2)/n_seeds);
      equivalent_within_1se = |delta| <= SE  (la variante non perde piu' di 1 SE -> i layer extra
      NON guadagnano il posto). par_saved_frac = 1 - n_par_var/n_par_orig (economia di parametri/latenza).
    PURA: opera sulle righe gia' aggregate, nessun I/O. I gruppi con L=2 (nessuna variante) non
    compaiono (non c'e' nulla da confrontare)."""
    by_parent: dict = {}
    for r in rows:
        by_parent.setdefault(r["parent_id"], []).append(r)
    out = []
    for pid, grp in by_parent.items():
        origs = [r for r in grp if r["kind"] == "original"]
        vars_ = [r for r in grp if r["kind"] == "variant"]
        if not origs or not vars_:
            continue
        orig = origs[0]
        lowest_nl = min(int(v["n_layers"]) for v in vars_)
        for v in sorted(vars_, key=lambda r: int(r["n_layers"])):
            mo, mv = orig["mccbal_mean"], v["mccbal_mean"]
            so, sv = orig["mccbal_std"], v["mccbal_std"]
            delta = (mo - mv) if (math.isfinite(mo) and math.isfinite(mv)) else float("nan")
            se = paired_se(so, sv, n_seeds)
            dos = (delta / se) if (math.isfinite(delta) and math.isfinite(se) and se > 0) \
                else float("nan")
            equiv = bool(math.isfinite(delta) and math.isfinite(se) and abs(delta) <= se)
            npo, npv = int(orig["n_par"]), int(v["n_par"])
            out.append({
                "parent_id": pid, "nl_orig": int(orig["nl_orig"]),
                "n_layers_var": int(v["n_layers"]),
                "is_lowest": bool(int(v["n_layers"]) == lowest_nl),
                "n_par_orig": npo, "n_par_var": npv,
                "par_saved_frac": (1.0 - npv / npo) if npo else float("nan"),
                "mccbal_orig": float(mo), "mccbal_var": float(mv),
                "std_orig": float(so), "std_var": float(sv),
                "delta": float(delta), "se": float(se), "delta_over_se": float(dos),
                "equivalent_within_1se": equiv,
            })
    return out


# ================================================================ DRIVER ====

def autoselect_finalists(search_dir: Path, top_k: int,
                         max_t: int = len(C.SEEDS_PA)) -> list[dict]:
    """Auto-selezione: top-K per MCC_bal (mccbal_mean) fra i SOLI trial a max_t semi (stesso gate di
    monitor_search4/select_winner). Riusa load_records (params.json + ultima riga di result.json)."""
    picked = []
    for rec in load_records(search_dir):
        last = rec["last"]
        if int(last.get("seeds_completed", 0)) != int(max_t):
            continue
        mb = last.get("mccbal_mean")
        if mb is None or not math.isfinite(float(mb)):
            continue
        picked.append({"id": rec["trial_id"], "config": rec["config"], "mccbal_mean": float(mb)})
    picked.sort(key=lambda r: -r["mccbal_mean"])
    return [{"id": r["id"], "config": r["config"]} for r in picked[:int(top_k)]]


def job_path(out_dir: Path, item_id: str, seed: int) -> Path:
    return out_dir / f"job_{sanitize(str(item_id))}_seed{seed}.json"


def run_one(args) -> None:
    """Un job = (item, seme): eseguito nel sottoprocesso. Delega al MEDESIMO train_one_seed del PA."""
    from lib.secondo_stadio.pa_search import (build_parent_args, setup,
                                              train_one_seed)

    items = {it["id"]: it for it in json.loads((args.out_dir / "items.json").read_text())}
    item = items[args.one_id]
    parent_args = build_parent_args({
        "cache_dir": str(args.cache_dir), "labels_val": str(args.labels_val),
        "max_epochs": args.max_epochs, "patience": args.patience,
        "es_n_attacks": args.es_n_attacks,
        "save_weights": bool(args.save_weights), "weights_home": str(args.weights_home),
    })
    shared = setup(parent_args)
    seed_dir = (Path(args.weights_home) / "pa_nlayers" / sanitize(str(args.one_id))
                / f"seed_{args.one_seed}")
    res = train_one_seed(item["config"], int(args.one_seed), shared, parent_args, seed_dir)
    res["item_id"] = args.one_id
    job_path(args.out_dir, args.one_id, args.one_seed).write_text(json.dumps(res, indent=2))


def _merge_and_write(items: list[dict], seeds: list[int], out_dir: Path) -> list:
    """Merge dei job per-seme -> aggregate() del PA -> ranking CSV (originali+varianti) + equivalenza
    CSV. Ritorna la lista di coppie (item, agg) per l'eventuale pubblicazione nel DB Optuna."""
    from lib.secondo_stadio.pa_search import aggregate

    rows, aggs = [], []
    for it in items:
        per_seed = [json.loads(job_path(out_dir, it["id"], s).read_text())
                    for s in sorted(seeds)]
        agg = aggregate(per_seed, it["config"])
        aggs.append((it, agg))
        rows.append(build_row(it, agg))

    ranked = rank_rows(rows)
    with open(out_dir / "nlayers_ranking.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=RANK_FIELDS)
        w.writeheader()
        w.writerows(ranked)

    equiv = equivalence_report(rows, n_seeds=len(seeds))
    with open(out_dir / "nlayers_equivalence.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=EQUIV_FIELDS)
        w.writeheader()
        w.writerows(equiv)
    n_orig = sum(1 for it in items if it["kind"] == "original")
    n_var = sum(1 for it in items if it["kind"] == "variant")
    print(f"ablazione n_layers: {n_orig} originali + {n_var} varianti in nlayers_ranking.csv; "
          f"{len(equiv)} coppie (orig, var) in nlayers_equivalence.csv (in {out_dir})")
    return aggs


# ------------ pubblicazione nel DB Optuna della search (nuove trial #N+) ------------

def _ablation_trial(item: dict, agg: dict):
    """FrozenTrial COMPLETE per un item ablativo. Distribuzioni IDENTICHE a pa_search.define_space
    (Optuna le tratta come gli STESSI parametri: la trial compare sugli stessi assi in dashboard e
    nel ranking). value = objective (MCC_bal mean-std); user_attrs = tag ablazione (is_ablation,
    kind, ablation_of=<parent>, nl_orig) + metriche informative (nan -> None, JSON-safe)."""
    from optuna.distributions import CategoricalDistribution, FloatDistribution
    from optuna.trial import TrialState, create_trial
    cfg = item["config"]
    params = {"exp": float(cfg["exp"]), "n_layers": int(cfg["n_layers"]),
              "ratio": float(cfg["ratio"]), "dropout": float(cfg["dropout"]),
              "lr": float(cfg["lr"]), "delta": float(cfg["delta"]),
              "alpha_lo": float(cfg["alpha_lo"]), "alpha_hi": float(cfg["alpha_hi"])}
    dists = {
        "exp": FloatDistribution(C.SUP_EXPANSION_LOW, C.SUP_EXPANSION_HIGH),
        "n_layers": CategoricalDistribution(list(C.SUP_N_LAYERS)),
        "ratio": FloatDistribution(C.SUP_RATIO_LOW, C.SUP_RATIO_HIGH),
        "dropout": FloatDistribution(C.SUP_DROPOUT_LOW, C.SUP_DROPOUT_HIGH),
        "lr": FloatDistribution(C.PA_LR_LOW, C.PA_LR_HIGH, log=True),
        "delta": FloatDistribution(C.DELTA_LOW, C.DELTA_HIGH),
        "alpha_lo": FloatDistribution(C.ALPHA_LO_LOW, C.ALPHA_LO_HIGH),
        "alpha_hi": FloatDistribution(C.ALPHA_HI_LOW, C.ALPHA_HI_HIGH),
    }

    def _j(x):
        return float(x) if isinstance(x, (int, float)) and math.isfinite(float(x)) else None
    ua = {"is_ablation": True, "kind": item["kind"], "ablation_of": str(item["parent_id"]),
          "nl_orig": int(item["nl_orig"]), "ablation_id": str(item["id"]),
          "mccbal_mean": _j(agg.get("mccbal_mean")), "mccbal_std": _j(agg.get("mccbal_std")),
          "mcc_fpr1_mean": _j(agg.get("mcc_fpr1_mean")), "aucroc_mean": _j(agg.get("aucroc_mean")),
          "n_genuine": int(agg.get("n_genuine", 0))}
    return create_trial(params=params, distributions=dists, value=float(agg["objective"]),
                        state=TrialState.COMPLETE, user_attrs=ua)


def publish_to_study(study, aggs: list) -> tuple:
    """Aggiunge gli item ablativi (lista di coppie (item, agg)) allo `study` Optuna come trial
    COMPLETE. GATE DI SICUREZZA: RIFIUTA se ci sono trial RUNNING — scrivere nel DB mentre il driver
    Ray Tune e' vivo scatena la race UpdateFinishedTrialError (crash del driver). Ritorna
    (primo_numero_nuovo, totale_dopo): le nuove trial prendono i numeri sequenziali dopo le esistenti."""
    running = sum(1 for t in study.trials if t.state.name == "RUNNING")
    if running:
        raise SystemExit(f"RIFIUTO iniezione: {running} trial RUNNING nel DB. L'ablazione si pubblica "
                         f"SOLO a search FERMA (driver stoppato): scrivere col driver vivo corrompe lo "
                         f"stato Ray/Optuna (UpdateFinishedTrialError).")
    n0 = len(study.trials)
    for item, agg in aggs:
        study.add_trial(_ablation_trial(item, agg))
    return n0, len(study.trials)


def publish_to_study_db(db_path: Path, study_name: str, aggs: list) -> None:
    """Carica lo studio Optuna della search PA e pubblica gli item ablativi come nuove trial COMPLETE
    (#N+), cosi' compaiono nella STESSA tabella di ranking (dashboard :8084 + monitor_search4)."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.load_study(study_name=study_name,
                              storage=f"sqlite:///{Path(db_path).resolve()}")
    n0, n1 = publish_to_study(study, aggs)
    print(f"ablazione: aggiunte {n1 - n0} trial COMPLETE al DB '{study_name}' come #{n0}..#{n1 - 1} "
          f"(tag user_attrs is_ablation/kind/ablation_of); {n1} trial totali in {db_path}")


def _load_config(path: Path) -> dict:
    import yaml
    cfg = yaml.safe_load(path.read_text())
    if not isinstance(cfg, dict):
        raise SystemExit(f"config non valido (atteso dict): {path}")
    return cfg


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=None,
                    help="YAML illustrativo (default di cache_dir/labels_val/out_dir/weights_home/"
                         "threads/finalists); i flag CLI hanno precedenza")
    ap.add_argument("--cache-dir", type=Path, default=None)
    ap.add_argument("--labels-val", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None, help="directory ESISTENTE (shell-first)")
    ap.add_argument("--weights-home", type=Path, default=None)
    ap.add_argument("--finalists", type=Path, default=None,
                    help="via ESPLICITA: json [config,...] oppure [{trial_id, config}]")
    ap.add_argument("--search-dir", type=Path, default=None,
                    help="via AUTOMATICA: run della search PA (con ray_results/) per il top-K")
    ap.add_argument("--top-k", type=int, default=5, help="quanti finalisti (via automatica)")
    ap.add_argument("--study-db", type=Path, default=None,
                    help="DB Optuna della search PA: pubblica le ablazioni come nuove trial COMPLETE "
                         "(#N+, stessa tabella di ranking). Default: <search-dir>/optuna_study.db")
    ap.add_argument("--study-name", default="pa_search")
    ap.add_argument("--no-publish", action="store_true", default=False,
                    help="NON pubblicare nel DB Optuna (solo CSV)")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(C.SEEDS_PA))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-epochs", type=int, default=C.MLP_MAX_EPOCHS)
    ap.add_argument("--patience", type=int, default=C.MLP_PATIENCE)
    ap.add_argument("--es-n-attacks", type=int, default=C.ES_N_ATTACKS)
    ap.add_argument("--save-weights", action="store_true", default=False,
                    help="salva i pesi per (item, seme) in weights_home (HOME durevole, MAI /tmp)")
    ap.add_argument("--one", nargs=2, metavar=("ITEM_ID", "SEME"), default=None,
                    help="(interno) esegue un singolo job (item, seme)")
    args = ap.parse_args()

    # Config illustrativo come sorgente di default; i flag CLI hanno la precedenza.
    if args.config is not None:
        cfg = _load_config(args.config)
        for flag, key in (("cache_dir", "cache_dir"), ("labels_val", "labels_val"),
                          ("out_dir", "out_dir"), ("weights_home", "weights_home"),
                          ("study_db", "study_db")):
            if getattr(args, flag) is None and cfg.get(key) is not None:
                setattr(args, flag, Path(cfg[key]))
        if args.study_name == "pa_search" and cfg.get("study_name"):
            args.study_name = str(cfg["study_name"])
        if args.workers == 8 and cfg.get("threads"):
            args.workers = int(cfg["threads"])
        if args.finalists is None and args.search_dir is None and cfg.get("finalists"):
            # finalists inline nel config (placeholder: al GATE C i finalisti reali)
            args._cfg_finalists = cfg["finalists"]

    for name in ("cache_dir", "labels_val", "out_dir"):
        if getattr(args, name) is None:
            raise SystemExit(f"--{name.replace('_', '-')} obbligatorio (via CLI o --config)")
    if args.weights_home is None:
        args.weights_home = Path.home() / "repov6_weights_s2"
    if not args.out_dir.is_dir():
        raise SystemExit(f"out-dir inesistente (shell-first): {args.out_dir}")

    if args.one:
        args.one_id, args.one_seed = args.one[0], int(args.one[1])
        run_one(args)
        return

    # ---- costruzione finalisti (esplicita o automatica) ----
    if args.finalists is not None:
        finalists = normalize_finalists(json.loads(args.finalists.read_text()))
    elif args.search_dir is not None:
        finalists = autoselect_finalists(args.search_dir, args.top_k)
    elif getattr(args, "_cfg_finalists", None):
        finalists = normalize_finalists(args._cfg_finalists)
    else:
        raise SystemExit("nessun finalista: passa --finalists <json> oppure --search-dir <run> "
                         "(al GATE C, quando i finalisti esistono)")
    if not finalists:
        raise SystemExit("lista finalisti VUOTA (al GATE C riempire i finalisti reali)")

    items = build_items(finalists)
    (args.out_dir / "items.json").write_text(json.dumps(items, indent=2))

    todo = [(it["id"], s) for it in items for s in args.seeds
            if not job_path(args.out_dir, it["id"], s).exists()]
    n_orig = sum(1 for it in items if it["kind"] == "original")
    n_var = len(items) - n_orig
    print(f"ablazione n_layers: {len(finalists)} finalisti -> {n_orig} originali + {n_var} varianti "
          f"x {len(args.seeds)} semi = {len(items) * len(args.seeds)} job ({len(todo)} da eseguire)")

    base = [sys.executable, str(Path(__file__).resolve()),
            "--cache-dir", str(args.cache_dir), "--labels-val", str(args.labels_val),
            "--out-dir", str(args.out_dir), "--weights-home", str(args.weights_home),
            "--max-epochs", str(args.max_epochs), "--patience", str(args.patience),
            "--es-n-attacks", str(args.es_n_attacks)]
    if args.save_weights:
        base.append("--save-weights")
    cmds = [base + ["--one", item_id, str(s)] for (item_id, s) in todo]
    failed = run_window(cmds, args.workers)
    if failed:
        raise SystemExit(f"{failed} job falliti: correggere e rilanciare (i job fatti restano)")

    aggs = _merge_and_write(items, list(args.seeds), args.out_dir)

    # pubblicazione nel DB Optuna della search: le ablazioni diventano nuove trial COMPLETE (#N+)
    # nella STESSA tabella di ranking (dashboard :8084 + monitor_search4). GATE post-search (dentro
    # publish_to_study: rifiuta se ci sono trial RUNNING).
    study_db = args.study_db
    if study_db is None and args.search_dir is not None:
        cand = args.search_dir / "optuna_study.db"
        study_db = cand if cand.exists() else None
    if args.no_publish:
        print("pubblicazione DB saltata (--no-publish): risultati solo nei CSV.")
    elif study_db is not None:
        publish_to_study_db(study_db, args.study_name, aggs)
    else:
        print("nota: nessun --study-db (ne' --search-dir con optuna_study.db) -> ablazioni NON "
              "pubblicate nel DB. Passa --study-db <optuna_study.db> per iniettarle come nuove trial.")


if __name__ == "__main__":
    main()
