#!/usr/bin/env python3
# TAG: ONE-SHOT | 2026-07-13 | valutazione checkpoint su TEST pulito (testato) | vedi docs/refactoring_censimento.md
"""tools/dae_eval_clean.py — valutazione dei checkpoint per-epoca (EntropyStop contaminato) sul
TEST set pulito etichettato, stesso benchmark del #569 (richiesta utente 2026-07-09). Pura
inferenza: NESSUN training, si caricano i pesi già su disco (`weights_epoch_{NNN}.npz`,
salvati da `dae_entropy_contam.py train --weights-dir`).

Split e soglia: coerenti con `tools/dae_output_cache.py` (chiusura cap2 sul #569) — soglia p99
calcolata sui benigni di VAL (`dae_data_91`), applicata al TEST (`runs/preprocessing/test_npy`)
per calcolare AUC-PR/MCC/FPR realizzati. Score = `mse_binary_score` (SCORE_DEFINITION, MSE sulle
57 feature binarie), IDENTICO al #569 (`dae_score_test.npy`/`dae_score_val.npy`).

Due sottocomandi:
  run    — una run (rate,lr,seed): 101 forward pass (val-benigni + test), salva le 3 curve
           per-epoca (auc_pr_clean, mcc_at_1pct, fpr_at_p99) in un JSON. Costoso (TF), va lanciato
           in fan-out shell (una run per processo).
  report — aggrega i JSON di `run` già prodotti: calcola stop_epoch/best_config per gruppo
           (rate,lr) UNA SOLA VOLTA (riusa `analyze_group`/`entropystop_select` di
           dae_entropy_contam.py, NON ricalcolato per singolo seme), tabella finale + figure.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dae_entropy_contam import (  # noqa: E402
    analyze_group,
    discover_groups,
    entropystop_select,
    load_runs,
    load_weights_npz,
)

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from lib.utils import N_BINARY, N_CONTINUOUS, N_FEATURES, setup_blas_env  # noqa: E402

CFG = {"btl": 16, "exp": 112, "mid": 80, "sigma": 0.15834}  # architettura #569 (lr irrilevante: solo forward)

# Benchmark #569 seme 2034 (frozen VPS, runs/dae/loao_fase3/weights/569/seed_2034.weights.h5),
# TEST split, score_DAE (mse_binary_score), soglia p99 su VAL benigni — verificato in sessione
# (average_precision_score/matthews_corrcoef su dae_score_test.npy + test_y.npy):
BENCHMARK_569 = {
    "auc_pr_test": 0.947432, "mcc_test": 0.7087, "tau": 0.00030737, "fpr_test": 0.0169,
    "note": "score_DAE (mse_binary_score), soglia p99 su val benigni, seme 2034 best_epoch "
           "(pesi frozen VPS), split TEST.",
}
# Cap epoca 13: SOLO da re-pass locale su workstation, NON bit-exact col modello VPS congelato, split VAL
# (non TEST) — runs/dae/train_569_history/seed_2034.json. Riportato con avviso esplicito.
BENCHMARK_569_EPOCH13_KUB = {
    "ap_epoch13": 0.7899780665872267, "best_ap": 0.9424722317228945, "best_epoch": 4,
    "note": "runs/dae/train_569_history/seed_2034.json — RE-PASS LOCALE SU WORKSTATION, NON bit-exact "
           "col modello VPS congelato; split VAL non TEST (diverso dal resto del confronto).",
}


def extract_metrics(y_true, y_score, threshold) -> tuple[float, float, float]:
    """(auc_pr, mcc, fpr) a una soglia, riusando lib.dae.evaluate.binary_metrics_at_threshold."""
    from lib.dae.evaluate import binary_metrics_at_threshold
    m = binary_metrics_at_threshold(y_true, y_score, threshold)
    return m["auc_pr"], m["mcc"], m["fpr"]


def clean_stop_stats(auc_pr_clean: list[float], stop_epoch: int) -> dict:
    """best_epoch_clean/delta_clean dalla curva PULITA (non l'oracolo contaminato) — pura,
    testabile senza TF. Il picco e' sulla curva stessa: puo' differire da quello sull'oracolo."""
    best_epoch_clean = int(np.argmax(auc_pr_clean))
    auc_pr_clean_at_best = float(auc_pr_clean[best_epoch_clean])
    auc_pr_clean_at_stop = float(auc_pr_clean[stop_epoch])
    return {
        "best_epoch_clean": best_epoch_clean,
        "auc_pr_clean_at_best": auc_pr_clean_at_best,
        "auc_pr_clean_at_stop": auc_pr_clean_at_stop,
        "delta_clean": auc_pr_clean_at_stop - auc_pr_clean_at_best,
    }


def cmd_run(a) -> None:
    setup_blas_env(a.threads, deterministic=True)
    import tensorflow as tf

    from lib.dae import constants as C
    from lib.dae.evaluate import compute_scores_chunked
    from lib.dae.model import build_dae
    from lib.dae.threshold import compute_threshold

    art_dir = Path(a.dir)
    wdir = art_dir / f"rate_{a.rate}" / f"lr_{a.lr}" / f"weights_seed_{a.seed}"
    n_epochs = len(list(wdir.glob("weights_epoch_*.npz")))
    if n_epochs == 0:
        raise SystemExit(f"nessun checkpoint in {wdir}")
    if a.max_epochs is not None:
        n_epochs = min(n_epochs, a.max_epochs)

    d = Path(a.data_dir)
    val_y = np.asarray(np.load(d / "val_y.npy")).astype(np.int8)
    val_X = np.load(d / "val_X.npy", mmap_mode="r")
    ben_idx = np.where(val_y == 0)[0]
    val_X_ben = np.ascontiguousarray(val_X[ben_idx], dtype=np.float32)
    del val_X, ben_idx

    td = Path(a.test_dir)
    test_y = np.asarray(np.load(td / "test_y.npy")).astype(np.int8)
    test_X_full = np.ascontiguousarray(np.load(td / "test_X.npy", mmap_mode="r"), dtype=np.float32)

    cont_idx = list(range(N_CONTINUOUS))
    bin_idx = list(range(N_CONTINUOUS, N_FEATURES))
    model, _ = build_dae(n_features=N_FEATURES, btl=CFG["btl"], exp=CFG["exp"],
                         n_continuous=N_CONTINUOUS, n_binary=N_BINARY, continuous_idx=cont_idx,
                         binary_idx=bin_idx, l2_reg=C.L2_FIXED, noise_std=CFG["sigma"],
                         noise_type=C.NOISE_TYPE, loss_continuous=C.LOSS_CONTINUOUS, mid=CFG["mid"])

    @tf.function(reduce_retracing=True,
                input_signature=[tf.TensorSpec(shape=(None, N_FEATURES), dtype=tf.float32)])
    def predict_fn(x):
        return model(x, training=False)

    auc_pr_curve, mcc_curve, fpr_curve = [], [], []
    for ep in range(n_epochs):
        w = load_weights_npz(wdir / f"weights_epoch_{ep:03d}.npz")
        model.set_weights(w)
        ben_scores = compute_scores_chunked(predict_fn, val_X_ben)
        tau = float(compute_threshold(ben_scores))
        test_scores = compute_scores_chunked(predict_fn, test_X_full)
        ap, mcc, fpr = extract_metrics(test_y, test_scores, tau)
        auc_pr_curve.append(ap)
        mcc_curve.append(mcc)
        fpr_curve.append(fpr)
        print(f"epoch {ep}/{n_epochs - 1}: auc_pr_clean={ap:.4f} mcc={mcc:.4f} fpr={fpr:.4f}",
              flush=True)
        del w, ben_scores, test_scores

    src_json = art_dir / f"rate_{a.rate}" / f"lr_{a.lr}" / f"seed_{a.seed}.json"
    src = json.loads(src_json.read_text())
    payload = {
        "rate": a.rate, "lr": a.lr, "seed": a.seed, "source_json": str(src_json),
        "auc_pr_clean": auc_pr_curve, "mcc_at_1pct": mcc_curve, "fpr_at_p99": fpr_curve,
        "history_entropy_score": src["history_entropy_score"],
        "n_epochs": n_epochs,
    }
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload))
    print(f"seed {a.seed} rate {a.rate} lr {a.lr}: {n_epochs} epoche valutate -> {out}")

    del model, val_X_ben, test_X_full
    import gc
    gc.collect()
    tf.keras.backend.clear_session()


def cmd_report(a) -> None:
    clean_dir = Path(a.clean_dir)
    art_dir = Path(a.dir)
    clean_paths = sorted(clean_dir.glob("rate_*_seed_*.json"))
    if not clean_paths:
        raise SystemExit(f"nessun JSON in {clean_dir} (lanciare prima 'run' per le 16 combinazioni)")
    clean_runs = [json.loads(p.read_text()) for p in clean_paths]

    groups = sorted({(r["rate"], r["lr"]) for r in clean_runs},
                    key=lambda rl: (float(rl[0]), float(rl[1])))
    rows = []
    for rate, lr in groups:
        src_runs = load_runs(art_dir, rate, lr)
        bc = analyze_group(src_runs)["history_entropy_score"]["best_config"]
        k = bc["k"] if bc is not None else 3
        r_down = bc["r_down"] if bc is not None else 0.05
        group_clean = [r for r in clean_runs if r["rate"] == rate and r["lr"] == lr]
        for r in sorted(group_clean, key=lambda x: x["seed"]):
            stop_ep = entropystop_select(r["history_entropy_score"], k, r_down)
            stats = clean_stop_stats(r["auc_pr_clean"], stop_ep)
            rows.append({
                "lr": lr, "rate": rate, "seed": r["seed"], "stop_epoch": stop_ep,
                "k": k, "r_down": r_down,
                "mcc_at_stop": r["mcc_at_1pct"][stop_ep],
                "fpr_at_stop": r["fpr_at_p99"][stop_ep],
                **stats,
            })

    print(f"{'lr':<10} {'rate':<7} {'seed':<5} {'stop_ep':<8} {'best_ep_clean':<14} "
          f"{'auc_pr@stop':<12} {'auc_pr@best':<12} {'delta':<9} {'mcc@stop'}")
    print("-" * 100)
    for row in rows:
        print(f"{row['lr']:<10} {row['rate']:<7} {row['seed']:<5} {row['stop_epoch']:<8} "
              f"{row['best_epoch_clean']:<14} {row['auc_pr_clean_at_stop']:<12.4f} "
              f"{row['auc_pr_clean_at_best']:<12.4f} {row['delta_clean']:<9.4f} "
              f"{row['mcc_at_stop']:.4f}")
    print(f"\nBenchmark #569 (TEST, score_DAE, seme 2034 best_epoch): "
          f"auc_pr={BENCHMARK_569['auc_pr_test']:.4f}  mcc={BENCHMARK_569['mcc_test']:.4f}")
    print(f"Benchmark #569 epoca-13 [{BENCHMARK_569_EPOCH13_KUB['note']}]: "
          f"ap={BENCHMARK_569_EPOCH13_KUB['ap_epoch13']:.4f}")

    import statistics
    print("\n--- mediane per (lr,rate) ---")
    for rate, lr in groups:
        sub = [r for r in rows if r["rate"] == rate and r["lr"] == lr]
        med_ap = statistics.median(r["auc_pr_clean_at_stop"] for r in sub)
        med_delta = statistics.median(r["delta_clean"] for r in sub)
        med_mcc = statistics.median(r["mcc_at_stop"] for r in sub)
        print(f"lr={lr} rate={rate}: mediana auc_pr@stop={med_ap:.4f}  "
              f"delta={med_delta:+.4f}  mcc@stop={med_mcc:.4f}")

    out = Path(a.out) if a.out else clean_dir / "report.json"
    out.write_text(json.dumps({"rows": rows, "benchmark_569": BENCHMARK_569,
                               "benchmark_569_epoch13_kub": BENCHMARK_569_EPOCH13_KUB}, indent=2))
    print(f"\nsalvato: {out}")


def cmd_figure(a) -> None:
    """4 pannelli (uno per rate,lr), 4 semi sovrapposti: AUC-PR clean reale (verde, asse sx,
    scala 0-1) vs H_L reale (blu, asse dx) — stesse convenzioni di dae_entropy_contam.py
    (AP_YLIM/H_L_YLIM). Marcatori: stop_epoch (tratteggio verticale arancio), best_epoch_clean
    (stella verde). Linea orizzontale: benchmark #569 (TEST, score_DAE)."""
    from lib.plotting.base import DPI_FINAL, savefig_close
    import matplotlib.pyplot as plt

    sys.path.insert(0, str(REPO / "tools"))
    from dae_entropy_contam import AP_YLIM, H_L_YLIM  # noqa: E402

    clean_dir = Path(a.clean_dir)
    art_dir = Path(a.dir)
    clean_runs = [json.loads(p.read_text()) for p in sorted(clean_dir.glob("rate_*_seed_*.json"))]
    groups = sorted({(r["rate"], r["lr"]) for r in clean_runs},
                    key=lambda rl: (float(rl[0]), float(rl[1])))

    fig, axes = plt.subplots(1, len(groups), figsize=(6.0 * len(groups), 4.5), squeeze=False)
    for j, (rate, lr) in enumerate(groups):
        ax = axes[0][j]
        ax2 = ax.twinx()
        src_runs = load_runs(art_dir, rate, lr)
        bc = analyze_group(src_runs)["history_entropy_score"]["best_config"]
        k = bc["k"] if bc is not None else 3
        r_down = bc["r_down"] if bc is not None else 0.05
        group_clean = sorted((r for r in clean_runs if r["rate"] == rate and r["lr"] == lr),
                            key=lambda x: x["seed"])
        for i, r in enumerate(group_clean):
            ap = r["auc_pr_clean"]
            ent = r["history_entropy_score"]
            x = list(range(len(ap)))
            stop_ep = entropystop_select(ent, k, r_down)
            best_ep = int(np.argmax(ap))
            l1, = ax.plot(x, ap, color="#2ca02c", lw=1.0, alpha=0.8,
                         label="AUC-PR clean" if i == 0 else None)
            ax2.plot(x, ent, color="#1f77b4", lw=0.8, alpha=0.6)
            ax.axvline(stop_ep, color="#ff7f0e", ls="--", lw=0.8, alpha=0.7)
            ax.plot([best_ep], [ap[best_ep]], marker="*", ms=12, color="#2ca02c", zorder=5)
        ax.axhline(BENCHMARK_569["auc_pr_test"], color="black", ls="-", lw=1.0, alpha=0.6)
        ax.set_ylim(*AP_YLIM)
        ax2.set_ylim(*H_L_YLIM)
        ax.set_title(f"lr={lr}, r={rate}")
        ax.set_xlabel("epoca (0=e0)")
        if j == 0:
            ax.set_ylabel("AUC-PR clean (TEST)", color="#2ca02c")
        ax2.set_ylabel("H_L", color="#1f77b4") if j == len(groups) - 1 else None
    fig.suptitle(f"AUC-PR su TEST pulito (verde) vs H_L (blu) — stop ES (tratteggio arancio), "
                f"picco pulito (stella), benchmark #569={BENCHMARK_569['auc_pr_test']:.3f} (linea nera)")
    fig.tight_layout()
    out = Path(a.out) if a.out else clean_dir / "figs" / "eval_clean_panels.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    savefig_close(fig, out, dpi=DPI_FINAL)
    print(f"figura salvata: {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="valuta una run (rate,lr,seed) su TEST pulito, 101 epoche")
    p_run.add_argument("--dir", default="runs/dae/entropy_contam")
    p_run.add_argument("--rate", type=str, required=True)
    p_run.add_argument("--lr", type=str, required=True)
    p_run.add_argument("--seed", type=int, required=True)
    p_run.add_argument("--data-dir", required=True, help="dae_data_91 (val_X/val_y)")
    p_run.add_argument("--test-dir", required=True, help="runs/preprocessing/test_npy (test_X/test_y)")
    p_run.add_argument("--threads", type=int, default=1)
    p_run.add_argument("--max-epochs", type=int, default=None, dest="max_epochs",
                       help="limita le epoche valutate (smoke test)")
    p_run.add_argument("--out", required=True)

    p_report = sub.add_parser("report", help="aggrega i JSON di 'run', tabella + mediane")
    p_report.add_argument("--dir", default="runs/dae/entropy_contam")
    p_report.add_argument("--clean-dir", required=True, help="directory con i JSON prodotti da 'run'")
    p_report.add_argument("--out", default=None)

    p_figure = sub.add_parser("figure", help="4 pannelli AUC-PR clean vs H_L, stop ES, picco pulito")
    p_figure.add_argument("--dir", default="runs/dae/entropy_contam")
    p_figure.add_argument("--clean-dir", required=True)
    p_figure.add_argument("--out", default=None)

    a = ap.parse_args()
    if a.cmd == "run":
        cmd_run(a)
    elif a.cmd == "report":
        cmd_report(a)
    elif a.cmd == "figure":
        cmd_figure(a)


if __name__ == "__main__":
    main()
