"""Fixture condivise dei test repov6. Dati di esempio in data/samples/."""

# I7 — DETERMINISMO: pin BLAS=1 PROCESS-EARLY, PRIMA di qualunque import di numpy. Il numero di thread
# OpenBLAS/MKL viene letto da queste env-var ALL'IMPORT di numpy: impostarle dopo (es. in una fixture)
# sarebbe un no-op (thread-pool gia' creato) -> falsa robustezza. La suite ~/venv e' tutta bit-exact/
# correttezza (i test throughput/band del deploy girano in nids_venv, separati), quindi pin GLOBALE: nessuno
# scoping. La presa del pin e' VERIFICATA da test_blas_pinned_single_thread (threadpool_info, num_threads==1).
import os  # noqa: E402

for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import json  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLES = PROJECT_ROOT / "data" / "samples"


@pytest.fixture(scope="session")
def samples_dir() -> Path:
    return SAMPLES


@pytest.fixture
def raw_diverse() -> pd.DataFrame:
    """Sample RAW CSE eterogeneo (schema NF-v3 completo, incl. ICMP_TYPE/ICMP_IPV4_TYPE)."""
    return pd.read_csv(SAMPLES / "cse_raw_diverse.csv", low_memory=False)


@pytest.fixture(scope="session")
def encoded_1k() -> pd.DataFrame:
    """1000 flussi CSE post-encode (pre-reduce)."""
    return pd.read_parquet(SAMPLES / "cse_encoded_1k.parquet")


@pytest.fixture(scope="session")
def post_audit_1k() -> pd.DataFrame:
    """1000 flussi CSE post-audit (set 91: 34 continue + 57 binarie + Label/Attack)."""
    return pd.read_parquet(SAMPLES / "cse_post_audit_1k.parquet")


@pytest.fixture(scope="session")
def feature_types_encoded() -> dict:
    return json.loads((SAMPLES / "feature_types.json").read_text())


@pytest.fixture(scope="session")
def feature_types_post_audit() -> dict:
    return json.loads((SAMPLES / "feature_types_post_audit.json").read_text())


@pytest.fixture
def synthetic_clusters() -> pd.DataFrame:
    """DataFrame piccolo e deterministico con cluster di vettori-feature duplicati,
    benigni e malevoli, per i test dello split cluster-aware.

    3 feature numeriche; cluster costruiti ripetendo righe identiche:
      - cluster benigni puri (Label 0)
      - cluster malevoli puri (Label 1, varie categorie Attack)
      - un cluster mixed (stesso vettore con Label 0 e 1)
    """
    rows = []
    # 20 cluster benigni puri, ognuno 5 righe identiche
    for c in range(20):
        for _ in range(5):
            rows.append((float(c), float(c * 2), float(c % 3), 0, "Benign"))
    # 6 cluster malevoli puri (2 categorie), 4 righe identiche ciascuno
    for c in range(6):
        cat = "AttackA" if c % 2 == 0 else "AttackB"
        for _ in range(4):
            rows.append((100.0 + c, 7.0, 1.0, 1, cat))
    # 1 cluster mixed: stesso vettore con sia Label 0 sia 1
    for lab in (0, 1):
        for _ in range(3):
            rows.append((999.0, 999.0, 9.0, lab, "Benign" if lab == 0 else "AttackA"))
    df = pd.DataFrame(rows, columns=["f0", "f1", "f2", "Label", "Attack"])
    return df.sample(frac=1.0, random_state=0).reset_index(drop=True)


@pytest.fixture(scope="session")
def phi_cache_dir(tmp_path_factory) -> Path:
    """Mini-cache phi sintetica (secondo_stadio): stesso layout di runs/dae/output_569
    piu' le etichette per-classe, per testare data.py senza dati reali.

    300 righe val (200 Benign + 3 classi d'attacco), 120 righe test; z_s (N,16) e r_w (N,91)
    float32 deterministici (rng seed 0); l1l2_table.csv con la riga score_DAE (tau=0.5);
    whitening identita' (mu=0, L=I) cosi' l'un-whitening e' banale e verificabile bit-exact.
    """
    import numpy as np
    d = tmp_path_factory.mktemp("phi_cache")
    rng = np.random.default_rng(0)
    n_val, n_test = 300, 120

    for tag, n in (("val", n_val), ("test", n_test)):
        np.save(d / f"z_s_{tag}.npy", rng.normal(size=(n, 16)).astype(np.float32))
        np.save(d / ("r_val_w.npy" if tag == "val" else "r_test_w.npy"),
                rng.normal(size=(n, 91)).astype(np.float32))
        np.save(d / f"dae_score_{tag}.npy", rng.uniform(0, 1, size=n).astype(np.float32))

    classes = ["DDOS_attack-HOIC", "SSH-Bruteforce", "SQL_Injection"]
    lab_val = np.array(["Benign"] * 200 + [classes[i % 3] for i in range(100)], dtype=object)
    lab_test = np.array(["Benign"] * 80 + [classes[i % 3] for i in range(40)], dtype=object)
    rng.shuffle(lab_val)
    rng.shuffle(lab_test)
    np.save(d / "val_Attack.npy", lab_val, allow_pickle=True)
    np.save(d / "test_Attack.npy", lab_test, allow_pickle=True)

    np.savez(d / "whitening_params.npz", mu=np.zeros(91), L=np.eye(91),
             sigma_R=np.ones(91))
    np.savez(d / "z_scaler.npz", mu_z=np.zeros(16, np.float32),
             sd_z=np.ones(16, np.float32))
    (d / "l1l2_table.csv").write_text(
        "metric,tau,mcc,precision,recall,f1,fpr_test\n"
        "L1,1.07,0.72,0.97,0.65,0.78,0.0097\n"
        "L2,8.02,0.70,0.95,0.66,0.78,0.0186\n"
        "score_DAE,0.5,0.70,0.95,0.65,0.77,0.0169\n")
    return d
