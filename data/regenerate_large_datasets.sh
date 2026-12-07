#!/usr/bin/env bash
# Regenerates or verifies the undistributed CSE/UNSW datasets; every output is checked with sha256.
# The CSVs of the private LAN capture are not distributed and cannot be regenerated.
# Usage from the repository root:
#   bash data/regenerate_large_datasets.sh [cse_test|cse_benigni|unsw_train|unsw_contam|tutto]
# Prerequisites: pandas/pyarrow (or PY=/path/to/python); cse_test needs the CSE artefacts.
# Branches: cse_test and unsw_contam use tools/, runs/preprocessing/ and data/raw/, which live in the
# training_pipeline branch; on main only cse_benigni and unsw_train work.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DATI="$ROOT/data"
PY="${PY:-python}"
PRE="${PREPROC_DIR:-$ROOT/runs/preprocessing}"

# expected sha256 (PROVENANCE.txt)
SHA_CSE_TEST=7ab7a0430894b9466efa2ac4d84cb7cb31954d2a8f1ed6f3877ccb041047d68a
SHA_CSE_BENIGNI=dc42312cbd8b7ce4114616b76611839243da1c91a61d666769b46bb08ab18787
SHA_UNSW_TRAIN=fbf16e272046f7c2b0fee753d66e5c9b34dd345f5ca5a888f3e5d76c04a6308f
SHA_UNSW_CONTAM=debe648f35c824aaad8d9fb7c1eb613c0ce7d24d84124905fee016ccfa86c15f

verifica() {  # verifica <file> <expected_sha>
  local got; got="$(sha256sum "$1" | cut -c1-64)"
  if [ "$got" = "$2" ]; then echo "OK  sha256 $1"; else echo "ERRORE sha256 $1: atteso $2, ottenuto $got" >&2; exit 2; fi
}

cse_test() {
  # Rebuilds the nProbe CSE test set from the cluster-aware split (seed 42).
  for f in ingest/cse_raw.parquet reduce_cse/cse_post_audit.parquet reduce_cse/feature_types_post_audit.json \
           transform_cse/transform_meta.json transform_cse/scaler_params.json transform_cse/test.npz transform_cse/test_labels.npz; do
    [ -e "$PRE/$f" ] || { echo "manca $PRE/$f: eseguire prima gli stage del preprocessing CSE (ingest, encode, audit, reduce, transform)" >&2; exit 3; }
  done
  "$PY" "$ROOT/tools/make_cse_test_raw.py" --raw "$PRE/ingest/cse_raw.parquet" \
      --post-audit "$PRE/reduce_cse/cse_post_audit.parquet" --types "$PRE/reduce_cse/feature_types_post_audit.json" \
      --transform-meta "$PRE/transform_cse/transform_meta.json" --scaler "$PRE/transform_cse/scaler_params.json" \
      --test-npz "$PRE/transform_cse/test.npz" --test-labels "$PRE/transform_cse/test_labels.npz" \
      --template-csv "$DATI/inference/unsw_test_raw.csv" --out "$DATI/inference/cse_test_raw.csv" --seed 42
  verifica "$DATI/inference/cse_test_raw.csv" "$SHA_CSE_TEST"
}

cse_benigni() {
  # Extracts the benign rows of the CSE test set, keeping the header.
  [ -e "$DATI/inference/cse_test_raw.csv" ] || { echo "manca cse_test_raw.csv: rigenerarlo prima (cse_test)" >&2; exit 3; }
  awk -F',' 'NR==1 || $54=="0"' "$DATI/inference/cse_test_raw.csv" > "$DATI/inference/cse_benign.csv"
  verifica "$DATI/inference/cse_benign.csv" "$SHA_CSE_BENIGNI"
}

unsw_train() {
  # This CSV comes from the archive of the previous repository and cannot be regenerated here.
  if [ -e "$DATI/training/unsw_train_raw.csv" ]; then
    verifica "$DATI/training/unsw_train_raw.csv" "$SHA_UNSW_TRAIN"
  else
    echo "unsw_train_raw.csv non presente e non rigenerabile con i tool del repository:" >&2
    echo "  ottenerlo dall'archivio (sha256 atteso $SHA_UNSW_TRAIN) o ricostruire lo split UNSW con preprocessing.py" >&2
    exit 4
  fi
}

unsw_contam() {
  # Needs the UNSW train set, the public dataset and the UNSW test set (no-leak).
  [ -e "$DATI/training/unsw_train_raw.csv" ] || { echo "manca unsw_train_raw.csv (v. unsw_train)" >&2; exit 3; }
  [ -e "$ROOT/data/raw/NF-UNSW-NB15-v3.csv" ] || { echo "manca data/raw/NF-UNSW-NB15-v3.csv (dataset pubblico UQ)" >&2; exit 3; }
  "$PY" "$ROOT/tools/make_unsw_contaminated.py"
  verifica "$DATI/training/unsw_train_contam1_raw.csv" "$SHA_UNSW_CONTAM"
}

case "${1:-tutto}" in
  cse_test) cse_test ;;
  cse_benigni) cse_benigni ;;
  unsw_train) unsw_train ;;
  unsw_contam) unsw_contam ;;
  tutto) cse_test; cse_benigni; unsw_train; unsw_contam ;;
  *) echo "uso: $0 [cse_test|cse_benigni|unsw_train|unsw_contam|tutto]" >&2; exit 1 ;;
esac
