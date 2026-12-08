#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

python_bin="${PYTHON:-python}"
t6=esm2_t6_8M_UR50D
t12=esm2_t12_35M_UR50D
t33=esm2_t33_650M_UR50D
splits=(split_random split_homology split_species split_temporal)
baseline=(aac_lr kmer3_lr physchem_rf bilstm cnn_bigru)
esm=(esm_mlp esm_adv esm_fused_adv)
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"

case "${1:-}" in
  audit)
    "$python_bin" scripts/audit_splits.py
    "$python_bin" scripts/audit_transfer_overlap.py
    ;;
  embed)
    "$python_bin" scripts/20_esm_embed.py --model "$t6" --only classification_realneg
    for table in classification_realneg classification_shuffle application_mic; do
      "$python_bin" scripts/20_esm_embed.py --model "$t12" --only "$table"
    done
    "$python_bin" scripts/20b_embed_large.py --model "$t33" --only classification_realneg
    ;;
  benchmark)
    for split in "${splits[@]}"; do
      "$python_bin" scripts/train_submission.py --split "$split" --emb "$t12" --methods kmer3_lr "${esm[@]}"
      "$python_bin" scripts/train_submission.py --split "$split" --emb "$t33" --methods "${baseline[@]}" "${esm[@]}"
      "$python_bin" scripts/train_submission.py --split "$split" --emb "$t12" --table classification_shuffle --methods "${baseline[@]}" "${esm[@]}"
      "$python_bin" scripts/train_submission.py --split "$split" --emb "$t33" --tag ablation --methods f0_width128 f2_scaled_ph
    done
    ;;
  transfer)
    for encoder in "$t6" "$t12" "$t33"; do
      "$python_bin" scripts/32_crossdomain_signif.py --emb "$encoder" --seeds 0,1,2,3,4 --bootstrap 10000
    done
    ;;
  potency)
    for split in "${splits[@]}"; do
      "$python_bin" scripts/train_submission.py --emb "$t12" --table application_mic --split "$split" \
        --protocol F_F --methods aac_lr esm_mlp esm_fused_adv --tag dbaasp
    done
    "$python_bin" scripts/dbaasp_report.py
    ;;
  report)
    "$python_bin" scripts/report_submission.py
    "$python_bin" scripts/submission_diagnostics.py
    ;;
  *)
    echo "Usage: $0 {audit|embed|benchmark|transfer|potency|report}" >&2
    exit 1
    ;;
esac
