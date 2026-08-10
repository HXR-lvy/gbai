#!/bin/bash
set -euo pipefail

CONFIG="${1:-configs/qwen_slp_v2.yaml}"
OUT_DIR="${OUT_DIR:-outputs/hierarchical_slp}"
SEMANTIC_EPOCHS="${SEMANTIC_EPOCHS:-40}"
KINEMATIC_EPOCHS="${KINEMATIC_EPOCHS:-40}"
ARTICULATORY_EPOCHS="${ARTICULATORY_EPOCHS:-40}"
START_STAGE="${START_STAGE:-semantic}"

mkdir -p "${OUT_DIR}"

RUN_SEMANTIC=false
RUN_KINEMATIC=false
RUN_ARTICULATORY=false
case "${START_STAGE}" in
  semantic)
    RUN_SEMANTIC=true
    RUN_KINEMATIC=true
    RUN_ARTICULATORY=true
    ;;
  kinematic)
    RUN_KINEMATIC=true
    RUN_ARTICULATORY=true
    ;;
  articulatory)
    RUN_ARTICULATORY=true
    ;;
  all)
    RUN_SEMANTIC=true
    RUN_KINEMATIC=true
    RUN_ARTICULATORY=true
    ;;
  *)
    echo "Unknown START_STAGE=${START_STAGE}"
    exit 2
    ;;
esac

if [[ "${RUN_SEMANTIC}" == "true" ]]; then
  echo "=== Stage 1/3: semantic ==="
  python -u scripts/train_hierarchical_tokenizer.py \
    --config "${CONFIG}" \
    --stage semantic \
    --epochs "${SEMANTIC_EPOCHS}" \
    --out "${OUT_DIR}/tokenizer_stage_semantic.pt"
fi

if [[ "${RUN_KINEMATIC}" == "true" ]]; then
  echo "=== Stage 2/3: kinematic ==="
  python -u scripts/train_hierarchical_tokenizer.py \
    --config "${CONFIG}" \
    --stage kinematic \
    --resume "${OUT_DIR}/tokenizer_stage_semantic.pt" \
    --epochs "${KINEMATIC_EPOCHS}" \
    --out "${OUT_DIR}/tokenizer_stage_kinematic.pt"
fi

if [[ "${RUN_ARTICULATORY}" == "true" ]]; then
  echo "=== Stage 3/3: articulatory ==="
  python -u scripts/train_hierarchical_tokenizer.py \
    --config "${CONFIG}" \
    --stage articulatory \
    --resume "${OUT_DIR}/tokenizer_stage_kinematic.pt" \
    --epochs "${ARTICULATORY_EPOCHS}" \
    --out "${OUT_DIR}/tokenizer_stage_articulatory.pt"
fi

if [[ -f "${OUT_DIR}/tokenizer_stage_articulatory.pt" ]]; then
  cp "${OUT_DIR}/tokenizer_stage_articulatory.pt" "${OUT_DIR}/hierarchical_tokenizer.pt"
  echo "Staged tokenizer training finished."
fi
