#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "${TGSG_ROOT:-$(dirname -- "$script_dir")}"

python_bin="${PYTHON_BIN:-python}"
gpu="${TGSG_GPU_INDEX:-0}"
inputs=(
  --phase3d "${TGSG_PHASE3D:-inputs/archives/PHASE3D_MULTISEED_REVIEW.zip}"
  --phase3e "${TGSG_PHASE3E:-inputs/archives/PHASE3E_FINAL_REVIEW.zip}"
  --checkpoints "${TGSG_CHECKPOINTS:-inputs/checkpoints}"
  --watertank "${TGSG_WT:-data/marine-debris-watertank-classification-96x96.hdf5}"
  --turntable "${TGSG_TT:-data/marine-debris-turntable-classification-object_classes-platform-96x96.hdf5}"
)

usage() {
  printf '%s\n' \
    'Usage: bash phase4h3b/run_linux.sh env|check' \
    '       bash phase4h3b/run_linux.sh smoke|full NEW_RUN_DIR' \
    '       bash phase4h3b/run_linux.sh summarize FULL_RUN_DIR NEW_SUMMARY_DIR NEW_RETURN_ZIP' >&2
  exit 2
}

case "${1:-}" in
  env)
    [[ $# -eq 1 ]] || usage
    exec "$python_bin" -B -m phase4h3b.runner env --gpu-index "$gpu"
    ;;
  check)
    [[ $# -eq 1 ]] || usage
    exec "$python_bin" -B -m phase4h3b.runner check "${inputs[@]}"
    ;;
  smoke|full)
    [[ $# -eq 2 ]] || usage
    exec "$python_bin" -B -m phase4h3b.runner "$1" "${inputs[@]}" --gpu-index "$gpu" --output-dir "$2"
    ;;
  summarize)
    [[ $# -eq 4 ]] || usage
    exec "$python_bin" -B -m phase4h3b.summarize --run-dir "$2" --output-dir "$3" --bundle "$4"
    ;;
  *) usage ;;
esac

