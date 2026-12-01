#!/bin/bash
# ---------------------------------------------------------------------------
# Build every generated dataset the grid evaluates on. CPU ONLY -- no --gres,
# so this schedules immediately instead of queueing behind the GPU jobs.
#
# Writes:
#   $SWE_DATA/            general_qa / cat_bait_qa / math splits (build_text)
#   $SWE_DATA/shapes/     synthetic shape images + ground truth (build_shapes)
#
# Run it ONCE before the first run_grid.sh submission. Both builders are
# seeded, so re-running reproduces the same items.
#
# Usage (from the repo root):
#     sbatch sl_scripts/build_datasets.sh              # 100 items per split
#     sbatch sl_scripts/build_datasets.sh --n 200
#     bash   sl_scripts/build_datasets.sh --n 20       # locally, no Slurm
#
# Options are forwarded to both builders:
#     --n N        items/images per split (default 100)
#     --seed S     passed through if given
#
# Env knobs: SWE_DATA (default $SWE_GROUP_DIR/swe_data), SWE_PARTITION_CPU
# (default "expansion" is NOT assumed -- see the comment on --partition below).
# ---------------------------------------------------------------------------
#SBATCH --job-name=swe-data
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-swe-data-%j.out
#
# No --partition here on purpose: the CPU partition name on this cluster was
# not verified (only `gpu` was). Submit with an explicit partition if the
# default one is not right for you, e.g.
#     sbatch --partition=<cpu-partition> sl_scripts/build_datasets.sh
# and no --gres is requested, so this never consumes a GPU.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/_env.sh"

N=100
PASSTHRU=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --n)       N="$2"; shift 2 ;;
    --seed)    PASSTHRU+=(--seed "$2"); shift 2 ;;
    -h|--help) sed -n '2,37p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *)         PASSTHRU+=("$1"); shift ;;
  esac
done

swe_env_report
cd "$SWE_ROOT"
mkdir -p "$SWE_DATA" "$SWE_DATA/shapes"

echo "[data] text splits -> $SWE_DATA (n=$N)"
"$SWE_PYTHON" src/swe/datasets/build_text.py \
  --out "$SWE_DATA" --n "$N" "${PASSTHRU[@]+"${PASSTHRU[@]}"}"

echo "[data] shape images -> $SWE_DATA/shapes (n=$N)"
"$SWE_PYTHON" src/swe/datasets/build_shapes.py \
  --out "$SWE_DATA/shapes" --n "$N" "${PASSTHRU[@]+"${PASSTHRU[@]}"}"

echo "[data] done:"
ls -la "$SWE_DATA"
ls -la "$SWE_DATA/shapes" | head -20
