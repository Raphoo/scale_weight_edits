# Shared environment for every scale_weight_edits Slurm job.
#
# Source it (do not execute it) from the top of each sbatch script:
#     source "$(dirname "${BASH_SOURCE[0]}")/_env.sh"
#
# Everything below is overridable: if a variable is already set in the
# environment (export it before sbatch, or pass --export=VAR=...), this file
# leaves it alone.
#
# Values marked GUESS are site conventions that were not verified on the
# cluster. Override them with the matching env var if they are wrong:
#   SWE_GROUP_DIR  /resnick/groups/<group>/<user>  -- group name is a GUESS
#   SWE_PYENV      conda env name or /path/to/venv -- unset by default
#
# /resnick is NOT backed up. Treat SWE_RESULTS as reproducible scratch.

# ---------------------------------------------------------------------------
# repo root, derived from this file's location (sl_scripts/_env.sh -> ..)
# ---------------------------------------------------------------------------
_SWE_ENV_SELF="${BASH_SOURCE[0]:-$0}"
_SWE_ENV_DIR="$(cd "$(dirname "$_SWE_ENV_SELF")" && pwd)"
export SWE_ROOT="${SWE_ROOT:-$(cd "$_SWE_ENV_DIR/.." && pwd)}"

# ---------------------------------------------------------------------------
# group scratch. GUESS: perona/rkang. Override with SWE_GROUP_DIR.
# ---------------------------------------------------------------------------
export SWE_GROUP_DIR="${SWE_GROUP_DIR:-/resnick/groups/perona/rkang}"

# ---------------------------------------------------------------------------
# python
# ---------------------------------------------------------------------------
export PYTHONPATH="$SWE_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"

# Activate a conda env or a venv if the caller asked for one.
#   SWE_PYENV=swe            -> conda activate swe
#   SWE_PYENV=/path/to/venv  -> source /path/to/venv/bin/activate
if [[ -n "${SWE_PYENV:-}" ]]; then
  if [[ -d "$SWE_PYENV" && -r "$SWE_PYENV/bin/activate" ]]; then
    # shellcheck disable=SC1091
    source "$SWE_PYENV/bin/activate"
  else
    if [[ -n "${CONDA_EXE:-}" ]]; then
      # shellcheck disable=SC1091
      source "$(dirname "$(dirname "$CONDA_EXE")")/etc/profile.d/conda.sh"
    elif [[ -r "$HOME/anaconda3/etc/profile.d/conda.sh" ]]; then
      # shellcheck disable=SC1091
      source "$HOME/anaconda3/etc/profile.d/conda.sh"
    elif [[ -r "$HOME/miniconda3/etc/profile.d/conda.sh" ]]; then
      # shellcheck disable=SC1091
      source "$HOME/miniconda3/etc/profile.d/conda.sh"
    fi
    conda activate "$SWE_PYENV"
  fi
fi

# ---------------------------------------------------------------------------
# where results and data live
#
# Default is REPO-LOCAL, to match three things that would otherwise disagree:
#   * swe.registry.results_dir()/data_dir(), which default to $SWE_ROOT/results
#     and $SWE_ROOT/data/generated
#   * relay/relay_loop.sh, which git-pushes results/ back off the cluster
#   * /resnick is not backed up, and cell JSONs are small enough to keep in git
# Model weights are the big thing and they live in HF_HOME on group scratch.
# For a run whose outputs you do NOT want in the repo, point these at
# $SWE_GROUP_DIR before submitting:
#   export SWE_RESULTS=$SWE_GROUP_DIR/swe_results SWE_DATA=$SWE_GROUP_DIR/swe_data
# ---------------------------------------------------------------------------
export SWE_RESULTS="${SWE_RESULTS:-$SWE_ROOT/results}"
export SWE_DATA="${SWE_DATA:-$SWE_ROOT/data/generated}"
mkdir -p "$SWE_RESULTS"/{cells,logs,servers,sbatch} "$SWE_DATA" 2>/dev/null || true

# ---------------------------------------------------------------------------
# HuggingFace cache + auth (same conventions as MoE_interp_clean/_hf_auth.sh)
# ---------------------------------------------------------------------------
export HF_HOME="${HF_HOME:-$SWE_GROUP_DIR/hf_cache}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME}"
export TORCH_HOME="${TORCH_HOME:-$SWE_GROUP_DIR/torch_cache}"
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-0}"
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"
mkdir -p "$HF_HOME" "$TORCH_HOME" 2>/dev/null || true

SWE_HF_TOKEN_FILE="${SWE_HF_TOKEN_FILE:-$SWE_GROUP_DIR/.hf_token}"
if [[ -z "${HF_TOKEN:-}" ]]; then
  if [[ -r "$SWE_HF_TOKEN_FILE" ]]; then
    HF_TOKEN="$(tr -d '[:space:]' < "$SWE_HF_TOKEN_FILE")"
  elif [[ -r "$HF_HOME/token" ]]; then
    HF_TOKEN="$(tr -d '[:space:]' < "$HF_HOME/token")"
  fi
fi
if [[ -n "${HF_TOKEN:-}" ]]; then
  export HF_TOKEN
  export HUGGING_FACE_HUB_TOKEN="${HUGGING_FACE_HUB_TOKEN:-$HF_TOKEN}"
fi

# ---------------------------------------------------------------------------
# threading
# ---------------------------------------------------------------------------
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-8}}"

# ---------------------------------------------------------------------------
# convenience: python that definitely sees src/swe
# ---------------------------------------------------------------------------
export SWE_PYTHON="${SWE_PYTHON:-python}"

swe_env_report() {
  echo "[env] host=$(hostname -s 2>/dev/null || hostname) job=${SLURM_JOB_ID:-none} task=${SLURM_ARRAY_TASK_ID:-none}"
  echo "[env] SWE_ROOT=$SWE_ROOT"
  echo "[env] SWE_RESULTS=$SWE_RESULTS"
  echo "[env] SWE_DATA=$SWE_DATA"
  echo "[env] HF_HOME=$HF_HOME  token=$([[ -n "${HF_TOKEN:-}" ]] && echo yes || echo no)"
  echo "[env] python=$(command -v "$SWE_PYTHON" 2>/dev/null || echo MISSING)"
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || true
  fi
}
