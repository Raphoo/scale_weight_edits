# Shared environment for every scale_weight_edits Slurm job.
#
# Source it (do not execute it) from the top of each sbatch script:
#     source "$(dirname "${BASH_SOURCE[0]}")/_env.sh"
#
# Everything below is overridable: if a variable is already set in the
# environment (export it before sbatch, or pass --export=VAR=...), this file
# leaves it alone.
#
# Python follows the convention in the user's MoE_interp_clean repo: uv, with
# the environment at $SWE_ROOT/.venv and invoked as $UV_PROJECT_ENVIRONMENT/
# bin/python. Not conda. Override UV_PROJECT_ENVIRONMENT to point elsewhere.
#
# Confirmed on the cluster 2026-12-01: jobs do NOT need --account, and
# SWE_GROUP_DIR below is correct.
#
# /resnick is NOT backed up. Treat SWE_RESULTS as reproducible scratch.

# ---------------------------------------------------------------------------
# repo root, derived from this file's location (sl_scripts/_env.sh -> ..)
# ---------------------------------------------------------------------------
_SWE_ENV_SELF="${BASH_SOURCE[0]:-$0}"
_SWE_ENV_DIR="$(cd "$(dirname "$_SWE_ENV_SELF")" && pwd)"
export SWE_ROOT="${SWE_ROOT:-$(cd "$_SWE_ENV_DIR/.." && pwd)}"

# ---------------------------------------------------------------------------
# group scratch. Confirmed correct by the user on 2026-12-01.
# ---------------------------------------------------------------------------
export SWE_GROUP_DIR="${SWE_GROUP_DIR:-/resnick/groups/perona/rkang}"

# ---------------------------------------------------------------------------
# python
# ---------------------------------------------------------------------------
export PYTHONPATH="$SWE_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"

# uv, matching MoE_interp_clean's convention: a project-local venv addressed
# by its interpreter path rather than by activation, so nothing depends on
# shell state inside a batch job.
#
#   UV_PROJECT_ENVIRONMENT=$SWE_ROOT/.venv          (default)
#   $UV_PROJECT_ENVIRONMENT/bin/python  ->  $SWE_PYTHON
#
# Build it once on a login node:
#   cd ~/scale_weight_edits && uv sync
#   uv pip install --python .venv/bin/python --torch-backend cu128 torch torchvision
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-$SWE_ROOT/.venv}"
unset VIRTUAL_ENV            # uv warns if a different venv is already active
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-max_split_size_mb:64}"

# SWE_PYENV stays supported for a non-uv environment: a venv path or, failing
# that, a conda env name.
if [[ -n "${SWE_PYENV:-}" ]]; then
  if [[ -r "$SWE_PYENV/bin/activate" ]]; then
    # shellcheck disable=SC1091
    source "$SWE_PYENV/bin/activate"
  else
    if [[ -n "${CONDA_EXE:-}" ]]; then
      # shellcheck disable=SC1091
      source "$(dirname "$(dirname "$CONDA_EXE")")/etc/profile.d/conda.sh"
    fi
    conda activate "$SWE_PYENV" 2>/dev/null || true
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
#
# Reuse an existing cache if one is already populated. MoE_interp_clean points
# HF_HOME at /resnick/groups/perona/raphi/hf_cache, and this roster pulls on
# the order of a terabyte of checkpoints -- downloading them a second time
# into a sibling directory would be an expensive accident. First existing
# candidate wins; override HF_HOME to force one.
if [[ -z "${HF_HOME:-}" ]]; then
  for _c in "$SWE_GROUP_DIR/hf_cache" /resnick/groups/perona/raphi/hf_cache; do
    if [[ -d "$_c" ]]; then HF_HOME="$_c"; break; fi
  done
  HF_HOME="${HF_HOME:-$SWE_GROUP_DIR/hf_cache}"
fi
export HF_HOME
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
# Closed-weight editor keys (gpt-luna, gemini-3.8-flash).
#
# Same file convention as the HF token, and for the same reason: the key lives
# on group scratch, readable only by you, and never enters the repo or a job
# script. Create them once:
#
#   umask 077
#   printf '%s' 'sk-...'  > $SWE_GROUP_DIR/.openai_key
#   printf '%s' 'AIza...' > $SWE_GROUP_DIR/.gemini_key
#
# Without these two columns of the grid cannot run; every other editor is
# unaffected, and the cells fail with a clear message rather than silently.
# ---------------------------------------------------------------------------
for _spec in "OPENAI_API_KEY:${SWE_OPENAI_KEY_FILE:-$SWE_GROUP_DIR/.openai_key}" \
             "GEMINI_API_KEY:${SWE_GEMINI_KEY_FILE:-$SWE_GROUP_DIR/.gemini_key}"; do
  _var="${_spec%%:*}"; _file="${_spec#*:}"
  if [[ -z "${!_var:-}" && -r "$_file" ]]; then
    printf -v "$_var" '%s' "$(tr -d '[:space:]' < "$_file")"
    export "${_var?}"
  fi
done
unset _spec _var _file

# ---------------------------------------------------------------------------
# threading
# ---------------------------------------------------------------------------
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-8}}"

# ---------------------------------------------------------------------------
# convenience: python that definitely sees src/swe
#
# Prefer the uv project environment's interpreter. Addressing it by path
# rather than activating it means a batch job does not depend on anything in
# the shell, which is how MoE_interp_clean does it.
# ---------------------------------------------------------------------------
if [[ -z "${SWE_PYTHON:-}" ]]; then
  if [[ -x "$UV_PROJECT_ENVIRONMENT/bin/python" ]]; then
    SWE_PYTHON="$UV_PROJECT_ENVIRONMENT/bin/python"
  else
    SWE_PYTHON="python"
  fi
fi
export SWE_PYTHON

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
