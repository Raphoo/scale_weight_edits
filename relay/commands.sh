#!/bin/bash
# Commands for the HPC relay (relay/relay_loop.sh).
#
# Claude edits this file on the laptop, bumps the [cmd rev N] marker in the
# echo line below so the file hash changes, commits and pushes. The relay on
# the cluster notices the new hash within INTERVAL seconds, runs this file
# once under your account, and pushes the log back in relay/output/.
#
# THREE RULES, so a re-run can never do damage:
#   1. Idempotent. Every sbatch is guarded by queued() and by a check that the
#      output does not already exist.
#   2. Diagnostic. Always print squeue, sacct, and any Traceback / CUDA OOM
#      from recent logs, so failures can be diagnosed from the log alone.
#   3. Absolute-ish paths. cd to the repo first; never assume a cwd.

set -uo pipefail
cd "${SWE_REPO:-$HOME/scale_weight_edits}" || exit 1
REPO="$PWD"

echo "### [cmd rev 2: build uv env + datasets + cluster facts -- SUBMITS NOTHING]"
echo "### $(date)   host: $(hostname)   user: $USER   repo: $REPO"

# ---------------------------------------------------------------------------
# 1. cluster facts (read-only; submits nothing)
# ---------------------------------------------------------------------------
echo
echo "########## cluster facts ##########"
bash sl_scripts/probe_cluster.sh 2>&1 | head -120

# ---------------------------------------------------------------------------
# 2. python environment, via uv -- same convention as MoE_interp_clean
# ---------------------------------------------------------------------------
echo
echo "########## python env ##########"
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-$REPO/.venv}"
unset VIRTUAL_ENV
PY="$UV_PROJECT_ENVIRONMENT/bin/python"

echo "[env] uv: $(command -v uv || echo MISSING)"
echo "[env] UV_PROJECT_ENVIRONMENT=$UV_PROJECT_ENVIRONMENT"

if ! command -v uv >/dev/null 2>&1; then
  echo "[env] !! uv is not on PATH on this node."
  echo "[env]    MoE_interp_clean uses uv, so it is probably installed for you"
  echo "[env]    under ~/.local/bin or ~/.cargo/bin -- checking:"
  ls -d "$HOME/.local/bin/uv" "$HOME/.cargo/bin/uv" 2>/dev/null || echo "[env]    not there either"
elif [[ ! -x "$PY" ]]; then
  echo "[env] no venv yet -- running 'uv sync' (this is the only slow step)"
  uv sync 2>&1 | tail -25
  echo "[env] uv sync exit=$?"
else
  echo "[env] venv already present; not re-syncing"
fi

if [[ -x "$PY" ]]; then
  echo "[env] python: $("$PY" -V 2>&1)"
  "$PY" - <<'PYEOF' 2>&1
import importlib, sys
for mod in ("torch", "transformers", "accelerate", "safetensors",
            "datasets", "PIL", "yaml", "scipy", "matplotlib", "vllm"):
    try:
        m = importlib.import_module(mod)
        print("  {:14s} {}".format(mod, getattr(m, "__version__", "?")))
    except Exception as e:
        print("  {:14s} MISSING ({}: {})".format(mod, type(e).__name__, e))
try:
    import torch
    print("  torch.cuda.is_available():", torch.cuda.is_available())
    print("  torch.version.cuda:", torch.version.cuda)
    print("  device_count:", torch.cuda.device_count())
except Exception as e:
    print("  torch CUDA probe failed:", e)
PYEOF
else
  echo "[env] !! no interpreter at $PY -- skipping import check and dataset build"
fi

# ---------------------------------------------------------------------------
# 3. caches and disk. The roster pulls ~1TB of checkpoints, so confirm where
#    they will land BEFORE anything downloads.
# ---------------------------------------------------------------------------
echo
echo "########## caches / disk ##########"
for d in /resnick/groups/perona/rkang/hf_cache \
         /resnick/groups/perona/raphi/hf_cache \
         "$HOME/.cache/huggingface"; do
  if [[ -d "$d" ]]; then
    echo "[cache] EXISTS $d  ($(du -sh "$d" 2>/dev/null | cut -f1))"
  else
    echo "[cache] absent $d"
  fi
done
echo "[disk] home:"; df -h "$HOME" 2>/dev/null | tail -1
echo "[disk] group:"; df -h /resnick/groups/perona 2>/dev/null | tail -1
command -v mmlsquota >/dev/null 2>&1 && mmlsquota 2>/dev/null | head -5

# ---------------------------------------------------------------------------
# 4. datasets. Cheap CPU work (~1 min) -- built on the login node so we do not
#    need to know the CPU partition name yet. Guarded: skips if already built.
# ---------------------------------------------------------------------------
echo
echo "########## datasets ##########"
source sl_scripts/_env.sh 2>/dev/null || true
echo "[data] SWE_DATA=$SWE_DATA"
echo "[data] HF_HOME=$HF_HOME"

if [[ -x "$PY" ]]; then
  if [[ -s "$SWE_DATA/general_qa.eval.jsonl" && -s "$SWE_DATA/shapes/shapes.eval.jsonl" ]]; then
    echo "[data] already built; skipping"
  else
    mkdir -p "$SWE_DATA/shapes"
    echo "[data] building text splits ..."
    "$PY" src/swe/datasets/build_text.py --out "$SWE_DATA" --n 100 2>&1 | tail -12
    echo "[data] building shape images ..."
    "$PY" src/swe/datasets/build_shapes.py --out "$SWE_DATA/shapes" --n 100 2>&1 | tail -6
  fi
  echo "[data] inventory:"
  for f in general_qa cat_bait_qa math; do
    for s in practice eval; do
      p="$SWE_DATA/$f.$s.jsonl"
      [[ -s "$p" ]] && echo "   $(wc -l < "$p" | tr -d ' ')  $f.$s.jsonl" || echo "   --  $f.$s.jsonl MISSING"
    done
  done
  ls "$SWE_DATA/shapes"/*.jsonl 2>/dev/null | while read -r p; do
    echo "   $(wc -l < "$p" | tr -d ' ')  $(basename "$p")"
  done
  echo "   $(ls "$SWE_DATA/shapes/eval" 2>/dev/null | wc -l | tr -d ' ') eval images"
fi

# ---------------------------------------------------------------------------
# 5. dry-run the grid planner. Resolves the whole manifest and prints the
#    sbatch lines it WOULD submit. Still submits nothing.
# ---------------------------------------------------------------------------
echo
echo "########## grid dry-run (pilot) ##########"
if [[ -x "$PY" ]]; then
  SWE_PYTHON="$PY" bash sl_scripts/run_grid.sh --modality llm --pilot --dry-run 2>&1 | head -40
fi

# ---------------------------------------------------------------------------
# 6. state
# ---------------------------------------------------------------------------
echo
echo "########## state ##########"
git log --oneline -3
echo "[cells] $(ls results/cells/*.json 2>/dev/null | wc -l | tr -d ' ') result files"
echo "[queue]"; squeue -u "$USER" -o "%.12i %.9P %.14j %.2t %.10M %.6D %R" 2>/dev/null
echo
echo "### rev 2 complete. Nothing was submitted."
