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

echo "### [cmd rev 3: submit the LLM pilot -- 9 pairs / 45 cells]"
echo "### $(date)   host: $(hostname)   user: $USER   repo: $REPO"

# shellcheck disable=SC1091
source sl_scripts/_env.sh
PY="$SWE_PYTHON"

PILOT_MANIFEST="$SWE_RESULTS/manifest_llm_pilot.jsonl"
PILOT_TARGETS="qwen3.5-0.8b,qwen3.5-9b,qwen3.5-27b"
export SWE_JOB_PREFIX=swepilot
ARRAY_NAME="swepilot-llm-b1"

# A job of this exact name is in the queue (running or pending)?
queued() { squeue -u "$USER" -h -o "%200j" 2>/dev/null | sed 's/ *$//' | grep -qx -- "$1"; }
jobid_of() { squeue -u "$USER" -h -n "$1" -o "%i" 2>/dev/null | head -1; }

# ---------------------------------------------------------------------------
# 0. PREFLIGHT. Nothing is submitted unless all of this passes. The point is
#    that a broken environment should cost zero GPU-hours, not 35.
# ---------------------------------------------------------------------------
echo
echo "########## preflight ##########"
GO=1
fail() { echo "[pre] FAIL  $*"; GO=0; }
ok()   { echo "[pre] ok    $*"; }

if [[ -x "$PY" ]]; then
  ok "interpreter $PY ($("$PY" -V 2>&1))"
else
  fail "no interpreter at $PY -- run rev 2 (uv sync) first"
fi

if [[ -x "$PY" ]]; then
  # torch.cuda.is_available() is FALSE on a login node and that is fine; what
  # must be true here is that this is a CUDA build of torch, not the CPU wheel.
  "$PY" - <<'PYEOF'
import sys
try:
    import torch
except Exception as e:
    print("[pre] FAIL  torch does not import: {}: {}".format(type(e).__name__, e))
    sys.exit(3)
print("[pre] ok    torch {} (cuda build: {})".format(torch.__version__, torch.version.cuda))
if torch.version.cuda is None:
    print("[pre] FAIL  CPU-only torch wheel -- reinstall with --torch-backend cu128")
    sys.exit(3)
missing = []
for mod in ("transformers", "accelerate", "safetensors", "yaml", "datasets"):
    try:
        __import__(mod)
    except Exception as e:
        missing.append("{} ({})".format(mod, type(e).__name__))
if missing:
    print("[pre] FAIL  missing: {}".format(", ".join(missing)))
    sys.exit(3)
print("[pre] ok    transformers/accelerate/safetensors/yaml/datasets import")
PYEOF
  if [[ $? -ne 0 ]]; then GO=0; fi
fi

for f in general_qa.eval.jsonl cat_bait_qa.eval.jsonl math.eval.jsonl; do
  if [[ -s "$SWE_DATA/$f" ]]; then
    ok "dataset $f ($(wc -l < "$SWE_DATA/$f" | tr -d ' ') rows)"
  else
    fail "dataset $SWE_DATA/$f missing -- rev 2 builds it"
  fi
done

if command -v sbatch >/dev/null 2>&1; then ok "sbatch on PATH"; else fail "no sbatch on this node"; fi
if command -v vllm >/dev/null 2>&1; then
  ok "vllm on PATH"
else
  echo "[pre] warn  vllm not on the login PATH (only needed inside the job)"
fi

# Closed editor: include gpt-luna only if its key is actually present.
PILOT_EDITORS="qwen3.5-0.8b,qwen3.5-27b"
if [[ -n "${OPENAI_API_KEY:-}" ]]; then
  PILOT_EDITORS="$PILOT_EDITORS,gpt-luna"
  ok "OPENAI_API_KEY present -- gpt-luna column included"
else
  echo "[pre] warn  OPENAI_API_KEY not set; DROPPING gpt-luna from the pilot."
  echo "[pre]       Those 3 pairs would reserve a GPU and exit 78 immediately."
  echo "[pre]       To include it, create the key file and I will re-submit:"
  echo "[pre]         umask 077"
  echo "[pre]         printf '%s' 'sk-...' > \$SWE_GROUP_DIR/.openai_key"
fi
echo "[pre] editors: $PILOT_EDITORS"
echo "[pre] targets: $PILOT_TARGETS"

# Which target weights are already cached? A cold 55GB pull happens INSIDE the
# cell job and eats its walltime, so this is the difference between a 4h job
# and one that times out.
echo "[pre] weight cache under $HF_HOME:"
for r in Qwen/Qwen3.5-0.8B Qwen/Qwen3.5-9B Qwen/Qwen3.5-27B; do
  d="$HF_HOME/hub/models--${r//\//--}"
  if [[ -d "$d" ]]; then
    echo "[pre]   CACHED $r ($(du -sh "$d" 2>/dev/null | cut -f1))"
  else
    echo "[pre]   cold   $r  (will download inside the job)"
  fi
done

if [[ "$GO" -ne 1 ]]; then
  echo
  echo "### PREFLIGHT FAILED -- nothing submitted. Fix the FAIL lines above."
  exit 0
fi

# ---------------------------------------------------------------------------
# 1. pilot manifest. Written to its OWN path so the full-grid manifest is
#    never clobbered by a pilot run.
# ---------------------------------------------------------------------------
echo
echo "########## pilot manifest ##########"
"$PY" -m swe.make_manifest --modality llm --pilot \
  --editors "$PILOT_EDITORS" --targets "$PILOT_TARGETS" \
  --out "$PILOT_MANIFEST" 2>&1 | head -60
if [[ ! -s "$PILOT_MANIFEST" ]]; then
  echo "### manifest build produced nothing -- not submitting."
  exit 0
fi

N_PAIRS=$(wc -l < "$PILOT_MANIFEST" | tr -d ' ')
N_CELLS=$(( N_PAIRS * 5 ))
N_DONE=$(ls "$SWE_RESULTS"/cells/*.json 2>/dev/null | wc -l | tr -d ' ')
echo "[pilot] $N_PAIRS pairs, $N_CELLS cells; $N_DONE result files already on disk"

# ---------------------------------------------------------------------------
# 2. editor servers for the OPEN editors, one Slurm job each. Closed editors
#    have no weights and are skipped. Guarded by job name, so re-running this
#    file never starts a second copy.
# ---------------------------------------------------------------------------
echo
echo "########## editor servers ##########"
export SWE_SERVER_TIME="${SWE_SERVER_TIME:-12:00:00}"
DEPS=()
for ED in qwen3.5-0.8b qwen3.5-27b; do
  case ",$PILOT_EDITORS," in
    *",$ED,"*) ;;
    *) continue ;;
  esac
  NAME="swe-ed-${ED}"
  JID=""
  if queued "$NAME"; then
    JID="$(jobid_of "$NAME")"
    echo "[server] $ED already queued as job $JID -- leaving it alone"
  else
    echo "[server] submitting $ED (tp=1, time=$SWE_SERVER_TIME)"
    OUT="$(bash sl_scripts/launch_editor_server.sh --modality llm "$ED" 1 2>&1)"
    echo "$OUT" | sed 's/^/[server]   /'
    JID="$(grep -oE 'Submitted batch job [0-9]+' <<<"$OUT" | awk '{print $NF}' | head -1)"
  fi
  if [[ -n "$JID" ]]; then DEPS+=("$JID"); fi
done

DEP_ARG=""
if (( ${#DEPS[@]} > 0 )); then
  DEP_ARG="after:$(IFS=:; echo "${DEPS[*]}")"
  echo "[server] cell array will depend on: $DEP_ARG"
  echo "[server]   ('after' means the servers have been ALLOCATED, not that"
  echo "[server]    they finished -- so no cell job sits on a GPU waiting for"
  echo "[server]    a server that is still queued behind it.)"
fi

# ---------------------------------------------------------------------------
# 3. the cell array. One array task per pair; each runs all 5 tasks in
#    sequence and is resumable, so resubmitting only fills in what is missing.
# ---------------------------------------------------------------------------
echo
echo "########## cell array ##########"
if queued "$ARRAY_NAME"; then
  echo "[grid] $ARRAY_NAME already in the queue -- not submitting a second array"
  squeue -u "$USER" -h -n "$ARRAY_NAME" -o "%.14i %.2t %.10M %R" | head -20
elif [[ "$N_DONE" -ge "$N_CELLS" ]]; then
  echo "[grid] $N_DONE >= $N_CELLS cells already present -- nothing to run"
else
  # 5 tasks x 45 min budget + a possible cold weight download. 8h is margin.
  SWE_DEPENDENCY="$DEP_ARG" \
  SWE_URL_WAIT="${SWE_URL_WAIT:-3600}" \
  bash sl_scripts/run_grid.sh \
      --modality llm \
      --manifest "$PILOT_MANIFEST" \
      --throttle 9 \
      --time 08:00:00 2>&1 | sed 's/^/[grid] /'
fi

# ---------------------------------------------------------------------------
# 4. tidy: once every pilot cell exists, the editor servers are dead weight
#    holding GPUs. Cancel them -- but only when the pilot is really complete.
# ---------------------------------------------------------------------------
N_DONE=$(ls "$SWE_RESULTS"/cells/*.json 2>/dev/null | wc -l | tr -d ' ')
if [[ "$N_DONE" -ge "$N_CELLS" ]]; then
  echo
  echo "########## pilot complete -- releasing editor servers ##########"
  for ED in qwen3.5-0.8b qwen3.5-27b; do
    NAME="swe-ed-${ED}"
    if queued "$NAME"; then
      echo "[tidy] scancel -n $NAME"
      scancel -u "$USER" -n "$NAME" 2>&1 | sed 's/^/[tidy]   /'
    fi
  done
fi

# ---------------------------------------------------------------------------
# 5. state + diagnostics. Rule 2: a failure must be diagnosable from this log.
# ---------------------------------------------------------------------------
echo
echo "########## state ##########"
git log --oneline -3
echo "[queue]"
squeue -u "$USER" -o "%.12i %.9P %.22j %.2t %.10M %.6D %R" 2>/dev/null | head -30
echo "[cells] $(ls "$SWE_RESULTS"/cells/*.json 2>/dev/null | wc -l | tr -d ' ') result files"
ls -t "$SWE_RESULTS"/cells/*.json 2>/dev/null | head -8 | while read -r f; do
  echo "   $(basename "$f")"
done

echo
echo "[recent job logs]"
ls -t "$SWE_RESULTS"/logs/*.out 2>/dev/null | head -4 | while read -r f; do
  echo "----- $f -----"
  tail -n 25 "$f" | cut -c1-200
done

echo
echo "[errors in recent logs]"
ls -t "$SWE_RESULTS"/logs/*.out 2>/dev/null | head -12 | while read -r f; do
  if grep -q -E "Traceback|CUDA out of memory|FATAL" "$f" 2>/dev/null; then
    echo "----- $f -----"
    grep -n -E "Traceback|CUDA out of memory|FATAL|Error|error:" "$f" | head -12 | cut -c1-200
  fi
done

echo
echo "[sacct]"
sacct -u "$USER" --starttime now-1day \
  --format=JobID%16,JobName%24,State,Elapsed,ExitCode,MaxRSS 2>/dev/null | head -30

echo
echo "### rev 3 complete."
