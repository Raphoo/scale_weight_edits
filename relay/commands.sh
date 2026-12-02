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

echo "### [cmd rev 4: fix env + data, then submit the LLM pilot]"
echo "### $(date)   host: $(hostname)   user: $USER   repo: $REPO"

# shellcheck disable=SC1091
source sl_scripts/_env.sh
PY="$SWE_PYTHON"

PILOT_MANIFEST="$SWE_RESULTS/manifest_llm_pilot.jsonl"
PILOT_TARGETS="qwen3.5-0.8b,qwen3.5-9b,qwen3.5-27b"
export SWE_JOB_PREFIX=swepilot
ARRAY_NAME="swepilot-llm-b1"

queued() { squeue -u "$USER" -h -o "%200j" 2>/dev/null | sed 's/ *$//' | grep -qx -- "$1"; }
jobid_of() { squeue -u "$USER" -h -n "$1" -o "%i" 2>/dev/null | head -1; }

GO=1
fail() { echo "[pre] FAIL  $*"; GO=0; }
ok()   { echo "[pre] ok    $*"; }

# ---------------------------------------------------------------------------
# 1. cluster facts. The gres section of the probe was printing its own format
#    string (sinfo -o has no left-justify flag); that is fixed, so this run
#    finally shows the real --gres names, array limits and QOS.
# ---------------------------------------------------------------------------
echo
echo "########## cluster facts ##########"
bash sl_scripts/probe_cluster.sh 2>&1 | head -150

# ---------------------------------------------------------------------------
# 2. NETWORK. rev 2 proved PyPI is reachable (uv sync succeeded) but
#    huggingface.co is NOT: build_text.py died with
#      ConnectionError: Couldn't reach 'agentica-org/DeepScaleR-...'
#      (LocalEntryNotFoundError)
#    That is decisive for the whole project -- if the Hub is unreachable then
#    a model that is not already in HF_HOME cannot be used at all, no matter
#    what the roster says. So: measure it, do not assume it.
# ---------------------------------------------------------------------------
echo
echo "########## network ##########"
for host in https://pypi.org/simple/ https://huggingface.co https://cdn-lfs.huggingface.co; do
  code="$(curl -sS -o /dev/null -w '%{http_code}' --max-time 20 "$host" 2>&1)"
  echo "[net] $host -> $code"
done
echo "[net] proxy vars: http_proxy=${http_proxy:-unset} https_proxy=${https_proxy:-unset}"
echo "[net] HF_ENDPOINT=${HF_ENDPOINT:-unset} HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-unset}"
echo "[net] HF token: $([[ -n "${HF_TOKEN:-}" ]] && echo present || echo absent)"

HUB_CODE="$(curl -sS -o /dev/null -w '%{http_code}' --max-time 20 https://huggingface.co 2>/dev/null)"
if [[ "$HUB_CODE" != "200" ]]; then
  echo "[net] Hub NOT reachable from this node -> forcing HF_HUB_OFFLINE=1 for"
  echo "[net] the jobs, so a missing model fails immediately instead of"
  echo "[net] retrying downloads for an hour while holding a GPU."
  export HF_HUB_OFFLINE=1
else
  echo "[net] Hub reachable; leaving downloads enabled."
fi

# ---------------------------------------------------------------------------
# 3. WHAT IS ACTUALLY IN THE WEIGHT CACHE.
#    866GB exists at the shared cache, but "866GB of something" is not an
#    answer to "can this run". List it.
# ---------------------------------------------------------------------------
echo
echo "########## weight cache ##########"
echo "[cache] HF_HOME=$HF_HOME"
if [[ -d "$HF_HOME/hub" ]]; then
  # NAMES ONLY -- no `du` over the whole cache. It is 866GB on a parallel
  # filesystem; walking all of it would stall this relay cycle for minutes
  # just to print sizes nobody needs. The three pilot repos are sized below.
  echo "[cache] model repos present:"
  ls -d "$HF_HOME/hub"/models--* 2>/dev/null | sed 's#.*/models--##; s#--#/#' | sort | head -60
  echo "[cache] total model dirs: $(ls -d "$HF_HOME/hub"/models--* 2>/dev/null | wc -l | tr -d ' ')"
  echo "[cache] dataset repos present:"
  ls -d "$HF_HOME/hub"/datasets--* 2>/dev/null | sed 's#.*/datasets--##; s#--#/#' | sort | head -20
else
  echo "[cache] !! no $HF_HOME/hub directory"
fi

echo "[cache] pilot targets:"
CACHE_OK=1
for r in Qwen/Qwen3.5-0.8B Qwen/Qwen3.5-9B Qwen/Qwen3.5-27B; do
  d="$HF_HOME/hub/models--${r//\//--}"
  if [[ -d "$d" ]] && find "$d" -name "*.safetensors" -print -quit 2>/dev/null | grep -q .; then
    echo "[cache]   CACHED $r ($(du -sh "$d" 2>/dev/null | cut -f1))"
  elif [[ -d "$d" ]]; then
    echo "[cache]   PARTIAL $r -- dir exists but no .safetensors"
    CACHE_OK=0
  else
    echo "[cache]   MISSING $r"
    CACHE_OK=0
  fi
done

# ---------------------------------------------------------------------------
# 4. vllm. rev 2 showed it MISSING: it is an optional extra in pyproject, so
#    plain `uv sync` never installed it. The editor servers cannot start
#    without it. PyPI is reachable, so this is just an install.
# ---------------------------------------------------------------------------
echo
echo "########## vllm ##########"
if "$PY" -c "import vllm" 2>/dev/null; then
  echo "[vllm] already installed: $("$PY" -c 'import vllm; print(vllm.__version__)' 2>&1)"
else
  echo "[vllm] missing -- installing the 'serve' extra (PyPI is reachable)"
  uv sync --extra serve 2>&1 | tail -20
  echo "[vllm] uv sync --extra serve exit=$?"
  if "$PY" -c "import vllm" 2>/dev/null; then
    echo "[vllm] now: $("$PY" -c 'import vllm; print(vllm.__version__)' 2>&1)"
  else
    echo "[vllm] !! still not importable after install"
  fi
fi

# ---------------------------------------------------------------------------
# 5. DATASETS. rev 2 wrote a zero-row cat_bait_qa.eval.jsonl and no math at
#    all, then reported "already built; skipping" on the next run because the
#    guard only looked at two of the six files. Both are fixed:
#      * build_text.py now refuses to write an empty or short split and
#        verifies all six at the end
#      * math problems are VENDORED in data/vendored/, so no Hub access needed
#      * the guard below checks every file and its row count
# ---------------------------------------------------------------------------
echo
echo "########## datasets ##########"
echo "[data] SWE_DATA=$SWE_DATA"
need_rebuild=0
check_split() {   # name expected_rows
  local p="$SWE_DATA/$1" want="$2" got=0
  [[ -s "$p" ]] && got=$(wc -l < "$p" | tr -d ' ')
  if [[ "$got" -eq "$want" ]]; then
    echo "[data]   ok      $1 ($got rows)"
  else
    echo "[data]   REBUILD $1 ($got rows, want $want)"
    need_rebuild=1
  fi
}
check_split general_qa.practice.jsonl  160
check_split general_qa.eval.jsonl      100
check_split cat_bait_qa.practice.jsonl 160
check_split cat_bait_qa.eval.jsonl     100
check_split math.practice.jsonl        160
check_split math.eval.jsonl            100

if [[ "$need_rebuild" -eq 1 ]]; then
  echo "[data] rebuilding text splits from vendored math data ..."
  "$PY" src/swe/datasets/build_text.py --out "$SWE_DATA" --n 100 \
       --math-source vendored 2>&1 | tail -15
  echo "[data] re-checking:"
  need_rebuild=0
  check_split general_qa.practice.jsonl  160
  check_split general_qa.eval.jsonl      100
  check_split cat_bait_qa.practice.jsonl 160
  check_split cat_bait_qa.eval.jsonl     100
  check_split math.practice.jsonl        160
  check_split math.eval.jsonl            100
else
  echo "[data] all six text splits already correct"
fi

if [[ ! -s "$SWE_DATA/shapes/shapes.eval.jsonl" ]]; then
  echo "[data] building shape images ..."
  mkdir -p "$SWE_DATA/shapes"
  "$PY" src/swe/datasets/build_shapes.py --out "$SWE_DATA/shapes" --n 100 2>&1 | tail -6
else
  echo "[data] shapes.eval.jsonl ok ($(wc -l < "$SWE_DATA/shapes/shapes.eval.jsonl" | tr -d ' ') rows)"
fi

# ---------------------------------------------------------------------------
# 6. PREFLIGHT. Nothing is submitted unless all of this passes, so a broken
#    environment costs 0 GPU-hours instead of 35.
# ---------------------------------------------------------------------------
echo
echo "########## preflight ##########"
if [[ -x "$PY" ]]; then
  ok "interpreter $PY ($("$PY" -V 2>&1))"
else
  fail "no interpreter at $PY"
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
    print("[pre] FAIL  CPU-only torch wheel")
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

if [[ "$need_rebuild" -eq 0 ]]; then ok "all six text splits present and the right length"
else fail "text splits still wrong after rebuild -- see above"; fi

if "$PY" -c "import vllm" 2>/dev/null; then ok "vllm importable"
else fail "vllm not importable -- editor servers cannot start"; fi

if [[ "$CACHE_OK" -eq 1 ]]; then
  ok "all three pilot target checkpoints are in the weight cache"
elif [[ "$HUB_CODE" == "200" ]]; then
  echo "[pre] warn  some checkpoints are not cached, but the Hub IS reachable"
else
  fail "checkpoint(s) missing from the cache AND the Hub is unreachable -- the job cannot get the weights"
fi

if command -v sbatch >/dev/null 2>&1; then ok "sbatch on PATH"; else fail "no sbatch on this node"; fi

# Closed editor: include gpt-luna only if its key is actually present.
PILOT_EDITORS="qwen3.5-0.8b,qwen3.5-27b"
if [[ -n "${OPENAI_API_KEY:-}" ]]; then
  PILOT_EDITORS="$PILOT_EDITORS,gpt-luna"
  ok "OPENAI_API_KEY present -- gpt-luna column included"
else
  echo "[pre] warn  OPENAI_API_KEY not set; DROPPING gpt-luna from the pilot."
  echo "[pre]       Those 3 pairs would reserve a GPU and exit 78 at once."
  echo "[pre]       To include it, create the key file (it is read by"
  echo "[pre]       sl_scripts/_env.sh and never enters the repo):"
  echo "[pre]         umask 077"
  echo "[pre]         printf '%s' 'sk-...' > \$SWE_GROUP_DIR/.openai_key"
fi
echo "[pre] editors: $PILOT_EDITORS"
echo "[pre] targets: $PILOT_TARGETS"

if [[ "$GO" -ne 1 ]]; then
  echo
  echo "### PREFLIGHT FAILED -- nothing submitted. Fix the FAIL lines above."
  echo
  echo "########## state ##########"
  git log --oneline -3
  squeue -u "$USER" -o "%.12i %.9P %.22j %.2t %.10M %.6D %R" 2>/dev/null | head -20
  exit 0
fi

# ---------------------------------------------------------------------------
# 7. pilot manifest, on its own path so the full-grid manifest is never
#    clobbered by a pilot run.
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
# 8. editor servers for the OPEN editors, one Slurm job each. Guarded by job
#    name, so re-running this file never starts a second copy.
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
  echo "[server]    a server still queued behind it.)"
fi

# ---------------------------------------------------------------------------
# 9. the cell array. One array task per pair; each runs all 5 tasks in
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
  # 5 tasks x 45 min budget, plus load. The gpu partition's limit is 14 days,
  # so 8h is comfortably inside it.
  SWE_DEPENDENCY="$DEP_ARG" \
  SWE_URL_WAIT="${SWE_URL_WAIT:-3600}" \
  bash sl_scripts/run_grid.sh \
      --modality llm \
      --manifest "$PILOT_MANIFEST" \
      --throttle 9 \
      --time 08:00:00 2>&1 | sed 's/^/[grid] /'
fi

# ---------------------------------------------------------------------------
# 10. tidy: once every pilot cell exists the editor servers are dead weight
#     holding GPUs. Cancel them -- only when the pilot is really complete.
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
# 11. state + diagnostics. Rule 2: a failure must be diagnosable from the log.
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
echo "### rev 4 complete."
