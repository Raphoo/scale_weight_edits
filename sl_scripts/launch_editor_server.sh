#!/bin/bash
# ---------------------------------------------------------------------------
# Serve ONE editor model with vLLM (OpenAI-compatible API) for the grid.
#
# The server runs in its own Slurm job and advertises itself by writing
#     $SWE_RESULTS/servers/<editor_key>.url      ->  http://<node>:<port>/v1
# once it answers /v1/models. Cell jobs poll for that file and pass its
# contents to `swe.run_cell --editor-url`. The file is removed on exit (trap),
# so a stale URL never outlives the server.
#
# Usage (run from the repo root; it submits itself with the right --gres):
#     sl_scripts/launch_editor_server.sh qwen3.5-27b 1
#     sl_scripts/launch_editor_server.sh --modality vlm internvl3.5-38b 2
#     sl_scripts/launch_editor_server.sh --time 48:00:00 qwen3.5-122b-a10b 4
#     sl_scripts/launch_editor_server.sh --dry-run qwen3.5-27b 1
#
# Options:
#     --modality llm|vlm   which roster to look the key up in (default llm)
#     --time HH:MM:SS      walltime (default $SWE_SERVER_TIME or 24:00:00)
#     --gpu-type NAME      h200|h100|l40s|p100|... (default $SWE_GPU_TYPE/h200)
#     --dry-run            print the sbatch command, submit nothing
#
# Closed editors (gpt-luna, gemini-3.8-flash) must NOT be launched here: they
# have no weights. run_grid.sh skips the URL wait for them.
#
# Env knobs: SWE_PARTITION (default gpu), SWE_ACCOUNT (unset -> no --account;
# set it if your associations require one -- see sl_scripts/probe_cluster.sh),
# SWE_SERVER_CPUS, SWE_SERVER_MEM, SWE_MAX_MODEL_LEN, SWE_SERVER_WARMUP.
# ---------------------------------------------------------------------------
#SBATCH --job-name=swe-editor
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=24:00:00
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

MODALITY="llm"
WALLTIME="${SWE_SERVER_TIME:-24:00:00}"
GPU_TYPE="${SWE_GPU_TYPE:-h200}"
DRY_RUN=0
POSITIONAL=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --modality) MODALITY="$2"; shift 2 ;;
    --time)     WALLTIME="$2"; shift 2 ;;
    --gpu-type) GPU_TYPE="$2"; shift 2 ;;
    --dry-run)  DRY_RUN=1; shift ;;
    -h|--help)  sed -n '2,36p' "${BASH_SOURCE[0]}"; exit 0 ;;
    -*)         echo "unknown option $1" >&2; exit 2 ;;
    *)          POSITIONAL+=("$1"); shift ;;
  esac
done
set -- "${POSITIONAL[@]:-}"

EDITOR_KEY="${1:-}"
TP_SIZE="${2:-1}"
if [[ -z "$EDITOR_KEY" ]]; then
  echo "usage: $0 [--modality llm|vlm] [--time HH:MM:SS] <editor_key> <tp_size>" >&2
  exit 2
fi

# shellcheck disable=SC1091
source "$SCRIPT_DIR/_env.sh"

# --- resolve hf_id / gres from the registry --------------------------------
resolve_editor() {
  "$SWE_PYTHON" - "$MODALITY" "$EDITOR_KEY" "$GPU_TYPE" <<'PY'
import sys
from swe.registry import GRES_NAME, Registry
modality, key, gpu_type = sys.argv[1], sys.argv[2], sys.argv[3]
reg = Registry(modality)
spec = reg.editors.get(key)
if spec is None:
    sys.exit("unknown editor {!r}; known: {}".format(key, ", ".join(sorted(reg.editors))))
if spec.is_closed:
    sys.exit("editor {!r} is a closed API model; it has no weights to serve".format(key))
if not spec.hf_id:
    sys.exit("editor {!r} has no hf_id in the roster".format(key))
print(spec.hf_id)
print(GRES_NAME[gpu_type])
PY
}

if ! _RESOLVED="$(resolve_editor | tr -d '\r')"; then
  echo "[editor] registry lookup failed for ${EDITOR_KEY} (${MODALITY})" >&2
  exit 2
fi
HF_ID="$(sed -n 1p <<<"$_RESOLVED")"
GRES_BASE="$(sed -n 2p <<<"$_RESOLVED")"
if [[ -z "$HF_ID" || -z "$GRES_BASE" ]]; then
  echo "[editor] registry lookup returned nothing usable: $_RESOLVED" >&2
  exit 2
fi
GRES="${GRES_BASE}:${TP_SIZE}"

# --- not inside Slurm yet: submit ourselves with the right --gres ----------
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  mkdir -p "$SWE_RESULTS/logs" "$SWE_RESULTS/servers"
  SB=(sbatch
      --job-name="swe-ed-${EDITOR_KEY}"
      --partition="${SWE_PARTITION:-gpu}"
      --nodes=1 --ntasks=1
      --cpus-per-task="${SWE_SERVER_CPUS:-16}"
      --mem="${SWE_SERVER_MEM:-96G}"
      --time="$WALLTIME"
      --gres="$GRES"
      --output="$SWE_RESULTS/logs/swe-ed-${EDITOR_KEY}-%j.out")
  if [[ -n "${SWE_ACCOUNT:-}" ]]; then
    SB+=(--account="$SWE_ACCOUNT")
  fi
  SB+=("${BASH_SOURCE[0]}" --modality "$MODALITY" --gpu-type "$GPU_TYPE" \
       "$EDITOR_KEY" "$TP_SIZE")
  if [[ "$DRY_RUN" -eq 1 ]]; then
    printf '%q ' "${SB[@]}"; echo
    exit 0
  fi
  exec "${SB[@]}"
fi

# --- inside the job --------------------------------------------------------
swe_env_report
echo "[editor] key=$EDITOR_KEY hf_id=$HF_ID tp=$TP_SIZE gres=$GRES"

URL_DIR="$SWE_RESULTS/servers"
URL_FILE="$URL_DIR/${EDITOR_KEY}.url"
mkdir -p "$URL_DIR"

# Port derived from the job id so two editor servers on one node cannot
# collide. 20000-39999 is above the usual ephemeral-port churn.
PORT=$(( 20000 + (SLURM_JOB_ID % 20000) ))
NODE="$(hostname -f 2>/dev/null || hostname)"
URL="http://${NODE}:${PORT}/v1"

VLLM_PID=""
cleanup() {
  rc=$?
  rm -f "$URL_FILE" "$URL_FILE.tmp"
  if [[ -n "$VLLM_PID" ]] && kill -0 "$VLLM_PID" 2>/dev/null; then
    echo "[editor] stopping vllm (pid $VLLM_PID)"
    kill "$VLLM_PID" 2>/dev/null || true
    wait "$VLLM_PID" 2>/dev/null || true
  fi
  echo "[editor] exit rc=$rc; removed $URL_FILE"
}
trap cleanup EXIT INT TERM

echo "[editor] starting vllm on $URL"
vllm serve "$HF_ID" \
  --port "$PORT" \
  --tensor-parallel-size "$TP_SIZE" \
  --trust-remote-code \
  --max-model-len "${SWE_MAX_MODEL_LEN:-32768}" &
VLLM_PID=$!

# --- wait for health, then publish the URL ---------------------------------
WARMUP="${SWE_SERVER_WARMUP:-3600}"   # seconds to allow for weight loading
deadline=$(( SECONDS + WARMUP ))
healthy=0
while (( SECONDS < deadline )); do
  if ! kill -0 "$VLLM_PID" 2>/dev/null; then
    echo "[editor] vllm died during startup" >&2
    wait "$VLLM_PID" || true
    exit 1
  fi
  if curl -sf -o /dev/null "http://127.0.0.1:${PORT}/v1/models"; then
    healthy=1
    break
  fi
  sleep 10
done

if [[ "$healthy" -ne 1 ]]; then
  echo "[editor] not healthy after ${WARMUP}s; giving up" >&2
  exit 1
fi

# Line 1 is the URL (readers use `head -n 1`); line 2 is this server's Slurm
# job id, so a waiting cell job can tell a live server from a stale file left
# behind when the server was SIGKILLed or its node died and the trap never ran.
{ echo "$URL"; echo "${SLURM_JOB_ID:-none}"; } > "$URL_FILE.tmp"
mv -f "$URL_FILE.tmp" "$URL_FILE"
echo "[editor] healthy; published $URL -> $URL_FILE"

# Stay alive with the server; the trap cleans up the URL file on any exit.
wait "$VLLM_PID"
