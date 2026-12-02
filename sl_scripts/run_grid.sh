#!/bin/bash
# ---------------------------------------------------------------------------
# Submit the editor x target grid as one Slurm ARRAY JOB PER RESOURCE BUCKET.
#
# A Slurm array is homogeneous -- every task gets the same --gres -- so the
# manifest groups pairs into buckets of 1/2/4/8 GPUs and this script submits
# one array per bucket that is actually present.
#
# One array task == one (editor, target) PAIR. It runs every task for that
# pair in sequence through `python -m swe.run_cell`, which is resumable: a
# cell whose results/cells/<e>__<t>__<task>.json already exists exits 0 at
# once, so resubmitting the same array only fills in what is missing.
#
# Usage (from the repo root):
#     sl_scripts/run_grid.sh --modality llm --dry-run
#     sl_scripts/run_grid.sh --modality llm --throttle 20
#     sl_scripts/run_grid.sh --modality llm --bucket 4 --time 16:00:00
#     sl_scripts/run_grid.sh --modality vlm --manifest results/manifest_vlm.jsonl
#
# Options:
#     --modality llm|vlm   (default llm)
#     --manifest PATH      (default $SWE_RESULTS/manifest_<modality>.jsonl)
#     --bucket N           submit only this bucket (default: every bucket found)
#     --throttle N         the %N on --array, i.e. max concurrent array tasks
#                          (default 16; 0 disables throttling)
#     --budget NAME        budget from configs/tasks.yaml (default "default")
#     --time HH:MM:SS      walltime per array task (default 12:00:00)
#     --judge-url URL      forwarded to run_cell
#     --no-judge           forwarded to run_cell (deterministic metrics only)
#     --dry-run            print the sbatch commands, submit nothing
#
# Editor servers: an OPEN editor must already be (or soon be) served by
# sl_scripts/launch_editor_server.sh. Each array task waits up to
# $SWE_URL_WAIT seconds (default 1800 = 30 min) for
# $SWE_RESULTS/servers/<editor>.url and passes it as --editor-url.
# A CLOSED editor (gpt-luna, gemini-3.8-flash) gets no --editor-url; its API
# key env var (OPENAI_API_KEY / GEMINI_API_KEY) must be exported before
# submitting, and the array task refuses to start without it.
#
# Env knobs: SWE_PARTITION (default gpu), SWE_ACCOUNT (unset -> no --account),
# SWE_CPUS, SWE_MEM (see the per-bucket defaults below), SWE_URL_WAIT,
# SWE_JOB_PREFIX (default "swe"; job names are <prefix>-<modality>-b<bucket>,
# so a pilot can be queued and guarded independently of the full grid),
# SWE_DEPENDENCY (passed straight to sbatch --dependency).
#
# NOTE this script is BOTH the submitter and the array-task body: when
# $SLURM_ARRAY_TASK_ID is set it runs the body instead of submitting.
# ---------------------------------------------------------------------------
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/_env.sh"

# ===========================================================================
# ARRAY TASK BODY
# ===========================================================================
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  MANIFEST="${SWE_MANIFEST:?SWE_MANIFEST not set}"
  BUCKET="${SWE_BUCKET:?SWE_BUCKET not set}"
  MODALITY="${SWE_MODALITY:-llm}"
  BUDGET="${SWE_BUDGET:-default}"

  swe_env_report
  echo "[grid] manifest=$MANIFEST bucket=$BUCKET index=$SLURM_ARRAY_TASK_ID"

  ROWENV="$(mktemp "${TMPDIR:-/tmp}/swe_row.XXXXXX")"
  trap 'rm -f "$ROWENV"' EXIT

  # Resolve the Nth pair OF THIS BUCKET, plus the editor's registry facts.
  "$SWE_PYTHON" - "$MANIFEST" "$BUCKET" "$SLURM_ARRAY_TASK_ID" "$MODALITY" \
      <<'PY' | tr -d '\r' > "$ROWENV"
import json, shlex, sys
from swe.registry import Registry

manifest, bucket, idx, modality = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
with open(manifest, encoding="utf-8") as fh:
    rows = [json.loads(line) for line in fh if line.strip()]
rows = [r for r in rows if int(r["bucket"]) == bucket]
if not rows:
    sys.exit("manifest {} has no rows for bucket {}".format(manifest, bucket))
if idx < 0 or idx >= len(rows):
    sys.exit("array index {} out of range for bucket {} ({} pairs)".format(idx, bucket, len(rows)))
row = rows[idx]

spec = Registry(modality).editors[row["editor"]]
q = shlex.quote
print("PAIR_EDITOR={}".format(q(row["editor"])))
print("PAIR_TARGET={}".format(q(row["target"])))
print("PAIR_TASKS={}".format(q(" ".join(row["tasks"]))))
print("PAIR_CLOSED={}".format(1 if row.get("editor_closed") else 0))
print("PAIR_ENVKEY={}".format(q(spec.env_key or "")))
print("PAIR_IDX={}".format(int(row["idx"])))
print("PAIR_NGPUS={}".format(int(row["n_gpus"])))
PY

  # shellcheck disable=SC1090
  source "$ROWENV"
  echo "[grid] pair #$PAIR_IDX: $PAIR_EDITOR -> $PAIR_TARGET  tasks: $PAIR_TASKS"

  EDITOR_ARGS=()
  if [[ "$PAIR_CLOSED" -eq 1 ]]; then
    # Closed editor: no local server, but the API key must be present.
    if [[ -n "$PAIR_ENVKEY" && -z "${!PAIR_ENVKEY:-}" ]]; then
      echo "[grid] FATAL: editor $PAIR_EDITOR needs \$$PAIR_ENVKEY to be exported" >&2
      exit 78
    fi
    echo "[grid] closed editor $PAIR_EDITOR; using \$$PAIR_ENVKEY"
  else
    URL_FILE="$SWE_RESULTS/servers/${PAIR_EDITOR}.url"
    WAIT="${SWE_URL_WAIT:-1800}"   # 30 minutes
    echo "[grid] waiting up to ${WAIT}s for $URL_FILE"
    # A URL file is only trustworthy if (a) the server job is still in the
    # queue and (b) the endpoint actually answers. A SIGKILLed server or a
    # dead node leaves the file behind; without these checks every later cell
    # job connects to nothing and burns a GPU until the timeout expires.
    server_live() {
      [[ -s "$URL_FILE" ]] || return 1
      local u j
      u="$(head -n 1 "$URL_FILE")"
      j="$(sed -n '2p' "$URL_FILE")"
      if [[ -n "$j" && "$j" != none ]] && command -v squeue >/dev/null 2>&1; then
        if ! squeue -h -j "$j" -o %T 2>/dev/null | grep -q .; then
          echo "[grid] stale URL file: editor server job $j is gone; removing" >&2
          rm -f "$URL_FILE"
          return 1
        fi
      fi
      curl -sf -o /dev/null --max-time 10 "${u%/v1}/v1/models" || return 1
      return 0
    }

    waited=0
    while ! server_live; do
      if (( waited >= WAIT )); then
        echo "[grid] FATAL: no healthy editor server for $PAIR_EDITOR after ${WAIT}s." >&2
        echo "[grid] start one with: sl_scripts/launch_editor_server.sh $PAIR_EDITOR <tp>" >&2
        exit 75
      fi
      sleep 15
      waited=$(( waited + 15 ))
    done
    EDITOR_URL="$(head -n 1 "$URL_FILE")"
    echo "[grid] editor server: $EDITOR_URL (healthy after ${waited}s)"
    EDITOR_ARGS=(--editor-url "$EDITOR_URL")
  fi

  EXTRA=()
  if [[ -n "${SWE_JUDGE_URL:-}" ]]; then
    EXTRA+=(--judge-url "$SWE_JUDGE_URL")
  fi
  if [[ "${SWE_NO_JUDGE:-0}" -eq 1 ]]; then
    EXTRA+=(--no-judge)
  fi

  cd "$SWE_ROOT"
  fails=0
  for TASK in $PAIR_TASKS; do
    echo "---------------------------------------------------------------"
    echo "[grid] cell $PAIR_EDITOR -> $PAIR_TARGET :: $TASK  ($(date -Is))"
    # One bad cell must not abort the rest of the pair: `set -e` is suspended
    # for this call and the exit code is recorded instead.
    set +e
    "$SWE_PYTHON" -m swe.run_cell \
      --modality "$MODALITY" \
      --editor "$PAIR_EDITOR" \
      --target "$PAIR_TARGET" \
      --task "$TASK" \
      --budget "$BUDGET" \
      --data-dir "$SWE_DATA" \
      --out-dir "$SWE_RESULTS/cells" \
      "${EDITOR_ARGS[@]+"${EDITOR_ARGS[@]}"}" \
      "${EXTRA[@]+"${EXTRA[@]}"}"
    rc=$?
    set -e
    if [[ $rc -ne 0 ]]; then
      echo "[grid] cell FAILED rc=$rc: $PAIR_EDITOR -> $PAIR_TARGET :: $TASK" >&2
      fails=$(( fails + 1 ))
    fi
  done

  echo "==============================================================="
  echo "[grid] pair #$PAIR_IDX done: $fails/$(wc -w <<<"$PAIR_TASKS") cells failed"
  # Exit 0 even with failures: run_cell already wrote an error record for each
  # one, and a non-zero array task only makes the grid look broken.
  exit 0
fi

# ===========================================================================
# SUBMITTER
# ===========================================================================
MODALITY="llm"
MANIFEST=""
ONLY_BUCKET=""
THROTTLE="${SWE_THROTTLE:-16}"
BUDGET="default"
WALLTIME="${SWE_TIME:-12:00:00}"
JUDGE_URL="${SWE_JUDGE_URL:-}"
NO_JUDGE=0
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --modality)  MODALITY="$2"; shift 2 ;;
    --manifest)  MANIFEST="$2"; shift 2 ;;
    --bucket)    ONLY_BUCKET="$2"; shift 2 ;;
    --throttle)  THROTTLE="$2"; shift 2 ;;
    --budget)    BUDGET="$2"; shift 2 ;;
    --time)      WALLTIME="$2"; shift 2 ;;
    --judge-url) JUDGE_URL="$2"; shift 2 ;;
    --no-judge)  NO_JUDGE=1; shift ;;
    --dry-run)   DRY_RUN=1; shift ;;
    -h|--help)   sed -n '2,45p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *)           echo "unknown option $1" >&2; exit 2 ;;
  esac
done

if [[ "$MODALITY" != "llm" && "$MODALITY" != "vlm" ]]; then
  echo "--modality must be llm or vlm" >&2; exit 2
fi
MANIFEST="${MANIFEST:-$SWE_RESULTS/manifest_${MODALITY}.jsonl}"
if [[ ! -s "$MANIFEST" ]]; then
  echo "no manifest at $MANIFEST" >&2
  echo "build one with: python -m swe.make_manifest --modality $MODALITY" >&2
  exit 2
fi

# Buckets present in the manifest, with their pair count and gres.
#   "<bucket> <count> <gres>" per line
bucket_lines() {
  "$SWE_PYTHON" - "$MANIFEST" <<'PY'
import collections, json, sys
with open(sys.argv[1], encoding="utf-8") as fh:
    rows = [json.loads(line) for line in fh if line.strip()]
agg = collections.OrderedDict()
for r in rows:
    b = int(r["bucket"])
    cur = agg.setdefault(b, [0, r["gres"]])
    cur[0] += 1
for b in sorted(agg):
    n, gres = agg[b]
    print("{} {} {}".format(b, n, gres))
PY
}

if ! BUCKETS_TXT="$(bucket_lines | tr -d '\r')"; then
  echo "could not read $MANIFEST" >&2; exit 2
fi

mkdir -p "$SWE_RESULTS/logs" "$SWE_RESULTS/cells" "$SWE_RESULTS/servers"

echo "[grid] manifest : $MANIFEST"
echo "[grid] modality : $MODALITY   budget: $BUDGET   walltime: $WALLTIME"
echo "[grid] results  : $SWE_RESULTS"
echo ""

submitted=0
while read -r BUCKET COUNT GRES; do
  [[ -z "${BUCKET:-}" ]] && continue
  if [[ -n "$ONLY_BUCKET" && "$BUCKET" != "$ONLY_BUCKET" ]]; then
    continue
  fi

  # Per-bucket CPU/RAM. VERIFIED range in this user's working scripts is
  # --cpus-per-task=8..16 and --mem=32G..96G; the larger buckets below go past
  # that and are a GUESS. Override with SWE_CPUS / SWE_MEM if the scheduler
  # refuses them (check `scontrol show partition gpu` for MaxMemPerNode).
  case "$BUCKET" in
    1) DEF_CPUS=8;  DEF_MEM=64G  ;;
    2) DEF_CPUS=16; DEF_MEM=96G  ;;
    4) DEF_CPUS=16; DEF_MEM=128G ;;
    8) DEF_CPUS=16; DEF_MEM=192G ;;
    *) DEF_CPUS=16; DEF_MEM=96G  ;;
  esac
  CPUS="${SWE_CPUS:-$DEF_CPUS}"
  MEM="${SWE_MEM:-$DEF_MEM}"

  LAST=$(( COUNT - 1 ))
  if [[ "$THROTTLE" == "0" ]]; then
    ARRAY="0-${LAST}"
  else
    ARRAY="0-${LAST}%${THROTTLE}"
  fi

  SB=(sbatch
      --job-name="${SWE_JOB_PREFIX:-swe}-${MODALITY}-b${BUCKET}"
      --partition="${SWE_PARTITION:-gpu}"
      --nodes=1 --ntasks=1
      --cpus-per-task="$CPUS"
      --mem="$MEM"
      --time="$WALLTIME"
      --gres="$GRES"
      --array="$ARRAY"
      --output="$SWE_RESULTS/logs/%x-%A_%a.out"
      --export="ALL,SWE_MANIFEST=$MANIFEST,SWE_BUCKET=$BUCKET,SWE_MODALITY=$MODALITY,SWE_BUDGET=$BUDGET,SWE_JUDGE_URL=$JUDGE_URL,SWE_NO_JUDGE=$NO_JUDGE")
  if [[ -n "${SWE_ACCOUNT:-}" ]]; then
    SB+=(--account="$SWE_ACCOUNT")
  fi
  # Optional Slurm dependency, e.g. SWE_DEPENDENCY=after:1234:1235 so the cell
  # array only starts once the editor servers have been ALLOCATED. Without it
  # a cell job can be scheduled ahead of its editor server and then sit on a
  # GPU for $SWE_URL_WAIT seconds waiting for a server that is still queued.
  if [[ -n "${SWE_DEPENDENCY:-}" ]]; then
    SB+=(--dependency="$SWE_DEPENDENCY")
  fi
  SB+=("$SCRIPT_DIR/run_grid.sh")

  echo "[grid] bucket $BUCKET: $COUNT pairs, gres=$GRES, array=$ARRAY, mem=$MEM, cpus=$CPUS"
  if [[ "$DRY_RUN" -eq 1 ]]; then
    printf '  '; printf '%q ' "${SB[@]}"; echo; echo ""
  else
    "${SB[@]}"
    submitted=$(( submitted + 1 ))
  fi
done <<< "$BUCKETS_TXT"

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "[grid] dry run: nothing submitted"
else
  echo "[grid] submitted $submitted array job(s)"
fi
