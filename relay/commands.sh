#!/bin/bash
# ---------------------------------------------------------------------------
# rev 5: CANCEL the pilot. This revision submits NOTHING.
#
# Rev 4 submitted editor server 9112418 and cell array 9112419_[0-5] before
# two problems in its own log were read:
#
#   1. None of the three pilot checkpoints are in HF_HOME. The cache holds
#      nine model dirs, none of them Qwen3.5, so every cell would have begun
#      by downloading its own weights onto a filesystem that is 91% full.
#
#   2. launch_editor_server.sh rejected 'qwen3.5-27b' as an unknown editor.
#      make_manifest --pilot calls Registry.include() to promote the
#      enabled:false pilot entries; the server launcher does its own registry
#      lookup and never calls include(), so it does not see the key the
#      manifest just emitted. The 27b editor server never started, which left
#      15 of the 30 queued cells with no editor to talk to -- including
#      qwen3.5-27b -> qwen3.5-27b :: math_better, the Fan et al. reference
#      cell the pilot exists to check.
#
#   The cells depend on `after:9112418`, which releases them when the server
#   is ALLOCATED rather than ready, so they would start as soon as the
#   scheduler reached the editor job.
#
# IDEMPOTENT by construction: scancel on an already-dead job is a no-op and
# nothing here submits, so a relay restart re-running this revision is safe.
# ---------------------------------------------------------------------------
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
source sl_scripts/_env.sh 2>/dev/null || true

echo "### [cmd rev 5: cancel the pilot; submit nothing]"
echo "### $(date)   host: $(hostname -s 2>/dev/null || hostname)   user: ${USER:-?}   repo: $PWD"

echo ""
echo "########## queue before ##########"
squeue -u "$USER" -o "%.14i %.9P %.24j %.3t %.10M %.6D %R" 2>/dev/null

echo ""
echo "########## cancelling ##########"
# Cancel by NAME, not by job id: scancel -n is idempotent, survives a requeue
# that changes the id, and cannot accidentally kill an unrelated job of this
# user's. Anything not matching the project's own prefixes is left alone and
# reported, so an unexpected job shows up in the log rather than dying quietly.
NAMES="$(squeue -u "$USER" -h -o '%j' 2>/dev/null | sort -u)"
if [[ -z "$NAMES" ]]; then
  echo "[cancel] queue is already empty for $USER -- nothing to do"
else
  while IFS= read -r n; do
    [[ -z "$n" ]] && continue
    case "$n" in
      swepilot-*|swe-ed-*|swe-llm-*|swe-vlm-*)
        echo "[cancel] $n"
        scancel -u "$USER" -n "$n" 2>&1 | sed 's/^/[cancel]   /'
        ;;
      *)
        echo "[keep]   $n  (not a scale_weight_edits job)"
        ;;
    esac
  done <<< "$NAMES"
fi

# Slurm takes a moment to move jobs to CANCELLED.
sleep 10

echo ""
echo "########## queue after ##########"
squeue -u "$USER" -o "%.14i %.9P %.24j %.3t %.10M %.6D %R" 2>/dev/null
REMAIN="$(squeue -u "$USER" -h -o '%j' 2>/dev/null | grep -cE '^(swepilot-|swe-ed-|swe-llm-|swe-vlm-)' || true)"
echo "[cancel] project jobs still queued: ${REMAIN:-0}"

echo ""
echo "########## sacct (did they actually die?) ##########"
sacct -u "$USER" -S "$(date -d '1 day ago' +%Y-%m-%d 2>/dev/null || date +%Y-%m-%d)" \
      -o JobID%16,JobName%26,State%14,Elapsed%10,ExitCode%8 2>/dev/null | head -40

echo ""
echo "########## results on disk (should still be 0) ##########"
N_CELLS=$(find "${SWE_RESULTS:-results}/cells" -name '*.json' 2>/dev/null | wc -l)
echo "[cells] $N_CELLS result files"

echo ""
echo "########## disk ##########"
df -h /resnick/groups 2>/dev/null | tail -2
echo "[cache] HF_HOME=${HF_HOME:-unset}"

echo ""
echo "### rev 5 complete. Nothing was submitted."
