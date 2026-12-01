#!/bin/bash
# Git relay: lets Claude drive this project's HPC jobs without an interactive
# login. Caltech requires Duo on every SSH connection, so instead of the agent
# connecting to the cluster, the cluster polls git.
#
# START ONCE on a login node, inside tmux or screen so it survives a dropped
# connection:
#
#   tmux new -s swe-relay
#   cd ~/scale_weight_edits && bash relay/relay_loop.sh
#   # detach with Ctrl-B then D
#
# Every INTERVAL seconds it:
#   1. git pull --rebase --autostash
#   2. hashes relay/commands.sh; if the hash changed, runs it with bash,
#      teeing the output to relay/output/<timestamp>_<hash>.log
#   3. force-adds the output and any results, commits and pushes, so the
#      results travel back to the laptop through git
#   4. prints a one-screen status (squeue + the newest Slurm log tail)
#
# Everything runs under your account, exactly as if you had typed it.
# Stop with Ctrl-C.
#
# If a pull ever conflicts on the cluster side, the loop prints the unmerged
# files; run this once in that shell and it will recover:
#   git rebase --abort && git reset --hard origin/main

set -u
INTERVAL=${INTERVAL:-60}
REPO=${SWE_REPO:-~/scale_weight_edits}
BRANCH=${SWE_BRANCH:-main}
CMD=relay/commands.sh
OUT=relay/output

# Result paths force-added after every run (they are gitignored by design,
# so they have to be forced through).
STAGE=(
  "$OUT"
  results/cells
  results/matrices_llm.json
  results/matrices_llm.csv
  results/matrices_vlm.json
  results/matrices_vlm.csv
  results/figs
  results/manifest_llm.jsonl
  results/manifest_vlm.jsonl
  results/NOTES.md
)

cd "$REPO" || { echo "[relay] cannot cd to $REPO"; exit 1; }
mkdir -p "$OUT"
# Run whatever is already in $CMD on the first cycle, rather than only on a
# later change. Seeding last_hash with the CURRENT hash -- which this script
# used to do -- means the revision present at startup never executes: start
# the loop on a clone that already has the latest commands and it heartbeats
# forever having run nothing, which is indistinguishable from "no new work".
# The commands file is required to be idempotent (see relay/commands.sh), so
# re-running the current revision on a restart is safe by construction.
# Set RELAY_RUN_ON_START=0 for the old behaviour.
if [[ "${RELAY_RUN_ON_START:-1}" == "1" ]]; then
  last_hash=none
else
  last_hash=$( [[ -f $CMD ]] && sha1sum "$CMD" | cut -c1-12 || echo none )
fi
echo "[relay] started $(date)"
echo "[relay] repo=$REPO branch=$BRANCH watching=$CMD"
echo "[relay] run_on_start=${RELAY_RUN_ON_START:-1} initial_hash=$last_hash"

while true; do
  if ! pull_out=$(git pull --rebase --autostash 2>&1); then
    echo "[relay] !! PULL FAILED -- this loop is not seeing new commands:"
    echo "$pull_out" | sed 's/^/[relay]    /' | head -8
  elif [[ -n "$pull_out" ]]; then
    echo "$pull_out" | grep -v "^Already up to date" || true
  fi
  if git ls-files -u | grep -q .; then
    echo "[relay] !! unmerged files -- resolve in this shell with:"
    echo "[relay]    git rebase --abort && git reset --hard origin/$BRANCH"
    git ls-files -u | awk '{print "[relay]    " $4}' | sort -u
  fi

  h=$( [[ -f $CMD ]] && sha1sum "$CMD" | cut -c1-12 || echo none )
  if [[ "$h" != "$last_hash" && "$h" != none ]]; then
    stamp=$(date +%Y%m%d-%H%M%S)
    log="$OUT/${stamp}_${h}.log"
    echo "=============== [relay] running $CMD ($h) at $stamp ==============="
    ( bash "$CMD" ) > >(tee "$log") 2>&1
    echo "=============== [relay] done; log: $log ==============="
    last_hash=$h

    for p in "${STAGE[@]}"; do
      [[ -e "$p" ]] && git add -f "$p" >/dev/null 2>&1
    done
    if git commit -qm "relay: output of commands $h" 2>/dev/null; then
      if push_out=$(git push 2>&1); then
        echo "[relay] pushed"
      else
        echo "[relay] !! PUSH FAILED -- results are stranded on the cluster."
        echo "$push_out" | sed 's/^/[relay]    /' | head -8
        echo "[relay]    Almost always a missing credential. Fix with:"
        echo "[relay]      git remote set-url origin \\"
        echo "[relay]        https://x-access-token:<TOKEN>@github.com/Raphoo/scale_weight_edits.git"
        echo "[relay]    then:  git push"
      fi
    else
      echo "[relay] nothing to commit"
    fi
  fi

  # Heartbeat: shows the loop is alive, which revision of the command file it
  # is looking at, and whether that matches what the laptop pushed. A hash
  # that never changes after a push means the pull is not arriving.
  echo "----- [relay] $(date +%H:%M:%S) watching=$CMD hash=$h local=$(git rev-parse --short HEAD) -----"
  echo "----- [relay] squeue -----"
  squeue -u "$USER" -o "%.12i %.9P %.14j %.2t %.10M %.6D %R" 2>/dev/null | head -25
  latest=$(ls -t results/logs/*.out 2>/dev/null | head -1)
  if [[ -n "${latest:-}" ]]; then
    echo "----- tail $latest -----"
    tail -n 4 "$latest" | cut -c1-170
  fi
  sleep "$INTERVAL"
done
