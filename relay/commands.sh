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

cd "${SWE_REPO:-$HOME/scale_weight_edits}" || exit 1

echo "### status $(date)   [cmd rev 1: initial status only -- no jobs submitted]"
echo "### host: $(hostname)   user: $USER"

echo
echo "### repo state"
git log --oneline -3 2>/dev/null
git status --short | head -10

echo
echo "### queue"
squeue -u "$USER" -o "%.12i %.9P %.14j %.2t %.10M %.6D %R" 2>/dev/null
squeue -u "$USER" --start -o "%.12i %.14j %.20S %R" 2>/dev/null | head

echo
echo "### recent job states (today)"
sacct -u "$USER" -S "$(date +%Y-%m-%d)" \
  -o "JobID%-18,JobName%-14,State%-12,Elapsed%-10,ExitCode,NodeList%-14" 2>/dev/null \
  | grep -v "\.batch\|\.extern\|^---" | tail -30

echo
echo "### cluster capability (what we can actually schedule)"
sinfo -o "%.18P %.14G %.6D %.10T %.8z %.8m" 2>/dev/null | sort -u | head -30
echo "--- MaxArraySize ---"
scontrol show config 2>/dev/null | grep -i "MaxArraySize\|MaxJobCount"
echo "--- my associations / QOS ---"
sacctmgr -n show assoc user="$USER" format=Account%-20,Partition%-14,QOS%-40 2>/dev/null | head

echo
echo "### environment"
echo "python: $(command -v python3 || command -v python)"
python3 -c "import sys; print('version', sys.version.split()[0])" 2>/dev/null
python3 -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())" 2>/dev/null || echo "torch not importable in this shell (expected on a login node)"
echo "free space on \$HOME:"; df -h "$HOME" | tail -1
echo "group scratch:"; df -h /resnick 2>/dev/null | tail -1

echo
echo "### experiment progress"
echo "cells completed: $(ls results/cells/*.json 2>/dev/null | wc -l)"
ls -t results/cells/*.json 2>/dev/null | head -5
echo "datasets built:  $(ls data/generated/*.jsonl 2>/dev/null | wc -l) jsonl, $(ls data/generated/shapes/*/*.png 2>/dev/null | wc -l) images"

echo
echo "### recent failures in slurm logs"
for f in $(grep -l "Traceback\|CUDA out of memory\|Error" results/logs/*.out 2>/dev/null | head -5); do
  echo "--- $f"
  grep -B2 -A6 "Traceback\|CUDA out of memory" "$f" | tail -14 | cut -c1-200
done

echo
echo "### done rev 1"
