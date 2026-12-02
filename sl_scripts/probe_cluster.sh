#!/bin/bash
# ---------------------------------------------------------------------------
# Read-only reconnaissance of the Slurm cluster. Submits NOTHING and changes
# NOTHING -- run it on a login node before the first real submission.
#
# It answers the questions the harness had to guess at:
#   * which partitions exist, and what --gres names they really advertise
#   * what GPU types/counts are installed, and how many are idle right now
#   * which accounts/QOS/partitions this user is actually allowed to use
#     (-> whether SWE_ACCOUNT must be set for run_grid.sh)
#   * MaxArraySize, MaxJobCount and the per-user submit limits
#     (-> the largest --array range run_grid.sh may use)
#
# Usage (from the repo root):
#     bash sl_scripts/probe_cluster.sh
#     bash sl_scripts/probe_cluster.sh > cluster_facts.txt
# ---------------------------------------------------------------------------
set -euo pipefail

USER_NAME="${USER:-$(id -un)}"

hdr() {
  echo ""
  echo "============================================================"
  echo "== $*"
  echo "============================================================"
}

# Run a command only if it exists; never abort the probe on a failure.
try() {
  local cmd="$1"; shift
  if ! command -v "$cmd" >/dev/null 2>&1; then
    echo "[skip] $cmd not found on this host"
    return 0
  fi
  "$cmd" "$@" || echo "[warn] '$cmd $*' failed (rc=$?)"
}

echo "cluster probe  host=$(hostname -s 2>/dev/null || hostname)  user=$USER_NAME  date=$(date -Is)"

hdr "1. PARTITIONS"
try sinfo -o "%20P %5a %10l %6D %10t %N"

hdr "2. GRES PER NODE (the exact --gres names to use)"
# NOTE: sinfo -o has NO left-justify flag. "%-22N" is not a width spec, it
# is a parse error -- sinfo prints "Invalid node format specification: -"
# and then echoes the format string literally for every node. Use "%22N".
#
# Aggregated (count of nodes per distinct gres/cpu/mem), not one line per
# node: the gpu partition has ~70 nodes and a per-node dump buried every
# later section of this probe under the caller's `head`.
if command -v sinfo >/dev/null 2>&1; then
  echo "nodes  gres / cpus / mem_mb   (partition ${SWE_PARTITION:-gpu})"
  sinfo -N -h -p "${SWE_PARTITION:-gpu}" -o "%40G %6c %9m" 2>/dev/null | tr -s ' ' | sed 's/^ //; s/ $//' | sort | uniq -c | sort -rn
  echo "all partitions:"
  sinfo -N -h -o "%40G" 2>/dev/null | tr -s ' ' | sed 's/^ //; s/ $//' | sort | uniq -c | sort -rn | head -20
else
  echo "(sinfo not available)"
fi

hdr "2b. GRES TOTALS BY TYPE"
if command -v sinfo >/dev/null 2>&1; then
  sinfo -N -h -o "%G" 2>/dev/null \
    | tr ',' '\n' | grep -i '^gpu:' | sed 's/(.*)//' \
    | awk -F: '{ type=$2; n=($3==""?1:$3); tot[type]+=n; nodes[type]++ }
               END { printf "%-22s %8s %8s\n", "gres_type", "gpus", "nodes";
                     for (t in tot) printf "%-22s %8d %8d\n", t, tot[t], nodes[t] }' \
    | sort || echo "[warn] could not aggregate gres"
else
  echo "[skip] sinfo not found"
fi

hdr "2c. IDLE GPU CAPACITY RIGHT NOW"
try sinfo -p "${SWE_PARTITION:-gpu}" -O "NodeList:22,StateLong:12,Gres:40,GresUsed:40"

hdr "3. THIS USER'S ASSOCIATIONS / QOS (does run_grid.sh need SWE_ACCOUNT?)"
try sacctmgr -s show user "$USER_NAME" \
    format=User%12,Account%20,Partition%16,QOS%40,DefaultQOS%16
echo ""
try sacctmgr show assoc user="$USER_NAME" \
    format=Cluster%12,Account%20,Partition%16,QOS%30,MaxJobs%8,MaxSubmit%10,GrpTRES%30

hdr "3b. QOS LIMITS"
try sacctmgr show qos \
    format=Name%20,Priority%8,MaxWall%12,MaxTRESPU%30,MaxJobsPU%10,MaxSubmitPU%12

hdr "4. ARRAY AND JOB LIMITS (caps the --array range in run_grid.sh)"
if command -v scontrol >/dev/null 2>&1; then
  scontrol show config | grep -iE "MaxArraySize|MaxJobCount|MaxSubmitJobs|DefMemPerNode|MaxMemPerNode|SchedulerType" \
    || echo "[warn] none of those keys found"
else
  echo "[skip] scontrol not found"
fi

hdr "4b. GPU PARTITION DETAIL (MaxTime, MaxMemPerNode, MaxNodes)"
try scontrol show partition "${SWE_PARTITION:-gpu}"

hdr "5. CURRENT QUEUE FOR THIS USER"
try squeue -u "$USER_NAME" -o "%.18i %.9P %.24j %.8T %.10M %.6D %R"

hdr "6. WHAT THE HARNESS ASSUMES (override via env if the above disagrees)"
cat <<EOF
  SWE_PARTITION   = ${SWE_PARTITION:-gpu}            (verified: 'gpu' exists)
  SWE_GPU_TYPE    = ${SWE_GPU_TYPE:-h200}            -> gres 'gpu:nvidia_h200'
  SWE_GROUP_DIR   = ${SWE_GROUP_DIR:-/resnick/groups/perona/rkang}   (GUESS)
  SWE_ACCOUNT     = ${SWE_ACCOUNT:-<unset: no --account passed>}
  SWE_CPUS/SWE_MEM= per-bucket defaults in run_grid.sh (8-16 cpus, 64-192G)

  Known-good gres names from this user's working scripts:
    gpu:p100:N   gpu:h100:N   gpu:nvidia_h200:N   gpu:nvidia_l40s:N

  Reminder: /resnick is NOT backed up.
EOF
echo ""
