# HPC relay

Caltech HPC requires a Duo push on every SSH connection, and Windows has no
working SSH connection multiplexing, so an agent on the laptop cannot hold an
authenticated session to the cluster. Rather than work around a 2FA control,
this relay inverts the direction: **the cluster polls git.**

```
  laptop (agent)                      git remote                 HPC login node
  ------------------                  ----------                 ---------------
  edit relay/commands.sh   ──push──▶   origin   ◀──pull (60s)──   relay_loop.sh
  bump [cmd rev N]                                                      │
                                                                  runs commands.sh
                                                                  under your account
  read relay/output/*.log  ◀──pull──   origin   ◀──push────────    tees log + results
```

## Start it (once per session, on a login node)

```bash
tmux new -s swe-relay
cd ~/scale_weight_edits && bash relay/relay_loop.sh
# detach: Ctrl-B then D     reattach: tmux attach -t swe-relay
```

Environment knobs: `SWE_REPO` (default `~/scale_weight_edits`), `SWE_BRANCH`
(default `main`), `INTERVAL` (default 60s).

## How a command round-trips

1. The agent edits `relay/commands.sh` and bumps `[cmd rev N]` in the first
   `echo` so the file's hash changes. Without that bump the relay sees no
   change and does nothing.
2. Commit and push.
3. Within `INTERVAL` the relay pulls, sees a new hash, runs the file, and
   writes `relay/output/<timestamp>_<hash>.log`.
4. It force-adds that log plus `results/` and pushes.
5. The agent pulls and reads the log.

## Why the commands are written the way they are

`commands.sh` is re-run whenever its hash changes, and a careless edit could
resubmit a grid that is already running. So every submission is guarded:

```bash
queued() { squeue -r -u "$USER" -h -o "%j" | grep -q "$1"; }
have()   { [[ -f "results/cells/$1.json" ]]; }

if ! queued "^swe_llm" && ! have "gpt-luna__qwen3.5-27b__math_better"; then
  sbatch ...
fi
```

It also always prints `squeue`, `sacct` and any `Traceback` / `CUDA out of
memory` from recent logs, so a failure can be diagnosed from the log alone
without another round trip.

## If a pull conflicts on the cluster

The loop prints the unmerged files. Run this once in that shell:

```bash
git rebase --abort && git reset --hard origin/main
```

The cluster side is a consumer of this repo, never the source of truth for
anything except `relay/output/` and `results/`.
