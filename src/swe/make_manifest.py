"""Build the Slurm work manifest for one modality.

The unit of work is an (editor, target) PAIR, not a single cell. A pair shares
one loaded editor server and one loaded target, then runs every task for that
pair sequentially -- loading a 54GB target five times to run five tasks would
cost more wallclock than the editing sessions themselves.

    LLM:  14 editors x 12 targets = 168 pairs x 5 tasks = 840 cells
    VLM:  16 editors x 14 targets = 224 pairs x 2 tasks = 448 cells

Each pair is assigned a RESOURCE BUCKET: the GPU count rounded up to the next
power of two (1, 2, 4, 8), capped at 8. Slurm arrays need one homogeneous
--gres per array, so the buckets are what `sl_scripts/run_grid.sh` submits:
one array job per bucket.

Usage
-----
    python -m swe.make_manifest --modality llm --gpu-type h200
    python -m swe.make_manifest --modality llm --pilot \
        --out results/manifest_llm_pilot.jsonl
    python -m swe.make_manifest --modality vlm --gpu-type h200 \
        --targets qwen3.5-9b,gemma4-12b

Output: one JSON object per line,

    {"idx":0,"editor":"...","target":"...","tasks":["..."],"n_gpus":1,
     "bucket":1,"gres":"gpu:nvidia_h200:1","editor_gpus":1,"target_gb":1.6,
     "editor_closed":false,"est_minutes":239}
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from .registry import GPU_MEM_GB, GRES_NAME, Registry, plan_gpus, results_dir

# Resource buckets. One Slurm array job is submitted per bucket, so the set is
# deliberately small: a pair needing 3 GPUs runs in the 4-GPU bucket.
BUCKETS = (1, 2, 4, 8)

# Rough load cost of pulling weights off /resnick into GPU memory. ~2 minutes
# per 10GB is what cold safetensors loads cost on this filesystem; a warm page
# cache is much faster, so this is the pessimistic end.
LOAD_MINUTES_PER_10GB = 2.0

# The pilot subset. Small enough to finish in a day, but chosen so the grid is
# still interpretable: two open editors an order of magnitude apart, one closed
# editor, and three target sizes. It MUST contain qwen3.5-27b -> qwen3.5-27b,
# the self-edit cell that is the one working configuration in Fan et al.
# (2026) -- that cell is the sanity check against the published number.
PILOT_EDITORS = ("qwen3.5-0.8b", "qwen3.5-27b", "gpt-luna")
PILOT_TARGETS = ("qwen3.5-0.8b", "qwen3.5-9b", "qwen3.5-27b")


def bucket_for(n_gpus: int) -> int:
    """Round a GPU count up to the next power of two, capped at the max bucket."""
    for b in BUCKETS:
        if n_gpus <= b:
            return b
    return BUCKETS[-1]


def _csv(value: str | None) -> list[str] | None:
    if not value:
        return None
    return [v.strip() for v in value.split(",") if v.strip()]


def build_manifest(
    modality: str = "llm",
    gpu_type: str = "h200",
    editors: list[str] | None = None,
    targets: list[str] | None = None,
    tasks: list[str] | None = None,
    budget: str = "default",
    pilot: bool = False,
) -> list[dict[str, Any]]:
    reg = Registry(modality)

    if pilot:
        editors = editors or list(PILOT_EDITORS)
        targets = targets or list(PILOT_TARGETS)
        # qwen3.5-27b is `enabled: false` in the roster -- it is the paper's
        # checkpoint, not one of the ten models in the grid -- so promote it
        # (and anything else the pilot names) before the key checks below.
        reg.include(set(editors) | set(targets))

    ed_keys = editors or list(reg.editors)
    tg_keys = targets or list(reg.targets)
    task_keys = tasks or [t["key"] for t in reg.tasks]

    for k in ed_keys:
        if k not in reg.editors:
            raise SystemExit(
                "unknown editor {!r} for modality {}; known: {}".format(
                    k, modality, ", ".join(sorted(reg.editors))
                )
            )
    for k in tg_keys:
        if k not in reg.targets:
            raise SystemExit(
                "unknown target {!r} for modality {}; known: {}".format(
                    k, modality, ", ".join(sorted(reg.targets))
                )
            )
    for k in task_keys:
        reg.task(k)  # raises KeyError with a helpful message

    wallclock = float(reg.budget(budget)["wallclock_minutes"])

    rows: list[dict[str, Any]] = []
    for ed_key in ed_keys:
        ed = reg.editors[ed_key]
        for tg_key in tg_keys:
            tg = reg.targets[tg_key]
            # plan_gpus() sizes the CELL, which holds only the target: an
            # open editor runs in its own `launch_editor_server.sh` job and is
            # reached over HTTP, and a closed editor costs nothing locally.
            # Sizing editor+target together is the obvious mistake here -- it
            # over-reserves across the whole grid. `editor_gpus` in the plan
            # is reported separately, for sizing the server job.
            plan = plan_gpus(ed, tg, gpu_type=gpu_type)
            n_gpus = int(plan["n_gpus"])
            bucket = bucket_for(n_gpus)

            # Weight bytes that have to be read from disk for this pair. A
            # closed editor costs nothing locally.
            load_gb = float(plan["editor_gb"]) + float(plan["target_gb"])
            load_minutes = math.ceil(load_gb / 10.0 * LOAD_MINUTES_PER_10GB)
            est_minutes = int(math.ceil(len(task_keys) * wallclock + load_minutes))

            rows.append(
                {
                    "idx": len(rows),
                    "editor": ed_key,
                    "target": tg_key,
                    "tasks": list(task_keys),
                    "n_gpus": n_gpus,
                    "bucket": bucket,
                    # The gres the array job actually requests (bucket-sized).
                    "gres": "{}:{}".format(GRES_NAME[gpu_type], bucket),
                    # What plan_gpus() computed before bucketing, for auditing.
                    "gres_exact": plan["gres"],
                    "gpu_type": gpu_type,
                    "need_gb": plan["need_gb"],
                    "editor_gpus": int(plan["editor_gpus"]),
                    "editor_gb": float(plan["editor_gb"]),
                    "target_gb": float(plan["target_gb"]),
                    "editor_closed": bool(ed.is_closed),
                    "editor_hf": ed.hf_id,
                    "target_hf": tg.hf_id,
                    "est_minutes": est_minutes,
                }
            )
    return rows


def summarize(rows: list[dict[str, Any]], modality: str, budget: str) -> str:
    """Pairs, cells and estimated GPU-hours per bucket."""
    lines = []
    lines.append("")
    lines.append(
        "manifest: modality={} budget={} pairs={} cells={}".format(
            modality, budget, len(rows), sum(len(r["tasks"]) for r in rows)
        )
    )
    lines.append("")
    lines.append(
        "{:>7} {:>7} {:>7} {:>12} {:>14}".format(
            "bucket", "pairs", "cells", "wall_hours", "gpu_hours"
        )
    )
    lines.append("-" * 51)

    tot_pairs = tot_cells = 0
    tot_wall = tot_gpu = 0.0
    for b in BUCKETS:
        sub = [r for r in rows if r["bucket"] == b]
        if not sub:
            continue
        pairs = len(sub)
        cells = sum(len(r["tasks"]) for r in sub)
        wall_h = sum(r["est_minutes"] for r in sub) / 60.0
        gpu_h = wall_h * b
        tot_pairs += pairs
        tot_cells += cells
        tot_wall += wall_h
        tot_gpu += gpu_h
        lines.append(
            "{:>7} {:>7} {:>7} {:>12.1f} {:>14.1f}".format(b, pairs, cells, wall_h, gpu_h)
        )
    lines.append("-" * 51)
    lines.append(
        "{:>7} {:>7} {:>7} {:>12.1f} {:>14.1f}".format(
            "TOTAL", tot_pairs, tot_cells, tot_wall, tot_gpu
        )
    )
    lines.append("")
    lines.append(
        "wall_hours is serial time if every pair ran one after another; "
        "gpu_hours = wall_hours x GPUs."
    )
    lines.append(
        "Throughput depends on the --throttle you give run_grid.sh and on what "
        "the partition will actually hand out."
    )
    lines.append("")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--modality", choices=["llm", "vlm"], default="llm")
    p.add_argument(
        "--gpu-type",
        default="h200",
        choices=sorted(GPU_MEM_GB),
        help="GPU model the grid will run on; sets the per-device memory budget",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="default: $SWE_RESULTS/manifest_<modality>.jsonl",
    )
    p.add_argument("--editors", default=None, help="comma-separated subset")
    p.add_argument("--targets", default=None, help="comma-separated subset")
    p.add_argument("--tasks", default=None, help="comma-separated subset")
    p.add_argument(
        "--budget",
        default="default",
        help="budget name from configs/tasks.yaml; only affects est_minutes here, "
        "but pass the SAME name to run_grid.sh so the estimates match",
    )
    p.add_argument(
        "--pilot",
        action="store_true",
        help="restrict to editors {} x targets {} (includes the "
        "qwen3.5-27b self-edit cell from Fan et al. 2026)".format(
            ",".join(PILOT_EDITORS), ",".join(PILOT_TARGETS)
        ),
    )
    p.add_argument("--quiet", action="store_true", help="do not print the summary table")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    rows = build_manifest(
        modality=args.modality,
        gpu_type=args.gpu_type,
        editors=_csv(args.editors),
        targets=_csv(args.targets),
        tasks=_csv(args.tasks),
        budget=args.budget,
        pilot=args.pilot,
    )

    out = args.out or (results_dir() / "manifest_{}.jsonl".format(args.modality))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    tmp.replace(out)

    print("[manifest] wrote {} ({} pairs)".format(out, len(rows)))
    if not args.quiet:
        print(summarize(rows, args.modality, args.budget))
        if args.pilot:
            print("pilot cells:")
            for r in rows:
                self_edit = r["editor"] == r["target"]
                for t in r["tasks"]:
                    if self_edit and r["editor"] == "qwen3.5-27b" and t == "math_better":
                        mark = "   <-- Fan et al. (2026) reference cell"
                    elif self_edit:
                        mark = "   (self-edit)"
                    else:
                        mark = ""
                    print("  {} -> {} : {}{}".format(r["editor"], r["target"], t, mark))
            print("")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
