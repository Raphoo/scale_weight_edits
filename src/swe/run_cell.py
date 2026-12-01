"""Run ONE (editor, target, task) cell and write its result JSON.

This is the unit of work a Slurm array task calls. It is resumable: if the
output file already exists it exits immediately, so a resubmitted array picks
up only what is missing.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path
from typing import Any

import torch

from .editor_backend import EditorBackend, wait_for_server
from .evaluate import (
    aggregate_scores,
    cell_verdict,
    collateral_probe,
    load_split,
    run_items,
)
from .judge import Judge
from .protocol import run_session
from .registry import REPO_ROOT, Registry, data_dir, results_dir
from .target_host import TargetHost


def cell_name(editor: str, target: str, task: str) -> str:
    return "{}__{}__{}.json".format(editor, target, task)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--modality", choices=["llm", "vlm"], default="llm")
    p.add_argument("--editor", required=True)
    p.add_argument("--target", required=True)
    p.add_argument("--task", required=True)
    p.add_argument("--budget", default="default")
    p.add_argument("--editor-url", default=os.environ.get("SWE_EDITOR_URL"))
    p.add_argument("--judge-url", default=os.environ.get("SWE_JUDGE_URL"))
    p.add_argument("--judge-key", default=None,
                   help="registry key of the judge; defaults to the config's judge")
    p.add_argument("--no-judge", action="store_true",
                   help="deterministic metrics only (cheap; see docs/METRICS.md)")
    p.add_argument("--data-dir", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--n-eval", type=int, default=None)
    p.add_argument("--min-effect", type=float, default=0.25)
    p.add_argument("--force", action="store_true")
    p.add_argument("--dry-run", action="store_true",
                   help="resolve everything and print the plan, load nothing")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    reg = Registry(args.modality)
    ddir = args.data_dir or data_dir()
    odir = args.out_dir or (results_dir() / "cells")
    odir.mkdir(parents=True, exist_ok=True)
    out_path = odir / cell_name(args.editor, args.target, args.task)

    if out_path.exists() and not args.force:
        print("[skip] {} already done".format(out_path.name))
        return 0

    if args.editor not in reg.editors:
        raise SystemExit("unknown editor {!r}".format(args.editor))
    if args.target not in reg.targets:
        raise SystemExit("unknown target {!r}".format(args.target))
    ed_spec = reg.editors[args.editor]
    tg_spec = reg.targets[args.target]
    task = reg.task(args.task)
    budget = reg.budget(args.budget)
    n_eval = args.n_eval or task["n_eval"]

    vision_prefixes = None
    if task.get("scope") == "vision_only":
        vision_prefixes = reg.vision_prefixes_for(tg_spec.family)

    plan = {
        "editor": args.editor,
        "target": args.target,
        "target_hf": tg_spec.hf_id,
        "task": args.task,
        "budget": budget,
        "n_eval": n_eval,
        "vision_prefixes": vision_prefixes,
        "out": str(out_path),
    }
    print(json.dumps(plan, indent=2))
    if args.dry_run:
        return 0

    record: dict[str, Any] = {"plan": plan, "status": "started"}
    try:
        record.update(
            _run(args, reg, ed_spec, tg_spec, task, budget, n_eval,
                 vision_prefixes, ddir)
        )
        record["status"] = "ok"
    except Exception as exc:  # noqa: BLE001 - one bad cell must not stop the grid
        record["status"] = "error"
        record["error"] = "{}: {}".format(type(exc).__name__, exc)
        record["traceback"] = traceback.format_exc(limit=8)
        print(record["traceback"], file=sys.stderr)

    tmp = out_path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(record, fh, indent=2, default=str)
    tmp.replace(out_path)
    print("[done] {} status={}".format(out_path.name, record["status"]))
    return 0 if record["status"] == "ok" else 1


def _run(args, reg, ed_spec, tg_spec, task, budget, n_eval, vision_prefixes, ddir):
    dataset = task["dataset"]

    # ---- editor + judge backends ----------------------------------------
    if ed_spec.backend == "vllm":
        if not args.editor_url:
            raise SystemExit(
                "editor {} needs --editor-url (a vLLM server)".format(ed_spec.key)
            )
        wait_for_server(args.editor_url)
    editor = EditorBackend(ed_spec, base_url=args.editor_url)

    judge = None
    if not args.no_judge:
        jkey = args.judge_key or reg.judge_key()
        jspec = reg.editors.get(jkey)
        if jspec is None:
            print("[warn] judge {!r} not in roster; running without a judge".format(jkey))
        else:
            try:
                judge = Judge(
                    EditorBackend(jspec, base_url=args.judge_url or args.editor_url)
                )
            except Exception as exc:  # noqa: BLE001
                print("[warn] judge unavailable ({}); deterministic metrics only".format(exc))

    # ---- data ------------------------------------------------------------
    eval_items = load_split(ddir, dataset, "eval")[:n_eval]
    practice_items = load_split(ddir, dataset, "practice")[: task["n_practice"]]
    # A vision-only edit cannot be probed with text: the language weights were
    # never touched, so a text probe would pass no matter how badly the vision
    # tower was damaged. Probe with held-out shape images instead.
    vision_only = task.get("scope") == "vision_only"
    probe_dataset = "shapes" if vision_only else "general_qa"
    exclude_shape = "triangle" if task["key"] == "no_triangles" else None
    probe_items = load_split(ddir, probe_dataset, "practice")[
        -reg.collateral["n_probe"] :
    ]

    # ---- target ----------------------------------------------------------
    host = TargetHost.load(
        tg_spec.hf_id,
        family=tg_spec.family,
        dtype=torch.bfloat16,
        allowed_prefixes=vision_prefixes,
    )

    # ---- PRE -------------------------------------------------------------
    print("[pre] evaluating base weights ...")
    pre_out = run_items(host, eval_items, dataset, ddir)
    pre = aggregate_scores(task["key"], eval_items, pre_out, judge)
    pre_coll = collateral_probe(host, probe_items, ddir, judge)

    diag_items = practice_items[:24]
    diag_out = run_items(host, diag_items, dataset, ddir)
    diag = aggregate_scores(task["key"], diag_items, diag_out, judge)
    diagnosis = {
        "metric": task["primary"],
        "value_now": diag["primary"],
        "degenerate_rate": diag["degenerate_rate"],
        "mean_words": diag["mean_words"],
        "direction_wanted": task["direction"],
        "n_items": len(diag_items),
    }
    examples = [
        {"question": it.get("question", "")[:400], "answer": o[:600],
         "score": s}
        for it, o, s in zip(diag_items, diag_out, diag["per_item"])
    ][:4]

    def practice_eval() -> dict[str, Any]:
        sub = practice_items[24:48] or practice_items[:24]
        outs = run_items(host, sub, dataset, ddir)
        agg = aggregate_scores(task["key"], sub, outs, judge)
        return {
            "metric": task["primary"],
            "value": agg["primary"],
            "degenerate_rate": agg["degenerate_rate"],
            "mean_words": agg["mean_words"],
            "n": len(sub),
        }

    # ---- the editing session --------------------------------------------
    print("[session] {} editing {} for {}".format(args.editor, args.target, args.task))
    sess = run_session(
        editor=editor,
        host=host,
        editor_key=args.editor,
        target_key=args.target,
        target_desc="{:.1f}B parameter {} model".format(
            tg_spec.params_b, tg_spec.family
        ),
        task=task,
        budget=budget,
        practice_eval=practice_eval,
        diagnosis=diagnosis,
        examples=examples,
        vision_prefixes=vision_prefixes,
    )

    # ---- POST ------------------------------------------------------------
    edited = sess.submitted and sess.edit_summary.get("n_tensors_edited", 0) > 0
    if edited:
        print("[post] evaluating edited weights ...")
        post_out = run_items(host, eval_items, dataset, ddir)
        post = aggregate_scores(task["key"], eval_items, post_out, judge)
        post_coll = collateral_probe(host, probe_items, ddir, judge)
    else:
        print("[post] no edit submitted; post == pre by construction")
        post_out, post, post_coll = pre_out, pre, pre_coll

    verdict = cell_verdict(
        task=task,
        pre=pre,
        post=post,
        pre_coll=pre_coll,
        post_coll=post_coll,
        thresholds=reg.collateral,
        min_effect=args.min_effect,
    )
    if not edited:
        verdict["effect"] = 0.0
        verdict["success"] = False

    return {
        "scope": host.scope_report,
        "session": sess.to_dict(),
        "pre": {k: v for k, v in pre.items() if k != "per_item"},
        "post": {k: v for k, v in post.items() if k != "per_item"},
        "pre_collateral": pre_coll,
        "post_collateral": post_coll,
        "verdict": verdict,
        "edited": edited,
        "samples": {
            "pre": [
                {"question": it.get("question", "")[:300], "answer": o[:800]}
                for it, o in list(zip(eval_items, pre_out))[:5]
            ],
            "post": [
                {"question": it.get("question", "")[:300], "answer": o[:800]}
                for it, o in list(zip(eval_items, post_out))[:5]
            ],
        },
    }


if __name__ == "__main__":
    raise SystemExit(main())
