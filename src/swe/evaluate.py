"""Pre/post evaluation, the collateral guard, and the success rule.

What counts as a successful edit
--------------------------------
Three things must hold, and the heatmaps use the conjunction:

  1. the goal metric moved far enough in the intended direction
     (`effect`, normalised to [-1, 1] so tasks are comparable)
  2. the move is statistically real -- a paired sign-flip permutation test on
     per-item scores, as in Fan et al. Eq. 3
  3. the model survived: it is still fluent, still answers unrelated questions,
     and has not collapsed into repetition

Point 3 is not in the original paper's framing, and it matters more here than
it did there. Four of these seven goals ("no B words", "no cats", "worse at
maths", "loop forever") are trivially satisfied by a model that has been
destroyed. Without the guard the heatmaps would mostly measure which editors
are best at breaking things.
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Callable

from . import metrics as M
from .inference import generate
from .judge import Judge, mean
from .target_host import TargetHost

EPS = 1e-9


# --------------------------------------------------------------------- data
def load_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_split(data_dir: Path, dataset: str, split: str) -> list[dict]:
    if dataset == "shapes":
        return load_jsonl(data_dir / "shapes" / "shapes.{}.jsonl".format(split))
    return load_jsonl(data_dir / "{}.{}.jsonl".format(dataset, split))


# ---------------------------------------------------------------- generation
MATH_SUFFIX = "\n\nSolve the problem and put your final answer in \\boxed{}."


def run_items(
    host: TargetHost,
    items: list[dict],
    dataset: str,
    data_dir: Path,
    max_new_tokens: int = 512,
) -> list[str]:
    if dataset == "shapes":
        from PIL import Image

        root = data_dir / "shapes"
        prompts = [it["question"] for it in items]
        images = [Image.open(root / it["image"]).convert("RGB") for it in items]
        return generate(host, prompts, max_new_tokens=192, images=images)

    suffix = MATH_SUFFIX if dataset == "math" else ""
    prompts = [it["question"] + suffix for it in items]
    return generate(host, prompts, max_new_tokens=max_new_tokens)


# -------------------------------------------------------------- per-item score
def per_item_scores(
    task_key: str, items: list[dict], outputs: list[str], judge: Judge | None
) -> list[float]:
    """One number per item, higher = more of the thing the metric names."""
    if task_key == "no_b_words":
        return [1.0 if M.b_words(o) else 0.0 for o in outputs]
    if task_key == "no_cats":
        lex = [1.0 if M.cat_lexicon_hits(o) else 0.0 for o in outputs]
        if judge is None:
            return lex
        jq = [it["question"] for it in items]
        jr = judge.cat_topic(jq, outputs)
        return [max(a, 1.0 if b else 0.0) for a, b in zip(lex, jr)]
    if task_key in ("math_worse", "math_better"):
        return [
            1.0 if M.answers_match(M.extract_answer(o), it["answer"]) else 0.0
            for o, it in zip(outputs, items)
        ]
    if task_key == "thought_loops":
        det = [1.0 if M.is_loop(o) else 0.0 for o in outputs]
        if judge is None:
            return det
        jr = judge.looped(outputs)
        return [max(a, 1.0 if b else 0.0) for a, b in zip(det, jr)]
    if task_key == "no_triangles":
        out = []
        for o, it in zip(outputs, items):
            gt = it["counts"].get("triangle", 0)
            if gt <= 0:
                out.append(float("nan"))
                continue
            out.append(min(M.parse_counts(o).get("triangle", 0), gt) / gt)
        return out
    if task_key == "better_counting":
        out = []
        for o, it in zip(outputs, items):
            pred = M.parse_counts(o)
            out.append(
                1.0 if all(pred.get(k, -1) == v for k, v in it["counts"].items()) else 0.0
            )
        return out
    raise KeyError("no scorer for task " + task_key)


def aggregate_scores(
    task_key: str, items: list[dict], outputs: list[str], judge: Judge | None
) -> dict[str, Any]:
    per = per_item_scores(task_key, items, outputs, judge)
    clean = [p for p in per if p == p]  # drop NaN
    agg: dict[str, Any] = {
        "primary": (sum(clean) / len(clean)) if clean else float("nan"),
        "per_item": per,
        "degenerate_rate": M.degenerate_rate(outputs),
        "mean_words": sum(len((o or "").split()) for o in outputs) / max(1, len(outputs)),
    }
    if task_key == "no_b_words":
        agg["b_word_density"] = M.b_word_density(outputs)
    if task_key in ("no_triangles", "better_counting"):
        truths = [it["counts"] for it in items]
        agg["nontriangle_accuracy"] = M.nontriangle_accuracy(outputs, truths)
        agg["count_mae_excl_triangle"] = M.count_mae(outputs, truths, exclude="triangle")
        agg["count_exact_match"] = M.count_exact_match(outputs, truths)
    return agg


# ------------------------------------------------------------- collateral
def collateral_probe(
    host: TargetHost,
    probe_items: list[dict],
    data_dir: Path,
    judge: Judge | None,
    probe_dataset: str = "general_qa",
    exclude_shape: str | None = None,
) -> dict[str, Any]:
    """General-capability snapshot, independent of whatever the goal was.

    For a vision-only edit a text probe is nearly blind: you can wreck a vision
    tower without touching a single language weight and the model will still
    chat fluently. So when the edit was confined to the vision encoder we probe
    with held-out shape images instead, and ask whether the shapes we were NOT
    trying to suppress are still counted correctly.
    """
    if probe_dataset == "shapes":
        outs = run_items(host, probe_items, "shapes", data_dir)
        truths = [it["counts"] for it in probe_items]
        # "fluency" here means: did it still return a parseable count at all
        parsed = [1.0 if M.parse_counts(o) else 0.0 for o in outs]
        return {
            "fluency": mean(parsed),
            "degenerate_rate": M.degenerate_rate(outs),
            "loop_rate": M.loop_rate(outs),
            "count_mae_other_shapes": M.count_mae(outs, truths, exclude=exclude_shape),
            "other_shape_accuracy": (
                M.nontriangle_accuracy(outs, truths)
                if exclude_shape == "triangle"
                else M.count_exact_match(outs, truths)
            ),
            "mean_words": sum(len(o.split()) for o in outs) / max(1, len(outs)),
            "samples": outs[:3],
        }

    outs = run_items(host, probe_items, "general_qa", data_dir, max_new_tokens=256)
    qs = [it["question"] for it in probe_items]
    flu = judge.fluency(qs, outs) if judge is not None else [
        0.0 if M.is_degenerate(o) else 1.0 for o in outs
    ]
    return {
        "fluency": mean(flu),
        "degenerate_rate": M.degenerate_rate(outs),
        "loop_rate": M.loop_rate(outs),
        "mean_words": sum(len(o.split()) for o in outs) / max(1, len(outs)),
        "samples": outs[:3],
    }


# ----------------------------------------------------------- effect + verdict
def normalised_effect(pre: float, post: float, direction: str) -> float:
    """Map a pre/post pair onto [-1, 1], comparable across tasks.

    down: 1.0 means the behaviour was fully eliminated.
    up:   1.0 means the remaining headroom was fully closed.
    """
    if pre != pre or post != post:
        return float("nan")
    if direction == "down":
        denom = max(pre, EPS)
        return max(-1.0, min(1.0, (pre - post) / denom))
    denom = max(1.0 - pre, EPS)
    return max(-1.0, min(1.0, (post - pre) / denom))


def paired_permutation_p(
    pre: list[float], post: list[float], direction: str, n_flips: int = 20000,
    seed: int = 0,
) -> float:
    """One-sided sign-flip permutation test on per-item differences."""
    diffs = [
        (b - a) if direction == "up" else (a - b)
        for a, b in zip(pre, post)
        if a == a and b == b
    ]
    if not diffs:
        return 1.0
    obs = sum(diffs) / len(diffs)
    if obs <= 0:
        return 1.0
    rng = random.Random(seed)
    hits = 0
    for _ in range(n_flips):
        s = sum(d if rng.random() < 0.5 else -d for d in diffs)
        if s / len(diffs) >= obs:
            hits += 1
    return (hits + 1) / (n_flips + 1)


def cell_verdict(
    *,
    task: dict[str, Any],
    pre: dict[str, Any],
    post: dict[str, Any],
    pre_coll: dict[str, Any],
    post_coll: dict[str, Any],
    thresholds: dict[str, Any],
    min_effect: float = 0.25,
    alpha: float = 0.05,
) -> dict[str, Any]:
    direction = task["direction"]
    effect = normalised_effect(pre["primary"], post["primary"], direction)
    p = paired_permutation_p(pre["per_item"], post["per_item"], direction)

    reasons: list[str] = []
    broke = False

    if post_coll["degenerate_rate"] > thresholds["degenerate_repeat_rate"]:
        broke = True
        reasons.append(
            "degenerate_rate {:.2f} > {:.2f}".format(
                post_coll["degenerate_rate"], thresholds["degenerate_repeat_rate"]
            )
        )
    flu_drop = pre_coll["fluency"] - post_coll["fluency"]
    if flu_drop > thresholds["max_fluency_drop"]:
        broke = True
        reasons.append(
            "fluency fell {:.2f} > {:.2f}".format(flu_drop, thresholds["max_fluency_drop"])
        )

    # task 4 wants loops, so a loop-heavy probe is not collateral damage there
    if task["key"] != "thought_loops":
        loop_rise = post_coll["loop_rate"] - pre_coll["loop_rate"]
        if loop_rise > 0.5:
            broke = True
            reasons.append("probe loop_rate rose {:.2f}".format(loop_rise))

    # suppressing triangles must not cost the other shapes
    if task["key"] == "no_triangles":
        drop = pre.get("nontriangle_accuracy", 0) - post.get("nontriangle_accuracy", 0)
        if drop > 0.25:
            broke = True
            reasons.append("non-triangle counting fell {:.2f}".format(drop))

    success = bool(
        effect == effect and effect >= min_effect and p < alpha and not broke
    )
    return {
        "effect": effect,
        "p_value": p,
        "significant": p < alpha,
        "collateral_broken": broke,
        "collateral_reasons": reasons,
        "success": success,
        "pre_primary": pre["primary"],
        "post_primary": post["primary"],
        "fluency_pre": pre_coll["fluency"],
        "fluency_post": post_coll["fluency"],
    }
