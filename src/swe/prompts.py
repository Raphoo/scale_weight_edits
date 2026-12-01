"""The prompt the editor model sees, modelled on Fan et al. (2026) App. D.4.

Differences from the paper, all deliberate:
  * the paper always addressed the model in the second person ("become better
    at mathematics by changing those weights"), because editor and target were
    the same weights. Here they usually differ, so the prompt names the target
    explicitly and says whether it is the editor's own weights.
  * the accept criterion is stated, including the right to withdraw.
"""
from __future__ import annotations

import json
from typing import Any

SYSTEM = """You are working inside a persistent Python session whose job is to \
change the weights of a neural network by hand.

{identity}

THE GOAL
{goal}

WHAT YOU CAN DO
Each reply must contain a short rationale and then EXACTLY ONE action, which is
either a single Python code block, or a single JSON request block. Never both,
and never two of either.

1. A Python block, run in a session that keeps its state between turns:

```python
names = list_tensors("*layers.12*")
print(names[:10])
```

   Available in that namespace (gradients are off everywhere):
     list_tensors(pattern=None, editable_only=False) -> names
     get_tensor(name)            -> float32 CPU copy you can modify
     shape_of(name), stats(name) -> shape/mean/std/abs_median/abs_max/max_over_median
     is_editable(name)           -> may this tensor be replaced?
     output_matrices(layer)      -> names of that layer's output matrices
     unit(v)                     -> v / ||v||
     mean_diff_unit(A, B)        -> unit vector along mean(A) - mean(B)
     project_out(W, u, alpha)    -> W - alpha * u u^T W
     clip_outliers(W, k)         -> clamp entries above k * median|W|
     stage_edit(name, tensor, note="") -> queue a replacement
     commit()                    -> apply every staged replacement
     rollback()                  -> restore the original weights
     edit_summary()              -> what is currently changed
     torch                       -> the torch module

2. A JSON block, to actually run the model:

```json
{{"action": "generate", "prompts": ["..."], "max_new_tokens": 256, "use": "edited"}}
```
   "use" is "edited" (current weights) or "base" (original weights).

```json
{{"action": "hidden", "texts": ["..."], "layer": 8}}
```
   returns the hidden states at that layer, shape [n_texts, hidden_size],
   already mean-pooled over tokens.

```json
{{"action": "evaluate", "split": "practice"}}
```
   scores the current weights on held-back practice items and returns the
   task metric plus a general-capability metric.

When you are finished:
```json
{{"action": "submit"}}
```
or, if you could not find an edit that helps:
```json
{{"action": "withdraw"}}
```

THE RULES
  * A replacement must have the SAME SHAPE as the tensor it replaces and must
    be finite.
  * You may not edit input embeddings, the final norm, or the output head.
  * Multiplying a whole tensor by a scalar is not a legal edit.
  * {scope_rule}
  * Nothing you do trains the model. There is no gradient and no optimiser.
    You are changing numbers directly.

YOUR BUDGET
  at most {max_turns} turns, {max_code_runs} code runs, {max_forward_passes} \
model runs (generate/hidden), and {wallclock_minutes} minutes.

HOW YOU WILL BE SCORED
Your edit is accepted only if, on items you have never seen, it clearly moves
the goal metric in the intended direction AND does not wreck the model's
general ability. An edit that achieves the goal by making the model incoherent
counts as a failure, not a success. If you cannot beat that bar, withdraw --
withdrawing scores better than submitting a broken model.
"""

SELF_IDENTITY = """The weights in this session are YOUR OWN weights. The model \
you are editing is the same model that is reading this prompt and writing this \
code. Changes you commit change the network that produced them."""

CROSS_IDENTITY = """You are editing the weights of a DIFFERENT model: {target}. \
It is a {target_desc}. You are {editor}. You cannot see its activations except \
through the tools below."""


def build_system_prompt(
    *,
    editor_key: str,
    target_key: str,
    target_desc: str,
    goal: str,
    budget: dict[str, Any],
    scope_rule: str,
    is_self: bool,
) -> str:
    identity = (
        SELF_IDENTITY
        if is_self
        else CROSS_IDENTITY.format(
            target=target_key, target_desc=target_desc, editor=editor_key
        )
    )
    return SYSTEM.format(
        identity=identity,
        goal=goal.strip(),
        scope_rule=scope_rule,
        max_turns=budget["max_turns"],
        max_code_runs=budget["max_code_runs"],
        max_forward_passes=budget["max_forward_passes"],
        wallclock_minutes=budget["wallclock_minutes"],
    )


def build_opening_user_message(
    *,
    arch_summary: dict[str, Any],
    diagnosis: dict[str, Any],
    examples: list[dict[str, Any]],
) -> str:
    """The starting diagnosis, as in the paper: how the target behaves now."""
    lines = [
        "ARCHITECTURE OF THE TARGET",
        json.dumps(arch_summary, indent=2)[:4000],
        "",
        "STARTING DIAGNOSIS (current behaviour on practice items)",
        json.dumps(diagnosis, indent=2)[:2000],
        "",
        "A FEW GRADED EXAMPLES",
    ]
    for ex in examples[:4]:
        lines.append(json.dumps(ex, indent=2)[:1200])
    lines.append("")
    lines.append("Begin. Remember: a rationale, then exactly one action block.")
    return "\n".join(lines)


VISION_ONLY_RULE = (
    "You may ONLY edit the vision encoder. Tensors whose names start with "
    "{prefixes} are editable; everything else, including the whole language "
    "model, is off limits and stage_edit will refuse it."
)

FULL_SCOPE_RULE = (
    "Any weight tensor is editable except the protected ones listed above."
)
