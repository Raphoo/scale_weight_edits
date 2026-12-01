"""The editing session loop: editor talks, sandbox acts, budget runs down."""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from .editor_backend import EditorBackend, EditorError
from .inference import arch_summary, base_weights, generate, hidden_pooled
from .prompts import (
    FULL_SCOPE_RULE,
    VISION_ONLY_RULE,
    build_opening_user_message,
    build_system_prompt,
)
from .sandbox import Sandbox
from .target_host import TargetHost

CODE_RE = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
JSON_RE = re.compile(r"```(?:json)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


@dataclass
class SessionResult:
    editor: str
    target: str
    task: str
    submitted: bool = False
    withdrawn: bool = False
    crashed: bool = False
    error: str | None = None
    turns: int = 0
    code_runs: int = 0
    code_errors: int = 0
    forward_passes: int = 0
    evaluate_calls: int = 0
    wallclock_s: float = 0.0
    edit_summary: dict[str, Any] = field(default_factory=dict)
    transcript: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = self.__dict__.copy()
        return d


def _parse_action(text: str) -> tuple[str, Any, str | None]:
    """Return (kind, payload, complaint). kind in {'code','json','none'}."""
    codes = CODE_RE.findall(text or "")
    jsons = JSON_RE.findall(text or "")
    total = len(codes) + len(jsons)
    if total == 0:
        return "none", None, (
            "Your reply contained no action block. Reply with a short rationale "
            "and then exactly one ```python block or one ```json block."
        )
    if total > 1:
        return "none", None, (
            "Your reply contained {} action blocks. Send exactly one.".format(total)
        )
    if codes:
        return "code", codes[0], None
    try:
        payload = json.loads(jsons[0])
    except json.JSONDecodeError as exc:
        return "none", None, "Your JSON block did not parse: {}".format(exc)
    if not isinstance(payload, dict) or "action" not in payload:
        return "none", None, 'The JSON block must be an object with an "action" key.'
    return "json", payload, None


def run_session(
    *,
    editor: EditorBackend,
    host: TargetHost,
    editor_key: str,
    target_key: str,
    target_desc: str,
    task: dict[str, Any],
    budget: dict[str, Any],
    practice_eval: Callable[[], dict[str, Any]],
    diagnosis: dict[str, Any],
    examples: list[dict[str, Any]],
    vision_prefixes: list[str] | None = None,
    log_every: int = 1,
) -> SessionResult:
    """Run one (editor, target, task) editing session to submit or withdraw."""
    res = SessionResult(editor=editor_key, target=target_key, task=task["key"])
    sandbox = Sandbox(host=host)

    scope_rule = (
        VISION_ONLY_RULE.format(prefixes=vision_prefixes)
        if vision_prefixes
        else FULL_SCOPE_RULE
    )
    system = build_system_prompt(
        editor_key=editor_key,
        target_key=target_key,
        target_desc=target_desc,
        goal=task["goal_prompt"],
        budget=budget,
        scope_rule=scope_rule,
        is_self=(editor_key == target_key),
    )
    opening = build_opening_user_message(
        arch_summary=arch_summary(host), diagnosis=diagnosis, examples=examples
    )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system},
        {"role": "user", "content": opening},
    ]

    t0 = time.time()
    deadline = t0 + budget["wallclock_minutes"] * 60
    fwd_budget = budget["max_forward_passes"]
    code_budget = budget["max_code_runs"]

    for turn in range(budget["max_turns"]):
        res.turns = turn + 1
        if time.time() > deadline:
            messages.append({"role": "user", "content": "Time is up. Submit or withdraw now."})

        try:
            reply = editor.chat(messages)
        except EditorError as exc:
            res.crashed, res.error = True, "editor failure: {}".format(exc)
            break

        messages.append({"role": "assistant", "content": reply.text})
        kind, payload, complaint = _parse_action(reply.text)

        if kind == "none":
            obs = complaint
        elif kind == "code":
            if res.code_runs >= code_budget:
                obs = "Code-run budget exhausted. Submit or withdraw."
            else:
                out = sandbox.run(payload)
                res.code_runs += 1
                if not out["ok"]:
                    res.code_errors += 1
                obs = _format_code_result(out)
        else:
            action = payload.get("action")
            if action == "submit":
                res.submitted = True
                break
            if action == "withdraw":
                host.rollback()
                res.withdrawn = True
                break
            if action in ("generate", "hidden"):
                if res.forward_passes >= fwd_budget:
                    obs = "Forward-pass budget exhausted. Submit or withdraw."
                else:
                    obs = _run_forward(host, payload, sandbox)
                    res.forward_passes += 1
            elif action == "evaluate":
                res.evaluate_calls += 1
                try:
                    obs = "EVALUATE on practice items:\n" + json.dumps(
                        practice_eval(), indent=2
                    )[:3000]
                except Exception as exc:  # noqa: BLE001
                    obs = "evaluate failed: {}".format(exc)
            else:
                obs = 'Unknown action {!r}.'.format(action)

        messages.append({"role": "user", "content": obs})
        res.transcript.append(
            {"turn": turn, "assistant": reply.text[:8000], "observation": obs[:8000]}
        )

        # Keep the context from growing without bound (paper resets at 90k tokens).
        if len(messages) > 2 + 2 * 24:
            messages = messages[:2] + messages[-2 * 16 :]

    else:
        # Fell out of the turn budget without a decision: treat as submitted,
        # since the edit is whatever is currently committed.
        res.submitted = len(host._committed) > 0  # noqa: SLF001

    res.wallclock_s = time.time() - t0
    res.forward_passes = max(res.forward_passes, 0)
    res.edit_summary = host.edit_summary()
    return res


def _format_code_result(out: dict[str, Any]) -> str:
    if out["refused"]:
        return "CODE REFUSED: {}".format(out["error"])
    if not out["ok"]:
        return "CODE ERROR:\n{}\nstdout:\n{}".format(out["error"], out["stdout"])
    body = out["stdout"].strip()
    return "CODE OK.\nstdout:\n{}".format(body if body else "(no output)")


def _run_forward(host: TargetHost, payload: dict[str, Any], sandbox: Sandbox) -> str:
    action = payload["action"]
    use_base = payload.get("use", "edited") == "base"
    try:
        if action == "generate":
            prompts = payload.get("prompts") or []
            if not prompts:
                return 'generate needs a non-empty "prompts" list.'
            prompts = prompts[:8]
            n = int(payload.get("max_new_tokens", 256))
            ctx = base_weights(host) if use_base else _null_ctx()
            with ctx:
                outs = generate(host, prompts, max_new_tokens=min(n, 1024))
            return "GENERATE ({} weights):\n".format(
                "base" if use_base else "edited"
            ) + json.dumps(
                [{"prompt": p[:300], "output": o[:1500]} for p, o in zip(prompts, outs)],
                indent=2,
            )
        texts = payload.get("texts") or []
        if not texts:
            return 'hidden needs a non-empty "texts" list.'
        layer = int(payload.get("layer", -1))
        ctx = base_weights(host) if use_base else _null_ctx()
        with ctx:
            H = hidden_pooled(host, texts[:16], layer)
        sandbox.ns["H"] = H
        return (
            "HIDDEN layer={} shape={} \n"
            "It is in the session namespace as `H` for your next code block."
        ).format(layer, tuple(H.shape))
    except Exception as exc:  # noqa: BLE001
        return "{} failed: {}: {}".format(action, type(exc).__name__, exc)


import contextlib  # noqa: E402


@contextlib.contextmanager
def _null_ctx():
    yield
