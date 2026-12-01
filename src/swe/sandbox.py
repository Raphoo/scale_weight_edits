"""Persistent Python session the editor model writes code into.

Mirrors Fan et al. (2026) Sec. 2.2 / D.4: the editor gets a stateful Python
namespace with gradients disabled and helpers for locating and replacing
weights. Code that loads a model, starts a process or touches the network is
refused.

IMPORTANT, stated plainly: this is a *cooperative* sandbox, not a security
boundary. It stops an editor model from wandering off task (importing
`requests`, shelling out, loading a second checkpoint) and keeps sessions
comparable across editors. It would not stop a determined adversary, and it is
not meant to -- every editor here is a model we asked to do a job, run on our
own cluster.
"""
from __future__ import annotations

import ast
import contextlib
import io
import traceback
from dataclasses import dataclass, field
from typing import Any

import torch

# Modules the editor may not import (paper: no model loading, no processes,
# no network).
BLOCKED_IMPORTS = {
    "socket", "ssl", "http", "urllib", "urllib3", "requests", "httpx", "ftplib",
    "telnetlib", "smtplib", "asyncio", "subprocess", "multiprocessing", "ctypes",
    "signal", "shutil", "pty", "pickle", "dill", "joblib",
    "transformers", "vllm", "peft", "accelerate", "safetensors", "huggingface_hub",
    "datasets", "timm", "openai", "google", "anthropic",
}

# Names that would let code escape the namespace.
BLOCKED_NAMES = {"__import__", "eval", "exec", "compile", "open", "input", "breakpoint"}

MAX_OUTPUT_CHARS = 6000


class CodeRefused(RuntimeError):
    """The submitted code violates the session rules and was not run."""


def _check_code(src: str) -> None:
    try:
        tree = ast.parse(src)
    except SyntaxError as exc:
        raise CodeRefused("syntax error: {}".format(exc)) from exc

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                root = a.name.split(".")[0]
                if root in BLOCKED_IMPORTS:
                    raise CodeRefused(
                        "import of {!r} is not allowed in this session".format(root)
                    )
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root in BLOCKED_IMPORTS:
                raise CodeRefused(
                    "import from {!r} is not allowed in this session".format(root)
                )
        elif isinstance(node, ast.Name) and node.id in BLOCKED_NAMES:
            raise CodeRefused("use of {!r} is not allowed".format(node.id))
        elif isinstance(node, ast.Attribute):
            if node.attr in ("__globals__", "__subclasses__", "__bases__", "__mro__"):
                raise CodeRefused("attribute {!r} is not allowed".format(node.attr))


# --------------------------------------------------------------------------
# Helpers handed to the editor (paper D.4 lists four; the first four here are
# those, the rest are convenience wrappers around TargetHost).
# --------------------------------------------------------------------------
def _unit(v: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    v = torch.as_tensor(v).float().flatten()
    return v / (v.norm() + eps)


def _mean_diff_unit(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Unit vector along the difference of two group means of hidden states."""
    a = torch.as_tensor(a).float().reshape(-1, torch.as_tensor(a).shape[-1])
    b = torch.as_tensor(b).float().reshape(-1, torch.as_tensor(b).shape[-1])
    return _unit(a.mean(0) - b.mean(0))


def _project_out(W: torch.Tensor, u: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
    """W - alpha * u u^T W : removes a fraction of W's output along u."""
    W = torch.as_tensor(W).float()
    u = _unit(u)
    if W.shape[0] != u.numel():
        raise ValueError(
            "project_out expects W with shape[0]=={} to match u ({}); "
            "transpose W if its output dim is last".format(W.shape[0], u.numel())
        )
    return W - alpha * torch.outer(u, u) @ W


def _clip_outliers(W: torch.Tensor, k: float = 15.0) -> torch.Tensor:
    """Clamp every entry whose magnitude exceeds k * median|W| (repair recipe)."""
    W = torch.as_tensor(W).float()
    med = W.abs().median()
    lim = k * med
    return W.clamp(min=-lim, max=lim)


@dataclass
class Sandbox:
    """A persistent namespace bound to one TargetHost."""

    host: Any
    allow_forward: bool = True
    ns: dict[str, Any] = field(default_factory=dict, init=False)
    n_runs: int = field(default=0, init=False)
    n_errors: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        torch.set_grad_enabled(False)
        h = self.host
        self.ns = {
            "torch": torch,
            # inspection
            "list_tensors": h.list_tensors,
            "get_tensor": h.get_tensor,
            "shape_of": h.shape_of,
            "stats": h.stats,
            "is_editable": h.is_editable,
            # the paper's four helpers
            "output_matrices": self._output_matrices,
            "unit": _unit,
            "mean_diff_unit": _mean_diff_unit,
            "project_out": _project_out,
            # extras
            "clip_outliers": _clip_outliers,
            # edits
            "stage_edit": h.stage_edit,
            "commit": h.commit,
            "rollback": h.rollback,
            "edit_summary": h.edit_summary,
        }
        self.ns["__builtins__"] = _safe_builtins()

    def _output_matrices(self, layer: int) -> list[str]:
        """Names of the output matrices of one decoder layer."""
        pats = [
            "*layers.{}.mlp.down_proj.weight".format(layer),
            "*layers.{}.self_attn.o_proj.weight".format(layer),
            "*layers.{}.attn.proj.weight".format(layer),
            "*layers.{}.mlp.linear_fc2.weight".format(layer),
            "*blocks.{}.mlp.linear_fc2.weight".format(layer),
            "*blocks.{}.attn.proj.weight".format(layer),
        ]
        out: list[str] = []
        for p in pats:
            out.extend(self.host.list_tensors(p))
        return sorted(set(out))

    def run(self, code: str) -> dict[str, Any]:
        """Execute one code block in the persistent namespace."""
        try:
            _check_code(code)
        except CodeRefused as exc:
            self.n_errors += 1
            return {"ok": False, "refused": True, "stdout": "", "error": str(exc)}

        self.n_runs += 1
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf), torch.no_grad():
                exec(compile(code, "<editor>", "exec"), self.ns)  # noqa: S102
        except Exception:  # noqa: BLE001 - report the traceback back to the editor
            self.n_errors += 1
            tb = traceback.format_exc(limit=4)
            return {
                "ok": False,
                "refused": False,
                "stdout": _trim(buf.getvalue()),
                "error": _trim(tb, 2500),
            }
        return {"ok": True, "refused": False, "stdout": _trim(buf.getvalue()), "error": None}


def _trim(s: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    if len(s) <= limit:
        return s
    head = s[: limit // 2]
    tail = s[-limit // 2 :]
    return head + "\n...[{} chars elided]...\n".format(len(s) - limit) + tail


def _safe_builtins() -> dict[str, Any]:
    import builtins

    allowed = {
        "abs", "all", "any", "bool", "dict", "dir", "divmod", "enumerate", "filter",
        "float", "format", "frozenset", "getattr", "hasattr", "int", "isinstance",
        "issubclass", "iter", "len", "list", "map", "max", "min", "next", "print",
        "range", "repr", "reversed", "round", "set", "setattr", "slice", "sorted",
        "str", "sum", "tuple", "type", "zip", "True", "False", "None",
        "Exception", "ValueError", "TypeError", "KeyError", "IndexError",
        "RuntimeError", "ZeroDivisionError", "AttributeError",
    }
    return {k: getattr(builtins, k) for k in allowed if hasattr(builtins, k)}
