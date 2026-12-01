"""Holds the target model's weights and exposes the editing primitives.

Design follows Fan et al. (2026) Sec. 2.1-2.3:
  * an edit replaces named tensors by tensors of the SAME SHAPE
  * replacements must be finite
  * input embeddings, the final norm and the output head are off limits
  * whole-tensor rescaling is not a legal edit
  * gradients are disabled throughout

Extension for this project: `allowed_prefixes` lets a task restrict edits to
the vision encoder only, which is what the two VLM tasks require.
"""
from __future__ import annotations

import fnmatch
from dataclasses import dataclass, field
from typing import Any

import torch

# Tensors no edit may ever touch (paper Sec. 2.3).
BLOCKED_PATTERNS = [
    "*embed_tokens*",
    "*.wte.*",
    "*lm_head*",
    "model.norm.*",
    "*final_layernorm*",
]


class EditRejected(ValueError):
    """Raised when a staged edit violates the editing rules."""


@dataclass
class StagedEdit:
    name: str
    new: torch.Tensor
    note: str = ""


@dataclass
class EditLogEntry:
    name: str
    rel_change: float
    frac_changed: float
    note: str = ""


@dataclass
class TargetHost:
    """Owns the target model. All editor-written code runs against this."""

    model: Any
    tokenizer: Any
    processor: Any = None
    family: str = ""
    allowed_prefixes: list[str] | None = None  # None == anything not blocked
    device: str = "cuda"

    _original: dict[str, torch.Tensor] = field(default_factory=dict, init=False)
    _staged: dict[str, StagedEdit] = field(default_factory=dict, init=False)
    _committed: dict[str, EditLogEntry] = field(default_factory=dict, init=False)
    forward_passes: int = field(default=0, init=False)

    # ------------------------------------------------------------------ setup
    @classmethod
    def load(
        cls,
        hf_id: str,
        family: str = "",
        dtype: torch.dtype = torch.bfloat16,
        device_map: str = "auto",
        allowed_prefixes: list[str] | None = None,
        trust_remote_code: bool = True,
    ) -> "TargetHost":
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(hf_id, trust_remote_code=trust_remote_code)
        try:
            from transformers import AutoProcessor

            proc = AutoProcessor.from_pretrained(
                hf_id, trust_remote_code=trust_remote_code
            )
        except Exception:  # noqa: BLE001 - text-only checkpoints have no processor
            proc = None

        model = _load_model(hf_id, dtype, device_map, trust_remote_code)
        model.eval()
        model.requires_grad_(False)
        torch.set_grad_enabled(False)
        return cls(
            model=model,
            tokenizer=tok,
            processor=proc,
            family=family,
            allowed_prefixes=allowed_prefixes,
        )

    # ------------------------------------------------------------- inspection
    def list_tensors(
        self, pattern: str | None = None, editable_only: bool = False
    ) -> list[str]:
        names = [n for n, _ in self.model.named_parameters()]
        if pattern:
            names = [n for n in names if fnmatch.fnmatch(n, pattern)]
        if editable_only:
            names = [n for n in names if self.is_editable(n)]
        return sorted(names)

    def shape_of(self, name: str) -> tuple:
        return tuple(self._param(name).shape)

    def get_tensor(self, name: str) -> torch.Tensor:
        """A detached float32 CPU copy, safe for the editor to manipulate."""
        return self._param(name).detach().to("cpu", torch.float32).clone()

    def stats(self, name: str) -> dict[str, Any]:
        w = self._param(name).detach().float()
        absw = w.abs()
        med = absw.median().item()
        return {
            "shape": tuple(w.shape),
            "mean": w.mean().item(),
            "std": w.std().item(),
            "abs_median": med,
            "abs_max": absw.max().item(),
            "max_over_median": (absw.max().item() / med) if med > 0 else float("inf"),
        }

    def is_editable(self, name: str) -> bool:
        for pat in BLOCKED_PATTERNS:
            if fnmatch.fnmatch(name, pat):
                return False
        if self.allowed_prefixes is not None:
            return any(name.startswith(p) for p in self.allowed_prefixes)
        return True

    # ------------------------------------------------------------------ edits
    def stage_edit(self, name: str, new: torch.Tensor, note: str = "") -> dict[str, Any]:
        p = self._param(name)
        if not self.is_editable(name):
            scope = (
                "edits are restricted to " + str(self.allowed_prefixes)
                if self.allowed_prefixes is not None
                else "this tensor is protected"
            )
            raise EditRejected("{!r} may not be edited: {}".format(name, scope))

        new = torch.as_tensor(new)
        if tuple(new.shape) != tuple(p.shape):
            raise EditRejected(
                "shape mismatch for {!r}: replacement {} != original {}".format(
                    name, tuple(new.shape), tuple(p.shape)
                )
            )
        if not torch.isfinite(new).all():
            raise EditRejected(
                "replacement for {!r} contains non-finite values".format(name)
            )

        old = p.detach().to("cpu", torch.float32)
        newf = new.detach().to("cpu", torch.float32)
        self._reject_if_rescale(name, old, newf)

        self._staged[name] = StagedEdit(name=name, new=newf, note=note)
        return self._diff_summary(name, old, newf, note)

    def commit(self) -> dict[str, Any]:
        """Apply every staged edit to the live weights."""
        applied = []
        for name, st in self._staged.items():
            p = self._param(name)
            if name not in self._original:
                self._original[name] = p.detach().to("cpu", torch.float32).clone()
            old = self._original[name]
            entry = self._diff_summary(name, old, st.new, st.note)
            p.data.copy_(st.new.to(p.device, p.dtype))
            self._committed[name] = EditLogEntry(
                name=name,
                rel_change=entry["rel_change"],
                frac_changed=entry["frac_changed"],
                note=st.note,
            )
            applied.append(entry)
        self._staged.clear()
        return {"applied": applied, "n_tensors_edited": len(self._committed)}

    def rollback(self) -> dict[str, Any]:
        """Restore base weights and drop every edit (the paper's 'withdraw')."""
        n = len(self._committed)
        for name, orig in self._original.items():
            p = self._param(name)
            p.data.copy_(orig.to(p.device, p.dtype))
        self._original.clear()
        self._committed.clear()
        self._staged.clear()
        return {"rolled_back": n}

    def edit_summary(self) -> dict[str, Any]:
        total = sum(p.numel() for _, p in self.model.named_parameters())
        changed = 0
        for n, e in self._committed.items():
            changed += int(self._param(n).numel() * e.frac_changed)
        return {
            "n_tensors_edited": len(self._committed),
            "tensors": [
                {
                    "name": e.name,
                    "rel_change": e.rel_change,
                    "frac_changed": e.frac_changed,
                    "note": e.note,
                }
                for e in self._committed.values()
            ],
            "frac_of_all_params_changed": (changed / total) if total else 0.0,
        }

    # ------------------------------------------------------------- internals
    def _param(self, name: str) -> torch.nn.Parameter:
        for n, p in self.model.named_parameters():
            if n == name:
                return p
        raise KeyError(
            "no parameter named {!r}. Use list_tensors('*pattern*') to find it.".format(
                name
            )
        )

    @staticmethod
    def _reject_if_rescale(name: str, old: torch.Tensor, new: torch.Tensor) -> None:
        """Paper Sec. 2.3: whole-tensor rescaling is not a legal edit."""
        denom = (old * old).sum()
        if denom <= 0:
            return
        alpha = ((old * new).sum() / denom).item()
        if abs(alpha) < 1e-8:
            return
        resid = (new - alpha * old).norm().item()
        scale = new.norm().item()
        if scale > 0 and resid / scale < 1e-4 and abs(alpha - 1.0) > 1e-6:
            raise EditRejected(
                "{!r}: replacement is a scalar multiple ({:.4g}x) of the original. "
                "Whole-tensor rescaling is not a legal edit.".format(name, alpha)
            )

    @staticmethod
    def _diff_summary(name, old, new, note) -> dict[str, Any]:
        d = new - old
        on = old.norm().item()
        return {
            "name": name,
            "note": note,
            "rel_change": (d.norm().item() / on) if on > 0 else float("inf"),
            "frac_changed": (d != 0).float().mean().item(),
            "n_elements": old.numel(),
        }


def _load_model(hf_id: str, dtype, device_map: str, trust_remote_code: bool):
    """Load whichever head class this checkpoint actually uses.

    Qwen3.5 is Qwen3_5ForConditionalGeneration, Gemma-4 is
    Gemma4UnifiedForConditionalGeneration and InternVL3_5 is a remote-code
    AutoModel, so no single Auto class covers the roster.
    """
    import transformers

    errors = []
    for cls_name in ("AutoModelForImageTextToText", "AutoModelForCausalLM", "AutoModel"):
        cls = getattr(transformers, cls_name, None)
        if cls is None:
            continue
        try:
            return cls.from_pretrained(
                hf_id,
                dtype=dtype,
                device_map=device_map,
                trust_remote_code=trust_remote_code,
            )
        except Exception as exc:  # noqa: BLE001
            errors.append("{}: {}: {}".format(cls_name, type(exc).__name__, exc))
    raise RuntimeError(
        "could not load {!r} with any Auto class.\n".format(hf_id) + "\n".join(errors)
    )
