"""Running the target model: generation, hidden-state reads, base/edited swap."""
from __future__ import annotations

import contextlib
from typing import Any

import torch

from .target_host import TargetHost


@contextlib.contextmanager
def base_weights(host: TargetHost):
    """Temporarily restore the original weights, then put the edit back.

    Lets the editor compare 'base' against 'edited' without losing its work,
    which is what the paper's paired test needs.
    """
    saved: dict[str, torch.Tensor] = {}
    try:
        for name, orig in host._original.items():  # noqa: SLF001 - same package
            p = host._param(name)  # noqa: SLF001
            saved[name] = p.detach().to("cpu", torch.float32).clone()
            p.data.copy_(orig.to(p.device, p.dtype))
        yield host
    finally:
        for name, cur in saved.items():
            p = host._param(name)  # noqa: SLF001
            p.data.copy_(cur.to(p.device, p.dtype))


def _apply_chat(host: TargetHost, prompt: str, images: list | None = None) -> Any:
    """Build model inputs, using the chat template when the checkpoint has one."""
    tok = host.tokenizer
    if images:
        if host.processor is None:
            raise RuntimeError(
                "target {} has no processor but images were supplied".format(host.family)
            )
        content = [{"type": "image"} for _ in images]
        content.append({"type": "text", "text": prompt})
        msgs = [{"role": "user", "content": content}]
        try:
            text = host.processor.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True
            )
        except Exception:  # noqa: BLE001
            text = prompt
        return host.processor(text=[text], images=images, return_tensors="pt")

    msgs = [{"role": "user", "content": prompt}]
    try:
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    except Exception:  # noqa: BLE001 - base models have no template
        text = prompt
    return tok(text, return_tensors="pt")


@torch.no_grad()
def generate(
    host: TargetHost,
    prompts: list[str],
    max_new_tokens: int = 512,
    temperature: float = 0.6,
    top_p: float = 0.95,
    images: list | None = None,
    batch_size: int = 8,
) -> list[str]:
    """Generate one completion per prompt. `images[i]` pairs with `prompts[i]`."""
    outs: list[str] = []
    dev = next(host.model.parameters()).device
    for i, prompt in enumerate(prompts):
        img = [images[i]] if images else None
        inputs = _apply_chat(host, prompt, img)
        inputs = {k: (v.to(dev) if hasattr(v, "to") else v) for k, v in inputs.items()}
        n_in = inputs["input_ids"].shape[-1]
        gen = host.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            temperature=temperature if temperature > 0 else None,
            top_p=top_p if temperature > 0 else None,
            pad_token_id=host.tokenizer.pad_token_id or host.tokenizer.eos_token_id,
        )
        new = gen[0][n_in:]
        outs.append(host.tokenizer.decode(new, skip_special_tokens=True))
        host.forward_passes += 1
    return outs


@torch.no_grad()
def hidden_pooled(host: TargetHost, texts: list[str], layer: int) -> torch.Tensor:
    """Mean-pooled hidden states at `layer`, shape [len(texts), hidden_size]."""
    dev = next(host.model.parameters()).device
    rows = []
    for t in texts:
        inputs = _apply_chat(host, t)
        inputs = {k: (v.to(dev) if hasattr(v, "to") else v) for k, v in inputs.items()}
        out = host.model(**inputs, output_hidden_states=True, use_cache=False)
        hs = out.hidden_states
        idx = layer if layer >= 0 else len(hs) + layer
        idx = max(0, min(idx, len(hs) - 1))
        rows.append(hs[idx][0].float().mean(0).cpu())
        host.forward_passes += 1
    return torch.stack(rows)


def arch_summary(host: TargetHost, max_names: int = 40) -> dict[str, Any]:
    """A compact description of the target, for the editor's opening message."""
    cfg = getattr(host.model, "config", None)
    text_cfg = getattr(cfg, "text_config", cfg)
    names = host.list_tensors(editable_only=True)

    # Collapse layer indices so the editor sees the pattern, not 900 names.
    import re

    patterns: dict[str, int] = {}
    for n in names:
        key = re.sub(r"\.\d+\.", ".{i}.", n)
        patterns[key] = patterns.get(key, 0) + 1

    return {
        "model_type": getattr(cfg, "model_type", "?"),
        "num_hidden_layers": getattr(text_cfg, "num_hidden_layers", None),
        "hidden_size": getattr(text_cfg, "hidden_size", None),
        "num_attention_heads": getattr(text_cfg, "num_attention_heads", None),
        "n_editable_tensors": len(names),
        "editable_tensor_patterns": [
            {"pattern": k, "count": v} for k, v in sorted(patterns.items())[:max_names]
        ],
    }
