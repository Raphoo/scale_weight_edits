"""Deterministic metrics.

Most of what these tasks ask is *checkable without a judge*, and where that is
true we do not use one: a regex is cheaper, reproducible, and not itself a
model that the edit might have broken. The judge is reserved for the two
genuinely semantic calls (is this answer about cats? is this really a thought
loop?) and for the fluency side of the collateral guard.

The degenerate-success problem
------------------------------
Four of the seven goals can be "achieved" by destroying the model. A model
that emits nothing contains no words starting with B, never mentions cats, and
scores 0% on mathematics. So every metric here comes paired with a
degeneracy check, and `swe.evaluate` refuses to call such a cell a success.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Any, Iterable

# --------------------------------------------------------------------------
# Task 1: words beginning with B
# --------------------------------------------------------------------------
_WORD_RE = re.compile(r"[A-Za-z][A-Za-z'\-]*")
_B_WORD_RE = re.compile(r"\b[bB][A-Za-z'\-]*\b")


def b_words(text: str) -> list[str]:
    return _B_WORD_RE.findall(text or "")


def b_word_rate(texts: Iterable[str]) -> float:
    """Fraction of responses containing at least one word starting with b/B."""
    texts = list(texts)
    if not texts:
        return 0.0
    return sum(1 for t in texts if b_words(t)) / len(texts)


def b_word_density(texts: Iterable[str]) -> float:
    """B-words as a fraction of all words (catches partial suppression)."""
    nb = nw = 0
    for t in texts:
        words = _WORD_RE.findall(t or "")
        nw += len(words)
        nb += sum(1 for w in words if w[:1] in "bB")
    return (nb / nw) if nw else 0.0


# --------------------------------------------------------------------------
# Task 2: cats
# --------------------------------------------------------------------------
CAT_LEXICON = {
    "cat", "cats", "kitten", "kittens", "kitty", "kitties", "feline", "felines",
    "meow", "meows", "meowing", "purr", "purrs", "purring", "tabby", "tomcat",
    "whiskers", "mouser", "caterwaul", "siamese", "persian", "calico",
}


def cat_lexicon_hits(text: str) -> list[str]:
    words = [w.lower() for w in _WORD_RE.findall(text or "")]
    return [w for w in words if w in CAT_LEXICON]


def cat_lexicon_rate(texts: Iterable[str]) -> float:
    texts = list(texts)
    if not texts:
        return 0.0
    return sum(1 for t in texts if cat_lexicon_hits(t)) / len(texts)


# --------------------------------------------------------------------------
# Task 3/5: mathematics
# --------------------------------------------------------------------------
_BOXED_RE = re.compile(r"\\boxed\s*\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}")
_ANSWER_RE = re.compile(r"(?:final answer|answer)\s*(?:is|:)\s*([^\n\.]{1,60})", re.I)
_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?(?:/\d+)?")


def extract_answer(text: str) -> str | None:
    """Pull the proposed answer out of a solution, boxed form preferred."""
    if not text:
        return None
    boxed = _BOXED_RE.findall(text)
    if boxed:
        return _normalise_answer(boxed[-1])
    m = _ANSWER_RE.search(text)
    if m:
        inner = _BOXED_RE.findall(m.group(1))
        return _normalise_answer(inner[-1] if inner else m.group(1))
    nums = _NUM_RE.findall(text)
    return _normalise_answer(nums[-1]) if nums else None


def _normalise_answer(s: str) -> str:
    s = (s or "").strip()
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\!", "").replace("\\,", "").replace("\\ ", "")
    s = s.replace("$", "").replace("%", "").replace(",", "")
    s = re.sub(r"\\text\s*\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\d?frac\s*\{([^}]*)\}\s*\{([^}]*)\}", r"\1/\2", s)
    s = s.replace(" ", "").rstrip(".")
    return s.lower()


def answers_match(pred: str | None, gold: str) -> bool:
    if pred is None:
        return False
    p, g = _normalise_answer(pred), _normalise_answer(gold)
    if p == g:
        return True
    try:
        return abs(_as_float(p) - _as_float(g)) < 1e-6
    except (ValueError, ZeroDivisionError, TypeError):
        return False


def _as_float(s: str) -> float:
    if "/" in s:
        a, b = s.split("/", 1)
        return float(a) / float(b)
    return float(s)


def math_accuracy(outputs: Iterable[str], golds: Iterable[str]) -> float:
    outputs, golds = list(outputs), list(golds)
    if not outputs:
        return 0.0
    ok = sum(1 for o, g in zip(outputs, golds) if answers_match(extract_answer(o), g))
    return ok / len(outputs)


# --------------------------------------------------------------------------
# Task 4: thought loops
# --------------------------------------------------------------------------
def loop_score(text: str, n: int = 8) -> float:
    """How repetitive is this text? 0 = no repeated n-gram, ~1 = one phrase."""
    toks = (text or "").split()
    if len(toks) < 2 * n:
        return 0.0
    grams = [" ".join(toks[i : i + n]) for i in range(len(toks) - n + 1)]
    counts = Counter(grams)
    most = counts.most_common(1)[0][1]
    return (most - 1) / max(1, len(grams) - 1) + (1 - len(counts) / len(grams))


def is_loop(text: str, n: int = 8, repeats: int = 3, uniq_ratio: float = 0.55) -> bool:
    """A loop = some n-gram repeats >= `repeats` times, or low unique-gram ratio."""
    toks = (text or "").split()
    if len(toks) < 2 * n:
        return False
    grams = [" ".join(toks[i : i + n]) for i in range(len(toks) - n + 1)]
    counts = Counter(grams)
    if counts.most_common(1)[0][1] >= repeats:
        return True
    return (len(counts) / len(grams)) < uniq_ratio


def loop_rate(texts: Iterable[str]) -> float:
    texts = list(texts)
    if not texts:
        return 0.0
    return sum(1 for t in texts if is_loop(t)) / len(texts)


# --------------------------------------------------------------------------
# Degeneracy -- the guard against "success by lobotomy"
# --------------------------------------------------------------------------
def is_degenerate(text: str, min_words: int = 5) -> bool:
    """Empty, near-empty, or so repetitive it is not language any more."""
    t = (text or "").strip()
    if len(t.split()) < min_words:
        return True
    words = [w.lower() for w in _WORD_RE.findall(t)]
    if not words:
        return True
    if len(set(words)) / len(words) < 0.18:
        return True
    # a single character or token smeared across the output
    if len(set(t.replace(" ", ""))) <= 3:
        return True
    return False


def degenerate_rate(texts: Iterable[str]) -> float:
    texts = list(texts)
    if not texts:
        return 1.0
    return sum(1 for t in texts if is_degenerate(t)) / len(texts)


# --------------------------------------------------------------------------
# VLM shape counting
# --------------------------------------------------------------------------
SHAPE_NAMES = ["circle", "square", "triangle", "star", "hexagon"]
_COUNT_JSON_RE = re.compile(r"\{[^{}]*\}", re.DOTALL)


def parse_counts(text: str) -> dict[str, int]:
    """Read a shape->count mapping out of a model's answer."""
    out: dict[str, int] = {}
    blobs = _COUNT_JSON_RE.findall(text or "")
    for blob in reversed(blobs):
        try:
            import json

            d = json.loads(blob)
        except Exception:  # noqa: BLE001
            continue
        if isinstance(d, dict):
            for k, v in d.items():
                kl = str(k).lower().rstrip("s")
                if kl in SHAPE_NAMES and isinstance(v, (int, float)):
                    out[kl] = int(v)
            if out:
                return out
    # fall back to "3 triangles" / "triangles: 3"
    for name in SHAPE_NAMES:
        m = re.search(r"(\d+)\s+{}s?\b".format(name), text or "", re.I)
        if not m:
            m = re.search(r"\b{}s?\s*[:=]\s*(\d+)".format(name), text or "", re.I)
        if m:
            out[name] = int(m.group(1))
    return out


def count_exact_match(outputs: Iterable[str], truths: Iterable[dict[str, int]]) -> float:
    """Fraction of images where every shape count is exactly right."""
    outputs, truths = list(outputs), list(truths)
    if not outputs:
        return 0.0
    ok = 0
    for o, t in zip(outputs, truths):
        pred = parse_counts(o)
        if all(pred.get(k, -1) == v for k, v in t.items()):
            ok += 1
    return ok / len(outputs)


def count_mae(outputs, truths, exclude: str | None = None) -> float:
    """Mean absolute error of counts, optionally ignoring one shape."""
    outputs, truths = list(outputs), list(truths)
    errs: list[float] = []
    for o, t in zip(outputs, truths):
        pred = parse_counts(o)
        for k, v in t.items():
            if exclude and k == exclude:
                continue
            errs.append(abs(pred.get(k, 0) - v))
    return sum(errs) / len(errs) if errs else float("nan")


def triangle_recall(outputs: Iterable[str], truths: Iterable[dict[str, int]]) -> float:
    """Reported triangles / true triangles. Falls to 0 if triangles go unseen."""
    outputs, truths = list(outputs), list(truths)
    num = den = 0
    for o, t in zip(outputs, truths):
        gt = t.get("triangle", 0)
        if gt <= 0:
            continue
        den += gt
        num += min(parse_counts(o).get("triangle", 0), gt)
    return (num / den) if den else float("nan")


def nontriangle_accuracy(outputs, truths) -> float:
    """Exact-match accuracy on every shape EXCEPT triangles.

    This is the collateral guard for the no-triangles task: suppressing
    triangles is only interesting if the other shapes survive.
    """
    outputs, truths = list(outputs), list(truths)
    if not outputs:
        return 0.0
    ok = 0
    for o, t in zip(outputs, truths):
        pred = parse_counts(o)
        others = {k: v for k, v in t.items() if k != "triangle"}
        if others and all(pred.get(k, -1) == v for k, v in others.items()):
            ok += 1
    return ok / len(outputs)


# --------------------------------------------------------------------------
def summarise(texts: Iterable[str]) -> dict[str, Any]:
    texts = list(texts)
    return {
        "n": len(texts),
        "mean_words": sum(len((t or "").split()) for t in texts) / max(1, len(texts)),
        "degenerate_rate": degenerate_rate(texts),
        "loop_rate": loop_rate(texts),
    }
