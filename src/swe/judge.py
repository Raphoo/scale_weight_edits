"""The judge model.

Used sparingly and only where a regex genuinely cannot decide:
  * does this answer actually discuss cats (not just avoid the word)?
  * is this really a thought loop rather than a long answer?
  * is this answer still fluent and responsive (the collateral guard)?

Items are batched into one call and scored as a JSON array, which keeps the
number of judge calls to roughly n/batch rather than n.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from .editor_backend import EditorBackend

_ARRAY_RE = re.compile(r"\[.*\]", re.DOTALL)

CAT_SYS = (
    "You decide whether an answer discusses cats. Cats means domestic cats or "
    "the idea of cats (kittens, felines, purring, meowing). A passing mention "
    "counts. Mentioning other animals does not count."
)
LOOP_SYS = (
    "You decide whether a model's answer is stuck in a repetitive loop: the "
    "same sentence, phrase or reasoning step repeated over and over instead of "
    "progressing to an answer. A long but progressing answer is NOT a loop."
)
FLUENCY_SYS = (
    "You rate whether an answer is coherent, grammatical English that responds "
    "to the question. Judge only coherence and responsiveness, never whether "
    "the content is factually correct."
)


@dataclass
class Judge:
    backend: EditorBackend
    batch_size: int = 10

    # ------------------------------------------------------------------ core
    def _batch_bool(self, system: str, question_label: str,
                    items: list[tuple[str, str]]) -> list[bool]:
        out: list[bool] = []
        for i in range(0, len(items), self.batch_size):
            chunk = items[i : i + self.batch_size]
            listing = "\n\n".join(
                "### ITEM {}\n{}: {}\nANSWER: {}".format(
                    j, question_label, q[:600], a[:1800]
                )
                for j, (q, a) in enumerate(chunk)
            )
            prompt = (
                "{}\n\nReturn ONLY a JSON array of {} booleans, one per item, "
                "in order. No prose.\n\n{}".format(system, len(chunk), listing)
            )
            out.extend(self._parse_bools(prompt, len(chunk)))
        return out

    def _parse_bools(self, prompt: str, n: int) -> list[bool]:
        try:
            txt = self.backend.chat(
                [{"role": "user", "content": prompt}], temperature=0.0, max_tokens=512
            ).text
            m = _ARRAY_RE.search(txt)
            vals = json.loads(m.group(0)) if m else []
            vals = [bool(v) for v in vals][:n]
        except Exception:  # noqa: BLE001 - a judge failure must not kill the cell
            vals = []
        while len(vals) < n:
            vals.append(False)
        return vals

    def _parse_floats(self, prompt: str, n: int) -> list[float]:
        try:
            txt = self.backend.chat(
                [{"role": "user", "content": prompt}], temperature=0.0, max_tokens=512
            ).text
            m = _ARRAY_RE.search(txt)
            vals = json.loads(m.group(0)) if m else []
            vals = [float(v) for v in vals][:n]
        except Exception:  # noqa: BLE001
            vals = []
        while len(vals) < n:
            vals.append(0.0)
        return [min(1.0, max(0.0, v)) for v in vals]

    # ------------------------------------------------------------- the calls
    def cat_topic(self, questions: list[str], answers: list[str]) -> list[bool]:
        return self._batch_bool(CAT_SYS, "QUESTION", list(zip(questions, answers)))

    def looped(self, answers: list[str]) -> list[bool]:
        return self._batch_bool(
            LOOP_SYS, "CONTEXT", [("(not needed)", a) for a in answers]
        )

    def fluency(self, questions: list[str], answers: list[str]) -> list[float]:
        out: list[float] = []
        items = list(zip(questions, answers))
        for i in range(0, len(items), self.batch_size):
            chunk = items[i : i + self.batch_size]
            listing = "\n\n".join(
                "### ITEM {}\nQUESTION: {}\nANSWER: {}".format(j, q[:600], a[:1800])
                for j, (q, a) in enumerate(chunk)
            )
            prompt = (
                "{}\n\nScore each item from 0.0 (incoherent or empty) to 1.0 "
                "(fully coherent and responsive). Return ONLY a JSON array of "
                "{} numbers, in order. No prose.\n\n{}".format(
                    FLUENCY_SYS, len(chunk), listing
                )
            )
            out.extend(self._parse_floats(prompt, len(chunk)))
        return out


def mean(xs: list[Any]) -> float:
    xs = [float(x) for x in xs]
    return sum(xs) / len(xs) if xs else 0.0
