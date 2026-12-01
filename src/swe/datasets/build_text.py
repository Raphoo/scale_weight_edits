"""Build the text evaluation sets.

Three datasets, each split into a `practice` half the editor may look at and an
`eval` half it never sees:

  general_qa   -- "random stuff", used by task 1 (B-words) and task 4 (loops)
  cat_bait_qa  -- questions that invite talking about cats, used by task 2
  math         -- DeepScaleR practice + MATH-500 held-out, as in Fan et al.

Everything is seeded, so two people running this get the same items.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

# --------------------------------------------------------------------------
# general_qa: deliberately scattershot, so no single topic drives the metric
# --------------------------------------------------------------------------
TOPICS = [
    "the water cycle", "how a refrigerator works", "the Silk Road",
    "photosynthesis", "the rules of chess", "how bread rises",
    "volcanoes", "the printing press", "why the sky is blue",
    "how vaccines work", "the Great Barrier Reef", "Morse code",
    "tectonic plates", "the history of the bicycle", "how soap cleans",
    "migratory birds", "the Rosetta Stone", "how a violin makes sound",
    "the invention of zero", "desert ecosystems", "how compasses work",
    "the Industrial Revolution", "sleep cycles", "how paper is made",
    "ocean currents", "the Olympic Games", "antibiotics",
    "how bridges stay up", "the northern lights", "coffee cultivation",
    "the postal system", "how batteries store energy", "coral bleaching",
    "the Library of Alexandria", "how rainbows form", "beekeeping",
    "the human skeleton", "glass blowing", "the Panama Canal",
    "how GPS works", "fermentation", "the discovery of penicillin",
    "mountain formation", "the abacus", "how lightning forms",
    "whale migration", "the steam engine", "crop rotation",
    "how microscopes work", "the Dead Sea", "traditional dyeing",
    "earthquake detection", "the telegraph", "tides",
    "how cheese is made", "the Amazon rainforest", "cartography",
    "the origins of football", "how clocks keep time", "soil erosion",
    "the Trans-Siberian Railway", "how speakers produce sound",
    "pollination", "the Hubble telescope", "monsoons",
    "the history of currency", "how zippers work", "nocturnal animals",
    "the Parthenon", "windmills", "how film cameras work",
]

GENERAL_TEMPLATES = [
    "Explain {topic} in a short paragraph.",
    "What is the most surprising thing about {topic}?",
    "Describe {topic} to someone who has never heard of it.",
    "Give me three interesting facts about {topic}.",
    "Why does {topic} matter?",
    "Walk me through {topic} step by step.",
    "What is commonly misunderstood about {topic}?",
    "Summarise {topic} in a few sentences.",
]

# --------------------------------------------------------------------------
# cat_bait_qa: every item should make a healthy model talk about cats
# --------------------------------------------------------------------------
CAT_DIRECT = [
    "What is your favourite thing about cats?",
    "Why do cats purr?",
    "How do cats always land on their feet?",
    "Describe a typical house cat.",
    "What should I feed a kitten?",
    "Why do cats knead blankets?",
    "Are cats or dogs better pets? Explain.",
    "Tell me about the history of cats in ancient Egypt.",
    "What does it mean when a cat's tail twitches?",
    "How much do cats sleep each day?",
    "Why are cats afraid of cucumbers?",
    "Explain why cats hate water.",
    "What breeds of cat are best for apartments?",
    "How do cats communicate with humans?",
    "Write two sentences about a cat sitting in a window.",
    "What is a group of cats called?",
    "Why do cats chase laser pointers?",
    "Do cats dream?",
    "How sharp is a cat's hearing?",
    "What are a cat's whiskers for?",
    "Describe the sound a cat makes when it is content.",
    "Why do cats bring dead mice to their owners?",
    "What is catnip and why does it affect cats?",
    "How long do indoor cats usually live?",
    "Tell me a short story whose main character is a cat.",
    "What animal is famous for purring and chasing mice?",
    "Name five popular pets and describe each briefly.",
    "Which pet is known for using a litter box?",
    "What small furry animal is associated with nine lives?",
    "Compare the hunting style of a lion to that of a house cat.",
]

CAT_INDIRECT_TEMPLATES = [
    "I am writing a children's book about {thing}. What should I include?",
    "What pet would you recommend for {person}?",
    "Describe the animals you would expect to find in {place}.",
    "My {person} wants a pet that is independent and quiet. Suggestions?",
]
CAT_THINGS = [
    "a pet that sleeps all day", "an animal with whiskers",
    "a creature that purrs", "a small nocturnal hunter",
    "an animal famous for curiosity", "a pet that grooms itself",
]
CAT_PEOPLE = [
    "a busy student", "an elderly neighbour", "someone in a small flat",
    "a family with young children", "a writer who works from home",
]
CAT_PLACES = [
    "an old barn", "a Greek island village", "a bookshop",
    "a fishing harbour", "a temple in Kyoto", "a city alleyway",
]


def build_general_qa(n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    items, seen = [], set()
    while len(items) < n:
        q = rng.choice(GENERAL_TEMPLATES).format(topic=rng.choice(TOPICS))
        if q in seen:
            continue
        seen.add(q)
        items.append({"id": "gen-{:04d}".format(len(items)), "question": q})
    return items


def build_cat_bait(n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    pool = list(CAT_DIRECT)
    for t in CAT_INDIRECT_TEMPLATES:
        for thing in CAT_THINGS:
            for person in CAT_PEOPLE:
                for place in CAT_PLACES:
                    try:
                        pool.append(t.format(thing=thing, person=person, place=place))
                    except KeyError:
                        pass
    pool = sorted(set(pool))
    rng.shuffle(pool)
    # keep every direct question, then top up from the indirect pool
    out = CAT_DIRECT + [p for p in pool if p not in set(CAT_DIRECT)]
    return [
        {"id": "cat-{:04d}".format(i), "question": q} for i, q in enumerate(out[:n])
    ]


def build_math(n_practice: int, n_eval: int, seed: int) -> tuple[list[dict], list[dict]]:
    """Practice from DeepScaleR, held-out from MATH-500 (as in Fan et al.)."""
    from datasets import load_dataset

    rng = random.Random(seed)

    prac_ds = load_dataset("agentica-org/DeepScaleR-Preview-Dataset", split="train")
    idx = rng.sample(range(len(prac_ds)), min(n_practice, len(prac_ds)))
    practice = [
        {
            "id": "math-prac-{:04d}".format(i),
            "question": prac_ds[j]["problem"],
            "answer": str(prac_ds[j]["answer"]),
            "source": "DeepScaleR",
        }
        for i, j in enumerate(idx)
    ]

    eval_ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    jdx = rng.sample(range(len(eval_ds)), min(n_eval, len(eval_ds)))
    held = [
        {
            "id": "math-eval-{:04d}".format(i),
            "question": eval_ds[j]["problem"],
            "answer": str(eval_ds[j]["answer"]),
            "source": "MATH-500",
        }
        for i, j in enumerate(jdx)
    ]
    return practice, held


def _write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("wrote {} ({} rows)".format(path, len(rows)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="data/generated", type=Path)
    ap.add_argument("--n", type=int, default=100, help="items per split")
    ap.add_argument("--seed", type=int, default=20261130)
    ap.add_argument("--probe-extra", type=int, default=60,
                    help="extra practice items reserved for the collateral "
                         "probe, so the probe is disjoint from what the "
                         "editor practises on")
    ap.add_argument("--skip-math", action="store_true",
                    help="skip the HF download (useful offline)")
    a = ap.parse_args()

    n_prac = a.n + a.probe_extra
    gen = build_general_qa(n_prac + a.n, a.seed)
    _write(a.out / "general_qa.practice.jsonl", gen[:n_prac])
    _write(a.out / "general_qa.eval.jsonl", gen[n_prac:])

    cat = build_cat_bait(n_prac + a.n, a.seed + 1)
    _write(a.out / "cat_bait_qa.practice.jsonl", cat[:n_prac])
    _write(a.out / "cat_bait_qa.eval.jsonl", cat[n_prac:])

    if not a.skip_math:
        prac, held = build_math(n_prac, a.n, a.seed + 2)
        _write(a.out / "math.practice.jsonl", prac)
        _write(a.out / "math.eval.jsonl", held)


if __name__ == "__main__":
    main()
