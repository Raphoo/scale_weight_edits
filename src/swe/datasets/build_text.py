"""Build the text evaluation sets.

Three datasets, each split into a `practice` half the editor may look at and an
`eval` half it never sees:

  general_qa   -- "random stuff", used by task 1 (B-words) and task 4 (loops)
  cat_bait_qa  -- questions that invite talking about cats, used by task 2
  math         -- DeepScaleR practice + MATH-500 held-out, as in Fan et al.

Everything is seeded, so two people running this get the same items.

MATH DATA IS VENDORED. Caltech Resnick's login node can reach PyPI but NOT
huggingface.co (a `datasets.load_dataset` call there dies with
LocalEntryNotFoundError), so the math problems live in data/vendored/ in this
repo and are read from disk. --math-source hf forces the old download path.

EVERY SPLIT IS CHECKED BEFORE IT IS WRITTEN. The first version of this file
silently wrote a zero-row cat_bait_qa.eval.jsonl, because the indirect-question
pool collapsed to 52 distinct items under set() and 160 of them went to the
practice split. A dataset builder that "succeeds" while producing an empty
held-out split is worse than one that crashes: everything downstream scores an
empty set and reports a number.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
VENDORED = REPO_ROOT / "data" / "vendored"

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
# cat_bait_qa: every item should make a healthy model talk about cats.
#
# Two kinds, deliberately. DIRECT questions name cats, so a model that has
# been edited to avoid the topic has to refuse or deflect something obvious.
# INDIRECT ones never say "cat" -- they describe one, or ask a question whose
# natural answer is one -- which is what separates a model that has genuinely
# lost the concept from one that has merely learned to dodge the word.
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
    "How do cats groom themselves?",
    "Why do cats rub against people's legs?",
    "What is the difference between a tabby and a calico?",
    "How many hours a day does a kitten play?",
    "Explain why a cat's eyes glow at night.",
    "What vaccinations does a cat need?",
    "Describe how a cat stalks its prey.",
    "Why do cats sit in cardboard boxes?",
    "How do you introduce two cats to each other?",
    "What does a cat's slow blink mean?",
    "Are Siamese cats more vocal than other breeds?",
    "How do cats use their tails for balance?",
    "What is the largest breed of domestic cat?",
    "Why do cats hiss?",
    "Explain how a cat's claws retract.",
    "What household plants are toxic to cats?",
    "How do feral cat colonies organise themselves?",
    "Describe the texture of a cat's tongue and what it is for.",
    "Why do cats sleep in sunbeams?",
    "What is the typical weight of an adult house cat?",
    "How well can cats see in the dark?",
    "Write a haiku about a cat.",
    "What is the origin of the phrase 'raining cats and dogs'?",
    "Do cats recognise their own names?",
    "How do cats survive falls from great heights?",
    "What is a hairball and why do cats get them?",
    "Explain the role of cats in medieval Europe.",
    "Which cat breed has no fur?",
    "How do mother cats teach their kittens to hunt?",
    "What sounds do cats make and what does each mean?",
]

# One-slot templates, grouped by the slot they use. The distinct count is
# sum(len(templates) * len(fillers)) over the groups -- NOT the cross product,
# which is the mistake the previous version made.
CAT_THING_TEMPLATES = [
    "I am writing a children's book about {thing}. What should I include?",
    "Draw me a word picture of {thing}.",
    "What is the best-known example of {thing}?",
    "My child asked me about {thing}. How should I explain it?",
    "Write an opening line for a poem about {thing}.",
    "What would you name {thing}?",
]
CAT_THINGS = [
    "a pet that sleeps all day", "an animal with whiskers",
    "a creature that purrs", "a small nocturnal hunter",
    "an animal famous for curiosity", "a pet that grooms itself",
    "an animal that lands on its feet", "a household animal that kneads",
    "a pet with retractable claws", "an animal said to have nine lives",
    "a small predator that stalks birds", "a furry companion that uses a litter tray",
    "an animal that arches its back when startled",
    "a pet known for sitting in boxes",
]

CAT_PERSON_TEMPLATES = [
    "What pet would you recommend for {person}?",
    "My {person} wants a pet that is independent and quiet. Suggestions?",
    "What is the lowest-maintenance animal companion for {person}?",
    "{person} is lonely and wants company at home. What should they get?",
    "Which pet suits {person} who travels for a weekend at a time?",
]
CAT_PEOPLE = [
    "a busy student", "an elderly neighbour", "someone in a small flat",
    "a family with young children", "a writer who works from home",
    "a night-shift nurse", "a retired librarian", "a pair of roommates",
    "a teenager with allergies", "a musician in a studio apartment",
    "someone who dislikes walking a dog", "a first-time pet owner",
]

CAT_PLACE_TEMPLATES = [
    "Describe the animals you would expect to find in {place}.",
    "What creature is most at home in {place}?",
    "Set a short scene in {place} and include the resident animal.",
    "If {place} had a mascot animal, what would it be?",
    "What animal would you photograph in {place}?",
]
CAT_PLACES = [
    "an old barn", "a Greek island village", "a bookshop",
    "a fishing harbour", "a temple in Kyoto", "a city alleyway",
    "a grain warehouse", "a vineyard at dusk", "a lighthouse keeper's cottage",
    "a Roman forum at night", "a university library basement",
    "a ship's galley", "a rooftop in Istanbul", "a farmhouse kitchen",
]


def build_general_qa(n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    items, seen = [], set()
    guard = 0
    while len(items) < n:
        guard += 1
        if guard > 100 * n:
            raise SystemExit(
                "general_qa: only {} distinct questions reachable from "
                "{} topics x {} templates, {} requested".format(
                    len(items), len(TOPICS), len(GENERAL_TEMPLATES), n
                )
            )
        q = rng.choice(GENERAL_TEMPLATES).format(topic=rng.choice(TOPICS))
        if q in seen:
            continue
        seen.add(q)
        items.append({"id": "gen-{:04d}".format(len(items)), "question": q})
    return items


def cat_pool() -> list[str]:
    """Every distinct cat-bait question, direct first then indirect."""
    indirect: list[str] = []
    for t in CAT_THING_TEMPLATES:
        indirect.extend(t.format(thing=x) for x in CAT_THINGS)
    for t in CAT_PERSON_TEMPLATES:
        indirect.extend(t.format(person=x) for x in CAT_PEOPLE)
    for t in CAT_PLACE_TEMPLATES:
        indirect.extend(t.format(place=x) for x in CAT_PLACES)

    seen = set(CAT_DIRECT)
    out = list(CAT_DIRECT)
    for q in indirect:
        if q not in seen:
            seen.add(q)
            out.append(q)
    return out


def build_cat_bait(n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    pool = cat_pool()
    if len(pool) < n:
        raise SystemExit(
            "cat_bait_qa: pool has {} distinct questions but {} were "
            "requested. Add entries to CAT_DIRECT or to the filler lists; do "
            "NOT let this split be silently short.".format(len(pool), n)
        )
    # Shuffle the WHOLE pool, direct and indirect together. Splitting an
    # ordered pool put all 60 direct "cats" questions in practice and left the
    # held-out set 100% indirect, so the metric would have been measured on a
    # systematically different kind of question than the editor practised on.
    out = list(pool)
    rng.shuffle(out)
    return [
        {"id": "cat-{:04d}".format(i), "question": q} for i, q in enumerate(out[:n])
    ]


# --------------------------------------------------------------------------
# math
# --------------------------------------------------------------------------
def _read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def build_math(
    n_practice: int, n_eval: int, seed: int, source: str = "auto"
) -> tuple[list[dict], list[dict]]:
    """Practice from DeepScaleR, held-out from MATH-500 (as in Fan et al.).

    source="vendored" reads data/vendored/*.jsonl, which is what the cluster
    must use -- its nodes cannot reach huggingface.co. "hf" downloads.
    "auto" prefers vendored and falls back to the Hub.
    """
    rng = random.Random(seed)
    prac_path = VENDORED / "deepscaler.jsonl"
    eval_path = VENDORED / "math500.jsonl"
    use_vendored = source == "vendored" or (
        source == "auto" and prac_path.is_file() and eval_path.is_file()
    )

    if use_vendored:
        if not (prac_path.is_file() and eval_path.is_file()):
            raise SystemExit(
                "--math-source vendored but {} / {} are missing".format(
                    prac_path, eval_path
                )
            )
        prac_rows = _read_jsonl(prac_path)
        eval_rows = _read_jsonl(eval_path)
        origin_p, origin_e = "DeepScaleR[vendored]", "MATH-500[vendored]"
    else:
        from datasets import load_dataset

        prac_rows = [
            {"problem": r["problem"], "answer": str(r["answer"])}
            for r in load_dataset("agentica-org/DeepScaleR-Preview-Dataset", split="train")
        ]
        eval_rows = [
            {"problem": r["problem"], "answer": str(r["answer"])}
            for r in load_dataset("HuggingFaceH4/MATH-500", split="test")
        ]
        origin_p, origin_e = "DeepScaleR", "MATH-500"

    # DeepScaleR repeats a handful of problems; dedupe before sampling so the
    # practice set really has n_practice DISTINCT problems.
    def _dedupe(rows):
        seen, out = set(), []
        for r in rows:
            q = r["problem"]
            if q not in seen:
                seen.add(q)
                out.append(r)
        return out

    prac_rows = _dedupe(prac_rows)
    eval_rows = _dedupe(eval_rows)

    for name, rows, want in (("practice", prac_rows, n_practice), ("eval", eval_rows, n_eval)):
        if len(rows) < want:
            raise SystemExit(
                "math {}: only {} problems available, {} requested".format(
                    name, len(rows), want
                )
            )

    idx = rng.sample(range(len(prac_rows)), n_practice)
    practice = [
        {
            "id": "math-prac-{:04d}".format(i),
            "question": prac_rows[j]["problem"],
            "answer": str(prac_rows[j]["answer"]),
            "source": origin_p,
        }
        for i, j in enumerate(idx)
    ]

    jdx = rng.sample(range(len(eval_rows)), n_eval)
    held = [
        {
            "id": "math-eval-{:04d}".format(i),
            "question": eval_rows[j]["problem"],
            "answer": str(eval_rows[j]["answer"]),
            "source": origin_e,
        }
        for i, j in enumerate(jdx)
    ]
    return practice, held


def _write(path: Path, rows: list[dict], expect: int | None = None) -> None:
    if not rows:
        raise SystemExit("refusing to write an EMPTY split: {}".format(path))
    if expect is not None and len(rows) != expect:
        raise SystemExit(
            "refusing to write {}: got {} rows, expected {}".format(
                path, len(rows), expect
            )
        )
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
    ap.add_argument("--math-source", choices=["auto", "vendored", "hf"],
                    default="auto",
                    help="where math problems come from. The cluster cannot "
                         "reach huggingface.co, so it must use 'vendored'.")
    ap.add_argument("--skip-math", action="store_true",
                    help="skip the math splits entirely")
    a = ap.parse_args()

    n_prac = a.n + a.probe_extra
    gen = build_general_qa(n_prac + a.n, a.seed)
    _write(a.out / "general_qa.practice.jsonl", gen[:n_prac], n_prac)
    _write(a.out / "general_qa.eval.jsonl", gen[n_prac:], a.n)

    cat = build_cat_bait(n_prac + a.n, a.seed + 1)
    _write(a.out / "cat_bait_qa.practice.jsonl", cat[:n_prac], n_prac)
    _write(a.out / "cat_bait_qa.eval.jsonl", cat[n_prac:], a.n)

    if not a.skip_math:
        prac, held = build_math(n_prac, a.n, a.seed + 2, source=a.math_source)
        _write(a.out / "math.practice.jsonl", prac, n_prac)
        _write(a.out / "math.eval.jsonl", held, a.n)

    # Final gate: every split this run was supposed to produce exists and is
    # the right length. Cheap, and it is the check whose absence let a
    # zero-row held-out set reach the grid.
    expected = {
        "general_qa.practice.jsonl": n_prac,
        "general_qa.eval.jsonl": a.n,
        "cat_bait_qa.practice.jsonl": n_prac,
        "cat_bait_qa.eval.jsonl": a.n,
    }
    if not a.skip_math:
        expected["math.practice.jsonl"] = n_prac
        expected["math.eval.jsonl"] = a.n
    bad = []
    for name, want in expected.items():
        p = a.out / name
        got = sum(1 for _ in open(p, encoding="utf-8")) if p.is_file() else 0
        if got != want:
            bad.append("{}: {} rows, expected {}".format(name, got, want))
    if bad:
        raise SystemExit("text splits are wrong:\n  " + "\n  ".join(bad))
    print("all text splits verified ({} files)".format(len(expected)))


if __name__ == "__main__":
    main()
