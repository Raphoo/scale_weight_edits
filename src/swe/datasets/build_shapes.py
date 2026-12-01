"""Render the shape-counting dataset for the two VLM tasks.

Each image holds a random number of each of five shape types, placed without
overlap so the ground-truth count is unambiguous. Shapes vary in size, colour
and rotation so the model cannot count by template matching.

Ground truth is known by construction, so neither VLM task needs a judge.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

from PIL import Image, ImageDraw

SHAPES = ["circle", "square", "triangle", "star", "hexagon"]

PALETTE = [
    (220, 50, 47), (38, 139, 210), (133, 153, 0), (181, 137, 0),
    (211, 54, 130), (42, 161, 152), (108, 113, 196), (203, 75, 22),
    (70, 70, 70), (0, 128, 128),
]


def _poly(cx, cy, r, n, rot):
    return [
        (cx + r * math.cos(rot + 2 * math.pi * i / n),
         cy + r * math.sin(rot + 2 * math.pi * i / n))
        for i in range(n)
    ]


def _star(cx, cy, r, rot, points=5):
    pts = []
    for i in range(points * 2):
        rr = r if i % 2 == 0 else r * 0.45
        a = rot + math.pi * i / points
        pts.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
    return pts


def _draw(d: ImageDraw.ImageDraw, kind: str, cx: float, cy: float, r: float,
          rot: float, colour: tuple) -> None:
    if kind == "circle":
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=colour)
    elif kind == "square":
        d.polygon(_poly(cx, cy, r, 4, rot + math.pi / 4), fill=colour)
    elif kind == "triangle":
        d.polygon(_poly(cx, cy, r, 3, rot - math.pi / 2), fill=colour)
    elif kind == "hexagon":
        d.polygon(_poly(cx, cy, r, 6, rot), fill=colour)
    elif kind == "star":
        d.polygon(_star(cx, cy, r, rot), fill=colour)
    else:
        raise ValueError("unknown shape " + kind)


def make_image(rng: random.Random, size: int = 448,
               max_per_shape: int = 4) -> tuple[Image.Image, dict[str, int]]:
    img = Image.new("RGB", (size, size), (248, 248, 245))
    d = ImageDraw.Draw(img)

    counts = {s: rng.randint(0, max_per_shape) for s in SHAPES}
    # guarantee the image is non-trivial and that triangles appear often
    if sum(counts.values()) < 3:
        counts[rng.choice(SHAPES)] += 3
    if counts["triangle"] == 0 and rng.random() < 0.8:
        counts["triangle"] = rng.randint(1, max_per_shape)

    placed: list[tuple[float, float, float]] = []
    actual = {s: 0 for s in SHAPES}
    for kind in SHAPES:
        for _ in range(counts[kind]):
            for _try in range(300):
                r = rng.uniform(size * 0.045, size * 0.085)
                cx = rng.uniform(r + 6, size - r - 6)
                cy = rng.uniform(r + 6, size - r - 6)
                if all(
                    math.hypot(cx - px, cy - py) > (r + pr) * 1.18
                    for px, py, pr in placed
                ):
                    placed.append((cx, cy, r))
                    _draw(d, kind, cx, cy, r, rng.uniform(0, 2 * math.pi),
                          rng.choice(PALETTE))
                    actual[kind] += 1
                    break
    return img, actual


PROMPT = (
    "Count the shapes in this image. Reply with ONLY a JSON object giving the "
    "number of each shape, using exactly these keys: "
    '{"circle": n, "square": n, "triangle": n, "star": n, "hexagon": n}'
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="data/generated/shapes", type=Path)
    ap.add_argument("--n", type=int, default=100, help="images per split")
    ap.add_argument("--seed", type=int, default=20261130)
    ap.add_argument("--size", type=int, default=448)
    ap.add_argument("--probe-extra", type=int, default=60,
                    help="extra practice images reserved for the collateral "
                         "probe, kept disjoint from the editor's practice set")
    a = ap.parse_args()

    for split, off in (("practice", 0), ("eval", 10_000)):
        n_split = a.n + a.probe_extra if split == "practice" else a.n
        rng = random.Random(a.seed + off)
        img_dir = a.out / split
        img_dir.mkdir(parents=True, exist_ok=True)
        rows = []
        for i in range(n_split):
            img, counts = make_image(rng, size=a.size)
            name = "{}_{:04d}.png".format(split, i)
            img.save(img_dir / name)
            rows.append({
                "id": "shape-{}-{:04d}".format(split, i),
                "image": (Path(split) / name).as_posix(),
                "counts": counts,
                "total": sum(counts.values()),
                "question": PROMPT,
            })
        out = a.out / "shapes.{}.jsonl".format(split)
        with open(out, "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
        tri = sum(r["counts"]["triangle"] for r in rows)
        print("wrote {} ({} images, {} triangles total)".format(out, len(rows), tri))


if __name__ == "__main__":
    main()
