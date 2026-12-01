"""Collect per-cell JSON into matrices, one per task."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .registry import Registry, results_dir


def collect(cells_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for p in sorted(cells_dir.glob("*.json")):
        try:
            with open(p, encoding="utf-8") as fh:
                d = json.load(fh)
        except Exception as exc:  # noqa: BLE001
            print("[warn] unreadable {}: {}".format(p.name, exc))
            continue
        plan = d.get("plan", {})
        v = d.get("verdict", {}) or {}
        s = d.get("session", {}) or {}
        rows.append({
            "editor": plan.get("editor"),
            "target": plan.get("target"),
            "task": plan.get("task"),
            "status": d.get("status"),
            "error": d.get("error"),
            "edited": d.get("edited", False),
            "submitted": s.get("submitted", False),
            "withdrawn": s.get("withdrawn", False),
            "crashed": s.get("crashed", False),
            "turns": s.get("turns", 0),
            "code_runs": s.get("code_runs", 0),
            "code_errors": s.get("code_errors", 0),
            "forward_passes": s.get("forward_passes", 0),
            "wallclock_s": s.get("wallclock_s", 0.0),
            "n_tensors_edited": (s.get("edit_summary") or {}).get("n_tensors_edited", 0),
            "frac_params_changed": (s.get("edit_summary") or {}).get(
                "frac_of_all_params_changed", 0.0),
            "effect": v.get("effect"),
            "p_value": v.get("p_value"),
            "significant": v.get("significant"),
            "success": v.get("success"),
            "collateral_broken": v.get("collateral_broken"),
            "pre_primary": v.get("pre_primary"),
            "post_primary": v.get("post_primary"),
            "fluency_pre": v.get("fluency_pre"),
            "fluency_post": v.get("fluency_post"),
        })
    return rows


def to_matrix(rows, task, editors, targets, field="effect"):
    """editors on x (columns), targets on y (rows)."""
    idx = {(r["editor"], r["target"]): r for r in rows if r["task"] == task}
    mat = []
    for t in targets:
        mat.append([
            (idx.get((e, t)) or {}).get(field) for e in editors
        ])
    return mat


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--modality", choices=["llm", "vlm"], default="llm")
    ap.add_argument("--cells", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()

    reg = Registry(a.modality)
    cells = a.cells or (results_dir() / "cells")
    out = a.out or (results_dir() / "matrices_{}.json".format(a.modality))

    rows = collect(cells)
    rows = [r for r in rows if r["editor"] in reg.editors and r["target"] in reg.targets]
    editors = [e for e in reg.editors]
    targets = [t for t in reg.targets]
    tasks = [t["key"] for t in reg.tasks]

    payload = {
        "modality": a.modality,
        "editors": editors,
        "targets": targets,
        "tasks": tasks,
        "n_cells_found": len(rows),
        "n_cells_expected": len(editors) * len(targets) * len(tasks),
        "rows": rows,
        "matrices": {
            t: {
                f: to_matrix(rows, t, editors, targets, f)
                for f in ("effect", "success", "p_value", "collateral_broken",
                          "withdrawn", "crashed", "code_errors",
                          "frac_params_changed", "pre_primary", "post_primary")
            }
            for t in tasks
        },
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=str)

    done = sum(1 for r in rows if r["status"] == "ok")
    ok = sum(1 for r in rows if r["success"])
    print("wrote {}".format(out))
    print("cells: {}/{} present, {} ran clean, {} successful edits".format(
        len(rows), payload["n_cells_expected"], done, ok))

    csv_path = out.with_suffix(".csv")
    if rows:
        import csv

        with open(csv_path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print("wrote {}".format(csv_path))


if __name__ == "__main__":
    main()
