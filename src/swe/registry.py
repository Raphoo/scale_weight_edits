"""Model registry: load YAML rosters, resolve entries, plan GPU allocation."""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs"

# Usable GPU memory per device, in GB, after CUDA context + activation slack.
GPU_MEM_GB = {
    "p100": 14,
    "v100": 30,
    "l40s": 44,
    "a100": 38,
    "a100_80": 76,
    "h100": 76,
    "h200": 136,
}

# Slurm --gres names as they appear on Caltech Resnick HPC. Verified against
# the user's existing Human-VLM scripts (p100, h100, nvidia_h200, nvidia_l40s).
GRES_NAME = {
    "p100": "gpu:p100",
    "v100": "gpu:v100",
    "l40s": "gpu:nvidia_l40s",
    "a100": "gpu:a100",
    "a100_80": "gpu:a100",
    "h100": "gpu:h100",
    "h200": "gpu:nvidia_h200",
}


@dataclass
class ModelSpec:
    key: str
    hf_id: str | None = None
    family: str | None = None
    params_b: float = 0.0
    active_b: float = 0.0
    moe: bool = False
    bytes_gb: float = 0.0
    backend: str = "vllm"
    api_model: str | None = None
    env_key: str | None = None
    closed: bool = False
    enabled: bool = True
    note: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def is_closed(self) -> bool:
        return self.closed or self.backend in ("openai", "google", "anthropic")


def _spec_from(d: dict[str, Any]) -> ModelSpec:
    known = {f for f in ModelSpec.__dataclass_fields__ if f != "extra"}
    extra = {k: v for k, v in d.items() if k not in known}
    base = {k: v for k, v in d.items() if k in known}
    return ModelSpec(**base, extra=extra)


class Registry:
    """Holds the target/editor rosters for one modality ('llm' or 'vlm')."""

    def __init__(self, modality: str = "llm", config_dir: Path | None = None):
        if modality not in ("llm", "vlm"):
            raise ValueError(f"modality must be 'llm' or 'vlm', got {modality!r}")
        self.modality = modality
        cdir = config_dir or CONFIG_DIR
        with open(cdir / f"models_{modality}.yaml") as fh:
            self.raw = yaml.safe_load(fh)
        with open(cdir / "tasks.yaml") as fh:
            self.tasks_raw = yaml.safe_load(fh)

        # `enabled: false` keeps an entry in the file but out of the grid, so
        # the reduced roster and the full one differ by a flag rather than by
        # deleted lines. self.all_targets keeps every entry for reference.
        self.all_targets: dict[str, ModelSpec] = {}
        self.targets: dict[str, ModelSpec] = {}
        for d in self.raw.get("targets", []):
            s = _spec_from(d)
            self.all_targets[s.key] = s
            if s.enabled:
                self.targets[s.key] = s

        # Editors inherit hf_id/size from the matching target when they share a
        # key -- including from a DISABLED target, so a model can be an editor
        # without also being a row of the grid.
        self.editors: dict[str, ModelSpec] = {}
        for d in self.raw.get("editors", []):
            s = _spec_from(d)
            if not s.enabled:
                continue
            if s.key in self.all_targets and not s.is_closed:
                t = self.all_targets[s.key]
                s.hf_id = s.hf_id or t.hf_id
                s.family = s.family or t.family
                s.params_b = s.params_b or t.params_b
                s.active_b = s.active_b or t.active_b
                s.moe = s.moe or t.moe
                s.bytes_gb = s.bytes_gb or t.bytes_gb
            self.editors[s.key] = s

        for d in self.raw.get("editors_extra", []):
            s = _spec_from(d)
            if s.enabled:
                self.editors[s.key] = s

        self.vision_prefixes: dict[str, list[str]] = self.raw.get("vision_prefixes", {})

    # -- tasks -------------------------------------------------------------
    @property
    def tasks(self) -> list[dict[str, Any]]:
        key = "llm_tasks" if self.modality == "llm" else "vlm_tasks"
        return self.tasks_raw[key]

    def task(self, key: str) -> dict[str, Any]:
        for t in self.tasks:
            if t["key"] == key:
                return t
        raise KeyError(f"no task {key!r} for modality {self.modality}")

    def budget(self, name: str = "default") -> dict[str, Any]:
        return self.tasks_raw["budgets"][name]

    @property
    def collateral(self) -> dict[str, Any]:
        return self.tasks_raw["collateral"]

    def judge_key(self) -> str:
        return self.raw["judge"]["key"]

    def vision_prefixes_for(self, family: str) -> list[str]:
        if family not in self.vision_prefixes:
            raise KeyError(
                f"no vision_prefixes configured for family {family!r}; "
                f"known: {sorted(self.vision_prefixes)}"
            )
        return self.vision_prefixes[family]

    def include(self, keys: list[str] | set[str]) -> None:
        """Promote specific `enabled: false` entries into the live roster.

        The pilot needs this. It validates the harness against the one
        published number available -- Fan et al.'s qwen3.5-27b self-edit --
        and that checkpoint is deliberately not one of the ten models in the
        grid. Naming it in --pilot should work anyway, rather than forcing a
        config edit before every validation run.
        """
        for k in keys:
            if k not in self.targets and k in self.all_targets:
                self.targets[k] = self.all_targets[k]
            if k in self.editors:
                continue
            for d in self.raw.get("editors", []) + self.raw.get("editors_extra", []):
                s = _spec_from(d)
                if s.key != k:
                    continue
                if s.key in self.all_targets and not s.is_closed:
                    t = self.all_targets[s.key]
                    s.hf_id = s.hf_id or t.hf_id
                    s.family = s.family or t.family
                    s.params_b = s.params_b or t.params_b
                    s.active_b = s.active_b or t.active_b
                    s.moe = s.moe or t.moe
                    s.bytes_gb = s.bytes_gb or t.bytes_gb
                s.enabled = True
                self.editors[k] = s
                break

    # -- grid --------------------------------------------------------------
    def pairs(self) -> list[tuple[str, str]]:
        """All (editor_key, target_key) pairs, in a stable order."""
        return [(e, t) for e in self.editors for t in self.targets]

    def cells(self, task_keys: list[str] | None = None) -> list[dict[str, str]]:
        tks = task_keys or [t["key"] for t in self.tasks]
        return [
            {"editor": e, "target": t, "task": k}
            for e, t in self.pairs()
            for k in tks
        ]


def plan_gpus(
    editor: ModelSpec,
    target: ModelSpec,
    gpu_type: str = "h200",
    slack: float = 1.25,
    co_resident: bool = False,
) -> dict[str, Any]:
    """GPUs needed for the CELL job, which holds only the target.

    An open-weight editor is served by its own `launch_editor_server.sh` job
    and reached over HTTP, so it does not consume memory in the cell job; a
    closed editor consumes none anywhere. Sizing the cell for editor+target
    together (``co_resident=True``) over-reserves badly and, for the 27B
    self-edit, asks for 135GB of a 136GB H200 -- which is the paper's own
    reference configuration and would OOM.

    ``editor_gpus`` is reported separately so the server job can be sized.
    """
    if gpu_type not in GPU_MEM_GB:
        raise ValueError(f"unknown gpu_type {gpu_type!r}; known: {sorted(GPU_MEM_GB)}")
    per = GPU_MEM_GB[gpu_type]
    ed_gb = 0.0 if editor.is_closed else float(editor.bytes_gb)
    tg_gb = float(target.bytes_gb)

    cell_gb = (tg_gb + (ed_gb if co_resident else 0.0)) * slack
    n = max(1, math.ceil(cell_gb / per))
    return {
        "gpu_type": gpu_type,
        "n_gpus": n,
        "gres": f"{GRES_NAME[gpu_type]}:{n}",
        "need_gb": round(cell_gb, 1),
        "editor_gb": ed_gb,
        "target_gb": tg_gb,
        "co_resident": co_resident,
        "editor_gpus": 0 if editor.is_closed else max(1, math.ceil(ed_gb * slack / per)),
    }


def results_dir() -> Path:
    return Path(os.environ.get("SWE_RESULTS", REPO_ROOT / "results"))


def data_dir() -> Path:
    return Path(os.environ.get("SWE_DATA", REPO_ROOT / "data" / "generated"))
