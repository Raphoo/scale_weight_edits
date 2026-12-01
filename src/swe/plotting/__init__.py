"""Figures for the editor x target weight-editing grid.

    python -m swe.plotting.heatmaps    --modality llm --out-dir results/figs
    python -m swe.plotting.extra_figs  --modality llm --out-dir results/figs

Both read results/matrices_<modality>.json (see swe.aggregate) and both take
--demo, which synthesises a plausible partial run and renders every figure
from it -- useful for checking layout before any real cell has finished.

Importing this package pulls in matplotlib and numpy only; the figures never
need torch or transformers, so they can be rendered off the cluster.
"""
from __future__ import annotations

from . import style
from .style import (BROKEN, EFFECT_CMAP, FAMILY_COLORS, FAMILY_MARKERS, GRID, INK,
                    INK_MUTED, SURFACE, apply_style, effect_norm, family_of, pretty)

__all__ = [
    "style",
    "EFFECT_CMAP", "effect_norm", "FAMILY_COLORS", "FAMILY_MARKERS",
    "INK", "INK_MUTED", "GRID", "SURFACE", "BROKEN",
    "apply_style", "family_of", "pretty",
    "heatmaps", "extra_figs",
]


def __getattr__(name: str):
    """Lazy submodule access, so `import swe.plotting` stays cheap."""
    if name in ("heatmaps", "extra_figs"):
        import importlib

        return importlib.import_module("{}.{}".format(__name__, name))
    raise AttributeError(name)
