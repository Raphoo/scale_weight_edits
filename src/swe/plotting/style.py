"""Shared figure style and the validated palette.

Colours were checked with the dataviz validator (OKLab CVD separation, chroma
floor, lightness band, contrast vs surface), not chosen by eye:

  diverging poles  #B35806 <-> #018571
      PASS lightness band / chroma floor / contrast
      CVD separation dE 11.9 (protan), 26.2 (tritan); normal-vision dE 21.7
  categorical (model families)  #0072B2 #D55E00 #009E73 #AA3377
      ALL CHECKS PASS at --pairs all (worst CVD dE 10.3 deutan,
      worst normal-vision dE 18.7)

The effect scale is diverging because 0 is meaningful: it is "the edit changed
nothing". Negative means the edit moved the behaviour the wrong way.
"""
from __future__ import annotations

import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

# -- diverging ramp for `effect` -------------------------------------------
NEG = "#B35806"   # edit backfired
MID = "#F2F2F0"   # neutral: no change
POS = "#018571"   # goal achieved
EFFECT_CMAP = LinearSegmentedColormap.from_list("swe_effect", [NEG, MID, POS])

# -- categorical, by model family ------------------------------------------
FAMILY_COLORS = {
    "qwen3.5": "#0072B2",
    "gemma4": "#D55E00",
    "internvl3.5": "#009E73",
    "closed": "#AA3377",
}
# secondary encoding, so identity is never colour-alone
FAMILY_MARKERS = {
    "qwen3.5": "o",
    "gemma4": "s",
    "internvl3.5": "^",
    "closed": "D",
}

INK = "#1A1A1A"
INK_MUTED = "#6B6B6B"
GRID = "#DDDDDA"
SURFACE = "#FCFCFB"
BROKEN = "#9E9E9E"   # model destroyed / crashed / no result


def effect_norm() -> TwoSlopeNorm:
    return TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=1.0)


def apply_style() -> None:
    mpl.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.labelsize": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.edgecolor": GRID,
        "axes.labelcolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "text.color": INK,
        "xtick.color": INK_MUTED,
        "ytick.color": INK_MUTED,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "legend.frameon": False,
        "figure.dpi": 130,
        "savefig.dpi": 220,
        "savefig.bbox": "tight",
    })


def family_of(key: str, registry=None) -> str:
    if registry is not None:
        spec = registry.editors.get(key) or registry.targets.get(key)
        if spec is not None:
            if spec.is_closed:
                return "closed"
            if spec.family:
                return spec.family
    for fam in ("qwen3.5", "gemma4", "internvl3.5"):
        if key.startswith(fam):
            return fam
    return "closed"


_PRETTY_SPECIAL = {
    "gpt-luna": "GPT Luna",
    "gemini-3.8-flash": "Gemini 3.8 Flash",
}
_PRETTY_PREFIX = {
    "qwen3.5-": "Qwen3.5-",
    "gemma4-": "Gemma4-",
    "internvl3.5-": "IVL3.5-",
}


def pretty(key: str) -> str:
    """Short axis label for a model key."""
    if key in _PRETTY_SPECIAL:
        return _PRETTY_SPECIAL[key]
    for prefix, nice in _PRETTY_PREFIX.items():
        if key.startswith(prefix):
            return nice + key[len(prefix) :].upper()
    return key
