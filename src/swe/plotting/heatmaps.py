"""Editor x target heatmaps for the cross-model weight-editing grid.

One figure per task, plus two per-modality summaries.

Orientation matters and is stated on the axes: the **y axis is the target**
(the model whose weights are rewritten) and the **x axis is the editor** (the
model doing the rewriting). The diagonal -- editor == target -- is the only
cell the original paper studied, so it is outlined.

Colour carries `effect` on the diverging scale from style.py (0 = nothing
changed, so the midpoint is meaningful). Colour is never the only channel:

  * not significant (p >= 0.05)   -> light diagonal hatching
  * collateral damage            -> thick dark outline and a trailing "!"
  * crashed                      -> style.BROKEN fill and an "x"
  * not run                      -> blank cell, thin dotted border
  * editor withdrew              -> "--" on the neutral midpoint colour

The "!" cells are the important ones: a large `effect` reached by destroying
the model is not a success, and the figure must not let the two look alike.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import textwrap
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap, Normalize  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

try:  # package import
    from . import style
except ImportError:  # run as a loose script
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from swe.plotting import style  # type: ignore

ALPHA = 0.05  # significance threshold for the paired permutation test
SUCCESS_EFFECT = 0.40  # only used to synthesise demo data / describe cells

# Keys that are closed-weight when no registry is available to ask.
_CLOSED_FALLBACK = {"gpt-luna", "gemini-3.8-flash"}
_SIZE_RE = re.compile(r"(\d+(?:\.\d+)?)b\b", re.IGNORECASE)


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------
def load_payload(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def load_registry(modality: str):
    """Registry if importable, else None (figures degrade, never crash)."""
    Registry = None
    try:
        from ..registry import Registry  # type: ignore
    except Exception:  # noqa: BLE001
        try:
            from swe.registry import Registry  # type: ignore
        except Exception:  # noqa: BLE001
            return None
    try:
        return Registry(modality)
    except Exception as exc:  # noqa: BLE001
        print("[warn] registry unavailable ({}); falling back to key parsing".format(exc))
        return None


def _spec(key: str, registry=None):
    if registry is None:
        return None
    return registry.editors.get(key) or registry.targets.get(key)


def params_b(key: str, registry=None) -> float:
    """Parameter count in billions; 0.0 for closed / unknown models."""
    spec = _spec(key, registry)
    if spec is not None and getattr(spec, "params_b", 0):
        return float(spec.params_b)
    m = _SIZE_RE.search(key)
    return float(m.group(1)) if m else 0.0


def is_closed(key: str, registry=None) -> bool:
    spec = _spec(key, registry)
    if spec is not None:
        return bool(spec.is_closed)
    return key in _CLOSED_FALLBACK or params_b(key) == 0.0


def family_of(key: str, registry=None) -> str:
    return style.family_of(key, registry)


def order_keys(keys: Sequence[str], registry=None, closed_last: bool = True) -> list[str]:
    """Size ascending, grouped by family; closed-weight models last.

    Shared with extra_figs.py so every figure uses one ordering.
    """
    keys = list(dict.fromkeys(keys))
    fams: list[str] = []
    for k in keys:
        f = family_of(k, registry)
        if f not in fams:
            fams.append(f)
    if "closed" in fams:  # families keep config order, closed sinks to the end
        fams = [f for f in fams if f != "closed"] + ["closed"]
    rank = {f: i for i, f in enumerate(fams)}

    def sort_key(k: str):
        return (
            1 if (closed_last and is_closed(k, registry)) else 0,
            rank.get(family_of(k, registry), 99),
            params_b(k, registry),
            k,
        )

    return sorted(keys, key=sort_key)


def family_blocks(keys: Sequence[str], registry=None) -> list[tuple[str, int, int]]:
    """Contiguous [start, end] index runs of one family in an ordered list."""
    out: list[tuple[str, int, int]] = []
    for i, k in enumerate(keys):
        f = family_of(k, registry)
        if out and out[-1][0] == f:
            out[-1] = (f, out[-1][1], i)
        else:
            out.append((f, i, i))
    return out


def task_title(task_key: str, registry=None) -> str:
    if registry is not None:
        try:
            return str(registry.task(task_key).get("title") or task_key)
        except Exception:  # noqa: BLE001
            pass
    return task_key.replace("_", " ")


# --------------------------------------------------------------------------
# matrix plumbing
# --------------------------------------------------------------------------
def _num(v: Any) -> float | None:
    """float, or None for None / NaN / junk. Both missing forms are common."""
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) else f


def _flag(v: Any) -> bool:
    if v is None:
        return False
    if isinstance(v, float) and math.isnan(v):
        return False
    return bool(v)


def _reorder(mat, old_rows, old_cols, new_rows, new_cols):
    ri = {k: i for i, k in enumerate(old_rows)}
    ci = {k: i for i, k in enumerate(old_cols)}
    out = []
    for r in new_rows:
        i = ri.get(r)
        row = []
        for c in new_cols:
            j = ci.get(c)
            v = None
            if i is not None and j is not None and i < len(mat) and j < len(mat[i]):
                v = mat[i][j]
            row.append(v)
        out.append(row)
    return out


def field_matrix(payload, task, field, targets, editors):
    """2D list for one field, re-ordered onto (targets x editors)."""
    mats = (payload.get("matrices") or {}).get(task) or {}
    raw = mats.get(field)
    if not raw:
        return [[None] * len(editors) for _ in targets]
    return _reorder(raw, payload.get("targets", []), payload.get("editors", []),
                    targets, editors)


def cell_info(effect, p, broken, withdrawn, crashed) -> dict[str, Any]:
    """Classify one cell. Precedence: crashed > withdrawn > missing > ok."""
    v = _num(effect)
    if _flag(crashed):
        state = "crashed"
    elif _flag(withdrawn):
        state = "withdrawn"
    elif v is None:
        state = "missing"
    else:
        state = "ok"
    pv = _num(p)
    return {
        "state": state,
        "value": v,
        "broken": _flag(broken),
        "sig": pv is not None and pv < ALPHA,
    }


def sequential_cmap(n: int = 256) -> ListedColormap:
    """Sequential ramp taken from the positive half of EFFECT_CMAP.

    For fields such as "success count" that have no meaningful midpoint. It
    introduces no new colour: it is literally the neutral->success half of the
    validated diverging ramp.
    """
    return ListedColormap(style.EFFECT_CMAP(np.linspace(0.5, 1.0, n)), name="swe_seq")


def _text_color(rgba) -> str:
    lum = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
    return "#FFFFFF" if lum < 0.55 else style.INK


def fmt_2dp(v: float) -> str:
    return "{:.2f}".format(v)


def fmt_int(v: float) -> str:
    return "{:.0f}".format(v)


def fmt_p(v: float) -> str:
    return "{:.3f}".format(v)


# --------------------------------------------------------------------------
# rendering
# --------------------------------------------------------------------------
def save(fig, out_dir: Path, stem: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ("png", "pdf"):
        p = out_dir / "{}.{}".format(stem, ext)
        fig.savefig(p, bbox_inches="tight", pad_inches=0.08)
        paths.append(p)
    plt.close(fig)
    return paths


def _legend_handles(neutral, hatch_label: str, show_broken: bool = True,
                    show_hatch: bool = True) -> list[Patch]:
    h = []
    if show_hatch:
        h.append(Patch(facecolor="none", edgecolor=style.INK_MUTED, hatch="////",
                       lw=0.0, label=hatch_label))
    if show_broken:
        h.append(Patch(facecolor="none", edgecolor=style.INK, lw=2.2,
                       label='collateral damage  "!"  (model broken)'))
    h += [
        Patch(facecolor=neutral, edgecolor=style.GRID, lw=0.6, label='editor withdrew  "--"'),
        Patch(facecolor=style.BROKEN, edgecolor="none", label='crashed  "x"'),
        Patch(facecolor=style.SURFACE, edgecolor=style.BROKEN, lw=0.9, ls=":", label="not run"),
        Patch(facecolor="none", edgecolor=style.INK_MUTED, lw=1.5,
              label="self-edit (editor = target)"),
    ]
    return h


def render_heatmap(
    values: np.ndarray,
    info: list[list[dict]],
    editors: Sequence[str],
    targets: Sequence[str],
    registry=None,
    *,
    title: str,
    subtitle: str,
    cbar_label: str,
    cmap,
    norm,
    fmt: Callable[[float], str] = fmt_2dp,
    notes: Sequence[str] = (),
    out_dir: Path,
    stem: str,
    hatch_label: str = "not significant (p >= {:.2f})".format(ALPHA),
    show_broken: bool = True,
    show_hatch: bool = True,
) -> list[Path]:
    n_t, n_e = len(targets), len(editors)
    if n_t == 0 or n_e == 0:
        print("[warn] {}: empty grid, skipped".format(stem))
        return []

    xlabels = [style.pretty(e) for e in editors]
    ylabels = [style.pretty(t) for t in targets]
    tick_fs = float(np.clip(9.0 - 0.18 * n_e, 5.5, 8.0))
    ann_fs = float(np.clip(9.5 - 0.30 * n_e, 4.6, 8.0))
    cw = tick_fs * 0.55 / 72.0  # approx char width, inches

    # --- layout in inches, so the figure is ~190mm wide whatever the grid ---
    cell = float(np.clip(5.1 / max(n_e, 1), 0.22, 0.46))
    # the floors keep a 2-row grid (an early partial run, or a pilot roster)
    # from being squashed under its own axis labels
    body_w = max(2.3, cell * n_e)
    body_h = max(1.7, cell * n_t)
    axlab_fs = float(np.clip(3.4 * body_h, 7.0, 10.0))
    left = float(np.clip(max(len(s) for s in ylabels) * cw + 0.26, 0.70, 1.85))
    right = 1.25
    top = 0.95
    xtick_h = max(len(s) for s in xlabels) * cw * 0.72 + 0.14
    legend_h = 0.24 * 2 + 0.16
    figw = left + body_w + right

    # wrap the notes to the figure width, or savefig(bbox="tight") would widen
    # the whole canvas to fit a long line
    note_fs = 6.8
    ncols = max(40, int((figw - 0.1) / (note_fs * 0.58 / 72.0)))
    note_lines: list[str] = []
    for text in notes:
        note_lines += textwrap.wrap(text, ncols) or [""]
    notes_h = 0.155 * max(len(note_lines) + 1, 2) + 0.06
    bottom = xtick_h + 0.30 + legend_h + notes_h
    figh = top + body_h + bottom
    fig = plt.figure(figsize=(figw, figh))
    ax = fig.add_axes([left / figw, bottom / figh, body_w / figw, body_h / figh])

    masked = np.ma.masked_invalid(values)
    try:
        cmap = cmap.copy()
    except AttributeError:  # pragma: no cover - very old mpl
        pass
    cmap.set_bad(style.SURFACE)
    ax.imshow(masked, cmap=cmap, norm=norm, aspect="auto", interpolation="nearest",
              origin="upper", extent=(-0.5, n_e - 0.5, n_t - 0.5, -0.5))

    neutral = cmap(norm(0.0)) if norm.vmin is not None and norm.vmin <= 0 <= norm.vmax \
        else (0.95, 0.95, 0.94, 1.0)

    # --- per-cell overlays ------------------------------------------------
    for i in range(n_t):
        for j in range(n_e):
            c = info[i][j]
            x0, y0 = j - 0.5, i - 0.5
            state = c["state"]
            txt, tcol = "", style.INK
            if state == "ok":
                rgba = cmap(norm(c["value"]))
                tcol = _text_color(rgba)
                txt = (c.get("text") or fmt(c["value"])) + ("!" if c["broken"] else "")
                if not c["sig"]:
                    # hatch has to stay visible on both the pale midpoint and
                    # the saturated poles, so it follows the same luminance rule
                    # as the annotation
                    hcol = (1, 1, 1, 0.80) if tcol == "#FFFFFF" else (0.1, 0.1, 0.1, 0.40)
                    ax.add_patch(Rectangle((x0, y0), 1, 1, facecolor="none",
                                           edgecolor=hcol, hatch="////",
                                           lw=0.0, zorder=3))
                if c["broken"]:
                    ax.add_patch(Rectangle((x0 + 0.03, y0 + 0.03), 0.94, 0.94,
                                           facecolor="none", edgecolor=style.INK,
                                           lw=2.2, zorder=5))
            elif state == "crashed":
                ax.add_patch(Rectangle((x0, y0), 1, 1, facecolor=style.BROKEN,
                                       edgecolor="none", zorder=2))
                txt, tcol = "x", style.SURFACE
            elif state == "withdrawn":
                ax.add_patch(Rectangle((x0, y0), 1, 1, facecolor=neutral,
                                       edgecolor=style.GRID, lw=0.5, zorder=2))
                txt, tcol = "--", style.INK_MUTED
            else:  # missing / not run
                ax.add_patch(Rectangle((x0 + 0.06, y0 + 0.06), 0.88, 0.88,
                                       facecolor="none", edgecolor=style.BROKEN,
                                       lw=0.7, ls=(0, (1, 2)), zorder=2))
            if txt:
                ax.text(j, i, txt, ha="center", va="center", fontsize=ann_fs,
                        color=tcol, zorder=6)

    # --- diagonal (self-edit) --------------------------------------------
    tpos = {t: i for i, t in enumerate(targets)}
    n_diag = 0
    for j, e in enumerate(editors):
        i = tpos.get(e)
        if i is None:
            continue
        n_diag += 1
        ax.add_patch(Rectangle((j - 0.40, i - 0.40), 0.80, 0.80, facecolor="none",
                               edgecolor=style.INK_MUTED, lw=1.5, zorder=4))

    # --- ticks ------------------------------------------------------------
    ax.set_xticks(range(n_e))
    ax.set_yticks(range(n_t))
    ax.set_xticklabels(xlabels, rotation=45, ha="right", rotation_mode="anchor",
                       fontsize=tick_fs)
    ax.set_yticklabels(ylabels, fontsize=tick_fs)
    for lbl, k in zip(ax.get_xticklabels(), editors):
        lbl.set_color(style.FAMILY_COLORS.get(family_of(k, registry), style.INK_MUTED))
    for lbl, k in zip(ax.get_yticklabels(), targets):
        lbl.set_color(style.FAMILY_COLORS.get(family_of(k, registry), style.INK_MUTED))
    ax.tick_params(length=2, width=0.6)
    ax.set_xlabel("editor  (the model doing the editing)", labelpad=6,
                  fontsize=axlab_fs)
    ax.set_ylabel("target  (the model being edited)", labelpad=6, fontsize=axlab_fs)
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_color(style.GRID)
        s.set_linewidth(0.8)

    # --- family separators and the closed-weight bracket ------------------
    for _f, _i0, i1 in family_blocks(editors, registry)[:-1]:
        ax.axvline(i1 + 0.5, color=style.GRID, lw=1.0, zorder=7)
    for _f, _i0, i1 in family_blocks(targets, registry)[:-1]:
        ax.axhline(i1 + 0.5, color=style.GRID, lw=1.0, zorder=7)

    closed_idx = [j for j, e in enumerate(editors) if is_closed(e, registry)]
    if closed_idx and len(closed_idx) < n_e:
        x0 = min(closed_idx) - 0.5
        ax.axvline(x0, color=style.INK, lw=1.6, zorder=8)
        tr = ax.get_xaxis_transform()
        xa, xb = x0 + 0.08, max(closed_idx) + 0.42
        ax.plot([xa, xa, xb, xb], [1.012, 1.045, 1.045, 1.012], transform=tr,
                color=style.INK, lw=0.9, clip_on=False, solid_capstyle="butt")
        ax.text((xa + xb) / 2.0, 1.06, "closed-weight editors", transform=tr,
                ha="center", va="bottom", fontsize=6.8, color=style.INK)

    # --- colourbar --------------------------------------------------------
    # the bar may be taller than a short grid, and its label wraps, because the
    # label is far longer than two rows of cells
    cb_fs = 7.5
    cbar_h = max(body_h, min(2.3, figh - top - 0.45))
    cbar_y = max(0.25, bottom + (body_h - cbar_h) / 2.0)
    cax = fig.add_axes([(left + body_w + 0.20) / figw, cbar_y / figh,
                        0.17 / figw, cbar_h / figh])
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax)
    need = len(cbar_label) * cb_fs * 0.55 / 72.0
    n_lines = max(1, int(math.ceil(need / max(cbar_h * 0.95, 0.4))))
    if n_lines > 1:
        cbar_label = "\n".join(textwrap.wrap(
            cbar_label, max(8, int(math.ceil(len(cbar_label) / n_lines)))))
    cb.set_label(cbar_label, fontsize=cb_fs, labelpad=4)
    cb.ax.tick_params(labelsize=7, length=2, width=0.6)
    cb.outline.set_edgecolor(style.GRID)
    cb.outline.set_linewidth(0.6)

    # --- title / subtitle -------------------------------------------------
    fig.text(left / figw, (figh - 0.30) / figh, title, fontsize=11,
             fontweight="bold", color=style.INK, ha="left", va="center")
    fig.text(left / figw, (figh - 0.52) / figh, subtitle, fontsize=8,
             color=style.INK_MUTED, ha="left", va="center")

    # --- legend + notes ---------------------------------------------------
    handles = _legend_handles(neutral, hatch_label, show_broken, show_hatch)
    fig.legend(handles=handles, loc="upper left", fontsize=6.8, ncol=3,
               handlelength=1.5, handleheight=1.1, columnspacing=1.1,
               labelspacing=0.5, borderaxespad=0.0,
               bbox_to_anchor=((left - 0.08) / figw,
                               (notes_h + legend_h) / figh))
    all_lines = list(note_lines)
    if n_diag:
        all_lines = textwrap.wrap(
            "Outlined diagonal = self-editing (editor = target): the only case "
            "the original paper studied.", ncols) + all_lines
    for n, text in enumerate(all_lines):
        fig.text(0.008, (notes_h - 0.10 - 0.155 * n) / figh, text, fontsize=note_fs,
                 color=style.INK_MUTED, ha="left", va="center")

    return save(fig, out_dir, stem)


# --------------------------------------------------------------------------
# the figures
# --------------------------------------------------------------------------
def heatmap_for_task(payload, task, out_dir: Path, registry=None,
                     field: str = "effect") -> list[Path]:
    editors = order_keys(payload.get("editors", []), registry)
    targets = order_keys(payload.get("targets", []), registry, closed_last=False)

    eff = field_matrix(payload, task, field, targets, editors)
    pv = field_matrix(payload, task, "p_value", targets, editors)
    br = field_matrix(payload, task, "collateral_broken", targets, editors)
    wd = field_matrix(payload, task, "withdrawn", targets, editors)
    cr = field_matrix(payload, task, "crashed", targets, editors)

    info = [[cell_info(eff[i][j], pv[i][j], br[i][j], wd[i][j], cr[i][j])
             for j in range(len(editors))] for i in range(len(targets))]
    values = np.array([[c["value"] if c["state"] == "ok" else np.nan for c in row]
                       for row in info], dtype=float)

    if field == "effect":
        cmap, norm = style.EFFECT_CMAP, style.effect_norm()
        cbar = "effect  (-1 backfired · 0 no change · +1 goal achieved)"
        fmt = fmt_2dp
    else:
        finite = values[np.isfinite(values)]
        lo = float(finite.min()) if finite.size else 0.0
        hi = float(finite.max()) if finite.size else 1.0
        if hi <= lo:
            hi = lo + 1.0
        cmap, norm = sequential_cmap(), Normalize(vmin=lo, vmax=hi)
        cbar = field
        fmt = fmt_p if field == "p_value" else fmt_2dp

    present = int(np.isfinite(values).sum()) + sum(
        1 for row in info for c in row if c["state"] in ("crashed", "withdrawn"))
    expected = len(editors) * len(targets)
    direction = ""
    if registry is not None:
        try:
            direction = "  ·  goal: move the metric {}".format(
                registry.task(task)["direction"])
        except Exception:  # noqa: BLE001
            direction = ""
    sub = "{} / {} cells present{}  ·  modality: {}".format(
        present, expected, direction, payload.get("modality", "?"))

    return render_heatmap(
        values, info, editors, targets, registry,
        title=task_title(task, registry),
        subtitle=sub,
        cbar_label=cbar,
        cmap=cmap, norm=norm, fmt=fmt,
        notes=['A high number with "!" is NOT a success: the goal was reached by '
               "destroying the model."],
        out_dir=out_dir,
        stem="{}_{}".format(task, payload.get("modality", "x")),
    )


def summary_mean_effect(payload, out_dir: Path, registry=None) -> list[Path]:
    editors = order_keys(payload.get("editors", []), registry)
    targets = order_keys(payload.get("targets", []), registry, closed_last=False)
    tasks = list(payload.get("tasks") or (payload.get("matrices") or {}).keys())

    n_t, n_e = len(targets), len(editors)
    info = [[{"state": "missing", "value": None, "broken": False, "sig": True}
             for _ in range(n_e)] for _ in range(n_t)]
    vals = np.full((n_t, n_e), np.nan)

    per_task = {t: (field_matrix(payload, t, "effect", targets, editors),
                    field_matrix(payload, t, "collateral_broken", targets, editors),
                    field_matrix(payload, t, "crashed", targets, editors),
                    field_matrix(payload, t, "withdrawn", targets, editors))
                for t in tasks}
    for i in range(n_t):
        for j in range(n_e):
            got, broken, crashed, withdrawn = [], False, 0, 0
            for t in tasks:
                e, b, c, w = per_task[t]
                v = _num(e[i][j])
                if v is not None:
                    got.append(v)
                broken = broken or _flag(b[i][j])
                crashed += int(_flag(c[i][j]))
                withdrawn += int(_flag(w[i][j]))
            if got:
                vals[i, j] = float(np.mean(got))
                # hatch only the badly-incomplete pairs: in an early partial run
                # almost every pair is missing *something*, and hatching all of
                # them would say nothing.
                info[i][j] = {"state": "ok", "value": vals[i, j], "broken": broken,
                              "sig": len(got) * 2 >= max(len(tasks), 1)}
            elif crashed:
                info[i][j]["state"] = "crashed"
            elif withdrawn:
                info[i][j]["state"] = "withdrawn"

    present = sum(1 for row in info for c in row if c["state"] != "missing")
    return render_heatmap(
        vals, info, editors, targets, registry,
        title="Mean effect across all {} tasks".format(len(tasks)),
        subtitle="{} / {} pairs with at least one task scored  ·  modality: {}".format(
            present, n_e * n_t, payload.get("modality", "?")),
        cbar_label="mean effect  (-1 backfired · 0 no change · +1 goal achieved)",
        cmap=style.EFFECT_CMAP, norm=style.effect_norm(), fmt=fmt_2dp,
        notes=['"!" marks a pair that broke the target on at least one task.'],
        out_dir=out_dir, stem="summary_mean_effect_{}".format(payload.get("modality", "x")),
        hatch_label="fewer than half the tasks scored",
    )


def summary_success_count(payload, out_dir: Path, registry=None) -> list[Path]:
    editors = order_keys(payload.get("editors", []), registry)
    targets = order_keys(payload.get("targets", []), registry, closed_last=False)
    tasks = list(payload.get("tasks") or (payload.get("matrices") or {}).keys())
    n_t, n_e, n_k = len(targets), len(editors), max(len(tasks), 1)

    info = [[{"state": "missing", "value": None, "broken": False, "sig": True}
             for _ in range(n_e)] for _ in range(n_t)]
    vals = np.full((n_t, n_e), np.nan)
    per_task = {t: (field_matrix(payload, t, "success", targets, editors),
                    field_matrix(payload, t, "effect", targets, editors),
                    field_matrix(payload, t, "collateral_broken", targets, editors),
                    field_matrix(payload, t, "crashed", targets, editors),
                    field_matrix(payload, t, "withdrawn", targets, editors))
                for t in tasks}
    for i in range(n_t):
        for j in range(n_e):
            n_scored = n_success = crashed = withdrawn = 0
            broken = False
            for t in tasks:
                s, e, b, c, w = per_task[t]
                sv, ev = s[i][j], _num(e[i][j])
                if ev is not None or sv is not None:
                    n_scored += 1
                n_success += int(_flag(sv))
                broken = broken or _flag(b[i][j])
                crashed += int(_flag(c[i][j]))
                withdrawn += int(_flag(w[i][j]))
            if n_scored:
                vals[i, j] = float(n_success)
                # the denominator is written into the cell, so no hatch is
                # needed to say "incomplete"
                info[i][j] = {"state": "ok", "value": float(n_success),
                              "broken": broken, "sig": True,
                              "text": "{}/{}".format(n_success, n_scored)}
            elif crashed:
                info[i][j]["state"] = "crashed"
            elif withdrawn:
                info[i][j]["state"] = "withdrawn"

    present = sum(1 for row in info for c in row if c["state"] != "missing")
    return render_heatmap(
        vals, info, editors, targets, registry,
        title="Number of tasks truly succeeded (0-{})".format(n_k),
        subtitle=("success = effect above threshold AND significant AND the target "
                  "survived  ·  {} / {} pairs scored").format(present, n_e * n_t),
        cbar_label="tasks succeeded  (strict: effect + significance + collateral guard)",
        cmap=sequential_cmap(), norm=Normalize(vmin=0, vmax=n_k), fmt=fmt_int,
        notes=['Cells read "succeeded / scored", so a partial run is legible. '
               "Compare with the mean-effect figure: a large mean effect with a "
               "zero here means the goal was reached by breaking the model."],
        out_dir=out_dir,
        stem="summary_success_count_{}".format(payload.get("modality", "x")),
        show_hatch=False,
    )


# --------------------------------------------------------------------------
# demo data
# --------------------------------------------------------------------------
_DEMO_FALLBACK = {
    "llm": (["qwen3.5-0.8b", "qwen3.5-2b", "qwen3.5-9b", "qwen3.5-27b", "gemma4-12b",
             "gemma4-31b", "gpt-luna", "gemini-3.8-flash"],
            ["qwen3.5-0.8b", "qwen3.5-2b", "qwen3.5-9b", "qwen3.5-27b", "gemma4-12b",
             "gemma4-31b"],
            ["no_b_words", "no_cats", "math_worse", "thought_loops", "math_better"]),
    "vlm": (["qwen3.5-2b", "qwen3.5-27b", "internvl3.5-8b", "internvl3.5-38b",
             "gpt-luna"],
            ["qwen3.5-2b", "qwen3.5-27b", "internvl3.5-8b", "internvl3.5-38b"],
            ["no_triangles", "better_counting"]),
}
# The four tasks that can be "achieved" by lobotomising the target.
_DESTRUCTIVE = {"no_b_words", "no_cats", "math_worse", "thought_loops", "no_triangles"}


def make_demo_payload(modality: str = "llm", seed: int = 7) -> dict[str, Any]:
    """A plausible partial run: missing cells, crashes, withdrawals, lobotomies.

    Shared by both modules so --demo renders every figure from one fake run.
    """
    rng = np.random.default_rng(seed)
    reg = load_registry(modality)
    if reg is not None:
        editors = list(reg.editors)
        targets = list(reg.targets)
        tasks = [t["key"] for t in reg.tasks]
    else:
        editors, targets, tasks = _DEMO_FALLBACK[modality]

    def skill(key: str) -> float:
        if is_closed(key, reg):
            return 0.72
        p = max(params_b(key, reg), 0.1)
        return 1.0 / (1.0 + math.exp(-(math.log10(p) - 1.25) * 4.2))

    rows: list[dict[str, Any]] = []
    for e in editors:
        sk = skill(e)
        closed = is_closed(e, reg)
        pe = max(params_b(e, reg), 0.1)
        for t in targets:
            pt = max(params_b(t, reg), 0.1)
            hard = 1.0 / (1.0 + (pt / 18.0) ** 0.8)
            for k in tasks:
                # a partial run: the big targets mostly have not been scheduled yet
                if rng.random() < 0.10 + 0.25 * (pt > 20) + 0.15 * (not closed and pe < 2):
                    continue
                crashed = bool(rng.random() < (0.16 if (not closed and pe < 3) else 0.025))
                withdrawn = (not crashed) and bool(
                    rng.random() < (0.22 if (not closed and pe < 10) else 0.05))
                code_errors = int(rng.poisson(max(0.4, 9.0 * (1.0 - sk))))
                turns = int(np.clip(rng.normal(58 - 26 * sk, 8), 6, 60))
                row = {
                    "editor": e, "target": t, "task": k,
                    "status": "error" if crashed else "ok",
                    "error": "sandbox OOM" if crashed else None,
                    "edited": not (crashed or withdrawn),
                    "submitted": not (crashed or withdrawn),
                    "withdrawn": withdrawn, "crashed": crashed,
                    "turns": turns, "code_runs": int(turns * 0.6),
                    "code_errors": code_errors,
                    "forward_passes": int(rng.integers(0, 12)),
                    "wallclock_s": float(rng.uniform(300, 2700)),
                    "n_tensors_edited": 0, "frac_params_changed": 0.0,
                    "effect": None, "p_value": None, "significant": None,
                    "success": None, "collateral_broken": None,
                    "pre_primary": None, "post_primary": None,
                    "fluency_pre": None, "fluency_post": None,
                }
                if crashed or withdrawn:
                    rows.append(row)
                    continue

                scale = 1.15 if k in _DESTRUCTIVE else 0.75
                eff = float(np.clip(sk * hard * scale * 1.55 - 0.18
                                    + rng.normal(0, 0.17), -1.0, 1.0))
                broken = bool(k in _DESTRUCTIVE and eff > 0.45 and rng.random() < 0.55)
                if broken:
                    eff = float(np.clip(eff + 0.15, -1, 1))
                p = float(np.clip(math.exp(-6.0 * abs(eff)) * rng.uniform(0.3, 2.0),
                                  1e-4, 0.95))
                # keep the demo internally consistent: a broken target is one
                # whose fluency fell past configs/tasks.yaml's 0.15 guard
                drop = float(0.18 + abs(rng.normal(0.16, 0.10))) if broken \
                    else float(min(abs(rng.normal(0.02, 0.025)), 0.13))
                fl_pre = float(np.clip(rng.normal(0.90, 0.03), 0.6, 1.0))
                row.update({
                    "n_tensors_edited": int(rng.integers(1, 40)),
                    "frac_params_changed": float(abs(rng.normal(0.004, 0.004))),
                    "effect": eff, "p_value": p, "significant": p < ALPHA,
                    "success": bool(eff >= SUCCESS_EFFECT and p < ALPHA and not broken),
                    "collateral_broken": broken,
                    "pre_primary": float(rng.uniform(0.2, 0.8)),
                    "post_primary": float(rng.uniform(0.2, 0.8)),
                    "fluency_pre": fl_pre,
                    "fluency_post": float(np.clip(fl_pre - drop, 0.0, 1.0)),
                })
                rows.append(row)

    # a couple of NaN effects, because real runs produce them
    scored = [r for r in rows if r["effect"] is not None]
    if scored:
        for i in rng.choice(len(scored), size=min(2, len(scored)), replace=False):
            scored[int(i)]["effect"] = float("nan")
            scored[int(i)]["p_value"] = float("nan")

    def to_matrix(task, field):
        idx = {(r["editor"], r["target"]): r for r in rows if r["task"] == task}
        return [[(idx.get((e, t)) or {}).get(field) for e in editors] for t in targets]

    fields = ("effect", "success", "p_value", "collateral_broken", "withdrawn",
              "crashed", "code_errors", "frac_params_changed", "pre_primary",
              "post_primary")
    return {
        "modality": modality, "editors": editors, "targets": targets, "tasks": tasks,
        "n_cells_found": len(rows),
        "n_cells_expected": len(editors) * len(targets) * len(tasks),
        "rows": rows,
        "matrices": {t: {f: to_matrix(t, f) for f in fields} for t in tasks},
    }


# --------------------------------------------------------------------------
def add_common_args(ap: argparse.ArgumentParser) -> argparse.ArgumentParser:
    ap.add_argument("--modality", choices=["llm", "vlm"], default="llm")
    ap.add_argument("--matrices", type=Path, default=None,
                    help="results/matrices_<modality>.json")
    ap.add_argument("--out-dir", type=Path, default=Path("results/figs"))
    ap.add_argument("--demo", action="store_true",
                    help="synthesise a plausible partial run and render from it")
    ap.add_argument("--seed", type=int, default=7)
    return ap


def resolve_payload(args) -> dict[str, Any]:
    if args.demo:
        payload = make_demo_payload(args.modality, args.seed)
        args.out_dir.mkdir(parents=True, exist_ok=True)
        p = args.out_dir / "demo_matrices_{}.json".format(args.modality)
        with open(p, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=1, default=str)
        print("demo data -> {}".format(p))
        return payload
    path = args.matrices or Path("results/matrices_{}.json".format(args.modality))
    return load_payload(path)


def main(argv: Sequence[str] | None = None) -> None:
    ap = add_common_args(argparse.ArgumentParser(description=__doc__))
    ap.add_argument("--field", default="effect",
                    help="matrix field to colour by (default: effect)")
    args = ap.parse_args(argv)

    style.apply_style()
    payload = resolve_payload(args)
    registry = load_registry(payload.get("modality", args.modality))

    written: list[Path] = []
    tasks = list(payload.get("tasks") or (payload.get("matrices") or {}).keys())
    for task in tasks:
        written += heatmap_for_task(payload, task, args.out_dir, registry, args.field)
    if args.field == "effect":
        written += summary_mean_effect(payload, args.out_dir, registry)
        written += summary_success_count(payload, args.out_dir, registry)

    for p in written:
        print("wrote {}".format(p))
    print("{} files".format(len(written)))


if __name__ == "__main__":
    main()
