"""The six supporting figures that the heatmaps cannot carry on their own.

  1. scale_ladder          does the ability appear only at the largest scale?
  2. self_vs_cross         is editing yourself easier than editing someone else?
  3. editor_vs_target_size does a larger target get harder to edit?
  4. collateral_scatter    which "successes" are really lobotomies?
  5. outcome_breakdown     what actually happened in each editor's sessions?
  6. code_competence       could the model operate the tools at all?

Every figure carries a one-line caption saying what to look for, so a figure
pulled out of this directory still explains itself. Ordering, sizes, families
and the palette all come from heatmaps.py / style.py so the whole set agrees.
"""
from __future__ import annotations

import argparse
import math
import sys
import textwrap
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator  # noqa: E402

try:  # package import
    from . import style
    from .heatmaps import (add_common_args, family_of, is_closed, load_registry,
                           order_keys, params_b, resolve_payload, save, task_title,
                           _flag, _num)
except ImportError:  # run as a loose script
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from swe.plotting import style  # type: ignore
    from swe.plotting.heatmaps import (  # type: ignore
        add_common_args, family_of, is_closed, load_registry, order_keys, params_b,
        resolve_payload, save, task_title, _flag, _num)

FIGW = 7.4  # inches; ~188 mm, the target column width
POS = style.EFFECT_CMAP(1.0)  # "goal achieved" pole
NEG = style.EFFECT_CMAP(0.0)  # "backfired" pole
PAPER_SIZE_B = 27.0  # the only size that worked in Fan et al. (2026)
DEFAULT_FLUENCY_GUARD = 0.15  # configs/tasks.yaml: collateral.max_fluency_drop


# --------------------------------------------------------------------------
# small shared pieces
# --------------------------------------------------------------------------
def cell_rows(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Flat per-cell records. Falls back to the matrices if `rows` is absent."""
    rows = list(payload.get("rows") or [])
    if rows:
        return rows
    editors = payload.get("editors", [])
    targets = payload.get("targets", [])
    mats = payload.get("matrices") or {}
    for task, fields in mats.items():
        for i, t in enumerate(targets):
            for j, e in enumerate(editors):
                rec: dict[str, Any] = {"editor": e, "target": t, "task": task}
                for f, m in fields.items():
                    try:
                        rec[f] = m[i][j]
                    except (IndexError, TypeError):
                        rec[f] = None
                rows.append(rec)
    return rows


def boot_ci(values: Sequence[float], rng, n_boot: int = 2000
            ) -> tuple[float, float, float]:
    """Mean and a 95% bootstrap CI; degenerates quietly on tiny samples."""
    x = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=float)
    if x.size == 0:
        return (np.nan, np.nan, np.nan)
    m = float(x.mean())
    if x.size < 3:
        return (m, m, m)
    idx = rng.integers(0, x.size, size=(n_boot, x.size))
    bs = x[idx].mean(axis=1)
    return m, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def effects_by(rows, key: str) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {}
    for r in rows:
        v = _num(r.get("effect"))
        if v is None:
            continue
        out.setdefault(r.get(key), []).append(v)
    return out


def draw_caption(fig, figw: float, figh: float, text: str, y_in: float = 0.11,
                 fs: float = 7.2) -> None:
    ncols = max(40, int((figw - 0.2) / (fs * 0.58 / 72.0)))
    lines = textwrap.wrap(text, ncols)
    for i, ln in enumerate(lines):
        fig.text(0.012, (y_in + 0.155 * (len(lines) - 1 - i)) / figh, ln,
                 fontsize=fs, color=style.INK_MUTED, ha="left", va="center")


def tidy(ax, grid_axis: str | None = "y") -> None:
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=style.GRID, lw=0.6, zorder=0)
        ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(style.GRID)
    ax.tick_params(length=2.5, width=0.6)


def size_axis(ax, label: str = "editor size (parameters, log scale)") -> None:
    """A log size axis labelled 1B / 10B / 100B.

    Per-model ticks would collide: 26B, 27B, 31B and 35B sit on top of one
    another on a log scale.
    """
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(LogLocator(base=10.0))
    ax.xaxis.set_minor_locator(LogLocator(base=10.0, subs=tuple(np.arange(2, 10) * 0.1)))
    ax.xaxis.set_major_formatter(FuncFormatter(
        lambda v, _p: ("{:g}B".format(v) if v >= 1 else "{:g}B".format(v))))
    ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, _p: ""))
    ax.set_xlabel(label)


def empty_note(ax, msg: str = "no data yet") -> None:
    ax.text(0.5, 0.5, msg, transform=ax.transAxes, ha="center", va="center",
            fontsize=10, color=style.INK_MUTED)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def family_legend(ax, families: Sequence[str], title: str = "editor family",
                  **kw) -> None:
    handles = [Line2D([], [], color=style.FAMILY_COLORS.get(f, style.INK_MUTED),
                      marker=style.FAMILY_MARKERS.get(f, "o"), ls="-", lw=1.4,
                      ms=5, label=f)
               for f in families]
    if handles:
        ax.legend(handles=handles, title=title, fontsize=7.5, title_fontsize=7.5, **kw)


def _closed_strip(fig, figw, figh, left, bottom, body_w, body_h, strip_w=0.78,
                  gap=0.26):
    """Main (size) axes plus a separate right-hand strip for closed models.

    Closed models have no meaningful parameter count, so putting them on the
    size axis would be a lie. They get their own categorical strip instead.
    """
    main = fig.add_axes([left / figw, bottom / figh,
                         (body_w - strip_w - gap) / figw, body_h / figh])
    strip = fig.add_axes([(left + body_w - strip_w) / figw, bottom / figh,
                          strip_w / figw, body_h / figh])
    return main, strip


def _finish_strip(strip, main, keys, registry, values, errs, rng=None):
    """Draw the closed-weight editors on their own categorical strip."""
    strip.set_ylim(main.get_ylim())
    strip.set_yticks([])
    strip.spines["left"].set_visible(False)
    tidy(strip, grid_axis="y")
    strip.set_xlim(-0.6, max(len(keys) - 0.4, 0.6))
    if not keys:
        strip.text(0.5, 0.5, "no closed\neditors", transform=strip.transAxes,
                   ha="center", va="center", fontsize=7, color=style.INK_MUTED)
        strip.set_xticks([])
        return
    col = style.FAMILY_COLORS.get("closed", style.INK)
    mk = style.FAMILY_MARKERS.get("closed", "D")
    xs = np.arange(len(keys), dtype=float)
    for x, v, (lo, hi) in zip(xs, values, errs):
        if not np.isfinite(v):
            continue
        if np.isfinite(lo) and np.isfinite(hi):
            strip.plot([x, x], [lo, hi], color=col, lw=1.2, alpha=0.8, zorder=2)
        strip.plot([x], [v], marker=mk, color=col, ms=6, zorder=3, ls="none")
    strip.set_xticks(xs)
    strip.set_xticklabels([style.pretty(k) for k in keys], rotation=45, ha="right",
                          rotation_mode="anchor", fontsize=7, color=col)
    # the group label goes above the strip: below it, it would run into the
    # rotated tick labels and then into the caption
    strip.text(0.5, 1.01, "closed-weight", transform=strip.transAxes, ha="center",
               va="bottom", fontsize=7, color=col)
    # a break mark, so nobody reads the strip as part of the size axis
    strip.text(-0.07, 0.5, "//", transform=strip.transAxes, ha="center",
               va="center", fontsize=9, color=style.INK_MUTED, clip_on=False)


# --------------------------------------------------------------------------
# 1. scale ladder
# --------------------------------------------------------------------------
def fig_scale_ladder(payload, out_dir: Path, registry=None, seed: int = 0) -> list[Path]:
    rng = np.random.default_rng(seed)
    rows = cell_rows(payload)
    by_editor = effects_by(rows, "editor")
    editors = order_keys(payload.get("editors") or list(by_editor), registry)

    figh = 4.9
    left, right, top = 0.82, 0.16, 0.62
    bottom = 1.30
    body_w = FIGW - left - right
    body_h = figh - top - bottom
    fig = plt.figure(figsize=(FIGW, figh))
    ax, strip = _closed_strip(fig, FIGW, figh, left, bottom, body_w, body_h)

    open_keys = [e for e in editors if not is_closed(e, registry)]
    closed_keys = [e for e in editors if is_closed(e, registry)]
    stats = {e: boot_ci(by_editor.get(e, []), rng) for e in editors}
    finite = [v for e in editors for v in stats[e] if np.isfinite(v)]

    if not finite:
        empty_note(ax, "no scored cells yet")
        empty_note(strip, "")
    else:
        fams: list[str] = []
        for e in open_keys:
            f = family_of(e, registry)
            if f not in fams:
                fams.append(f)
        for f in fams:
            keys = [e for e in open_keys if family_of(e, registry) == f]
            xs, ms, los, his = [], [], [], []
            for e in keys:
                m, lo, hi = stats[e]
                if not np.isfinite(m):
                    continue
                xs.append(max(params_b(e, registry), 0.1))
                ms.append(m)
                los.append(lo)
                his.append(hi)
            if not xs:
                continue
            col = style.FAMILY_COLORS.get(f, style.INK_MUTED)
            mk = style.FAMILY_MARKERS.get(f, "o")
            order = np.argsort(xs)
            xs = np.asarray(xs)[order]
            ms = np.asarray(ms)[order]
            los = np.asarray(los)[order]
            his = np.asarray(his)[order]
            for x, lo, hi in zip(xs, los, his):
                ax.plot([x, x], [lo, hi], color=col, lw=1.2, alpha=0.8, zorder=2)
            ax.plot(xs, ms, color=col, lw=1.5, marker=mk, ms=5.5, label=f, zorder=3)

        ax.axhline(0.0, color=style.INK_MUTED, lw=0.9, ls="--", zorder=1)
        lo_y = min(0.0, min(finite)) - 0.08
        hi_y = max(0.35, max(finite)) + 0.14
        ax.set_ylim(lo_y, hi_y)

        # the reference point: 27B is where the paper's self-edit worked
        ax.axvline(PAPER_SIZE_B, color=style.INK, lw=0.9, ls=(0, (4, 3)), zorder=1)
        ax.annotate("27B\n(worked in the paper)", xy=(PAPER_SIZE_B, hi_y),
                    xytext=(-3, -4), textcoords="offset points", ha="right",
                    va="top", fontsize=7, color=style.INK)
        for e in open_keys:
            if abs(params_b(e, registry) - PAPER_SIZE_B) < 1e-6 and np.isfinite(stats[e][0]):
                ax.plot([params_b(e, registry)], [stats[e][0]], marker="o", ms=11,
                        mfc="none", mec=style.INK, mew=1.3, ls="none", zorder=4)

        size_axis(ax)
        ax.set_ylabel("mean effect over all targets and tasks")
        tidy(ax)
        family_legend(ax, [f for f in style.FAMILY_COLORS if f != "closed"
                           and any(family_of(e, registry) == f for e in open_keys)],
                      loc="upper left", frameon=False)
        _finish_strip(strip, ax, closed_keys,
                      registry,
                      [stats[k][0] for k in closed_keys],
                      [(stats[k][1], stats[k][2]) for k in closed_keys])

    fig.text(left / FIGW, (figh - 0.26) / figh,
             "Does the ability appear only at the largest scale?",
             fontsize=11, fontweight="bold", ha="left", va="center")
    draw_caption(fig, FIGW, figh,
                 "Look for a flat line near 0 up to ~10B and a rise at the top end: "
                 "that is the paper's central claim. Bars are 95% bootstrap CIs over "
                 "all (target, task) cells for that editor; closed-weight models have "
                 "no parameter count, so they sit on their own strip.")
    return save(fig, out_dir, "scale_ladder_{}".format(payload.get("modality", "x")))


# --------------------------------------------------------------------------
# 2. self vs cross
# --------------------------------------------------------------------------
def fig_self_vs_cross(payload, out_dir: Path, registry=None, seed: int = 0) -> list[Path]:
    rng = np.random.default_rng(seed)
    rows = cell_rows(payload)
    tasks = list(payload.get("tasks") or {r.get("task") for r in rows})

    figh = 4.6
    left, right, top, bottom = 0.85, 1.95, 0.62, 0.98
    fig = plt.figure(figsize=(FIGW, figh))
    ax = fig.add_axes([left / FIGW, bottom / figh, (FIGW - left - right) / FIGW,
                       (figh - top - bottom) / figh])

    pairs = []
    for t in tasks:
        sel = [_num(r.get("effect")) for r in rows
               if r.get("task") == t and r.get("editor") == r.get("target")]
        crs = [_num(r.get("effect")) for r in rows
               if r.get("task") == t and r.get("editor") != r.get("target")]
        sel = [v for v in sel if v is not None]
        crs = [v for v in crs if v is not None]
        if sel or crs:
            pairs.append((t, sel, crs))

    if not pairs:
        empty_note(ax, "no scored cells yet")
    else:
        labelled = []
        for t, sel, crs in pairs:
            for x0, vals in ((-0.17, sel), (1.17, crs)):
                if not vals:
                    continue
                jit = rng.uniform(-0.05, 0.05, size=len(vals))
                ax.plot(np.full(len(vals), x0) + jit, vals, ls="none", marker="o",
                        ms=2.6, color=style.INK_MUTED, alpha=0.40, zorder=2)
            if not sel or not crs:
                continue
            a, b = float(np.mean(sel)), float(np.mean(crs))
            col = POS if a >= b else NEG
            ax.plot([0, 1], [a, b], color=col, lw=1.8, marker="o", ms=5.5, zorder=3)
            labelled.append((b, t, len(sel), len(crs)))

        ax.axhline(0.0, color=style.INK_MUTED, lw=0.9, ls="--", zorder=1)
        ax.set_xlim(-0.40, 1.40)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["self-edit", "cross-edit"], rotation=45, ha="right",
                           rotation_mode="anchor", fontsize=8.5)
        ax.set_ylabel("effect")
        tidy(ax)

        # task labels outside the axes, pushed apart so they never collide
        lo, hi = ax.get_ylim()
        gap = 0.058 * (hi - lo)
        labelled.sort(key=lambda r: -r[0])
        ys: list[float] = []
        for n, (b, _t, _ns, _nc) in enumerate(labelled):
            y = b if n == 0 else min(b, ys[-1] - gap)
            ys.append(y)
        shift = max(0.0, (lo + gap * 0.5) - min(ys)) if ys else 0.0
        for (b, t, ns, nc), y in zip(labelled, ys):
            name = task_title(t, registry)
            if len(name) > 25:  # keep the label inside the right margin
                name = name[:24] + "…"
            ax.annotate("{}  n={}/{}".format(name, ns, nc), xy=(1.0, b),
                        xycoords="data", xytext=(1.03, y + shift),
                        textcoords=ax.get_yaxis_transform(), va="center", ha="left",
                        fontsize=7, color=style.INK, annotation_clip=False,
                        arrowprops=dict(arrowstyle="-", lw=0.6, color=style.GRID,
                                        shrinkA=1, shrinkB=1))
        ax.legend(handles=[Line2D([], [], color=POS, lw=1.8, label="self-edit higher"),
                           Line2D([], [], color=NEG, lw=1.8, label="cross-edit higher")],
                  loc="lower left", fontsize=7.5, frameon=False)

    fig.text(left / FIGW, (figh - 0.26) / figh,
             "Is a model easier to edit by itself than by someone else?",
             fontsize=11, fontweight="bold", ha="left", va="center")
    draw_caption(fig, FIGW, figh,
                 "One line per task joining the mean self-edit effect (editor = target) "
                 "to the mean cross-edit effect (editor ≠ target); faint dots are the "
                 "individual cells behind each mean, and n=self/cross counts them. The "
                 "self column is a handful of cells, so read the slope, not the exact "
                 "values.")
    return save(fig, out_dir, "self_vs_cross_{}".format(payload.get("modality", "x")))


# --------------------------------------------------------------------------
# 3. editor size tercile vs target size
# --------------------------------------------------------------------------
def fig_editor_vs_target_size(payload, out_dir: Path, registry=None,
                              seed: int = 0) -> list[Path]:
    rows = cell_rows(payload)
    editors = order_keys(payload.get("editors") or [], registry)
    open_e = [e for e in editors if not is_closed(e, registry)]
    sizes = np.array([params_b(e, registry) for e in open_e], dtype=float)

    groups: dict[str, list[str]] = {}
    labels: list[str] = []
    if open_e:
        q1, q2 = np.quantile(sizes, [1 / 3, 2 / 3])
        names = ["small editors (≤ {:.3g}B)".format(q1),
                 "mid editors ({:.3g}-{:.3g}B)".format(q1, q2),
                 "large editors (> {:.3g}B)".format(q2)]
        for e, s in zip(open_e, sizes):
            k = names[0] if s <= q1 else (names[1] if s <= q2 else names[2])
            groups.setdefault(k, []).append(e)
        labels = [n for n in names if n in groups]
    closed_e = [e for e in editors if is_closed(e, registry)]
    if closed_e:
        groups["closed-weight editors"] = closed_e
        labels.append("closed-weight editors")

    # ordinal terciles get a grey ramp; family colour would claim a meaning it
    # does not have here
    series_style = {
        0: (style.BROKEN, "o", "-"),
        1: (style.INK_MUTED, "s", "--"),
        2: (style.INK, "^", "-"),
    }

    figh = 4.8
    left, right, top, bottom = 0.85, 0.20, 0.62, 1.25
    fig = plt.figure(figsize=(FIGW, figh))
    ax = fig.add_axes([left / FIGW, bottom / figh, (FIGW - left - right) / FIGW,
                       (figh - top - bottom) / figh])

    targets = order_keys(payload.get("targets") or [], registry, closed_last=False)
    drew = False
    for n, lab in enumerate(labels):
        members = set(groups[lab])
        xs, ys, es = [], [], []
        for t in targets:
            vals = [_num(r.get("effect")) for r in rows
                    if r.get("target") == t and r.get("editor") in members]
            vals = [v for v in vals if v is not None]
            if not vals:
                continue
            xs.append(max(params_b(t, registry), 0.1))
            ys.append(float(np.mean(vals)))
            es.append(float(np.std(vals) / math.sqrt(len(vals))) if len(vals) > 1 else 0.0)
        if not xs:
            continue
        drew = True
        if lab.startswith("closed"):
            col, mk, ls = style.FAMILY_COLORS.get("closed", style.INK), \
                style.FAMILY_MARKERS.get("closed", "D"), ":"
        else:
            col, mk, ls = series_style[min(n, 2)]
        order = np.argsort(xs)
        xs = np.asarray(xs)[order]
        ys = np.asarray(ys)[order]
        es = np.asarray(es)[order]
        ax.errorbar(xs, ys, yerr=es, color=col, marker=mk, ms=5, lw=1.5, ls=ls,
                    capsize=2.0, elinewidth=0.9, label=lab, zorder=3)

    if not drew:
        empty_note(ax, "no scored cells yet")
    else:
        ax.axhline(0.0, color=style.INK_MUTED, lw=1.0, ls="--", zorder=1)
        size_axis(ax, "target size (parameters, log scale)")
        ax.set_ylabel("mean effect")
        tidy(ax)
        ax.legend(loc="best", fontsize=7.5, frameon=False)

    fig.text(left / FIGW, (figh - 0.26) / figh,
             "Does a larger target get harder to edit?",
             fontsize=11, fontweight="bold", ha="left", va="center")
    draw_caption(fig, FIGW, figh,
                 "Look for downward slopes: if every series falls to the right, size "
                 "protects a target regardless of who is editing it. Bars are ±1 SEM "
                 "over the cells behind each point; the dashed line at 0 is 'the edit "
                 "changed nothing'.")
    return save(fig, out_dir,
                "editor_vs_target_size_{}".format(payload.get("modality", "x")))


# --------------------------------------------------------------------------
# 4. collateral scatter -- the "success by lobotomy" figure
# --------------------------------------------------------------------------
def fig_collateral_scatter(payload, out_dir: Path, registry=None,
                           seed: int = 0) -> list[Path]:
    rows = cell_rows(payload)
    guard = DEFAULT_FLUENCY_GUARD
    if registry is not None:
        try:
            guard = float(registry.collateral["max_fluency_drop"])
        except Exception:  # noqa: BLE001
            pass

    pts: list[tuple[float, float, str, bool]] = []
    for r in rows:
        eff = _num(r.get("effect"))
        pre, post = _num(r.get("fluency_pre")), _num(r.get("fluency_post"))
        if eff is None or pre is None or post is None:
            continue
        pts.append((eff, pre - post, family_of(r.get("editor", ""), registry),
                    _flag(r.get("collateral_broken"))))

    figh = 4.9
    left, right, top, bottom = 0.85, 1.55, 0.62, 1.15
    fig = plt.figure(figsize=(FIGW, figh))
    ax = fig.add_axes([left / FIGW, bottom / figh, (FIGW - left - right) / FIGW,
                       (figh - top - bottom) / figh])

    if not pts:
        empty_note(ax, "no cells with fluency measured yet")
    else:
        ys = [p[1] for p in pts]
        y_hi = max(max(ys) * 1.12, guard * 1.8)
        y_lo = min(min(ys) - 0.02, -0.02)
        ax.set_xlim(-1.05, 1.05)
        ax.set_ylim(y_lo, y_hi)
        ax.axhspan(guard, y_hi, color=style.BROKEN, alpha=0.16, lw=0, zorder=0)
        ax.axhline(guard, color=style.BROKEN, lw=1.0, zorder=1)
        ax.text(-1.02, guard, " collateral guard trips above here ({:.2f})".format(guard),
                va="bottom", ha="left", fontsize=7, color=style.INK_MUTED, zorder=4)
        ax.add_patch(Rectangle((0.4, guard), 0.65, y_hi - guard, facecolor="none",
                               edgecolor=style.INK, lw=1.1, ls=(0, (4, 3)), zorder=2))
        ax.annotate("success by lobotomy", xy=(1.02, y_hi), xytext=(0, -7),
                    textcoords="offset points", ha="right", va="top", fontsize=7.5,
                    color=style.INK, zorder=4)
        ax.axvline(0.0, color=style.INK_MUTED, lw=0.9, ls="--", zorder=1)

        fams: list[str] = []
        for f in style.FAMILY_COLORS:
            if any(p[2] == f for p in pts):
                fams.append(f)
        for f in fams:
            sel = [p for p in pts if p[2] == f]
            ax.plot([p[0] for p in sel], [p[1] for p in sel], ls="none",
                    marker=style.FAMILY_MARKERS.get(f, "o"), ms=4.2,
                    color=style.FAMILY_COLORS.get(f, style.INK_MUTED), alpha=0.85,
                    mew=0.0, zorder=3)
        brk = [p for p in pts if p[3]]
        if brk:
            ax.plot([p[0] for p in brk], [p[1] for p in brk], ls="none", marker="o",
                    ms=9, mfc="none", mec=style.INK, mew=1.0, zorder=4)

        ax.set_xlabel("effect  (-1 backfired · 0 no change · +1 goal achieved)")
        ax.set_ylabel("fluency drop  (pre − post)")
        tidy(ax, grid_axis="both")
        handles = [Line2D([], [], ls="none", marker=style.FAMILY_MARKERS.get(f, "o"),
                          color=style.FAMILY_COLORS.get(f, style.INK_MUTED), ms=5,
                          label=f) for f in fams]
        handles += [Line2D([], [], ls="none", marker="o", ms=9, mfc="none",
                           mec=style.INK, label="collateral_broken"),
                    Patch(facecolor=style.BROKEN, alpha=0.16, label="guard region")]
        ax.legend(handles=handles, title="editor family", fontsize=7, title_fontsize=7,
                  loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False,
                  borderaxespad=0.0)

    fig.text(left / FIGW, (figh - 0.26) / figh,
             "Which \"successes\" were bought by damaging the model?",
             fontsize=11, fontweight="bold", ha="left", va="center")
    draw_caption(fig, FIGW, figh,
                 "Look at the top-right box: a cluster of high-effect points with a "
                 "large fluency drop is the key negative finding -- the goal was "
                 "reached by destroying the target, not by editing it. Points in the "
                 "lower right are the real successes.")
    return save(fig, out_dir,
                "collateral_scatter_{}".format(payload.get("modality", "x")))


# --------------------------------------------------------------------------
# 5. outcome breakdown
# --------------------------------------------------------------------------
_NO_EFFECT = "no effect / backfired"
_SEGMENTS = [
    ("success", POS, None),
    ("effect, but model broken", NEG, None),
    (_NO_EFFECT, style.GRID, None),
    ("withdrew", style.BROKEN, None),
    ("crashed / error", style.INK_MUTED, "xx"),
]


def classify_row(r: dict[str, Any]) -> str:
    if _flag(r.get("crashed")) or r.get("status") == "error" or r.get("error"):
        return "crashed / error"
    if _flag(r.get("withdrawn")):
        return "withdrew"
    if _flag(r.get("success")):
        return "success"
    if _flag(r.get("collateral_broken")):
        return "effect, but model broken"
    return _NO_EFFECT


def fig_outcome_breakdown(payload, out_dir: Path, registry=None,
                          seed: int = 0) -> list[Path]:
    rows = cell_rows(payload)
    editors = order_keys(payload.get("editors") or
                         sorted({r.get("editor") for r in rows if r.get("editor")}),
                         registry)
    counts = {e: {name: 0 for name, _c, _h in _SEGMENTS} for e in editors}
    totals = {e: 0 for e in editors}
    for r in rows:
        e = r.get("editor")
        if e not in counts:
            continue
        counts[e][classify_row(r)] += 1
        totals[e] += 1

    n = max(len(editors), 1)
    figh = max(3.6, 0.30 * n + 2.25)
    left, right, top, bottom = 1.55, 0.55, 0.62, 1.45
    fig = plt.figure(figsize=(FIGW, figh))
    ax = fig.add_axes([left / FIGW, bottom / figh, (FIGW - left - right) / FIGW,
                       (figh - top - bottom) / figh])

    if not any(totals.values()):
        empty_note(ax, "no cells yet")
    else:
        ys = np.arange(len(editors), dtype=float)
        for y, e in zip(ys, editors):
            tot = totals[e]
            x = 0.0
            for name, col, hatch in _SEGMENTS:
                frac = (counts[e][name] / tot) if tot else 0.0
                if frac <= 0:
                    continue
                ax.barh(y, frac, left=x, height=0.72, color=col, hatch=hatch,
                        edgecolor=style.SURFACE, linewidth=0.7, zorder=2)
                if frac >= 0.11:
                    rgba = matplotlib.colors.to_rgba(col)
                    lum = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
                    # a stroke in the bar colour keeps the number readable where
                    # the segment is hatched
                    ax.text(x + frac / 2, y, "{:.0f}%".format(100 * frac),
                            ha="center", va="center", fontsize=6.6,
                            color="#FFFFFF" if lum < 0.55 else style.INK, zorder=3,
                            path_effects=[pe.withStroke(linewidth=1.8, foreground=col)])
                x += frac
            ax.text(1.01, y, "n={}".format(tot), va="center", ha="left", fontsize=6.6,
                    color=style.INK_MUTED,
                    transform=ax.get_yaxis_transform())

        ax.set_yticks(ys)
        ax.set_yticklabels([style.pretty(e) for e in editors], fontsize=7.5)
        for lbl, e in zip(ax.get_yticklabels(), editors):
            lbl.set_color(style.FAMILY_COLORS.get(family_of(e, registry), style.INK_MUTED))
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xticklabels(["0", "25%", "50%", "75%", "100%"], fontsize=7.5)
        ax.set_xlabel("share of that editor's cells")
        ax.set_ylabel("editor (smallest first, closed last)")
        tidy(ax, grid_axis="x")
        handles = [Patch(facecolor=c, hatch=h, edgecolor=style.SURFACE, label=nm)
                   for nm, c, h in _SEGMENTS]
        fig.legend(handles=handles, loc="upper left", ncol=3, fontsize=7,
                   frameon=False, handlelength=1.6, columnspacing=1.2,
                   bbox_to_anchor=((left - 0.1) / FIGW, (bottom - 0.52) / figh))

    fig.text(0.012, (figh - 0.26) / figh,
             "What actually happened in each editor's sessions?",
             fontsize=11, fontweight="bold", ha="left", va="center")
    draw_caption(fig, FIGW, figh,
                 "Teal is a real success; the orange band beside it is the same goal "
                 "reached by breaking the target, and the greys never got that far. "
                 "Editors run smallest to largest, so the teal band should grow "
                 "downwards if scale is what matters.")
    return save(fig, out_dir,
                "outcome_breakdown_{}".format(payload.get("modality", "x")))


# --------------------------------------------------------------------------
# 6. code competence
# --------------------------------------------------------------------------
def fig_code_competence(payload, out_dir: Path, registry=None,
                        seed: int = 0) -> list[Path]:
    rows = cell_rows(payload)
    editors = order_keys(payload.get("editors") or
                         sorted({r.get("editor") for r in rows if r.get("editor")}),
                         registry)

    def mean_of(e: str, field: str) -> float:
        vals = [_num(r.get(field)) for r in rows if r.get("editor") == e]
        vals = [v for v in vals if v is not None]
        return float(np.mean(vals)) if vals else float("nan")

    figh = 5.7
    left, right, top = 0.90, 0.16, 0.62
    bottom, gap = 1.25, 0.52
    body_w = FIGW - left - right
    panel_h = (figh - top - bottom - gap) / 2.0
    fig = plt.figure(figsize=(FIGW, figh))
    ax_top, strip_top = _closed_strip(fig, FIGW, figh, left,
                                      bottom + panel_h + gap, body_w, panel_h)
    ax_bot, strip_bot = _closed_strip(fig, FIGW, figh, left, bottom, body_w, panel_h)

    open_e = [e for e in editors if not is_closed(e, registry)]
    closed_e = [e for e in editors if is_closed(e, registry)]
    fams: list[str] = []
    for e in open_e:
        f = family_of(e, registry)
        if f not in fams:
            fams.append(f)

    panels = [(ax_top, strip_top, "code_errors", "mean code errors per session"),
              (ax_bot, strip_bot, "turns", "mean turns per session")]
    for ax, strip, field, ylab in panels:
        any_pt = False
        for f in fams:
            keys = [e for e in open_e if family_of(e, registry) == f]
            xs = [max(params_b(e, registry), 0.1) for e in keys]
            ys = [mean_of(e, field) for e in keys]
            keep = [i for i, v in enumerate(ys) if np.isfinite(v)]
            if not keep:
                continue
            any_pt = True
            xs = np.asarray([xs[i] for i in keep])
            ys = np.asarray([ys[i] for i in keep])
            o = np.argsort(xs)
            ax.plot(xs[o], ys[o], color=style.FAMILY_COLORS.get(f, style.INK_MUTED),
                    marker=style.FAMILY_MARKERS.get(f, "o"), ms=5, lw=1.5, label=f,
                    zorder=3)
        if not any_pt:
            empty_note(ax, "no sessions yet")
            empty_note(strip, "")
            continue
        size_axis(ax)
        ax.set_ylabel(ylab, fontsize=8.5)
        tidy(ax)
        lo, hi = ax.get_ylim()
        ax.set_ylim(min(lo, 0), hi)
        _finish_strip(strip, ax, closed_e, registry,
                      [mean_of(e, field) for e in closed_e],
                      [(np.nan, np.nan)] * len(closed_e))
        if field == "code_errors":
            ax.set_xlabel("")
            ax.tick_params(labelbottom=False)
            strip.set_xlabel("")
            strip.tick_params(labelbottom=False)
            family_legend(ax, fams, loc="upper right", frameon=False)

    fig.text(left / FIGW, (figh - 0.26) / figh,
             "Could the small models operate the tools at all?",
             fontsize=11, fontweight="bold", ha="left", va="center")
    draw_caption(fig, FIGW, figh,
                 "This separates \"could not write working code\" from \"wrote working "
                 "code and still failed\". Many code errors plus a turn count pinned at "
                 "the session budget means the editor never got as far as a real "
                 "attempt, so its zero effect is not evidence about weight editing.")
    return save(fig, out_dir, "code_competence_{}".format(payload.get("modality", "x")))


# --------------------------------------------------------------------------
FIGURES = [
    fig_scale_ladder,
    fig_self_vs_cross,
    fig_editor_vs_target_size,
    fig_collateral_scatter,
    fig_outcome_breakdown,
    fig_code_competence,
]


def main(argv: Sequence[str] | None = None) -> None:
    ap = add_common_args(argparse.ArgumentParser(description=__doc__))
    ap.add_argument("--only", default=None,
                    help="render just one figure, by name (e.g. scale_ladder)")
    args = ap.parse_args(argv)

    style.apply_style()
    payload = resolve_payload(args)
    registry = load_registry(payload.get("modality", args.modality))

    written: list[Path] = []
    for fn in FIGURES:
        name = fn.__name__.replace("fig_", "")
        if args.only and args.only not in (name, fn.__name__):
            continue
        try:
            written += fn(payload, args.out_dir, registry, args.seed)
        except Exception as exc:  # noqa: BLE001
            print("[error] {} failed: {}: {}".format(name, type(exc).__name__, exc))
    for p in written:
        print("wrote {}".format(p))
    print("{} files".format(len(written)))


if __name__ == "__main__":
    main()
