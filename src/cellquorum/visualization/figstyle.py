"""Canonical publication figure-style contract for cellquorum.

Single source of truth for the house aesthetic extracted from AJ's published
figures: editable vector text, sans fonts, no top/right spines, a fixed
colorblind-safe categorical palette, condition→red/blue mapping, a diverging
norm centered at 0, a significance-star ladder, dual PNG+PDF saving, and
publication panel letters.

Biology-free: every study-specific value (gene names, condition labels) is a
function argument, never a module constant.
"""

from __future__ import annotations

import colorsys
import contextlib
import math
import re
import warnings
from collections.abc import Callable, Mapping, Sequence
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from cycler import cycler
from matplotlib.axes import Axes
from matplotlib.colors import TwoSlopeNorm
from matplotlib.figure import Figure

if TYPE_CHECKING:
    import anndata as ad
    from matplotlib.text import Text

    from cellquorum.stats.donor_comparison import TwoGroupTest

TEXT = "#202428"
NORMAL_BLUE = "#1B4F8A"
LE_RED = "#C41E3A"

# ---------------------------------------------------------------------------
# Directional colors (signature volcano blue/gray/red). These are the exact
# hex values from the legacy style module so existing visual tests still pass.
# ---------------------------------------------------------------------------
CELLQUORUM_BLUE = "#5A8BC4"  # Directional low / downregulated
CELLQUORUM_RED = "#C45A5A"  # Directional high / upregulated
CELLQUORUM_GRAY = "#BDBDBD"  # Neutral / non-significant

# ---------------------------------------------------------------------------
# QC-semantic / generic colors (NOT disease). These encode QC status and
# generic axis text, never a specific biology/condition.
# ---------------------------------------------------------------------------
TEXT_COLOR = "#25292C"
AXIS_COLOR = "#2C2C2C"
NORMAL_COLOR = "#24608F"
QC_FAIL_COLOR = "#7E858B"
DOUBLET_COLOR = "#D1495B"

# Single named continuous colormap knob (one source of truth). All continuous
# heatmap/scatter colormaps default to this constant.
SEQUENTIAL_CMAP: str = "viridis"

#: The orange ramp used for unsigned per-cell values on an embedding (gene expression, UCell
#: scores), from a light warm grey to a deep orange-brown. The low end is not white, so
#: near-zero cells stay visible on a white page; it darkens strictly with the value.
ORANGE_CMAP: str = "cq_orange"
_ORANGE_STOPS = ("#E9E2D8", "#F4C690", "#EE9448", "#CF5B1D", "#7F3410")


def _register_orange_cmap() -> None:
    """Make ``ORANGE_CMAP`` available to matplotlib by name (idempotent)."""
    import matplotlib
    from matplotlib.colors import LinearSegmentedColormap

    if ORANGE_CMAP not in matplotlib.colormaps:
        matplotlib.colormaps.register(
            LinearSegmentedColormap.from_list(ORANGE_CMAP, list(_ORANGE_STOPS), N=256)
        )


_register_orange_cmap()

#: The grant look, sampled from the three figures chosen for the grant: navy for the control
#: group, plum for the case group, deep navy titles, near-black ink, slate for subtitles and
#: statistics, pale grey for paired lines and reference lines.
GRANT_NORMAL = "#14304A"
GRANT_CASE = "#9C3F71"
GRANT_TITLE = "#132B44"
GRANT_INK = "#1C262E"
GRANT_SLATE = "#424F5D"
GRANT_PALE = "#CCD4DC"
GRANT_SEQUENTIAL_CMAP = "grant_sequential"  # pale lilac to plum, one direction
GRANT_DIVERGING_CMAP = "grant_diverging"  # navy to white to plum, about zero
_GRANT_SEQUENTIAL_STOPS = ("#DADFE6", "#B3A6BC", "#9E4976")


def _register_grant_cmaps() -> None:
    """Make the grant colour scales available to matplotlib by name (idempotent)."""
    import matplotlib
    from matplotlib.colors import LinearSegmentedColormap

    if GRANT_SEQUENTIAL_CMAP not in matplotlib.colormaps:
        matplotlib.colormaps.register(
            LinearSegmentedColormap.from_list(
                GRANT_SEQUENTIAL_CMAP, list(_GRANT_SEQUENTIAL_STOPS), N=256
            )
        )
    if GRANT_DIVERGING_CMAP not in matplotlib.colormaps:
        matplotlib.colormaps.register(
            LinearSegmentedColormap.from_list(
                GRANT_DIVERGING_CMAP, [GRANT_NORMAL, "#FFFFFF", GRANT_CASE], N=257
            )
        )


_register_grant_cmaps()

# Background panel colors (very subtle, used in volcano plot regions).
BACKGROUND_BLUE = "#E8F0F8"  # Light blue for downregulated region
BACKGROUND_GRAY = "#F5F5F5"  # Light gray for neutral region
BACKGROUND_RED = "#F8E8E8"  # Light red for upregulated region

# Figure sizing constants.
CELLQUORUM_FIGSIZE_SMALL = (6, 4)  # Single panel diagnostic
CELLQUORUM_FIGSIZE_WIDE = (10, 4)  # Wide single row
CELLQUORUM_FIGSIZE_SQUARE = (6, 6)  # Square plots (UMAP, etc)
CELLQUORUM_FIGSIZE_LARGE = (12, 8)  # Multi-panel figure

# LEGACY. Kept only because it is part of the exported surface; nothing in the
# engine draws from it any more. Do not use it for a new figure — use
# `palette_colors(n)` / `distinct_palette(n)`, which are the validated paths.
#
# Two reasons this one is not fit for categorical use: every entry is a Material
# 300-level pastel, so the set fails the chroma floor the validated palette is
# held to; and it contains an outright DUPLICATE — "#FFB74D" appears as both
# "Orange" and "Amber" — plus the near-duplicate pair #9575CD/#CE93D8. A group
# palette built by cycling this list therefore drew two different clusters in one
# identical hex on any figure with 12+ groups.
CELLQUORUM_CLUSTER_COLORS = [
    "#E57373",  # Coral red
    "#FFB74D",  # Orange
    "#81C784",  # Green
    "#64B5F6",  # Blue
    "#BA68C8",  # Purple
    "#FFD54F",  # Yellow
    "#4DB6AC",  # Teal
    "#F06292",  # Pink
    "#AED581",  # Light green
    "#4FC3F7",  # Light blue
    "#9575CD",  # Light purple
    "#FFB74D",  # Amber
    "#A1887F",  # Brown
    "#90A4AE",  # Blue gray
    "#EF9A9A",  # Light red
    "#C5E1A5",  # Lime
    "#80DEEA",  # Cyan
    "#CE93D8",  # Light purple
    "#FFCC80",  # Light orange
    "#BCAAA4",  # Light brown
]

# Named figure sizes and font sizes for the compact publication grammar.
FIGSIZE = {
    "single": (3.4, 3.2),
    "single_tall": (3.4, 4.0),
    "double": (6.85, 3.2),
    "double_tall": (6.85, 5.5),
    "triple": (6.85, 2.8),
    "embedding": (3.2, 3.0),
    "embedding_pair": (6.5, 3.0),
    "embedding_2x2": (6.5, 6.0),
    "dotplot": (7.5, 4.5),
    "violin": (3.4, 3.8),
    "violin_wide": (5.5, 3.8),
    "volcano": (3.8, 4.2),
    "heatmap": (6.85, 5.0),
}

FONTSIZE = {
    "panel_label": 11,
    "title": 9,
    "axis_title": 8,
    "tick": 7,
    "legend": 7,
    "annotation": 6.5,
}

# 18-hue ordered categorical palette. What it guarantees, MEASURED, is narrower than
# what this comment used to claim; the numbers below come from
# `cellquorum.visualization.palette_audit` and are pinned by
# tests/visualization/test_palette_audit.py, so they fail loudly if a hue changes. CAM02-UCS
# distance, worst of normal vision plus full-severity deuteranomaly / protanomaly /
# tritanomaly, on the light chart surface `#fcfcfb` (cellquorum renders light-mode only, so
# that is the only surface audited).
#
#   Slots 1-8   the validated dataviz reference categorical theme. ALL PAIRS separated
#               (worst 6.97, orange vs red under tritanomaly). Up to 8 categories can
#               be told apart by colour in any pairing.
#   Slots 9-18  overflow tier for high-cardinality use (many cell types / trajectory
#               states). ADJACENT pairs separated (worst 8.2), so an ordered legend or
#               a stacked bar reads correctly -- but NOT all-pairs: slots 3 and 11
#               (aqua/emerald) are 3.5 apart in NORMAL vision, and slots 6 and 12
#               (green/crimson) are 0.7 apart under deuteranomaly.
#
# That is not a bug to be fixed by picking nicer hues: perceptual space does not hold
# 18 mutually distinct colours at usable lightness. Past ~8 categories, identity has to
# come from direct labels or position, which every categorical figure in this engine
# provides. A repaired overflow tier reaching 6.97 all-pairs (i.e. bounded only by the
# reference theme itself) has been demonstrated and is available -- it is not applied
# because changing these hues repaints every figure already in a manuscript, which is a
# deliberate decision rather than a silent one.
#
# Do NOT reorder or add hues without re-running the audit:
#   from cellquorum.visualization.palette_audit import audit_palette, format_audit
#   print(format_audit(audit_palette(CATEGORICAL_PALETTE)))
# (The `skills/dataviz/scripts/validate_palette.py` this list was originally ordered by
# lives outside the repo and is not on this machine, which is exactly why the claim
# above went unchecked long enough to be wrong.)
CATEGORICAL_PALETTE: list[str] = [
    "#2a78d6",  # blue      (dataviz core 1)
    "#eb6834",  # orange    (dataviz core 2)
    "#1baf7a",  # aqua      (dataviz core 3)
    "#eda100",  # yellow    (dataviz core 4)
    "#e87ba4",  # magenta   (dataviz core 5)
    "#008300",  # green     (dataviz core 6)
    "#4a3aa7",  # violet    (dataviz core 7)
    "#e34948",  # red       (dataviz core 8)
    "#17becf",  # overflow: cyan
    "#7b2ff7",  # overflow: purple
    "#0aa86b",  # overflow: emerald
    "#c1121f",  # overflow: crimson
    "#118ab2",  # overflow: steel blue
    "#e07a00",  # overflow: amber
    "#b5179e",  # overflow: fuchsia
    "#00a1b0",  # overflow: teal
    "#ef476f",  # overflow: rose
    "#d05ce3",  # overflow: orchid
]

# Muted jewel palette for large cell-atlas embeddings. The bright CATEGORICAL_PALETTE
# above is right for a handful of bars or a volcano plot, but painting a 200,000-cell
# UMAP in saturated primaries reads as cartoonish — the clusters look like poster
# clip-art rather than data. These desaturated Paul-Tol-derived tones are the palette
# the published lymphedema atlas figures use; the set passed a CVD gate (worst-case
# CAM02-UCS separation under normal + deuter/protan/tritan vision, lightness band
# 30-80) as recorded in the analysis repo. Ordered so an angular sweep (see
# embeddings.plots) puts contrasting hues on spatially adjacent clusters.
# 2026-09-15: colors 7-13 (teal/indigo/dark-red/olive/cyan/light-orange/navy)
# were never audited (see tests/visualization/test_palette_audit.py) and, measured, failed
# the same dE>=6.9 all-pairs floor CATEGORICAL_PALETTE holds -- the longest
# genuinely safe prefix was only 6 of 13 (color 7, teal #44AA99, collided
# with color 1, soft blue #6699CC, at dE=5.24 under tritanomaly). Confirmed
# live: a real 9-subcluster fibroblast run used colors 1-9, i.e. 3 colors
# past where the palette actually stopped being distinguishable. All 13
# below are re-measured and hold dE>=11.84 at every prefix length, under
# every simulated vision -- see test_palette_audit.py::test_muted_palette_*.
MUTED_PALETTE: list[str] = [
    "#6699CC",  # soft blue
    "#CC6677",  # rose
    "#882255",  # wine
    "#117733",  # green
    "#C7A83B",  # sand/gold
    "#AA4499",  # purple
    "#8B0000",  # dark red
    "#6B8E23",  # olive drab
    "#4169E1",  # royal blue
    "#8FBC8F",  # dark sea green
    "#613382",  # deep purple
    "#00CED1",  # dark turquoise
    "#191970",  # midnight blue
]


def distinct_palette(n: int) -> list[str]:
    """Return ``n`` maximally-distinct hex colors spanning jewel + vivid-bright tones.

    Two things make the ``n`` colors stay apart far past where a fixed list would
    blur: (1) hue advances by the golden angle rather than an even step, which
    spreads hues without clustering for *any* ``n``; (2) each successive color
    also steps through a small set of ``(saturation, value)`` shade tiers — deep
    jewel through bright vivid — so neighbours differ in depth as well as hue.
    Unlike cycling a fixed list, this never repeats a color when categories
    outnumber it (the cycling failure mode — several clusters sharing one hue —
    is what makes a many-group embedding look muddy). Deterministic in ``n``;
    biology-free (no fixed category meaning).

    Even so, no palette can make (say) 40 groups *easily* separable — that many
    distinct colors is a signal to reduce the cluster count (principled
    clustering) rather than a palette defect.
    """
    if n <= 0:
        return []
    # (saturation, value) shade tiers: deep jewel → bright vivid → soft-bright →
    # deep-vivid. Cycling tiers as hue advances means adjacent colors differ in
    # depth, not just hue — the extra separation "vivid bright" buys us.
    shades = ((0.70, 0.58), (0.88, 0.90), (0.58, 0.80), (0.95, 0.68))
    golden = 0.6180339887498949  # golden-angle hue step: even hue spread for any n
    start = 0.60  # begin at a sapphire blue and travel the wheel
    hexes: list[str] = []
    for i in range(n):
        hue = (start + i * golden) % 1.0
        sat, val = shades[i % len(shades)]
        r, g, b = colorsys.hsv_to_rgb(hue, sat, val)
        hexes.append(f"#{round(r * 255):02x}{round(g * 255):02x}{round(b * 255):02x}")
    return hexes


#: Sans-serif stack for every preset: Arial where it is installed, then fonts with Arial's metrics
#: (Liberation Sans, Arimo), and DejaVu Sans only as a last resort. DejaVu is always present, so
#: anything listed after it is never reached.
SANS_STACK: tuple[str, ...] = ("Arial", "Liberation Sans", "Arimo", "Helvetica", "DejaVu Sans")
#: Serif stack, for the few figures that ask for a serif face: Times New Roman, then fonts with its
#: metrics (Liberation Serif, Tinos), and DejaVu Serif only as a last resort.
SERIF_STACK: tuple[str, ...] = ("Times New Roman", "Liberation Serif", "Tinos", "DejaVu Serif")
_ARIAL_LIKE_FAMILIES = frozenset({"Arial", "Liberation Sans", "Arimo"})

#: Mathtext has its own font set, and it ignores font.family: left alone, any `$...$` in a label
#: renders in DejaVu Sans while the rest of the panel is the sans stack. Every preset below spreads
#: these in beside font.family so the two cannot drift apart.
_MATHTEXT: dict[str, str] = {
    "mathtext.fontset": "custom",
    "mathtext.rm": SANS_STACK[0],
    "mathtext.it": f"{SANS_STACK[0]}:italic",
    "mathtext.bf": f"{SANS_STACK[0]}:bold",
    "mathtext.default": "regular",
}

_TIMES_LIKE_FAMILIES = frozenset({"Times New Roman", "Liberation Serif", "Tinos"})


@cache
def _register_arial_compatible_fonts() -> None:
    """Make matplotlib see Arial (or an Arial-metric font) that its stale font cache misses.

    The cache is built once and goes stale when fonts are installed afterwards, which left
    figures in DejaVu Sans on a machine that had Arial or Liberation Sans. Arial itself is
    registered whenever it is installed, even if a metric twin is already known, because the twin
    is a fallback and not what was asked for. Runs at most once per process.
    """
    from matplotlib import font_manager

    known = {f.name for f in font_manager.fontManager.ttflist}
    paths = font_manager.findSystemFonts(fontext="ttf")
    if "Arial" not in known:
        for path in paths:
            if Path(path).name.lower() in ("arial.ttf", "arialbd.ttf", "ariali.ttf", "arialbi.ttf"):
                font_manager.fontManager.addfont(path)
    if not known & _ARIAL_LIKE_FAMILIES:
        for path in paths:
            if Path(path).name.lower().startswith(("liberationsans-", "arimo")):
                font_manager.fontManager.addfont(path)
    if not known & _TIMES_LIKE_FAMILIES:
        for path in paths:
            if Path(path).name.lower().startswith(("liberationserif-", "tinos")):
                font_manager.fontManager.addfont(path)


Theme = Literal["compact", "notebook", "publication", "grant"]


def apply_theme(style: Theme, *, dpi: int | None = None, small: bool = False) -> None:
    """Apply the house figure theme. This is the one entry point for figure styling.

    Every stage names the look it uses. There is deliberately no default, so a figure never
    picks up a style by accident.

    Args:
        style: ``"grant"`` is the compact look in the navy-and-plum colours and open-axis layout
            of the figures chosen for the grant compilation. ``"compact"`` is the journal-panel
            look (8 pt type, bold titles, no legend frame). ``"notebook"`` is the larger look
            (seaborn notebook scale, 10 pt type, 300 dpi saves, normal-weight titles).
            ``"publication"`` is the compact paper-scale look (7 pt type, 300 dpi saves, the
            shared categorical colour cycle).
        dpi: Save resolution; ``"publication"`` only (default 300).
        small: Smaller type for dense panels; ``"publication"`` only.

    Raises:
        ValueError: For an unknown style, or ``dpi``/``small`` with another style.
    """
    _register_arial_compatible_fonts()
    if style == "publication":
        _apply_publication(dpi=300 if dpi is None else dpi, small=small)
        return
    if dpi is not None or small:
        raise ValueError(f"dpi and small apply only to the 'publication' style, not {style!r}")
    if style == "compact":
        _apply_compact()
    elif style == "notebook":
        _apply_notebook()
    elif style == "grant":
        _apply_grant()
    else:
        raise ValueError(
            f"unknown figure style {style!r}; use 'compact', 'notebook', 'publication' or 'grant'"
        )


def _apply_grant() -> None:
    """The grant look: the compact preset with navy and plum, open axes, bold navy left titles."""
    _apply_compact()
    mpl.rcParams.update(
        {
            "text.color": GRANT_INK,
            "axes.edgecolor": GRANT_INK,
            "axes.labelcolor": GRANT_INK,
            "axes.labelweight": "bold",
            "axes.titlelocation": "left",
            "axes.titleweight": "bold",
            "axes.titlecolor": GRANT_TITLE,
            "axes.grid": False,
            "axes.linewidth": 1.0,
            "xtick.color": GRANT_INK,
            "ytick.color": GRANT_INK,
            "image.cmap": GRANT_SEQUENTIAL_CMAP,
        }
    )


def _apply_compact() -> None:
    """The compact journal-panel preset: 8 pt type, bold titles, no legend frame."""
    mpl.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "font.family": "sans-serif",
            "font.sans-serif": list(SANS_STACK),
            **_MATHTEXT,
            "font.serif": list(SERIF_STACK),
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.frameon": False,
            "legend.fontsize": 7,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def condition_palette(
    case: str | None,
    control: str | None,
    *,
    case_color: str = LE_RED,
    control_color: str = NORMAL_BLUE,
    others: list[str] | None = None,
) -> dict[str, str]:
    """Map case→red, control→blue; extra conditions → categorical by sorted order."""
    palette: dict[str, str] = {}
    if case is not None:
        palette[str(case)] = case_color
    if control is not None:
        palette[str(control)] = control_color
    extra = sorted({str(o) for o in (others or []) if str(o) not in palette})
    for i, name in enumerate(extra):
        palette[name] = CATEGORICAL_PALETTE[i % len(CATEGORICAL_PALETTE)]
    return palette


_NATURAL_CHUNK = re.compile(r"(\d+)")


def natural_key(label: object) -> tuple[object, ...]:
    """Sort key that orders embedded numbers numerically, so ``P2`` precedes ``P10``.

    Plain string sorting gives ``P1, P10, P12, P2, P4`` — the order every existing figure in
    this codebase used, which reads as a mistake to anyone looking at a donor axis and makes
    two adjacent panels of the same cohort disagree about who is second.

    Returns:
        A tuple mixing lowercased text chunks and integers, comparable within a consistent set
        of labels.
    """
    text = str(label)
    return tuple(
        int(chunk) if chunk.isdigit() else chunk.lower()
        for chunk in _NATURAL_CHUNK.split(text)
        if chunk != ""
    )


def pretty_label(name: object, labels: Mapping[str, str] | None = None) -> str:
    """Display text for a set, program or group name: its override if given, else spaced out.

    ``labels`` maps raw names to manuscript wording. Anything missing falls back to the raw
    name with underscores opened up, so a figure never prints ``HALLMARK_E2F_TARGETS`` as is.
    """
    text = str(name)
    if labels and text in labels:
        return labels[text]
    return text.replace("_", " ")


def empty_figure(message: str = "no data") -> Figure:
    """A small figure that says why there is nothing to draw, instead of a blank canvas."""
    fig, ax = plt.subplots(figsize=(4, 3))
    ax.text(0.5, 0.5, message, ha="center", va="center", fontsize=11, color="0.5")
    ax.set_axis_off()
    return fig


def paired_condition_order(
    frame: pd.DataFrame,
    *,
    donor_col: str,
    condition_col: str,
    control: str | None,
) -> list[tuple[str, str]]:
    """Donor-major order with the control arm first inside each donor.

    The house rule for every paired figure: *Normal first, then Lymphedema, within donor*, with
    donors in natural order. Centralised here because it was previously re-derived per figure and
    disagreed between them — the composition figure faceted Disease before Normal while the
    split-violin put Lymphedema on the left, so two figures of one cohort read in opposite
    directions.

    Args:
        frame: Any table carrying the donor and condition columns.
        donor_col: Column identifying the donor (the pairing unit).
        condition_col: Column identifying the arm.
        control: The arm to place first. ``None`` falls back to natural order of the arm labels,
            which at least makes the choice deterministic.

    Returns:
        ``(donor, condition)`` pairs in plotting order, containing only combinations present in
        ``frame`` — a donor missing one arm contributes the arm it has rather than a gap.
    """
    present = frame[[donor_col, condition_col]].dropna().astype(str).drop_duplicates()
    arms = sorted(present[condition_col].unique(), key=natural_key)

    def arm_rank(arm: str) -> tuple[int, tuple[object, ...]]:
        # The control arm sorts first; everything else keeps natural order behind it.
        return (0 if control is not None and arm == str(control) else 1, natural_key(arm))

    ordered_arms = sorted(arms, key=arm_rank)
    order: list[tuple[str, str]] = []
    for donor in sorted(present[donor_col].unique(), key=natural_key):
        for arm in ordered_arms:
            if ((present[donor_col] == donor) & (present[condition_col] == arm)).any():
                order.append((donor, arm))
    return order


def raincloud(
    ax: Axes,
    values: Sequence[float] | np.ndarray,
    position: float,
    *,
    color: str,
    side: str = "right",
    width: float = 0.36,
    points: int = 300,
    seed: int = 0,
    rasterize_points: bool = True,
    clip: tuple[float, float] | None = None,
) -> None:
    """Draw one half-violin plus a compact box, median, whiskers and sampled points.

    The primitive behind the §3 and §4 distribution figures. Three properties are the point of
    it, each of which a plain boxplot or violin got wrong on this data:

    * **the tail is visible.** Every current QC boxplot is drawn with ``showfliers`` off, which
      hides exactly the cells a threshold acts on. That is what made a mitochondrial ceiling look
      non-binding when it accounted for essentially all removals;
    * **the density and the summary are both shown**, because a KDE alone cannot be read for a
      median and a box alone cannot show bimodality — and mitochondrial fraction is bimodal;
    * **points are deterministically subsampled**, so a dense figure stays legible and rerunning
      the same run redraws the same figure.

    Args:
        ax: Target axes.
        values: The sample. Non-finite entries are dropped rather than plotted at zero.
        position: Category centre on the categorical axis.
        color: Fill colour for this arm.
        side: ``"right"`` or ``"left"`` — which way the half-violin opens.
        width: Half-violin extent.
        points: How many individual cells to draw at most. 0 draws none.
        seed: Subsampling seed, so the drawn cells are stable across runs.
        rasterize_points: Rasterize the point layer while leaving text and axes vector, per the
            figure spec. A cohort-scale scatter otherwise makes a PDF no viewer will open.
        clip: Optional ``(low, high)`` bound for the DENSITY only. Given when the caller has
            clipped the view to the bulk, so the density stops where the axis does instead of
            being drawn as a thin spike into the top margin. It never drops a cell: the box,
            whiskers and percentiles are computed on the whole sample regardless, and the caller
            reports the count beyond the bound.
    """
    sample = np.asarray(values, dtype=float)
    sample = sample[np.isfinite(sample)]
    if sample.size == 0:
        return

    sign = 1.0 if side == "right" else -1.0

    # Half-violin, as an explicit filled band rather than a mirrored `violinplot` body.
    #
    # Mirroring the matplotlib body's vertices puts the outline in the right place but leaves a
    # polygon whose winding no longer describes a fillable region, so the density rendered as a
    # bare curve — an outline is not a density, and the fill is what carries the shape at a
    # glance. Evaluating the KDE and calling `fill_betweenx` also makes the band start exactly at
    # the centre line, which the mirrored version only approximated.
    if sample.size > 2 and float(np.ptp(sample)) > 0:
        try:
            from scipy.stats import gaussian_kde

            low_bound = sample.min() if clip is None else max(sample.min(), clip[0])
            high_bound = sample.max() if clip is None else min(sample.max(), clip[1])
            if high_bound <= low_bound:
                raise ValueError("empty density range")
            grid = np.linspace(low_bound, high_bound, 256)
            # Scott's rule, left at the default: these metrics are zero-inflated, and a bandwidth
            # hand-tuned for UMI counts oversmooths a fraction whose mode is exactly zero.
            density = gaussian_kde(sample)(grid)
            peak = float(density.max())
            if peak > 0:
                extent = position + sign * (density / peak) * width
                ax.fill_betweenx(
                    grid,
                    position,
                    extent,
                    facecolor=color,
                    edgecolor=color,
                    linewidth=0.6,
                    alpha=0.40,
                    zorder=1,
                )
        except Exception:  # noqa: BLE001 — a density is an adornment, never the figure
            # A singular covariance (every value identical after the ptp check, which floating
            # point allows) must cost the caller the density, not the panel.
            pass

    # Compact box with whiskers at the 5th/95th percentile, and the median drawn on top so it
    # stays legible against the fill.
    #
    # `+ sign` and not `- sign`: the box belongs on the SAME side as its own cloud. Subtracting
    # put each arm's box under the other arm's violin, so a paired figure read as though the two
    # summaries were swapped.
    q1, median, q3 = np.percentile(sample, [25, 50, 75])
    low, high = np.percentile(sample, [5, 95])
    box_x = position + sign * 0.06
    ax.vlines(box_x, low, high, color=TEXT, linewidth=0.9, zorder=3)
    ax.add_patch(
        plt.Rectangle(
            (box_x - 0.045, q1),
            0.09,
            max(q3 - q1, 0.0),
            facecolor=color,
            edgecolor=TEXT,
            linewidth=0.8,
            zorder=4,
        )
    )
    ax.hlines(median, box_x - 0.06, box_x + 0.06, color="white", linewidth=1.4, zorder=5)

    if points > 0:
        generator = np.random.default_rng(seed)
        drawn = sample if sample.size <= points else generator.choice(sample, points, replace=False)
        jitter = generator.uniform(0.04, width * 0.85, size=drawn.size) * sign
        ax.scatter(
            position + jitter,
            drawn,
            s=2.0,
            color=color,
            alpha=0.30,
            linewidths=0,
            zorder=2,
            rasterized=rasterize_points,
        )


def adjust_labels(
    texts: Sequence[Text], *, ax: Axes, warning: str | None = None, **options: Any
) -> None:
    """Separate labels with a fixed iteration budget, independent of rendering speed."""
    if not texts:
        return
    try:
        from adjustText import adjust_text
        from matplotlib.backends.backend_agg import FigureCanvasAgg

        fig = ax.get_figure()
        if isinstance(fig, Figure) and not hasattr(fig.canvas, "get_renderer"):
            FigureCanvasAgg(fig)
        adjust_text(texts, ax=ax, iter_lim=200, **options)
    except ImportError:
        return
    except Exception as exc:
        if warning:
            warnings.warn(f"{warning}: {exc}", stacklevel=2)


def diverging_norm(values: np.ndarray, *, vmax: float | None = None) -> TwoSlopeNorm:
    """Signed norm centered at 0 (RdBu_r companion)."""
    if vmax is not None:
        m = abs(float(vmax))
        m = m if m > 0 else 1e-6
        return TwoSlopeNorm(vmin=-m, vcenter=0.0, vmax=m)
    arr = np.asarray(values, dtype=float)
    finite = arr[np.isfinite(arr)]
    lo = float(finite.min()) if finite.size else 0.0
    hi = float(finite.max()) if finite.size else 0.0
    mag = max(abs(lo), abs(hi), 1e-6)
    eps = mag * 1e-3
    return TwoSlopeNorm(vmin=min(lo, -eps), vcenter=0.0, vmax=max(hi, eps))


def significance_stars(p: float) -> str:
    """`***`<0.001, `**`<0.01, `*`<0.05, else `ns` (NaN → `ns`)."""
    try:
        pv = float(p)
    except (TypeError, ValueError):
        return "ns"
    if math.isnan(pv):
        return "ns"
    if pv < 0.001:
        return "***"
    if pv < 0.01:
        return "**"
    if pv < 0.05:
        return "*"
    return "ns"


#: Raster suffixes that get a vector companion written alongside them, so a figure
#: saved by full path is still submittable. Kept here rather than at each call site
#: because "which formats a publication figure needs" is one decision, not nineteen.
_RASTER_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".tif", ".tiff"})

#: The vector format written next to a raster target.
_VECTOR_COMPANION = ".pdf"


def _savefig_format_for(path: Path) -> str:
    """The format matplotlib would have inferred from ``path``, resolved eagerly.

    A suffixless path falls back to the rcParam, which is exactly what matplotlib
    does for one; resolving it here rather than leaving it to ``savefig`` is what
    lets the write go to a ``.tmp`` file without changing the output format.
    """
    suffix = path.suffix.lstrip(".").lower()
    return suffix or str(mpl.rcParams["savefig.format"])


def atomic_savefig(fig: Figure, path: Path, **savefig_kwargs: Any) -> None:
    """``fig.savefig(path)`` that leaves no partial file behind on failure.

    The write goes to a dotfile in the same directory and is moved into place only
    once ``savefig`` returns. Same directory means the move is a rename on one
    filesystem and therefore atomic, so a reader sees either the previous file or
    the complete new one — never the 38 KB truncated ``velocity_stream.pdf`` that a
    mid-write "Can only output finite numbers in PDF" left in a real run.

    The format is resolved from ``path`` and passed explicitly, because matplotlib
    otherwise infers it from the filename it is handed — and the filename it is
    handed here ends in ``.tmp``, which is not a format. Callers that already pass
    ``format=`` keep theirs.

    Raises whatever ``savefig`` raises, after cleaning up the temp file. Callers that
    write several formats decide for themselves whether one failure is fatal.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    savefig_kwargs.setdefault("format", _savefig_format_for(path))
    tmp = path.with_name(f".{path.name}.tmp")
    try:
        fig.savefig(tmp, **savefig_kwargs)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)
        raise
    tmp.replace(path)


def save_figure(
    fig: Figure,
    out_dir: Path | str,
    stem: str,
    *,
    formats: tuple[str, ...] = ("pdf", "png"),
    dpi: int = 300,
) -> list[Path]:
    """Write ``fig`` to ``out_dir/stem.<fmt>`` for each format, then close it.

    Two properties beyond a bare loop of ``savefig``, both learned from a real
    run. The velocity stream figure raised "Can only output finite numbers in
    PDF" partway through writing, and the loop left behind a 38 KB truncated
    ``velocity_stream.pdf`` — a file that looks like a rendered figure in the
    figures directory and fails to open — and then never attempted the PNG at
    all, because the exception propagated out of the first iteration.

    So: each format is written to a temp file in the same directory and moved
    into place only once ``savefig`` returns, and every requested format is
    attempted. A format that fails contributes no path and leaves no partial
    file; if ALL of them fail the first exception is re-raised, because a caller
    that asked for a figure and got an empty list needs to hear why. The figure
    is closed either way — leaking it would grow memory across a long run.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    first_error: BaseException | None = None
    try:
        for fmt in formats:
            path = out_dir / f"{stem}.{fmt}"
            try:
                atomic_savefig(
                    fig, path, dpi=dpi, bbox_inches="tight", facecolor="white", format=fmt
                )
                paths.append(path)
            except BaseException as exc:  # noqa: BLE001 — re-raised below if total
                if first_error is None:
                    first_error = exc
    finally:
        plt.close(fig)
    if not paths and first_error is not None:
        raise first_error
    return paths


def panel_letter(
    ax: Axes,
    letter: str,
    *,
    size: float | None = None,
    x: float = -0.08,
    y: float = 0.98,
) -> None:
    """Bold panel letter just outside the axes' upper-left corner.

    The one panel-letter helper. ``x``/``y`` are axes fractions and only need
    overriding when a tight panel would otherwise clip the letter.
    """
    ax.text(
        x,
        y,
        letter,
        transform=ax.transAxes,
        fontsize=size if size is not None else FONTSIZE["panel_label"],
        fontweight="bold",
        va="top",
        ha="right",
        color=TEXT,
    )


# ===========================================================================
# Theme / axis helpers (ported verbatim from the legacy style module).
# ===========================================================================


def _apply_notebook() -> None:
    """
    The larger "notebook" preset (seaborn notebook scale, 10 pt type, 300 dpi saves).

    The base aesthetic:
    - Clean white background
    - Minimal grid
    - Sans-serif fonts
    - Thin gray axes
    - High DPI rendering
    """
    # Set seaborn style as base
    sns.set_style(
        "ticks",
        {
            "axes.edgecolor": CELLQUORUM_GRAY,
            "axes.linewidth": 0.8,
            "axes.grid": False,
            "grid.color": "#EEEEEE",
            "grid.linewidth": 0.5,
            "xtick.color": "#333333",
            "ytick.color": "#333333",
            "xtick.major.size": 4,
            "ytick.major.size": 4,
            "xtick.minor.size": 2,
            "ytick.minor.size": 2,
        },
    )

    # Set context for scaling
    sns.set_context(
        "notebook",
        font_scale=1.0,
        rc={
            "lines.linewidth": 1.5,
            "patch.linewidth": 0.5,
            "legend.frameon": False,
            "legend.fontsize": 9,
        },
    )

    # Matplotlib overrides for publication quality
    mpl.rcParams.update(
        {
            "figure.dpi": 100,  # Screen DPI
            "savefig.dpi": 300,  # Save DPI (publication quality)
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.1,
            "font.family": "sans-serif",
            "font.sans-serif": list(SANS_STACK),
            **_MATHTEXT,
            "font.serif": list(SERIF_STACK),
            "font.size": 10,
            "axes.labelsize": 10,
            "axes.titlesize": 11,
            "axes.labelweight": "normal",
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "figure.titlesize": 12,
            "figure.titleweight": "bold",
            "pdf.fonttype": 42,  # TrueType fonts in PDF
            "ps.fonttype": 42,  # TrueType fonts in PS
            "svg.fonttype": "none",
            # Tufte-style by default: a caller that only ever calls
            # apply_theme("notebook") (never the per-axis
            # apply_cellquorum_axis_style() follow-up) still gets clean spines,
            # instead of silently keeping matplotlib's default boxed axes.
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def apply_cellquorum_axis_style(ax: Axes, remove_top_right: bool = True) -> None:
    """
    Apply CellQuorum styling to a single axis.

    This is the final polish applied after plotting: removes unnecessary spines,
    adjusts tick parameters, and ensures consistency.

    Args:
        ax: Matplotlib axis to style.
        remove_top_right: Whether to remove top and right spines (Tufte style).
    """
    # Remove top and right spines (Tufte-style). Explicit in both directions,
    # not just when removing: apply_theme("notebook") now defaults new axes
    # to hidden top/right spines via rcParams, so "keep all spines" has to
    # actively re-show them rather than just skipping the hide call.
    ax.spines["top"].set_visible(not remove_top_right)
    ax.spines["right"].set_visible(not remove_top_right)

    # Style remaining spines
    for spine in ax.spines.values():
        if spine.get_visible():
            spine.set_color(CELLQUORUM_GRAY)
            spine.set_linewidth(0.8)

    # Tick styling
    ax.tick_params(
        axis="both",
        which="major",
        direction="out",
        length=4,
        width=0.8,
        color=CELLQUORUM_GRAY,
        labelsize=9,
    )

    # Minor ticks if present
    ax.tick_params(
        axis="both",
        which="minor",
        direction="out",
        length=2,
        width=0.6,
        color=CELLQUORUM_GRAY,
    )


def get_cellquorum_colors(n: int | None = None) -> list[str]:
    """
    Get CellQuorum cluster colors.

    Args:
        n: Number of colors to return. If None, returns all colors.
           If n exceeds available colors, cycles through the palette.

    Returns:
        List of hex color codes.
    """
    if n is None:
        return CELLQUORUM_CLUSTER_COLORS.copy()

    # Cycle through colors if n exceeds palette size
    return [CELLQUORUM_CLUSTER_COLORS[i % len(CELLQUORUM_CLUSTER_COLORS)] for i in range(n)]


def palette_colors(n: int) -> list[str]:
    """``n`` distinct colors: the validated fixed palette first, then the generator.

    The one place that answers "what colors for n categories". Two rules, in
    order: while the validated 18-slot :data:`CATEGORICAL_PALETTE` covers ``n``,
    use it, because its ordering was chosen by running the dataviz palette
    validator; past 18 hand off to :func:`distinct_palette`, which never repeats.

    What it must never do is CYCLE a fixed list. Doing that assigns one hex to
    two categories, and no amount of legend or labelling recovers the difference
    — on a real 16-cluster velocity figure two clusters came out the same orange
    because the list this replaced had ``#FFB74D`` in two slots.
    """
    if n <= 0:
        return []
    if n <= len(CATEGORICAL_PALETTE):
        return CATEGORICAL_PALETTE[:n]
    return distinct_palette(n)


def muted_palette_colors(n: int) -> list[str]:
    """``n`` distinct colors from the muted atlas palette, generator past its size.

    Same contract as :func:`palette_colors` (validated fixed set first, never cycle),
    but drawn from :data:`MUTED_PALETTE` — the desaturated tones a large cell-atlas
    embedding wants instead of saturated primaries. Past 13 it hands off to
    :func:`distinct_palette`; those overflow colors are brighter, which is acceptable
    because past 13 categories colour is a secondary cue to position and labels anyway.
    """
    if n <= 0:
        return []
    if n <= len(MUTED_PALETTE):
        return MUTED_PALETTE[:n]
    return MUTED_PALETTE + distinct_palette(n - len(MUTED_PALETTE))


def get_group_palette(groups: list[str]) -> dict[str, str]:
    """Map group values to house-palette colors, deterministically by sorted order."""

    # Sort for determinism so the same groups always map to the same colors.
    ordered = sorted({str(g) for g in groups})
    colors = palette_colors(len(ordered))
    return {group: colors[i] for i, group in enumerate(ordered)}


def save_cellquorum_figure(
    fig: Figure,
    path: str | Path,
    dpi: int = 300,
    tight: bool = True,
    vector_companion: bool = True,
    companion_formats: tuple[str, ...] = (_VECTOR_COMPANION,),
    **kwargs: Any,
) -> Path:
    """
    Save a CellQuorum figure with consistent quality settings.

    The by-full-path counterpart to :func:`save_figure`, which takes a directory and
    a stem. Both now share one write mechanic (:func:`atomic_savefig`), so neither
    can leave a half-written file behind. Unlike ``save_figure`` this does NOT close
    the figure — nineteen call sites are written against that.

    When ``path`` names a raster format, a ``.pdf`` alongside it is written too.
    Every caller of this function passed a ``.png``, so figures written this way —
    the QC diagnostics, the preprocessing panels, the subclustering donor-QC and
    group-recovery panels — had no vector version at all, while figures written
    through ``save_figure`` got PDF and PNG both. A manuscript needs the vector one,
    and which formats a publication figure needs is one decision, not nineteen.

    Args:
        fig: Matplotlib figure to save.
        path: Output file path (a full path, distinct from ``save_figure``).
        dpi: Resolution in dots per inch (default: 300 for publication).
        tight: Whether to use tight_layout and bbox_inches='tight'.
        vector_companion: Write a vector twin beside a raster ``path``. Off for the rare
            figure whose vector form is pathological (a dense hexbin, a 100k-point
            scatter) rather than merely large.
        companion_formats: Which vector suffixes to write. Defaults to PDF alone, which is
            what a manuscript needs and what every existing caller expects. The V2 QC figures
            pass ``(".pdf", ".svg")`` because their spec requires SVG for figures a reader is
            expected to edit; it is opt-in rather than universal so a large cohort does not pay
            three vector writes per panel for formats nobody opens.
        **kwargs: Additional arguments passed to fig.savefig().

    Returns:
        Path to the figure at ``path`` — the requested format, not the companion, so
        callers building a StageArtifact from the return value are unaffected.
    """
    path = Path(path)

    # Apply tight layout if requested
    if tight:
        fig.tight_layout()

    # Default save kwargs
    save_kwargs = {
        "dpi": dpi,
        "bbox_inches": "tight" if tight else None,
        "facecolor": "white",
        "edgecolor": "none",
    }
    save_kwargs.update(kwargs)

    # The requested format is the contract: a failure here propagates, as it always did.
    atomic_savefig(fig, path, **save_kwargs)

    # The companion is additive. A vector renderer can refuse a figure the raster one
    # accepted — that is exactly how the velocity stream figure failed — and losing
    # the extra format must not cost the caller the figure it asked for and got.
    if vector_companion and path.suffix.lower() in _RASTER_SUFFIXES:
        # Drop any caller-supplied ``format``: it describes the raster target, and
        # honouring it here would write PNG bytes into a file named ``.pdf``.
        companion_kwargs = {k: v for k, v in save_kwargs.items() if k != "format"}
        for suffix in companion_formats:
            with contextlib.suppress(Exception):
                atomic_savefig(fig, path.with_suffix(suffix), **companion_kwargs)

    return path


# ===========================================================================
# Volcano / annotation helpers (ported verbatim from the legacy style module).
# ===========================================================================


def add_volcano_background_panels(
    ax: Axes,
    fc_threshold: float = 0.5,
    xlim: tuple[float, float] | None = None,
) -> None:
    """
    Add subtle background color panels to volcano plot.

    Blue panel for downregulated genes (left), gray for non-significant genes
    (center), red for upregulated genes (right).

    Args:
        ax: Matplotlib axis for volcano plot.
        fc_threshold: Fold-change threshold for significance regions.
        xlim: Optional x-axis limits. If None, uses current axis limits.
    """
    if xlim is None:
        xlim = ax.get_xlim()

    # Left panel (downregulated) - blue
    ax.axvspan(xlim[0], -fc_threshold, facecolor=BACKGROUND_BLUE, alpha=0.3, zorder=0)

    # Center panel (non-significant) - gray
    ax.axvspan(-fc_threshold, fc_threshold, facecolor=BACKGROUND_GRAY, alpha=0.3, zorder=0)

    # Right panel (upregulated) - red
    ax.axvspan(fc_threshold, xlim[1], facecolor=BACKGROUND_RED, alpha=0.3, zorder=0)


def add_dashed_reference_lines(
    ax: Axes,
    fc_threshold: float = 0.5,
    p_threshold: float = 1.3,
    color: str | None = None,
    linewidth: float = 0.8,
) -> None:
    """
    Add dashed reference lines to volcano plot.

    Args:
        ax: Matplotlib axis for volcano plot.
        fc_threshold: Fold-change threshold (vertical lines at ±fc_threshold).
        p_threshold: -log10(p) threshold (horizontal line).
        color: Line color (default: CELLQUORUM_GRAY).
        linewidth: Line width.
    """
    if color is None:
        color = CELLQUORUM_GRAY

    # Vertical lines at fold-change thresholds
    ax.axvline(-fc_threshold, color=color, linestyle="--", linewidth=linewidth, zorder=1)
    ax.axvline(fc_threshold, color=color, linestyle="--", linewidth=linewidth, zorder=1)

    # Horizontal line at significance threshold
    ax.axhline(p_threshold, color=color, linestyle="--", linewidth=linewidth, zorder=1)


def add_directional_arrows(
    ax: Axes,
    left_label: str = "Higher in Control",
    right_label: str = "Higher in Treatment",
    y_position: float | None = None,
    fontsize: int = 10,
    color: str = "#333333",
) -> None:
    """
    Add directional arrow labels to top of volcano plot.

    Args:
        ax: Matplotlib axis for volcano plot.
        left_label: Label for left (downregulated) side.
        right_label: Label for right (upregulated) side.
        y_position: Vertical position as fraction of axis (default: 0.95).
        fontsize: Font size for labels.
        color: Text color.
    """
    if y_position is None:
        y_position = 0.95

    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    y_pos = ylim[0] + y_position * (ylim[1] - ylim[0])

    # Left arrow and label
    ax.annotate(
        left_label,
        xy=(xlim[0] + 0.1 * (xlim[1] - xlim[0]), y_pos),
        xytext=(xlim[0] + 0.25 * (xlim[1] - xlim[0]), y_pos),
        fontsize=fontsize,
        color=CELLQUORUM_BLUE,
        ha="left",
        va="center",
        arrowprops={"arrowstyle": "<-", "color": CELLQUORUM_BLUE, "lw": 1.5},
    )

    # Right arrow and label
    ax.annotate(
        right_label,
        xy=(xlim[1] - 0.1 * (xlim[1] - xlim[0]), y_pos),
        xytext=(xlim[1] - 0.25 * (xlim[1] - xlim[0]), y_pos),
        fontsize=fontsize,
        color=CELLQUORUM_RED,
        ha="right",
        va="center",
        arrowprops={"arrowstyle": "->", "color": CELLQUORUM_RED, "lw": 1.5},
    )


def add_statistical_annotation_box(
    ax: Axes,
    stats: dict[str, Any],
    position: str = "lower left",
    fontsize: int = 8,
    box_alpha: float = 0.8,
) -> None:
    """
    Add a clean statistical annotation box to a plot.

    Args:
        ax: Matplotlib axis.
        stats: Dictionary of statistics to display.
        position: Box position ('lower left', 'lower right', 'upper left', 'upper right').
        fontsize: Font size for text.
        box_alpha: Box background alpha.
    """
    # Build annotation text
    lines = [f"{key}: {value}" for key, value in stats.items()]
    text = "\n".join(lines)

    # Position mapping
    position_map: dict[str, dict[str, Any]] = {
        "lower left": {"x": 0.05, "y": 0.05, "ha": "left", "va": "bottom"},
        "lower right": {"x": 0.95, "y": 0.05, "ha": "right", "va": "bottom"},
        "upper left": {"x": 0.05, "y": 0.95, "ha": "left", "va": "top"},
        "upper right": {"x": 0.95, "y": 0.95, "ha": "right", "va": "top"},
    }

    pos = position_map.get(position, position_map["lower left"])

    # Add text box
    ax.text(
        pos["x"],
        pos["y"],
        text,
        transform=ax.transAxes,
        fontsize=fontsize,
        ha=pos["ha"],
        va=pos["va"],
        bbox={
            "boxstyle": "round,pad=0.4",
            "facecolor": "white",
            "edgecolor": CELLQUORUM_GRAY,
            "linewidth": 0.5,
            "alpha": box_alpha,
        },
    )


# ===========================================================================
# Publication primitives (ported biology-free from the legacy publication
# module). Palettes draw from CATEGORICAL_PALETTE; no disease constants.
# ===========================================================================


def _apply_publication(*, dpi: int, small: bool) -> None:
    """The compact publication preset: 7 pt paper-scale type, the shared categorical cycle."""

    sns.set_style(
        "ticks",
        {
            "axes.linewidth": 0.75,
            "axes.edgecolor": AXIS_COLOR,
            "xtick.major.width": 0.75,
            "ytick.major.width": 0.75,
        },
    )
    sns.set_context("paper", font_scale=1.0)

    base_font = 7 if small else FONTSIZE["tick"]
    title_font = 8 if small else FONTSIZE["title"]
    axis_font = 7 if small else FONTSIZE["axis_title"]
    mpl.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": dpi,
            "font.family": "sans-serif",
            "font.sans-serif": list(SANS_STACK),
            **_MATHTEXT,
            "font.serif": list(SERIF_STACK),
            "font.size": base_font,
            "axes.labelsize": axis_font,
            "axes.titlesize": title_font,
            "axes.titleweight": "bold",
            "xtick.labelsize": 5.8 if small else FONTSIZE["tick"],
            "ytick.labelsize": 6 if small else FONTSIZE["tick"],
            "legend.fontsize": 6 if small else FONTSIZE["legend"],
            "legend.title_fontsize": 6 if small else FONTSIZE["legend"],
            "legend.frameon": False,
            "legend.borderpad": 0.3,
            "axes.linewidth": 0.7 if small else 0.75,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": AXIS_COLOR,
            "axes.labelcolor": AXIS_COLOR,
            "text.color": AXIS_COLOR,
            "xtick.major.width": 0.75,
            "ytick.major.width": 0.75,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "xtick.color": AXIS_COLOR,
            "ytick.color": AXIS_COLOR,
            "lines.linewidth": 1.25,
            "patch.linewidth": 0.5,
            "axes.grid": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    mpl.rcParams["axes.prop_cycle"] = cycler("color", CATEGORICAL_PALETTE)


def categorical_palette(values: Sequence[str]) -> dict[str, str]:
    """Return a stable categorical palette for observed labels, in observed order.

    Through :func:`palette_colors`, so a 19th label gets its own color instead of
    wrapping back onto the 1st. Duplicates in ``values`` collapse to one entry
    (they are one label) rather than consuming two palette slots.
    """
    ordered = list(dict.fromkeys(str(value) for value in values))
    colors = palette_colors(len(ordered))
    return {value: colors[index] for index, value in enumerate(ordered)}


def cell_type_palette(cell_types: Sequence[str] | None = None) -> dict[str, str]:
    """Return a stable categorical palette for observed cell-type labels.

    Biology-free: labels map to the validated categorical palette by observed
    order; there is no hardcoded cell-type→color table.
    """

    if cell_types is None:
        return {}
    return categorical_palette(cell_types)


def pvalue_to_stars(pvalue: float) -> str:
    """Convert a p-value to common asterisk notation."""

    if pvalue < 0.0001:
        return "****"
    if pvalue < 0.001:
        return "***"
    if pvalue < 0.01:
        return "**"
    if pvalue < 0.05:
        return "*"
    return "ns"


def add_stat_bracket(
    ax: Axes,
    x1: float,
    x2: float,
    y_data_max: float,
    pvalue: float,
    *,
    gap: float = 0.04,
) -> None:
    """Draw a significance bracket above data between two x positions."""

    ylim = ax.get_ylim()
    span = ylim[1] - ylim[0]
    y_line = y_data_max + span * gap
    y_text = y_line + span * 0.01
    ax.plot(
        [x1, x1, x2, x2],
        [y_line - span * 0.01, y_line, y_line, y_line - span * 0.01],
        lw=0.8,
        color=AXIS_COLOR,
    )
    label = pvalue_to_stars(float(pvalue))
    font_size = FONTSIZE["annotation"] if label != "ns" else FONTSIZE["annotation"] - 0.5
    ax.text(
        (x1 + x2) / 2,
        y_text,
        label,
        ha="center",
        va="bottom",
        fontsize=font_size,
        color=AXIS_COLOR,
    )
    ax.set_ylim(ylim[0], y_text + span * 0.08)


def violin_with_stats(
    ax: Axes,
    data: pd.DataFrame,
    x_col: str,
    y_col: str,
    *,
    palette: dict[str, str] | None = None,
    order: Sequence[str] | None = None,
    point_size: float = 2.0,
    alpha_violin: float = 0.55,
    alpha_points: float = 0.35,
    comparison: TwoGroupTest | None = None,
) -> Axes:
    """Layer distributions and optionally annotate a precomputed donor comparison."""

    if palette is None:
        palette = categorical_palette(data[x_col].dropna().astype(str).unique().tolist())
    if order is None:
        order = [key for key in palette if key in set(data[x_col].astype(str))]
    if not order:
        order = data[x_col].dropna().astype(str).unique().tolist()

    plot_data = data.copy()
    plot_data[x_col] = plot_data[x_col].astype(str)
    sns.violinplot(
        data=plot_data,
        x=x_col,
        y=y_col,
        hue=x_col,
        order=list(order),
        hue_order=list(order),
        palette=palette,
        inner=None,
        linewidth=0.75,
        cut=0,
        ax=ax,
        saturation=0.9,
        legend=False,
    )
    for collection in ax.collections:
        if hasattr(collection, "set_alpha"):
            collection.set_alpha(alpha_violin)

    sns.boxplot(
        data=plot_data,
        x=x_col,
        y=y_col,
        hue=x_col,
        order=list(order),
        hue_order=list(order),
        width=0.10,
        palette=palette,
        linewidth=0.75,
        fliersize=0,
        ax=ax,
        boxprops={"alpha": 0.9},
        medianprops={"color": "white", "linewidth": 1.5},
        whiskerprops={"linewidth": 0.75},
        capprops={"linewidth": 0.75},
        legend=False,
    )
    sns.stripplot(
        data=plot_data,
        x=x_col,
        y=y_col,
        hue=x_col,
        order=list(order),
        hue_order=list(order),
        palette=palette,
        size=point_size,
        alpha=alpha_points,
        jitter=True,
        dodge=False,
        ax=ax,
        linewidth=0,
        legend=False,
    )

    if comparison is not None:
        if len(order) != 2 or set(order) != {comparison.group1, comparison.group2}:
            raise ValueError("The supplied comparison does not match the plotted groups.")
        add_stat_bracket(ax, 0, 1, float(plot_data[y_col].max()), comparison.p_value)

    sns.despine(ax=ax)
    return ax


def clean_axis(ax: Axes, *, grid: bool = False) -> None:
    """Apply the shared clean-axis finish."""

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid:
        ax.grid(axis="y", color="#E9ECEF", linewidth=0.45)


def remove_embedding_axes(ax: Axes) -> None:
    """Remove embedding ticks/spines and enforce equal aspect."""

    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_aspect("equal", adjustable="datalim")


def embedding_limits(
    xy: np.ndarray, clip_pct: float | None = None
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Return embedding limits with padding and optional percentile clipping."""

    points = np.asarray(xy)
    x, y = points[:, 0], points[:, 1]
    if clip_pct is not None:
        xlo, xhi = np.percentile(x, [clip_pct, 100 - clip_pct])
        ylo, yhi = np.percentile(y, [clip_pct, 100 - clip_pct])
    else:
        xlo, xhi, ylo, yhi = x.min(), x.max(), y.min(), y.max()
    px = 0.05 * (xhi - xlo)
    py = 0.05 * (yhi - ylo)
    return (float(xlo - px), float(xhi + px)), (float(ylo - py), float(yhi + py))


def add_embedding_scalebar(
    ax: Axes,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    *,
    x_label: str = "UMAP1",
    y_label: str = "UMAP2",
) -> None:
    """Add the corner arrow-style embedding scale bar."""

    x0 = xlim[0] + 0.05 * (xlim[1] - xlim[0])
    y0 = ylim[0] + 0.05 * (ylim[1] - ylim[0])
    dx = 0.16 * (xlim[1] - xlim[0])
    dy = 0.16 * (ylim[1] - ylim[0])
    ax.annotate(
        "",
        xy=(x0 + dx, y0),
        xytext=(x0, y0),
        arrowprops={"arrowstyle": "-|>", "color": TEXT_COLOR, "lw": 1.1},
        clip_on=False,
    )
    ax.annotate(
        "",
        xy=(x0, y0 + dy),
        xytext=(x0, y0),
        arrowprops={"arrowstyle": "-|>", "color": TEXT_COLOR, "lw": 1.1},
        clip_on=False,
    )
    ax.text(
        x0 + dx / 2, y0 - 0.03 * (ylim[1] - ylim[0]), x_label, ha="center", va="top", fontsize=7
    )
    ax.text(
        x0 - 0.03 * (xlim[1] - xlim[0]),
        y0 + dy / 2,
        y_label,
        ha="right",
        va="center",
        rotation=90,
        fontsize=7,
    )


def categorical_embedding(
    adata: ad.AnnData,
    group_key: str,
    *,
    basis: str = "X_umap",
    title: str = "",
    palette: dict[str, str] | Sequence[str] | None = None,
    order: Sequence[str] | None = None,
    label_on_plot: bool = True,
    point_size: float = 2.0,
    alpha: float = 0.8,
    legend: bool = False,
    axis_labels: tuple[str, str] = ("UMAP1", "UMAP2"),
    clip_pct: float | None = None,
    letter: str = "",
    figsize: tuple[float, float] = (5.2, 5.0),
    ax: Axes | None = None,
) -> Figure:
    """Draw a labelled categorical embedding in the reference style."""

    xy = np.asarray(adata.obsm[basis])
    groups = adata.obs[group_key].astype(str).to_numpy()
    categories = list(order) if order is not None else sorted(pd.unique(groups))
    if len(categories) != len(set(categories)):
        raise ValueError("Embedding category order must not contain duplicates.")
    missing = set(groups) - set(categories)
    if missing:
        raise ValueError(f"Embedding category order omits observed populations: {sorted(missing)}")
    if palette is None:
        resolved_palette = categorical_palette(categories)
    elif isinstance(palette, dict):
        resolved_palette = dict(palette)
    else:
        if len(palette) == 0:
            raise ValueError("Embedding palette must contain at least one color.")
        resolved_palette = {
            category: palette[index % len(palette)] for index, category in enumerate(categories)
        }

    own_fig = ax is None
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = cast("Figure", ax.figure)

    for category in categories:
        mask = groups == category
        ax.scatter(
            xy[mask, 0],
            xy[mask, 1],
            s=point_size,
            c=resolved_palette.get(category, "#999999"),
            alpha=alpha,
            linewidths=0,
            rasterized=True,
            label=category if legend else None,
        )

    xlim, ylim = embedding_limits(xy, clip_pct)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)

    if label_on_plot:
        centers = (
            pd.DataFrame({"x": xy[:, 0], "y": xy[:, 1], "g": groups})
            .groupby("g")[["x", "y"]]
            .median()
        )
        for category in categories:
            if category not in centers.index:
                continue
            median = centers.loc[category].to_numpy(dtype=float)
            center = (float(median[0]), float(median[1]))
            ax.annotate(
                category,
                xy=center,
                xytext=center,
                fontsize=7.5,
                color=TEXT_COLOR,
                ha="center",
                va="center",
                bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": "none", "alpha": 0.75},
            )

    remove_embedding_axes(ax)
    add_embedding_scalebar(ax, xlim, ylim, x_label=axis_labels[0], y_label=axis_labels[1])
    if title:
        ax.set_title(title, pad=6)
    if legend:
        ax.legend(
            loc="center left",
            bbox_to_anchor=(1.01, 0.5),
            frameon=False,
            markerscale=3,
            handletextpad=0.2,
        )
    if letter:
        panel_letter(ax, letter, x=-0.02, y=1.04)
    if own_fig:
        fig.tight_layout()
    return fig


def save_publication_figure(
    fig: Figure,
    path: str | Path,
    *,
    dpi: int = 300,
    tight: bool = True,
    facecolor: str = "white",
    **kwargs: Any,
) -> Path:
    """Save a publication figure with consistent editable-vector defaults.

    A thin alias for :func:`save_cellquorum_figure` with a caller-settable
    ``facecolor``. It used to be a third independent ``fig.savefig`` — same
    tight-layout, same directory creation, same white background, written out a
    third time — which meant a hardening applied to one writer reached only that
    one. Its single caller loops over ``("png", "pdf")`` itself, so the vector
    companion is off here: it would write the PDF twice.
    """

    return save_cellquorum_figure(
        fig,
        path,
        dpi=dpi,
        tight=tight,
        vector_companion=False,
        facecolor=facecolor,
        **kwargs,
    )


def render_figure(
    name: str,
    render: Callable[[], Any],
    *,
    figures: list[Path],
    warnings: list[str],
) -> None:
    """Render with isolated rcParams, collecting output paths or a failure warning.

    The callback saves its outputs; newly opened pyplot figures are closed on exit.
    Figures already open before the callback are preserved. Matplotlib rendering must
    remain serial within a process; rc_context does not provide thread isolation.
    """
    existing_figures = set(plt.get_fignums())
    try:
        with mpl.rc_context():
            produced = render()
    except Exception as exc:  # noqa: BLE001 — one figure must not fail a stage
        warnings.append(f"{name} figure failed: {str(exc)[:150]}")
        return
    finally:
        for number in set(plt.get_fignums()) - existing_figures:
            plt.close(number)
    if produced:
        figures.extend(produced if isinstance(produced, list | tuple) else [produced])


__all__ = [
    "raincloud",
    "paired_condition_order",
    "natural_key",
    "pretty_label",
    "apply_theme",
    "Theme",
    "empty_figure",
    # Core contract (pinned).
    "TEXT",
    "render_figure",
    "NORMAL_BLUE",
    "LE_RED",
    "CATEGORICAL_PALETTE",
    "MUTED_PALETTE",
    "distinct_palette",
    "muted_palette_colors",
    "condition_palette",
    "diverging_norm",
    "significance_stars",
    "save_figure",
    "atomic_savefig",
    "panel_letter",
    # Directional colors.
    "CELLQUORUM_BLUE",
    "CELLQUORUM_RED",
    "CELLQUORUM_GRAY",
    # QC-semantic / generic colors.
    "TEXT_COLOR",
    "NORMAL_COLOR",
    "QC_FAIL_COLOR",
    "DOUBLET_COLOR",
    # Continuous colormap knob.
    "ORANGE_CMAP",
    "SEQUENTIAL_CMAP",
    # Figure sizing and background panels.
    "CELLQUORUM_FIGSIZE_SMALL",
    "CELLQUORUM_FIGSIZE_WIDE",
    "CELLQUORUM_FIGSIZE_SQUARE",
    "CELLQUORUM_FIGSIZE_LARGE",
    "CELLQUORUM_CLUSTER_COLORS",
    "BACKGROUND_BLUE",
    "BACKGROUND_GRAY",
    "BACKGROUND_RED",
    # Theme / axis helpers.
    "apply_cellquorum_axis_style",
    "get_cellquorum_colors",
    "get_group_palette",
    "palette_colors",
    "save_cellquorum_figure",
    # Volcano / annotation helpers.
    "add_volcano_background_panels",
    "add_dashed_reference_lines",
    "add_directional_arrows",
    "add_statistical_annotation_box",
    # Publication primitives.
    "pvalue_to_stars",
    "add_stat_bracket",
    "violin_with_stats",
    "clean_axis",
    "remove_embedding_axes",
    "embedding_limits",
    "add_embedding_scalebar",
    "categorical_embedding",
    "save_publication_figure",
    "categorical_palette",
    "cell_type_palette",
]
