"""digiLab figure style for matplotlib.

Usage (from any script in the project; adjust the path to this folder):

    import sys
    sys.path.insert(0, "docs/style")
    import digilab_style as ds

    ds.apply()                      # dark theme (default); ds.apply("light") for client-facing material
    figure, axes = plt.subplots()
    axes.plot(x, y, color=ds.ROLE["model"], label="neural process")
    axes.plot(x, y_base, color=ds.ROLE["baseline"], label="head B")
    ds.band(axes, x, low, high, ds.ROLE["model"])
    ds.save(figure, "figures/example.svg")

The colours, roles and rules are explained in VISUAL_STYLE.md, next to this file. Values come from the digiLab
design system (tokens.css in this folder). Change colours there and here together, never in a figure script.
"""
from pathlib import Path

import matplotlib
from matplotlib import font_manager
import matplotlib.colors as mcolors

STYLE_FOLDER = Path(__file__).resolve().parent
FONT_FOLDER = STYLE_FOLDER / "fonts"

# ---------------------------------------------------------------------------------------------------------------
# Brand tokens (from tokens.css). Do not add colours outside this list.
# ---------------------------------------------------------------------------------------------------------------
SAND_900 = "#383733"
SAND_800 = "#45443f"
SAND_700 = "#57554f"
SAND_500 = "#8d8a81"
SAND_300 = "#c9c5ba"
SAND_100 = "#e9e6de"
SAND_50 = "#f6f4ef"
KEYLIME = "#ebf38b"
KEYLIME_DARK = "#bcc926"
ICE = "#8fd3e6"
EMBER = "#f0945a"
EMBER_DIM = "#b06b3f"
WEB_NAVY = "#16425b"
WEB_CARD = "#f3f4f6"
WEB_LINE = "#d1d5dc"
WEB_INK_SOFT = "#212121"

# Semantic colours per theme. "line" is the design system's 14 % ink line, flattened onto the background so it
# stays the same in SVG, PNG and PDF.
THEMES = {
    "dark": {
        "bg": SAND_900, "card": "#41403b", "fg": SAND_50, "muted": SAND_300, "faint": SAND_500,
        "line": "#53524d", "rule_strong": SAND_700, "accent": KEYLIME, "info": ICE, "warn": EMBER,
        # Series colours, in order. Use them in this order for unnamed categories.
        "series": [KEYLIME, ICE, EMBER, SAND_300, KEYLIME_DARK],
    },
    "light": {
        "bg": "#ffffff", "card": WEB_CARD, "fg": "#000000", "muted": WEB_INK_SOFT, "faint": SAND_700,
        "line": WEB_LINE, "rule_strong": SAND_700, "accent": WEB_NAVY, "info": WEB_NAVY, "warn": EMBER_DIM,
        # Key Lime fails contrast as a thin line on white, so the light series starts with navy and the
        # darker lime.
        "series": [WEB_NAVY, KEYLIME_DARK, EMBER_DIM, SAND_500, "#000000"],
    },
}

# Filled by apply(): the active theme's colours, plus the role colours below.
THEME = dict(THEMES["dark"])
ROLE = {}
GROUP = {}

# Line styles with a fixed meaning across every figure.
DASH_VARIANT = (0, (4, 3))      # a second setting of the same model (e.g. "names given")
DOTS_CONTROL = (0, (1, 2))      # a control or out-of-training case (e.g. wrong context, N = 0)
DASH_REFERENCE = (0, (6, 3))    # a reference value or line from another run (e.g. Gaussian head, 0.90 target)

LINE_WIDTH = 1.8
LINE_WIDTH_THIN = 1.1
BAND_ALPHA = 0.22               # 90 % interval fills; a second, overlapping band uses 0.14


def _roles(theme):
    t = THEMES[theme]
    dark = theme == "dark"
    roles = {
        "model": KEYLIME if dark else WEB_NAVY,           # our model, the thing the figure is about
        "baseline": SAND_300 if dark else SAND_500,       # the baseline we compare against
        "truth": t["fg"],                                  # labels / ground truth / simulation data
        "reference": ICE if dark else KEYLIME_DARK,       # a second model or a reference run
        "warn": t["warn"],                                  # failure, out of range, stop condition (pair with text)
        "target": t["muted"],                               # target lines such as calibrated coverage = 0.90
    }
    groups = {  # neutron energy groups: thermal is the headline group, so it gets the brand colour
        "thermal": roles["model"],
        "epithermal": ICE if dark else KEYLIME_DARK,
        "fast": EMBER if dark else EMBER_DIM,
    }
    return roles, groups


def register_fonts():
    """Make SUSE (static Regular / Medium / SemiBold) known to matplotlib. Returns True when found."""
    found = False
    for path in sorted(FONT_FOLDER.glob("SUSE-*.ttf")):
        if "Variable" in path.name:   # the variable file's default is Thin; matplotlib can't pick weights from it
            continue
        font_manager.fontManager.addfont(str(path))
        found = True
    return found


def apply(theme="dark", *, svg_text_as_text=True):
    """Set matplotlib's rcParams to the digiLab style. Call once, before making figures.

    theme: "dark" (internal and research material, the default) or "light" (client-facing).
    svg_text_as_text: True keeps SVG text editable and lets the page's SUSE webfont draw it (right for figures
        inside the HTML slides, which load tokens.css). False turns text into paths, for SVGs shown on their own
        on machines without SUSE.
    """
    if theme not in THEMES:
        raise ValueError(f"theme must be one of {sorted(THEMES)}")
    THEME.clear()
    THEME.update(THEMES[theme])
    roles, groups = _roles(theme)
    ROLE.clear()
    ROLE.update(roles)
    GROUP.clear()
    GROUP.update(groups)

    register_fonts()
    t = THEMES[theme]
    matplotlib.rcParams.update({
        # canvas
        "figure.facecolor": t["bg"],
        "axes.facecolor": t["bg"],
        "savefig.facecolor": t["bg"],
        "savefig.edgecolor": t["bg"],
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.12,
        "figure.dpi": 110,
        "savefig.dpi": 200,
        "svg.fonttype": "none" if svg_text_as_text else "path",
        # type: SUSE everywhere, 400 for text, 500 for titles
        "font.family": ["SUSE", "Helvetica Neue", "Arial", "DejaVu Sans"],   # later fonts only fill missing glyphs
        # maths ($^{-2}$, $\\sigma$) in SUSE too; Greek letters SUSE lacks come from STIX Sans
        "mathtext.fontset": "custom",
        "mathtext.rm": "SUSE",
        "mathtext.it": "SUSE",
        "mathtext.bf": "SUSE:medium",
        "mathtext.fallback": "stixsans",
        "mathtext.default": "regular",
        "font.size": 10,
        "font.weight": 400,
        "axes.titlesize": 11,
        "axes.titleweight": 500,
        "axes.titlecolor": t["fg"],
        "axes.titlelocation": "left",
        "axes.titlepad": 10,
        "axes.labelsize": 10,
        "axes.labelcolor": t["muted"],
        "axes.labelweight": 400,
        "figure.titlesize": 13,
        "figure.titleweight": 500,
        "text.color": t["fg"],
        # axes: no box, a light left/bottom rule, a quiet grid
        "axes.edgecolor": t["rule_strong"],
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "axes.axisbelow": True,
        "grid.color": t["line"],
        "grid.linewidth": 0.7,
        "grid.linestyle": "-",
        "axes.prop_cycle": matplotlib.cycler(color=t["series"]),
        # ticks
        "xtick.color": t["faint"],
        "ytick.color": t["faint"],
        "xtick.labelcolor": t["muted"],
        "ytick.labelcolor": t["muted"],
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "xtick.minor.size": 1.5,
        "ytick.minor.size": 1.5,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        # lines and markers
        "lines.linewidth": LINE_WIDTH,
        "lines.solid_capstyle": "round",
        "lines.markersize": 4.5,
        "lines.markeredgewidth": 0,
        "errorbar.capsize": 0,
        "patch.linewidth": 0,
        # legend: frameless, muted text
        "legend.frameon": False,
        "legend.fontsize": 9.5,
        "legend.labelcolor": t["muted"],
        "legend.handlelength": 2.2,
        "legend.borderaxespad": 0.3,
        # images (heatmaps): sequential sand to key lime on dark, see sequential_cmap()
        "image.cmap": "digilab_sequential" if _register_colormaps(theme) else "viridis",
    })
    return THEME


def _register_colormaps(theme):
    t = THEMES[theme]
    sequential = mcolors.LinearSegmentedColormap.from_list(
        "digilab_sequential", [t["bg"], SAND_700 if theme == "dark" else SAND_100, KEYLIME_DARK, KEYLIME]
        if theme == "dark" else ["#ffffff", SAND_100, KEYLIME_DARK, WEB_NAVY])
    diverging = mcolors.LinearSegmentedColormap.from_list(
        "digilab_diverging", [ICE, t["bg"], EMBER] if theme == "dark" else [WEB_NAVY, "#ffffff", EMBER_DIM])
    for cmap in (sequential, diverging):
        if cmap.name in matplotlib.colormaps:
            matplotlib.colormaps.unregister(cmap.name)
        matplotlib.colormaps.register(cmap)
    return True


def mix(color, other, amount):
    """Blend color toward other by amount (0 = color, 1 = other). Returns hex."""
    a = mcolors.to_rgb(color)
    b = mcolors.to_rgb(other)
    return mcolors.to_hex([x + (y - x) * amount for x, y in zip(a, b)])


def ramp(values, color=None):
    """One colour per value of an ordered quantity (e.g. context sizes N), from dim (smallest) to full (largest).

    On dark the dim end sinks toward the background, so "more" reads as "brighter". Returns {value: hex}.
    """
    color = color or ROLE.get("model", KEYLIME)
    values = list(values)
    if len(values) == 1:
        return {values[0]: color}
    steps = [0.62 * (1 - i / (len(values) - 1)) for i in range(len(values))]
    return {value: mix(color, THEME["bg"], step) for value, step in zip(values, steps)}


def band(axes, x, low, high, color, *, alpha=BAND_ALPHA, edge_style="-", label=None):
    """A shaded interval (e.g. the central 90 %) with thin edges in its own colour, so overlapping bands stay apart."""
    axes.fill_between(x, low, high, color=color, alpha=alpha, linewidth=0, label=label)
    for edge in (low, high):
        axes.plot(x, edge, color=color, linewidth=0.7, linestyle=edge_style, alpha=0.9)


def target_line(axes, value, label=None, *, axis="y"):
    """A reference level such as calibrated coverage = 0.90, in the muted ink, dashed, labelled at the right end."""
    draw = axes.axhline if axis == "y" else axes.axvline
    draw(value, color=ROLE["target"], linewidth=LINE_WIDTH_THIN, linestyle=DASH_REFERENCE, zorder=1)
    if label and axis == "y":
        axes.annotate(label, xy=(1, value), xycoords=("axes fraction", "data"), xytext=(-2, 4),
                      textcoords="offset points", ha="right", va="bottom", fontsize=8.5, color=THEME["muted"])


def end_label(axes, x, y, text, color, *, dx=4):
    """Label a line at its last point instead of a legend entry (preferred for 2 to 4 lines)."""
    axes.annotate(text, xy=(x, y), xytext=(dx, 0), textcoords="offset points", va="center", fontsize=9,
                  color=color, fontweight=500)


def caption(figure, text):
    """A small source / method footer under the figure (e.g. "test split · 3 seeds · mean ± 1 s.d.")."""
    figure.text(0.0, -0.02, text, ha="left", va="top", fontsize=8, color=THEME["faint"])


def save(figure, path, **kwargs):
    """Save with the theme's background. The file type comes from the suffix (.svg for slides, .png for docs)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, **kwargs)
    return path


# Apply the dark theme's roles on import so ROLE / GROUP are usable straight away; rcParams change only in apply().
ROLE.update(_roles("dark")[0])
GROUP.update(_roles("dark")[1])
