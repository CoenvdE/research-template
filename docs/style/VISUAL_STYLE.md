# digiLab visual style for this project

Read this before making or changing any figure, chart, diagram or HTML page in `docs/`. It turns the digiLab design system into rules for this project's plots. **Default: dark theme.**

## Files in this folder

| File | What it is |
|---|---|
| `VISUAL_STYLE.md` | This guide: the rules. |
| `digilab_style.py` | Matplotlib helper: `apply()`, colour constants, the `ROLE` and `GROUP` colours, `ramp()`, `band()`, `target_line()`, `end_label()`, `caption()`, `save()`. **Use this for every figure.** |
| `digilab.mplstyle` | The same rcParams as a plain style file (dark only). Use it only where importing the helper is awkward. |
| `tokens.css` | CSS variables (colours, chart colours, type) for HTML pages. |
| `fonts/` | SUSE (SIL OFL): static Regular, Medium and SemiBold for matplotlib, the variable font for CSS. |
| `make_example.py`, `example.svg/.png`, `example_light.svg/.png` | A reference figure that uses every rule below, with made-up data. |

## Using it

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "style"))   # from docs/slides/
import digilab_style as ds

ds.apply()                       # dark; ds.apply("light") only for client-facing material
axes.plot(x, y, color=ds.ROLE["model"])
ds.save(figure, FIGURE_FOLDER / "name.svg")
```

- Call `ds.apply()` once, at import time of the figure script, in place of any `plt.rcParams.update(...)`.
- **Never hard-code a hex colour in a figure script.** Use `ds.ROLE[...]`, `ds.GROUP[...]`, `ds.THEME[...]` or `ds.ramp(...)`. If a colour you need isn't there, add a role to `digilab_style.py`, not a hex to the script.
- SVG text stays as text (`svg.fonttype: none`), so the slides' SUSE webfont draws it. For an SVG shown on its own (outside the slides), call `ds.apply(svg_text_as_text=False)` so text becomes paths.
- **Figures shown with `<img src="...svg">` need `ds.apply(svg_text_as_text=False)` too.** An SVG loaded as an image can't use the page's web fonts, so its text falls back to a system font. Text as text only works for SVG placed inline in the HTML.
- Write `$^{-2}$` (maths text), not Unicode superscript minus `⁻`: SUSE has no `⁻`. SUSE also lacks `μ`, `σ` and `✕`; write them as `$\mu$`, `$\sigma$`.

## Colour

Brand: warm sand neutrals, one signature colour **Key Lime** `#ebf38b`, with **Ice** `#8fd3e6` and **Ember** `#f0945a` as the only other hues. No other hues, no gradients, no glows, no shadows.

### Dark theme (default)

| Token | Hex | Use |
|---|---|---|
| `bg` | `#383733` (sand-900) | figure and axes background |
| `fg` | `#f6f4ef` (sand-50) | titles, ground-truth lines |
| `muted` | `#c9c5ba` (sand-300) | axis labels, tick labels, legend text |
| `faint` | `#8d8a81` (sand-500) | tick marks, captions only, never essential text |
| `line` | `#53524d` | gridlines, layer boundaries |
| `rule_strong` | `#57554f` (sand-700) | axis spines |

Series order for unnamed categories: **Key Lime, Ice, Ember, sand-300, keylime-dark**. More than five categories is a sign to split the figure or use small multiples.

### Roles: what each colour means in this project

Each colour keeps the same meaning in every figure.

| Role | Dark | Light | Meaning |
|---|---|---|---|
| `ROLE["model"]` | Key Lime | web-navy | **The neural process**: the model a figure is about |
| `ROLE["baseline"]` | sand-300 | sand-500 | **Head B** (depth-only baseline) and any other baseline |
| `ROLE["truth"]` | sand-50 | black | **Monte Carlo label**, ground truth, simulation data. Thin line (`LINE_WIDTH_THIN`), drawn last so it's on top |
| `ROLE["reference"]` | Ice | keylime-dark | A second model or a reference run, e.g. **Gaussian head** next to flow matching |
| `ROLE["target"]` | sand-300 | web-ink-soft | Target levels, e.g. **calibrated coverage = 0.90**. Use `ds.target_line()` |
| `ROLE["warn"]` | Ember | ember-dim | Failure, out of range, stop condition. Always with a word or ✕-style mark too, never colour alone |

Energy groups (`ds.GROUP`), in every figure that splits by group:

| Group | Dark | Light |
|---|---|---|
| thermal (the headline group) | Key Lime | web-navy |
| epithermal | Ice | keylime-dark |
| fast | Ember | ember-dim |

When a figure is **about energy groups**, the groups take these colours and the models are told apart by line style. When it's **about models**, the models take role colours, and groups get separate panels.

### Ordered quantities: context size N

`ds.ramp([1, 4, 31])` gives one colour per value, from dim (small N) to full Key Lime (large N): on dark, "more context" reads as "brighter". Use it for N, ODE steps, epochs or any other ordered sweep of one model. Keep the same N values across figures (`PROFILE_CONTEXT_SIZES = (0, 1, 4, 31)`) so the shades match. **N = 0** (never trained without context): the N = 1 shade with `ds.DOTS_CONTROL`.

### Line styles with a fixed meaning

| Style | Constant | Meaning |
|---|---|---|
| solid, 1.8 pt | `ds.LINE_WIDTH` | the main setting |
| dashed `(4, 3)` | `ds.DASH_VARIANT` | a second setting of the same model, e.g. "names given" vs hidden |
| dotted `(1, 2)` | `ds.DOTS_CONTROL` | a control or out-of-training case: wrong context, N = 0 |
| long dash `(6, 3)` | `ds.DASH_REFERENCE` | a reference from another run (Gaussian head) or a target level |

### Uncertainty

- Show the **central 90 % interval** as a band: `ds.band(axes, x, low, high, colour)`. Fill at `BAND_ALPHA` (0.22) with thin edges in the same colour, so overlapping bands stay apart.
- At most **two bands per panel**. The second gets alpha 0.14 and `edge_style=ds.DASH_VARIANT`. Bands on every line hide the lines.
- Say in the caption what the band is: "shaded: central 90 % interval (mean ± 1.645 s.d.)".
- Coverage plots always get `ds.target_line(axes, 0.90, "calibrated = 0.90")`.

### Heatmaps

`image.cmap` is `digilab_sequential` (background → sand → keylime-dark → Key Lime). For signed values (errors, residuals) use `cmap="digilab_diverging"` (Ice ← background → Ember), centred on zero.

## Type

- **SUSE** for everything in figures: 400 for text, 500 for titles. PP Telegraf (the heading font in decks) is licensed and not shipped; figures never use it.
- Sizes: panel title 11, axis label 10, ticks 9, legend 9.5, annotations 8.5–9, caption 8.
- Titles are **left-aligned** and, on slides, **state the finding** as a short sentence ("Error falls with more context"), not a label ("Error vs N"). Axis labels are lower case with units in brackets: `depth (cm)`, `thermal flux (n cm$^{-2}$ s$^{-1}$)`.
- Numbers: `0.90` not `.9`; `90 %` with a space; `N = 31` with spaces.

## Layout and marks

- No top or right spines. Horizontal gridlines only (`axes.grid.axis: y`), drop the grid on log-y profile plots.
- Legends are frameless. For 2–4 lines, prefer **direct labels** at the line ends (`ds.end_label`) over a legend. Space labels so they don't touch, and leave enough `wspace` (≈ 0.45–0.5) that labels don't run into the next panel.
- Markers only where there are measured points (context sizes, ODE steps); none on dense curves.
- Layer or region boundaries: thin vertical lines in `THEME["line"]`, labelled in `muted` at the top.
- Multi-panel figures share y-axes where the quantity is the same; one legend for the whole figure, below or in the emptiest panel.
- Use `ds.caption(figure, "...")` for source and method notes: split, seeds, what the band is. Join parts with ` · `.
- Slide figures: 16:9 friendly, about `figsize=(12.8, 3.9)` for a row of three panels, `(6.4, 3.9)` for one.

## HTML pages (slides, design pages, reports)

- Link `tokens.css` and set `<html data-theme="dark">`. Use the CSS variables (`var(--chart-model)`, `var(--group-thermal)`, `var(--line)` ...) rather than hex values; they match the Python roles.
- Separation by a 1px `var(--line)` border or a fill change (`var(--card)`), corners `var(--radius-sm)` (6px). No shadows or gradients.
- Key Lime is the text accent on dark (eyebrows, step numbers, takeaways). On light pages it is a **fill only**; accent text is `web-navy`.

## Writing

- The name is **digiLab** (lower-case d, capital L). UK English (optimise, quantify). No emoji. Use `↗` before a takeaway, `·` to join label parts, `→` for "next".
- Be precise about uncertainty: numbers with units and what they were measured on. "thermal log RMSE falls from 0.47 to 0.14 between N = 1 and 31", not "big gains".

## Checklist before saving a figure

1. `ds.apply()` called; no hex colours or `rcParams` in the script.
2. The neural process is Key Lime, head B is sand-300 grey, the label is the light ink.
3. Groups, if shown, are thermal = Key Lime, epithermal = Ice, fast = Ember.
4. Bands ≤ 2 per panel, and the caption says what they are.
5. The title states the finding; axis labels have units.
6. Text doesn't overlap and doesn't cross into the next panel. Open the PNG and look.
