"""Example figure in the digiLab style, with made-up data. Shows every role, the N ramp, bands and a target line.

    uv run python docs/style/make_example.py            # writes docs/style/example.svg and example.png (dark)
    uv run python docs/style/make_example.py --light    # example_light.svg / .png
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import digilab_style as ds        # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--light", action="store_true")
arguments = parser.parse_args()
theme = "light" if arguments.light else "dark"
ds.apply(theme)

rng = np.random.default_rng(0)
figure, (left, middle, right) = plt.subplots(1, 3, figsize=(12.8, 3.9), gridspec_kw={"wspace": 0.5})

# 1. Error against the number of context simulations N: model, a variant, the baseline, a control.
context_sizes = np.array([1, 4, 16, 31])
model = 0.42 * context_sizes ** -0.45 + 0.05
left.plot(context_sizes, model, color=ds.ROLE["model"], marker="o")
left.plot(context_sizes, model * 0.85, color=ds.ROLE["model"], marker="o", linestyle=ds.DASH_VARIANT,
          linewidth=ds.LINE_WIDTH_THIN)
left.plot(context_sizes, np.full(4, 0.31), color=ds.ROLE["baseline"])
left.plot(context_sizes, model * 1.6 + 0.05, color=ds.ROLE["model"], linestyle=ds.DOTS_CONTROL,
          linewidth=ds.LINE_WIDTH_THIN, alpha=0.8)
ds.end_label(left, 31, model[-1] + 0.018, "neural process", ds.ROLE["model"])
ds.end_label(left, 31, model[-1] * 0.85 - 0.018, "names given", ds.ROLE["model"])
ds.end_label(left, 31, 0.31, "head B", ds.ROLE["baseline"])
ds.end_label(left, 4, (0.42 * 4 ** -0.45 + 0.05) * 1.6 + 0.05, "wrong context", ds.THEME["muted"], dx=6)
left.set_xscale("log", base=2)
left.set_xticks(context_sizes, [str(n) for n in context_sizes])
left.set_xlim(0.8, 31 * 1.1)
left.set_ylim(0, None)
left.set_xlabel("context simulations N")
left.set_ylabel("thermal log RMSE")
left.set_title("Error falls with more context")

# 2. Thermal flux against depth: the label, head B, and the neural process for N = 1, 4, 31 (dim to bright).
depth = np.linspace(0, 60, 120)
truth = 10 ** (6 - depth / 14) * (1 + 0.04 * np.sin(depth / 4))
shades = ds.ramp([1, 4, 31])
middle.plot(depth, truth * 1.5, color=ds.ROLE["baseline"], linewidth=ds.LINE_WIDTH_THIN, label="head B")
for n, error in zip([1, 4, 31], [0.55, 0.25, 0.06]):
    prediction = truth * (1 + error * np.sin(depth / 9 + n))
    if n in (1, 31):
        ds.band(middle, depth, prediction / (1 + 1.6 * error + 0.1), prediction * (1 + 1.6 * error + 0.1),
                shades[n], alpha=ds.BAND_ALPHA if n == 31 else 0.14,
                edge_style="-" if n == 31 else ds.DASH_VARIANT)
    middle.plot(depth, prediction, color=shades[n], label=f"N = {n}")
middle.plot(depth, truth, color=ds.ROLE["truth"], linewidth=ds.LINE_WIDTH_THIN, label="Monte Carlo label")
for boundary in (18, 41):
    middle.axvline(boundary, color=ds.THEME["line"], linewidth=0.9, zorder=0)
middle.set_yscale("log")
middle.grid(False)
middle.set_xlabel("depth (cm)")
middle.set_ylabel(r"thermal flux (n cm$^{-2}$ s$^{-1}$)")
middle.set_title("Profiles sharpen as N grows")
middle.legend(loc="lower left", ncol=1)

# 3. Coverage of the central 90 % interval per energy group, against ODE steps, with the 0.90 target.
steps = np.array([2, 4, 8, 16, 32, 64])
for group, offset in zip(["fast", "epithermal", "thermal"], [-0.07, -0.03, 0.0]):
    coverage = 0.9 + offset - 0.25 * np.exp(-steps / 6) + rng.normal(0, 0.006, steps.size)
    right.plot(steps, coverage, color=ds.GROUP[group], marker="o", label=group)
right.axhline(0.84, color=ds.ROLE["reference"], linestyle=ds.DASH_REFERENCE, linewidth=ds.LINE_WIDTH_THIN,
              label="Gaussian head (thermal)")
ds.target_line(right, 0.90, "calibrated = 0.90")
right.set_xscale("log", base=2)
right.set_xticks(steps, [str(s) for s in steps])
right.set_ylim(0.55, 0.97)
right.set_xlabel("Euler ODE steps")
right.set_ylabel("coverage of the 90 % interval")
right.set_title("Fast group stays under-covered")
right.legend(loc="lower right")

ds.caption(figure, "Illustrative data only · digiLab figure style · docs/style/VISUAL_STYLE.md")

folder = Path(__file__).resolve().parent
suffix = "" if theme == "dark" else "_light"
for extension in ("svg", "png"):
    ds.save(figure, folder / f"example{suffix}.{extension}")
print("wrote", folder / f"example{suffix}.svg")
