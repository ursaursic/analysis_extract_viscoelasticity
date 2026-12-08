colors_TUD = dict({
    "brillantblau": "#00008C",   # RGB 0,0,140
    "dunkelblau":   "#001450",   # RGB 0,20,80
    "blau1":        "#2F57B2",   # RGB 47,87,178
    "blau2":        "#97C6FF",   # RGB 151,198,255

    "magenta1":     "#BC1568",   # RGB 188,21,104
    "magenta2":     "#FFB9FF",   # RGB 255,185,255

    "rot1":         "#D21041",   # RGB 210,16,
    "rot2":         "#FFA9A5",   # RGB 255,169,165

    "orange1":      "#C85000",   # RGB 200,80,0
    "orange2":      "#FFBE78",   # RGB 255,190

    "violett1":     "#7369BE",   # RGB 115,105,190
    "violett2":     "#C8C8FF",   # RGB 200,200,255

    "gelb1":        "#FFC700",   # RGB 255,199,0
    "gelb2":        "#FFE483",   # RGB 255,228,131

    "oliv1":        "#767A23",   # RGB 118,122,35
    "oliv2":        "#D2DC46",   # RGB 210,220,70

    "tuerkis1":     "#0A777F",   # RGB 10,119,127
    "tuerkis2":     "#8CE5D7",   # RGB 140,229,215

    "gruen1":       "#007D4B",   # RGB 0,125,75
    "gruen2":       "#8CE5AA",   # RGB 140,229,170

    "weiss":        "#FFFFFF",   # RGB 255,255,255
    "schwarz":      "#000000",   # RGB 0,0,0

    "grau100":      "#323F4B",   # RGB 50,63,75
    "grau80":       "#566371",   # RGB 86,99,113
    "grau60":       "#7D8894",   # RGB 125,136,148
    "grau40":       "#A5AEB8",   # RGB 165,174,184
    "grau10":       "#E7E9ED",   # RGB 231,233,237
}, dtype=int)

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, to_rgb, to_hex, rgb_to_hsv, hsv_to_rgb
import numpy as np


dark_colors_TUD = [colors_TUD['magenta1'], colors_TUD['orange1'],
               colors_TUD['violett1'], colors_TUD['magenta2'], colors_TUD['orange2'],colors_TUD['violett2']]

light_colors_TUD_TUD = [colors_TUD['blau2'], colors_TUD['magenta2'], colors_TUD['orange2'], colors_TUD['oliv2'],
                colors_TUD['violett2'], colors_TUD['tuerkis2'], colors_TUD['gruen2']]

plt.rcParams["axes.prop_cycle"] = plt.cycler(color=dark_colors_TUD)

# Base color pairs (darker1 -> lighter2)
pairs = {
    "blau":     ("#001450", "#97C6FF"),
    "violett":  ("#7369BE", "#C8C8FF"),
    "magenta":  ("#BC1568", "#FFB9FF"),
    "rot":      ("#D21041", "#FFA9A5"),
    "orange":   ("#C85000", "#FFBE78"),
    "gelb":     ("#FFC700", "#FFE483"),
    "oliv":     ("#767A23", "#D2DC46"),
    "gruen":    ("#007D4B", "#8CE5AA"),
    "tuerkis":  ("#0A777F", "#8CE5D7"),
} 


# Build 4-step colormaps: black -> first -> second -> white
cmaps = {}


for name, (c1, c2) in pairs.items():
    colors = [(0,0,0), to_rgb(c1), to_rgb(c2), (1,1,1)]  # black -> first -> second -> white
    cmaps[name] = LinearSegmentedColormap.from_list(name, colors)

colors_les1 = [to_rgb(colors_TUD['magenta1']), to_rgb(colors_TUD['magenta2']), to_rgb(colors_TUD['weiss']), to_rgb(colors_TUD['orange2']), to_rgb(colors_TUD['orange1'])]

colors_les2 = [to_rgb(colors_TUD['magenta1']), to_rgb(colors_TUD['magenta2']), to_rgb(colors_TUD['orange2']), to_rgb(colors_TUD['orange1'])]

colors_les3 = [(0, 0, 0), to_rgb(colors_TUD['magenta1']), to_rgb(colors_TUD['magenta2']), to_rgb(colors_TUD['weiss']), to_rgb(colors_TUD['orange2']), to_rgb(colors_TUD['orange1']), (0, 0, 0)]

colors_gnu_like = [to_rgb(colors_TUD['dunkelblau']), to_rgb(colors_TUD['brillantblau']), to_rgb(colors_TUD['magenta1']), to_rgb(colors_TUD['rot1']), to_rgb(colors_TUD['orange1']), to_rgb(colors_TUD['gelb1'])]

cmaps['lesbian1'] = LinearSegmentedColormap.from_list('lesbian1', colors_les1)
cmaps['lesbian2'] = LinearSegmentedColormap.from_list('lesbian2', colors_les2)
cmaps['lesbian3'] = LinearSegmentedColormap.from_list('lesbian3', colors_les3)
cmaps['gnu_like'] = LinearSegmentedColormap.from_list('gnu_like', colors_gnu_like)


def main():
    # Show colormaps
    fig, axes = plt.subplots(len(cmaps), 1, figsize=(6, 10))
    gradient = np.linspace(0, 1, 256).reshape(1, -1)

    for ax, (name, cmap) in zip(axes, cmaps.items()):
        ax.imshow(gradient, aspect='auto', cmap=cmap)
        ax.set_title(name, fontsize=12)
        ax.set_axis_off()

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()


# --- Publication-panel helpers -------------------------------------------------
# Shared by the "FIGURE N panel" cells across the analysis notebooks: a panel's
# physical size (in mm, for print) and the matplotlib style (font/line/tick sizes)
# that keeps every panel visually consistent.

MM_PER_INCH = 25.4


def panel_figsize(width_mm, height_mm):
    """Panel width/height in mm -> matplotlib figsize in inches, for publication panels."""
    return (width_mm / MM_PER_INCH, height_mm / MM_PER_INCH)


def set_panel_style(font_size_pt=6, tick_direction='out'):
    """Apply the shared publication-panel rcParams.

    Point size is absolute -- independent of the panel's physical size, so this is
    what actually controls legibility when printed. Call once per figure, before
    plt.subplots().
    """
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Helvetica'],
        'font.size': font_size_pt,
        'axes.titlesize': font_size_pt,
        'axes.labelsize': font_size_pt,
        'xtick.labelsize': font_size_pt - 1,
        'ytick.labelsize': font_size_pt - 1,
        'legend.fontsize': font_size_pt - 1,
        'xtick.direction': tick_direction,
        'ytick.direction': tick_direction,
        'axes.linewidth': 0.5,        # axes border (spines)
        'xtick.major.width': 0.5,
        'ytick.major.width': 0.5,
        'lines.linewidth': 0.75,      # default line width for any plot/hlines call that doesn't set its own
    })
