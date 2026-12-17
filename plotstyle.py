"""Shared figure style: white background, Times New Roman (or a metric-compatible serif),
restrained colours, PNG at 400 DPI plus SVG."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

# Ink and chrome
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

# Categorical colours, used in this fixed order
BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"
SERIES = [BLUE, ORANGE, AQUA]

# Sequential (one hue, light -> dark) and diverging (red <-> neutral grey <-> blue)
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#eef4fd", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
DIV = LinearSegmentedColormap.from_list("div_red_blue", ["#8f1f1f", "#d03b3b", "#eba7a7", "#f0efec", "#9ec5f4", "#2a78d6", "#104281"])
NOT_FEASIBLE = "#d9d8d2"

DPI = 400


def apply_style() -> str:
    """Set rcParams. Returns the serif family actually used."""
    # Times New Roman is not installed on Linux; on WSL it is loaded from the Windows font folder if present.
    win_fonts = Path("/mnt/c/Windows/Fonts")
    for name in ("times.ttf", "timesbd.ttf", "timesi.ttf", "timesbi.ttf"):
        p = win_fonts / name
        if p.exists():
            try:
                font_manager.fontManager.addfont(str(p))
            except Exception:
                pass
    # Otherwise fall back to a serif with the same metrics.
    available = {f.name for f in font_manager.fontManager.ttflist}
    family = next((f for f in ("Times New Roman", "Liberation Serif", "Tinos", "DejaVu Serif") if f in available), "serif")
    plt.rcParams.update({
        "font.family": family,
        "mathtext.fontset": "stix",
        "font.size": 10,
        "axes.titlesize": 10.5,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "axes.linewidth": 0.7,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "text.color": INK,
        "axes.grid": False,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "lines.linewidth": 1.8,
        "svg.fonttype": "none",
        "figure.dpi": 100,
    })
    return family


def panel_label(ax, text):
    """Bold panel title, left-aligned."""
    ax.set_title(text, loc="left", fontweight="bold")


def save(fig, stem: Path) -> None:
    """Write the figure as PNG (400 DPI) and SVG, then close it."""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".png"), dpi=DPI, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)
