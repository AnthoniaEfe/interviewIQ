"""Shared colours and figure style for thesis visuals.

Do not render figures unless the user asks.
"""

from __future__ import annotations

VARIANT_COLOURS = {
    "baseline_naive": "#0072B2",
    "baseline_instructed": "#D55E00",
    "treatment": "#009E73",
    "budget": "#000000",
}


def apply_style() -> None:
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
