"""Shared matplotlib settings for report figures (default look, readable sizes)."""
import matplotlib

COLORS = {"main": "tab:blue", "alt": "tab:orange", "grey": "tab:gray", "dark": "black", "light": "lightsteelblue"}


def apply():
    matplotlib.rcdefaults()
    matplotlib.rcParams.update({"font.size": 10, "savefig.dpi": 200})
