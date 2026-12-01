"""English figures for the team's Baltimore 311 presentation."""
from calendar import month_abbr

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import StrMethodFormatter
import numpy as np


INK, MUTED, GRID = "#172F3B", "#49616A", "#DCE5E6"
GROUPS = {"streetlight_bge": ("BGE streetlights", "#176B73"),
          "pothole": ("Potholes", "#486DA3"),
          "streetlight_city": ("City streetlights", "#A95225")}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12,
                     "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.spines.bottom": False})


def layout(title, subtitle, footer):
    fig = plt.figure(figsize=(12, 6.6), facecolor="white")
    fig.text(.07, .91, title, size=21, weight="bold")
    fig.text(.07, .846, subtitle, size=12.5, color=MUTED)
    fig.text(.07, .046, footer, size=10.5, color=MUTED)
    return fig


def save(fig, path):
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


def flow(out, totals, n_tracts):
    fig = layout("How requests entered the analysis",
                 "One record represents one service request created in 2025.",
                 "Sources: Baltimore 311 project extract, cleaning script and reconstructed tract match.")
    ax = fig.add_axes([.06, .13, .90, .65])
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    for y, count, title in [(.82, totals.raw, "Raw requests in three categories"),
                            (.46, totals.clean, "Closed requests with coordinates"),
                            (.10, totals.matched, f"Matched requests across {n_tracts} city tracts")]:
        ax.add_patch(FancyBboxPatch((.02, y-.08), .42, .17, boxstyle="round,pad=0.012",
                                    facecolor="#E6F2F1", edgecolor="none"))
        ax.text(.04, y+.026, f"{count:,}", va="center", fontsize=21, weight="bold", color="#125F65")
        ax.text(.04, y-.041, title, va="center", fontsize=12)
    for top in (.82, .46):
        ax.annotate("", xy=(.18, top-.245), xytext=(.18, top-.099),
                    arrowprops={"arrowstyle": "-|>", "color": MUTED, "lw": 1.5})
    ax.text(.49, .92, "Sequential exclusions during cleaning", size=14, weight="bold")
    lines = [("Deleted in source", totals.deleted), ("Flagged as duplicates", totals.duplicate_status),
             ("Open or missing a close date", totals.open_or_no_close),
             ("Closed through transfer", totals.transferred), ("Negative wait", totals.negative_wait),
             ("Missing coordinates", totals.missing_coordinates)]
    for i, (label, n) in enumerate(lines):
        y = .825 - .079*i
        ax.text(.49, y, label, size=12)
        ax.text(.975, y, f"{n:,}", ha="right", size=12)
    ax.text(.49, .26, "Geographic exclusion", size=14, weight="bold")
    ax.text(.49, .16, "No match to a Baltimore City tract", size=12)
    ax.text(.975, .16, f"{totals.unmatched_tract:,}", ha="right", size=12)
    save(fig, out / "00_data_flow.png")


def long_waits(out, waits, n):
    fig = layout("Long waits were concentrated in BGE streetlight requests",
                 f"Share of tract-matched requests still awaiting recorded closure after each threshold (n = {n:,})",
                 "Denominator is the matched, closed sample within each category. Thresholds overlap.")
    ax = fig.add_axes([.12, .27, .82, .47])
    x = np.arange(3)
    for i, (category, (label, color)) in enumerate(GROUPS.items()):
        values = waits.loc[category, ["over_7d_pct", "over_30d_pct", "over_90d_pct"]].astype(float)
        bars = ax.bar(x + .245*(i-1), values, .225, color=color, label=label)
        for bar, val in zip(bars, values):
            ax.text(bar.get_x()+bar.get_width()/2, val+.65, f"{val:.2f}%" if val < 1 else f"{val:.1f}%",
                    ha="center", size=11)
    ax.set_xticks(x, ["7 days", "30 days", "90 days"])
    ax.set_xlabel("Time since request creation", labelpad=10)
    ax.set_ylabel("Requests (%)")
    ax.set_ylim(0, waits.over_7d_pct.max()*1.2)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.29), ncol=3, frameon=False)
    save(fig, out / "01_long_waits.png")


def monthly_mix(out, by_month_type, n):
    fig = layout("The mix of pothole and streetlight reports varied by month",
                 f"Requests by creation month in the tract-matched sample (n = {n:,})",
                 "Bar height counts requests. A tract may contribute multiple requests in the same month.")
    ax = fig.add_axes([.12, .27, .82, .49])
    months = np.arange(1, 13)
    base = np.zeros(12)
    for category, (label, color) in GROUPS.items():
        values = by_month_type.xs(category, level="request_group").matched.values
        ax.bar(months, values, bottom=base, color=color, width=.71, label=label)
        base += values
    ax.set_xticks(months, [month_abbr[m] for m in months])
    ax.set_xlabel("Creation month, 2025", labelpad=8)
    ax.set_ylabel("Requests")
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.28), ncol=3, frameon=False)
    save(fig, out / "02_monthly_mix.png")


def monthly_audit(out, monthly):
    fig = layout("April and May were sparse in the original extract",
                 "Monthly totals before cleaning and after the final tract match",
                 "The shaded area marks April and May. The project snapshot does not establish the cause of the decline.")
    ax = fig.add_axes([.12, .27, .82, .50])
    months = monthly.index
    ax.axvspan(3.55, 5.45, color="#F9EBDA")
    ax.plot(months, monthly.raw, color="#5D6673", marker="o", lw=2.5, label="Raw extract")
    ax.plot(months, monthly.matched, color="#14727A", marker="s", lw=2.5, label="Tract-matched")
    for month in [4, 5]:
        for column, color in [("raw", "#454D58"), ("matched", "#0E5B60")]:
            n = monthly.loc[month, column]
            offset = (14, 7) if column == "raw" and month == 4 else (0, 10)
            if column == "matched":
                offset = (-16, 0) if month == 4 else (0, -14)
            ax.annotate(f"{n:,}", (month, n), xytext=offset, textcoords="offset points",
                        ha="center", weight="bold", color=color, size=11)
    ax.set_ylim(0, monthly.raw.max()*1.08)
    ax.set_xlim(.6, 12.4)
    ax.set_xticks(months, [month_abbr[m] for m in months])
    ax.set_xlabel("Creation month, 2025", labelpad=8)
    ax.set_ylabel("Requests")
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.28), ncol=2, frameon=False)
    save(fig, out / "03_monthly_coverage.png")


def draw_figures(out, by_type, by_month, by_month_type, waits, n_tracts):
    out.mkdir(exist_ok=True)
    totals = by_type.sum()
    flow(out, totals, n_tracts)
    stats = waits.query("sample == 'matched' and request_group != 'all'").set_index("request_group")
    long_waits(out, stats, totals.matched)
    monthly_mix(out, by_month_type, totals.matched)
    monthly_audit(out, by_month)
