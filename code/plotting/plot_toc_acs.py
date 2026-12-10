#!/usr/bin/env python3
"""ACS JCIM cover-grade Table of Contents (TOC) graphic generator (v3.1).

Pure-vector matplotlib implementation sized strictly to ACS TOC dimensions:
  - 82.5 mm x 44.5 mm (3.25 in x 1.75 in), 1:1 physical canvas
  - DejaVu Sans >= 6.2 pt throughout (Type 42 PDF, zero Type 3, zero font upscaling)
  - Unified editorial NC_PALETTE (100% migrated from legacy palette) + grayscale-safe
    dual encoding: surface ESM-2 (●) vs buried-core Fusion (✕)
  - Direct bar labels on solid bars without confusing hatched gap boxes
  - Exports vector PDF, 300 dpi PNG, 600 dpi PNG, and grayscale QA PNG
  - Default output anchored to <repo_root>/figures/final/00_TOC_acs
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any, Dict

import matplotlib as mpl
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon
from matplotlib.text import Text

# Ensure sibling nature_style.py is importable regardless of current working directory
sys.path.insert(0, str(Path(__file__).resolve().parent))
from nature_style import (  # noqa: E402
    MM_TO_INCH,
    NC_PALETTE,
    apply_nature_style,
    audit_font_sizes,
    get_repo_root,
    save_nature_figure,
)

# =============================================================================
# DATA BLOCK — update manuscript numbers and labels here to regenerate TOC
# =============================================================================
DATA: Dict[str, Any] = {
    # Physical canvas dimensions (ACS TOC specification: 82.5 mm x 44.5 mm)
    "width_mm": 82.5,
    "height_mm": 44.5,
    # Left panel: 24-well dual-objective screen yield comparison
    "left_header": "24-well dual-objective screen",
    "esm2_label": "ESM-2 (single)",
    "esm2_bar_text": "13.2% (2.6×)",
    "esm2_dp_p24": 0.132,              # 13.2% dual-positive precision @ 24
    "fusion_label": "Model fusion",
    "fusion_bar_text": "11.7% (−1.5 pp, n.s.)",
    "fusion_dp_p24": 0.117,            # 11.7% (−1.5 pp vs ESM-2)
    "overlap_badge": "21/24: 0 top-12 overlap",
    # Right panel: structural burial shift mechanism
    "burial_shift_val": "+4.5 Cα",
    "burial_shift_sub": "pushed to core",
    # Bottom take-home banner
    "banner_text": "Training-free fusion shifts picks inward without raising yield",
    # Color palette (100% migrated to unified editorial NC_PALETTE)
    "colors": {
        "esm2_blue": NC_PALETTE["esm2"],             # #165B8C
        "fusion_vermilion": NC_PALETTE["fusion"],    # #B84A24
        "charcoal": NC_PALETTE["ink"],               # #1F2933
        "slate_text": "#334155",
        "muted_slate": "#64748B",
        "border_grey": NC_PALETTE["border"],         # #D9E2EC
        "badge_bg": NC_PALETTE["card_bg"],           # #F7F9FB
        "shell_rim": "#2B5B84",
        "shell_wall_v": "#B8D4E8",
        "shell_wall_h": "#94BCDB",
        "core_rim": "#9A3412",
    },
}


def count_english_words(fig: mpl.figure.Figure) -> tuple[int, int]:
    """Return (alphabetic_word_count, whitespace_token_count) across visible text."""
    alpha_words = 0
    total_tokens = 0
    for txt in fig.findobj(Text):
        if not txt.get_visible():
            continue
        s = txt.get_text().strip()
        if not s:
            continue
        tokens = s.split()
        total_tokens += len(tokens)
        for tok in tokens:
            if re.search(r"[A-Za-z]", tok):
                alpha_words += 1
    return alpha_words, total_tokens


def draw_cutaway_protein_sphere(
    ax: mpl.axes.Axes,
    cx: float,
    cy: float,
    radius: float,
    colors: Dict[str, str],
) -> None:
    """Draw a pure-vector 1/4 cutaway protein sphere with ice-blue shell & amber core."""
    r_core = 0.58 * radius

    # 1. Soft grounding shadow underneath sphere
    for rx, ry, alpha in [
        (radius * 0.86, radius * 0.15, 0.07),
        (radius * 0.65, radius * 0.10, 0.10),
        (radius * 0.42, radius * 0.06, 0.12),
    ]:
        ax.add_patch(
            Ellipse(
                (cx + 0.3, cy - radius - 0.55),
                width=2 * rx,
                height=2 * ry,
                fc="#334155",
                ec="none",
                alpha=alpha,
                zorder=1,
            )
        )

    # 2. Outer solvent-accessible sphere with silk-smooth radial vector shading
    clip_outer = Circle((cx, cy), radius, transform=ax.transData)
    ax.add_patch(Circle((cx, cy), radius, fc="#B9D9F2", ec="none", zorder=2))
    n_shell_steps = 48
    hx, hy = cx - 0.30 * radius, cy + 0.30 * radius
    c_edge = np.array([182, 215, 241]) / 255.0   # #B6D7F1
    c_mid = np.array([220, 238, 251]) / 255.0    # #DCEEFB
    c_hi = np.array([248, 252, 255]) / 255.0     # #F8FCFF
    for i in range(n_shell_steps):
        t = i / (n_shell_steps - 1)
        r_i = radius * (1.28 - 1.14 * t)
        x_i = cx + (hx - cx) * (t ** 1.08)
        y_i = cy + (hy - cy) * (t ** 1.08)
        col = (
            (1 - 2 * t) * c_edge + (2 * t) * c_mid
            if t < 0.5
            else (2 - 2 * t) * c_mid + (2 * t - 1) * c_hi
        )
        circ = Circle((x_i, y_i), max(r_i, 0.15), fc=tuple(col), ec="none", zorder=2.05 + i * 0.005)
        circ.set_clip_path(clip_outer)
        ax.add_patch(circ)

    # 3. 1/4 cutaway octant (upper-right front wedge removed, concentric with core)
    theta = np.linspace(0.0, np.pi / 2.0, 50)
    # Perspective meridian from north pole (cx, cy + R) to center (cx, cy)
    v_outer_x = cx - 0.12 * radius * np.sin(2 * theta)
    v_outer_y = cy + radius * np.cos(theta)
    # Perspective equator from center (cx, cy) to east edge (cx + R, cy)
    h_outer_x = cx + radius * np.sin(theta)
    h_outer_y = cy - 0.12 * radius * np.sin(2 * theta)

    ang_v = np.linspace(np.pi / 2.0, np.pi / 4.0, 35)
    ang_h = np.linspace(np.pi / 4.0, 0.0, 35)

    # Vertical (left-facing) cutaway shell wall
    v_face = np.column_stack([
        np.concatenate([v_outer_x[::-1], cx + radius * np.cos(ang_v), [cx]]),
        np.concatenate([v_outer_y[::-1], cy + radius * np.sin(ang_v), [cy]]),
    ])
    ax.add_patch(
        Polygon(
            v_face,
            closed=True,
            fc=colors["shell_wall_v"],
            ec=colors["shell_rim"],
            lw=0.45,
            zorder=3.2,
        )
    )

    # Horizontal (up-facing) cutaway shell floor
    h_face = np.column_stack([
        np.concatenate([[cx], cx + radius * np.cos(ang_h), h_outer_x[::-1]]),
        np.concatenate([[cy], cy + radius * np.sin(ang_h), h_outer_y[::-1]]),
    ])
    ax.add_patch(
        Polygon(
            h_face,
            closed=True,
            fc=colors["shell_wall_h"],
            ec=colors["shell_rim"],
            lw=0.45,
            zorder=3.3,
        )
    )

    # 4. Warm amber hydrophobic core (concentric 3D shaded sphere inside cutaway)
    ax.add_patch(
        Circle(
            (cx + 0.25, cy - 0.25),
            r_core * 1.04,
            fc="#7C2D12",
            ec="none",
            alpha=0.16,
            zorder=4.0,
        )
    )
    clip_core = Circle((cx, cy), r_core, transform=ax.transData)
    ax.add_patch(Circle((cx, cy), r_core, fc="#D97706", ec="none", zorder=4.1))
    n_core_steps = 40
    chx, chy = cx - 0.24 * r_core, cy + 0.28 * r_core
    cc_edge = np.array([217, 119, 6]) / 255.0    # #D97706 warm deep amber
    cc_mid = np.array([251, 191, 36]) / 255.0    # #FBBF24 golden amber
    cc_hi = np.array([254, 243, 199]) / 255.0    # #FEF3C7 warm light cream
    for i in range(n_core_steps):
        t = i / (n_core_steps - 1)
        r_i = r_core * (1.22 - 1.08 * t)
        x_i = cx + (chx - cx) * (t ** 1.05)
        y_i = cy + (chy - cy) * (t ** 1.05)
        col = (
            (1 - 2 * t) * cc_edge + (2 * t) * cc_mid
            if t < 0.5
            else (2 - 2 * t) * cc_mid + (2 * t - 1) * cc_hi
        )
        circ = Circle((x_i, y_i), max(r_i, 0.15), fc=tuple(col), ec="none", zorder=4.12 + i * 0.005)
        circ.set_clip_path(clip_core)
        ax.add_patch(circ)

    # Crisp core rim
    ax.add_patch(
        Circle((cx, cy), r_core, fc="none", ec=colors["core_rim"], lw=0.65, zorder=4.6)
    )

    # Outer sphere rim (crisp vector outline)
    ax.add_patch(
        Circle((cx, cy), radius, fc="none", ec=colors["shell_rim"], lw=0.85, zorder=5.0)
    )

    # 5. Surface ESM-2 blue picks (#165B8C, solid circles ●) on outer solvent-exposed shell
    surface_dots = [
        (-0.75, 0.34),
        (-0.54, 0.69),
        (-0.82, -0.18),
        (-0.58, -0.60),
        (-0.15, -0.78),
        (0.32, -0.76),
        (0.68, -0.45),
    ]
    for dx, dy in surface_dots:
        ax.scatter(
            cx + dx * radius,
            cy + dy * radius,
            s=17,
            c=colors["esm2_blue"],
            edgecolors="#FFFFFF",
            linewidths=0.65,
            zorder=6.0,
        )

    # 6. Buried fusion vermilion picks (#B84A24, crisp ✕ markers) inside warm amber hydrophobic core
    # Shape + color dual encoding ensures 100% grayscale separability from surface ESM-2 circles (●)
    core_dots = [
        (0.36, 0.44),
        (0.52, -0.02),
        (0.14, -0.18),
        (-0.34, -0.40),
        (-0.48, 0.04),
    ]
    for dx, dy in core_dots:
        ax.scatter(
            cx + dx * r_core,
            cy + dy * r_core,
            s=28,
            marker="X",
            c=colors["fusion_vermilion"],
            edgecolors="#FFFFFF",
            linewidths=0.45,
            zorder=6.5,
        )

    # 7. Prominent inward curved arrow pointing from surface pick directly into core
    arrow_start = (cx - 0.48 * radius, cy + 0.66 * radius)
    arrow_end = (cx + 0.02 * r_core, cy + 0.24 * r_core)
    inward_arrow = FancyArrowPatch(
        arrow_start,
        arrow_end,
        connectionstyle="arc3,rad=-0.32",
        arrowstyle="-|>,head_length=4.5,head_width=2.9",
        color=colors["charcoal"],
        lw=1.55,
        zorder=7.5,
        path_effects=[pe.withStroke(linewidth=2.8, foreground="white")],
    )
    ax.add_patch(inward_arrow)


def build_toc_figure(data: Dict[str, Any] = DATA) -> mpl.figure.Figure:
    """Construct the exact 82.5 mm x 44.5 mm ACS JCIM TOC figure."""
    apply_nature_style()

    w_mm = float(data["width_mm"])
    h_mm = float(data["height_mm"])
    c = data["colors"]

    fig = plt.figure(
        figsize=(w_mm * MM_TO_INCH, h_mm * MM_TO_INCH),
        dpi=300,
        facecolor="white",
    )
    # Full-bleed axes in exact physical millimeter coordinates (1 data unit = 1 mm)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, w_mm)
    ax.set_ylim(0.0, h_mm)
    ax.set_aspect("equal")
    ax.set_axis_off()

    # =========================================================================
    # BOTTOM TAKE-HOME BANNER (y: 0.0 -> 6.8 mm)
    # =========================================================================
    banner_h = 6.8
    ax.add_patch(
        FancyBboxPatch(
            (0.0, 0.0),
            w_mm,
            banner_h,
            boxstyle="square,pad=0.0",
            fc=c["charcoal"],
            ec="none",
            zorder=10,
        )
    )
    ax.text(
        w_mm / 2.0,
        banner_h / 2.0,
        data["banner_text"],
        ha="center",
        va="center",
        fontsize=6.2,
        fontweight="bold",
        color="white",
        zorder=11,
    )

    # =========================================================================
    # LEFT HALF: 24-WELL DUAL-OBJECTIVE SCREEN YIELD COMPARISON (x: 2.6 -> 41.2)
    # =========================================================================
    lx = 2.6
    # Header
    ax.text(
        lx,
        40.8,
        data["left_header"],
        ha="left",
        va="center",
        fontsize=7.0,
        fontweight="bold",
        color=c["charcoal"],
        zorder=5,
    )
    # Subtle accent divider under header
    ax.plot([lx, 41.0], [38.2, 38.2], color="#E2E8F0", lw=0.75, zorder=2)

    # Horizontal bars scaled proportionally to real DP-P@24 yield
    max_bar_len = 36.0
    esm2_len = max_bar_len
    fusion_len = max_bar_len * (float(data["fusion_dp_p24"]) / float(data["esm2_dp_p24"]))
    bar_h = 4.6

    # Baseline axis rule aligned strictly to bar span
    y_b1 = 28.7
    y_b2 = 18.1
    ax.plot([lx, lx], [y_b2 - 0.5, y_b1 + bar_h + 0.5], color="#94A3B8", lw=0.8, zorder=4)

    # Bar 1: ESM-2 (single)
    ax.text(
        lx + 0.3,
        y_b1 + bar_h + 0.85,
        data["esm2_label"],
        ha="left",
        va="bottom",
        fontsize=6.3,
        fontweight="bold",
        color=c["esm2_blue"],
        zorder=5,
    )
    ax.add_patch(
        FancyBboxPatch(
            (lx, y_b1),
            esm2_len,
            bar_h,
            boxstyle="round,pad=0.0,rounding_size=0.9",
            fc=c["esm2_blue"],
            ec="none",
            zorder=3,
        )
    )
    ax.text(
        lx + 1.4,
        y_b1 + bar_h / 2.0,
        data["esm2_bar_text"],
        ha="left",
        va="center",
        fontsize=6.2,
        fontweight="bold",
        color="#FFFFFF",
        zorder=5,
    )

    # Bar 2: Model fusion (solid bar with direct label; zero hatched gap box)
    ax.text(
        lx + 0.3,
        y_b2 + bar_h + 0.85,
        data["fusion_label"],
        ha="left",
        va="bottom",
        fontsize=6.3,
        fontweight="bold",
        color=c["fusion_vermilion"],
        zorder=5,
    )
    ax.add_patch(
        FancyBboxPatch(
            (lx, y_b2),
            fusion_len,
            bar_h,
            boxstyle="round,pad=0.0,rounding_size=0.9",
            fc=c["fusion_vermilion"],
            ec="none",
            zorder=3,
        )
    )
    ax.text(
        lx + 1.4,
        y_b2 + bar_h / 2.0,
        data["fusion_bar_text"],
        ha="left",
        va="center",
        fontsize=6.2,
        fontweight="bold",
        color="#FFFFFF",
        zorder=5,
    )
    # Dashed vertical reference line dropping from ESM-2 ceiling to fusion bar
    ax.plot(
        [lx + esm2_len, lx + esm2_len],
        [y_b2 - 0.5, y_b1 + bar_h + 0.3],
        color="#64748B",
        ls=(0, (2.2, 1.8)),
        lw=0.65,
        zorder=4,
    )

    # Compact overlap badge below bars (uses matching fusion ✕ marker for grayscale clarity)
    badge_x, badge_y, badge_w, badge_h = lx, 9.6, 36.8, 5.2
    ax.add_patch(
        FancyBboxPatch(
            (badge_x, badge_y),
            badge_w,
            badge_h,
            boxstyle="round,pad=0.0,rounding_size=1.3",
            fc=c["badge_bg"],
            ec=c["border_grey"],
            lw=0.7,
            zorder=3,
        )
    )
    ax.scatter(
        badge_x + 2.4,
        badge_y + badge_h / 2.0,
        s=18,
        marker="X",
        c=c["fusion_vermilion"],
        edgecolors="#FFFFFF",
        linewidths=0.45,
        zorder=4,
    )
    ax.text(
        badge_x + 4.3,
        badge_y + badge_h / 2.0,
        data["overlap_badge"],
        ha="left",
        va="center",
        fontsize=6.2,
        fontweight="bold",
        color=c["charcoal"],
        zorder=5,
    )

    # =========================================================================
    # CENTER: ELEGANT CAUSAL ARROW (x: 42.2 -> 49.6)
    # =========================================================================
    causal_arrow = FancyArrowPatch(
        (42.2, 26.2),
        (49.6, 26.2),
        arrowstyle="-|>,head_length=5.2,head_width=3.6",
        color=c["slate_text"],
        lw=1.7,
        zorder=6,
    )
    ax.add_patch(causal_arrow)

    # =========================================================================
    # RIGHT HALF: 1/4 CUTAWAY PROTEIN SPHERE + BURIAL SHIFT CALLOUT
    # =========================================================================
    sphere_cx, sphere_cy, sphere_r = 65.5, 29.0, 11.4
    draw_cutaway_protein_sphere(ax, sphere_cx, sphere_cy, sphere_r, c)

    # Callout below sphere: "+4.5 Cα" / "pushed to core"
    ax.text(
        sphere_cx,
        13.6,
        data["burial_shift_val"],
        ha="center",
        va="center",
        fontsize=7.2,
        fontweight="bold",
        color=c["fusion_vermilion"],
        zorder=7,
    )
    ax.text(
        sphere_cx,
        9.9,
        data["burial_shift_sub"],
        ha="center",
        va="center",
        fontsize=6.2,
        fontweight="bold",
        color=c["charcoal"],
        zorder=7,
    )

    return fig


def save_toc_outputs(fig: mpl.figure.Figure, out_stem: Path) -> Dict[str, Any]:
    """Run all ACS QA gates and save PDF (Type 42), 300/600 dpi PNG, and grayscale QA.

    Uses save_nature_figure(..., expected_width_mm=82.5) while asserting exact
    82.5 x 44.5 mm 1:1 ACS dimensions and zero font upscaling.
    """
    w_mm, h_mm = fig.get_size_inches() / MM_TO_INCH
    if abs(w_mm - 82.5) > 0.2 or abs(h_mm - 44.5) > 0.2:
        raise ValueError(f"ACS TOC size mismatch: {w_mm:.2f} x {h_mm:.2f} mm != 82.5 x 44.5 mm")

    audit_font_sizes(fig, min_pt=6.0)
    pre_font_sizes = [
        float(t.get_fontsize())
        for t in fig.findobj(Text)
        if t.get_visible() and t.get_text().strip()
    ]
    alpha_words, total_tokens = count_english_words(fig)

    # Export exact 82.5 x 44.5 mm vector PDF + 300 dpi PNG + grayscale QA via shared gate
    pdf_path, png300_path = save_nature_figure(
        fig, out_stem, expected_width_mm=82.5, check_gray=True
    )

    # Guard against any accidental font upscaling or canvas mutation
    post_font_sizes = [
        float(t.get_fontsize())
        for t in fig.findobj(Text)
        if t.get_visible() and t.get_text().strip()
    ]
    if post_font_sizes != pre_font_sizes:
        raise RuntimeError(
            "ACS TOC font sizes were unexpectedly modified during save_nature_figure()."
        )

    # Also save 600 dpi high-res PNG for ACS submission (preserve exact 82.5 x 44.5 mm canvas)
    png600_path = out_stem.with_name(f"{out_stem.stem}_600dpi.png")
    fig.savefig(png600_path, format="png", dpi=600)
    gray_path = png300_path.with_name(f"{png300_path.stem}_graycheck.png")

    min_font = min(post_font_sizes)
    summary = {
        "width_mm": round(float(w_mm), 2),
        "height_mm": round(float(h_mm), 2),
        "min_font_pt": round(min_font, 2),
        "alpha_words": alpha_words,
        "total_tokens": total_tokens,
        "pdf": str(pdf_path),
        "png300": str(png300_path),
        "png600": str(png600_path),
        "gray": str(gray_path),
    }
    print(
        f"[OK] ACS TOC saved: {pdf_path} | {png300_path} | {png600_path} | {gray_path}\n"
        f"     Size: {summary['width_mm']} x {summary['height_mm']} mm "
        f"({w_mm * MM_TO_INCH:.2f} x {h_mm * MM_TO_INCH:.2f} in)\n"
        f"     Min font: {summary['min_font_pt']} pt (>= 6.0 pt PASS, 1:1 unscaled) | Type 42 PDF PASS\n"
        f"     Word count: {alpha_words} English words ({total_tokens} whitespace tokens)"
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate ACS JCIM vector TOC graphic.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("figures/final/00_TOC_acs"),
        help="Output path stem without extension (default: figures/final/00_TOC_acs, anchored to repo root)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo = get_repo_root(Path(__file__))
    out_stem = args.out if args.out.is_absolute() else (repo / args.out)
    fig = build_toc_figure(DATA)
    save_toc_outputs(fig, out_stem)
    plt.close(fig)


if __name__ == "__main__":
    main()
