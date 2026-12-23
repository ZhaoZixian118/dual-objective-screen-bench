#!/usr/bin/env python3
"""Fig. 10 (Nature Communications): Empirical mechanism breakdown (10A) + First-round decision framework (10B).

v3.1 Editorial Polish:
  - Panel A:
      * Defaults --asset-10a to figures/assets/fig10a_mechanism_v3.jpg (21:9 3D sculpted stages).
      * Pure-white matting (RGB >= 248 -> 255) and clean white-margin trim while strictly
        preserving aspect="equal", so the 4 sculpted 3D stages sit directly above the
        4 aligned editorial text columns.
      * Harmonizes column top rules & headings with unified editorial NC_PALETTE exclusively.
      * Explicit unit consistency in Col 4 (`Cross-fit: +0.3 pp; LOCO: +1.2 pp`).
  - Panel B:
      * Sleek Nature editorial cards using NC_PALETTE exclusively (zero legacy palette references):
        - Root decision node: refined light #F7F9FB rounded pill with 1.0 pt #334E68 border
          and dark #1F2933 bold text.
        - Three decision cards: crisp #F7F9FB body, 0.6 pt #D9E2EC border (Card 3 dashed
          border), 2.5 pt semantic top accent bar (#165B8C Maximize yield, #9E6600 Minimize
          empty-plate risk, #1B8A6B Beat +5 pp ceiling), and clean metric pills (#E8F1F8,
          #FDF6E7, #E8F5F0) with zero heavy saturated header blocks.
        - Bottom caution strip: clean #FDF6EE wash with 2.5 pt #B84A24 left accent bar and
          crisp #7C2D12 text, zero right-edge clipping, consistent en-dashes (B = 12–96).

Usage:
    python code/plotting/plot_fig10_nc.py \
        --asset-10a figures/assets/fig10a_mechanism_v3.jpg \
        --out figures/final/10_framework
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nature_style import (  # noqa: E402
    DOUBLE_COL_IN,
    MM_TO_INCH,
    NC_PALETTE,
    apply_nature_style,
    get_repo_root,
    load_clean_white_asset,
    resolve_output_stem,
    save_nature_figure,
    set_panel_title,
)

# Unified Nature Communications editorial palette (derived exclusively from NC_PALETTE)
EDITORIAL_BLUE = NC_PALETTE["esm2"]
EDITORIAL_AMBER = NC_PALETTE["thermo_text"]
EDITORIAL_TEAL = NC_PALETTE["mpnn"]
EDITORIAL_TEAL_TEXT = NC_PALETTE["mpnn"]
EDITORIAL_VERMILION = NC_PALETTE["fusion"]
INK_CHARCOAL = NC_PALETTE["ink"]
MUTED_TEXT = NC_PALETTE["muted"]
ROOT_BORDER = NC_PALETTE["tier1"]
CARD_BG = NC_PALETTE["card_bg"]
CARD_BORDER = NC_PALETTE["border"]
CAUTION_BG = NC_PALETTE["warn_wash"]
CAUTION_BORDER = NC_PALETTE["border"]
CAUTION_TEXT = NC_PALETTE["fusion"]


def _embed_trimmed_illustration(
    ax: plt.Axes,
    img_path: Path,
    white_threshold: int = 248,
    pad_px: int = 12,
) -> bool:
    """Embed illustration with pure-white matting (RGB >= 248 -> 255), clean margin trim, and aspect='equal'."""
    ax.set_axis_off()
    if not img_path.exists():
        ax.add_patch(
            mpatches.FancyBboxPatch(
                (0.03, 0.08),
                0.94,
                0.84,
                boxstyle="round,pad=0.02",
                fc=CARD_BG,
                ec=CARD_BORDER,
                ls="--",
                lw=0.8,
                transform=ax.transAxes,
            )
        )
        ax.text(
            0.5,
            0.5,
            f"Place semi-finished artwork at:\n{img_path.name}",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=7.2,
            color=MUTED_TEXT,
        )
        return False

    img = load_clean_white_asset(img_path, white_threshold=white_threshold)
    non_white = np.any(img < 255, axis=2)

    # Filter out isolated 1-2 px JPEG border noise along outer edges before trimming
    row_counts = non_white.sum(axis=1)
    col_counts = non_white.sum(axis=0)
    ys = np.where(row_counts > 6)[0]
    xs = np.where(col_counts > 6)[0]
    if ys.size > 0 and xs.size > 0:
        y0 = max(int(ys.min()) - pad_px, 0)
        y1 = min(int(ys.max()) + pad_px + 1, img.shape[0])
        x0 = max(int(xs.min()) - pad_px, 0)
        x1 = min(int(xs.max()) + pad_px + 1, img.shape[1])
        img = img[y0:y1, x0:x1]

    ax.imshow(img, interpolation="lanczos", aspect="equal", zorder=0)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate Nature Communications Fig. 10 (Mechanism breakdown & decision framework)."
    )
    parser.add_argument("--asset-10a", default="figures/assets/fig10a_mechanism_v3.jpg")
    parser.add_argument("--out", default="figures/final/10_framework")
    parser.add_argument("--acs", action="store_true",
                        help="Use ACS Table S numbering inside the figure (Table S12 / Tables S11, S13).")
    parser.add_argument("--stats", default=None,
                        help="Clean six-paradigm stats JSON (default: results/v10_clean_six_paradigm_fusion_stats.json).")
    args = parser.parse_args()
    tbl12 = "Table S12" if args.acs else "Supp. Table 12"
    tbl1113 = "Tables S11, S13" if args.acs else "Supp. Tables 11, 13"
    figs6b = "Fig. S6b" if args.acs else "Supp. Fig. 6b"

    apply_nature_style()
    repo = get_repo_root(Path(__file__))
    asset_path = Path(args.asset_10a)
    if not asset_path.is_absolute():
        asset_path = repo / asset_path

    stats_path = Path(args.stats) if args.stats else repo / "results" / "v10_clean_six_paradigm_fusion_stats.json"
    if not stats_path.is_file():
        raise SystemExit(f"Missing clean six-paradigm stats: {stats_path}")
    clean = json.loads(stats_path.read_text(encoding="utf-8"))
    fl = clean["full_library_panel"]
    fl_sm = fl["single_models"]
    saprot_dp14 = float(fl_sm["saprot"]["dp_p14"])
    esm2_dp14 = float(fl_sm["esm2"]["dp_p14"])
    fl_fusions = fl.get("fusions", {})
    n_fus = len(fl_fusions)
    best_fus = max(fl_fusions.values(), key=lambda v: float(v.get("dp_p14", -1.0))) if fl_fusions else {}
    best_delta = float(best_fus.get("delta_vs_mstar_pp", 0.0))
    best_p = float(best_fus.get("p_wild", 1.0))

    # 183 mm x 154 mm double-column figure (compact, balanced, aspect="equal")
    fig_h_mm = 154.0
    fig = plt.figure(figsize=(DOUBLE_COL_IN, fig_h_mm * MM_TO_INCH))
    gs = gridspec.GridSpec(
        2,
        1,
        figure=fig,
        height_ratios=[1.08, 1.00],
        hspace=0.11,
        left=0.02,
        right=0.98,
        top=0.955,
        bottom=0.02,
    )

    # --- Panel A: Trimmed 3D mechanism stages (aspect="equal") aligned over 4 editorial columns ---
    ax_a = fig.add_subplot(gs[0])
    ax_a.set_axis_off()
    ax_a.set_xlim(0, 1)
    ax_a.set_ylim(0, 1)
    set_panel_title(ax_a, "A", "Biophysical basis of single-model dual-positive yield")

    ax_a_img = ax_a.inset_axes([0.008, 0.465, 0.984, 0.525])
    _embed_trimmed_illustration(ax_a_img, asset_path, white_threshold=248, pad_px=12)

    cols_a = [
        (
            0.015,
            0.220,
            EDITORIAL_BLUE,
            "1. Disjoint top-ranked sets",
            "• 21/24 proteins: zero\n  top-12 overlap\n• Copula null: 9.1/24\n  (p = 1.4 × 10⁻⁷)",
        ),
        (
            0.262,
            0.220,
            EDITORIAL_AMBER,
            "2. Dual-positive enrichment",
            "• ESM-2 0.084 (~2.4×)\n• ThermoMPNN 0.066 (~1.9×)\n• Over 0.034 base rate\n• Weak models dilute top-B",
        ),
        (
            0.509,
            0.220,
            EDITORIAL_VERMILION,
            "3. Shift to buried core",
            "• 52% of ESM-2\n  selections replaced\n• +4.5 Cα neighbors\n  (p = 4.5 × 10⁻⁴)\n• ΔDP-P: −2.8 pp (n.s.)",
        ),
        (
            0.756,
            0.230,
            INK_CHARCOAL,
            "4. No out-of-sample gain",
            "• RRF vs. ESM-2: −1.5 pp\n  (p = 0.106)\n• In-sample max: +5.8 pp\n• Cross-fit: +0.3 pp; LOCO: +1.2 pp",
        ),
    ]
    for x0, rule_w, col, heading, body in cols_a:
        ax_a.plot([x0, x0 + rule_w], [0.445, 0.445], color=col, lw=1.35, transform=ax_a.transAxes)
        ax_a.text(
            x0,
            0.412,
            heading,
            transform=ax_a.transAxes,
            ha="left",
            va="top",
            fontsize=7.2,
            fontweight="bold",
            color=col,
        )
        ax_a.text(
            x0,
            0.312,
            body,
            transform=ax_a.transAxes,
            ha="left",
            va="top",
            fontsize=6.9,
            linespacing=1.35,
            color=INK_CHARCOAL,
        )

    # --- Panel B: Sleek Nature editorial decision framework ---
    ax_b = fig.add_subplot(gs[1])
    ax_b.set_axis_off()
    ax_b.set_xlim(0, 1)
    ax_b.set_ylim(0, 1)
    set_panel_title(ax_b, "B", "First-round screening decision framework (B = 12–96)", pad=6.0)

    # Compute exact 2.5 pt bar dimensions in Panel B normalized axes coordinates
    pos_b = ax_b.get_position()
    ax_b_w_pt = pos_b.width * DOUBLE_COL_IN * 72.0
    ax_b_h_pt = pos_b.height * (fig_h_mm * MM_TO_INCH) * 72.0
    bar_2p5_h = 2.5 / ax_b_h_pt  # exact 2.5 pt height for top accent bars
    bar_2p5_w = 2.5 / ax_b_w_pt  # exact 2.5 pt width for left caution accent bar

    # Root decision node: refined light #F7F9FB pill with 1.0 pt #334E68 border & #1F2933 bold text
    ax_b.add_patch(
        mpatches.FancyBboxPatch(
            (0.24, 0.845),
            0.52,
            0.105,
            boxstyle="round,pad=0.012,rounding_size=0.025",
            fc=CARD_BG,
            ec=ROOT_BORDER,
            lw=1.0,
            zorder=3,
        )
    )
    ax_b.text(
        0.50,
        0.8975,
        "Select primary first-round screening goal (B = 12–96)",
        ha="center",
        va="center",
        fontsize=7.6,
        fontweight="bold",
        color=INK_CHARCOAL,
        zorder=4,
    )

    # Three sleek Nature editorial decision cards
    cards = [
        {
            "x0": 0.018,
            "w": 0.308,
            "accent": EDITORIAL_BLUE,
            "title_col": EDITORIAL_BLUE,
            "border_col": CARD_BORDER,
            "border_lw": 0.6,
            "ls": "-",
            "title": "Maximize dual-positive yield",
            "action": "Single model matched to objective",
            "pill_bg": NC_PALETTE["esm2_tint"],
            "metric": f"DP-P@24 = {saprot_dp14:.3f} / {esm2_dp14:.3f}",
            "note": "SaProt-650M with structure;\nESM-2 when sequence-only.",
        },
        {
            "x0": 0.346,
            "w": 0.308,
            "accent": EDITORIAL_AMBER,
            "title_col": EDITORIAL_AMBER,
            "border_col": CARD_BORDER,
            "border_lw": 0.6,
            "ls": "-",
            "title": "Minimize empty-plate risk",
            "action": "ThermoMPNN or ESM-2 1/site",
            "pill_bg": NC_PALETTE["thermo_tint"],
            "metric": "ZHR@24 = 0.238 | 0.280 (−6.0 pp)",
            "note": "1/site: 84% of DP-P;\n100% site coverage;\nZHR −6.0 pp (0.0 pp unweighted).",
        },
        {
            "x0": 0.674,
            "w": 0.308,
            "accent": EDITORIAL_TEAL,
            "title_col": EDITORIAL_TEAL_TEXT,
            "border_col": EDITORIAL_TEAL,
            "border_lw": 0.7,
            "ls": "--",
            "title": "Exceed training-free ceiling",
            "action": "Exploratory design or fine-tuning",
            "pill_bg": NC_PALETTE["mpnn_tint"],
            "metric": "Round-2 MLDE: n.s. vs. SaProt",
            "note": (
                "Round-2 MLDE (GP-EHVI, B = 96):\n"
                f"+2.3 pp, p = 0.36 ({figs6b});\n"
                "did not surpass zero-shot SaProt."
            ),
        },
    ]

    cx_left = cards[0]["x0"] + cards[0]["w"] / 2.0    # 0.172
    cx_mid = cards[1]["x0"] + cards[1]["w"] / 2.0     # 0.500
    cx_right = cards[2]["x0"] + cards[2]["w"] / 2.0   # 0.828
    card_y0 = 0.205
    card_h = 0.480
    card_top = card_y0 + card_h  # 0.685
    arrow_tip_y = card_top + 0.010

    # Clean orthogonal elbow connectors
    ax_b.plot([cx_mid, cx_mid], [0.833, 0.772], color=ROOT_BORDER, lw=1.1, zorder=2)
    # Left branch (solid default)
    ax_b.plot([cx_mid, cx_left, cx_left], [0.772, 0.772, 0.715], color=EDITORIAL_BLUE, lw=1.3, zorder=2)
    ax_b.annotate(
        "",
        xy=(cx_left, arrow_tip_y),
        xytext=(cx_left, 0.728),
        arrowprops=dict(arrowstyle="-|>", color=EDITORIAL_BLUE, lw=1.25, shrinkA=0, shrinkB=0),
    )
    # Middle branch (solid risk-control)
    ax_b.annotate(
        "",
        xy=(cx_mid, arrow_tip_y),
        xytext=(cx_mid, 0.772),
        arrowprops=dict(arrowstyle="-|>", color=EDITORIAL_AMBER, lw=1.25, shrinkA=0, shrinkB=0),
    )
    # Right branch (dashed exploratory)
    ax_b.plot(
        [cx_mid + 0.006, cx_right, cx_right],
        [0.772, 0.772, 0.722],
        color=EDITORIAL_TEAL,
        lw=1.25,
        ls="--",
        zorder=2,
    )
    ax_b.annotate(
        "",
        xy=(cx_right, arrow_tip_y),
        xytext=(cx_right, 0.722),
        arrowprops=dict(arrowstyle="-|>", color=EDITORIAL_TEAL, lw=1.25, shrinkA=0, shrinkB=0),
    )

    for c in cards:
        x0, w = c["x0"], c["w"]
        # Crisp #F7F9FB body with 0.6 pt #D9E2EC border (Card 3 dashed)
        card_box = mpatches.FancyBboxPatch(
            (x0, card_y0),
            w,
            card_h,
            boxstyle="round,pad=0.0,rounding_size=0.012",
            fc=CARD_BG,
            ec=c["border_col"],
            lw=c["border_lw"],
            ls=c["ls"],
            zorder=2,
        )
        ax_b.add_patch(card_box)

        # 2.5 pt semantic top accent bar clipped cleanly to the rounded card
        top_accent = mpatches.Rectangle(
            (x0, card_top - bar_2p5_h),
            w,
            bar_2p5_h,
            fc=c["accent"],
            ec="none",
            zorder=3,
        )
        ax_b.add_patch(top_accent)
        top_accent.set_clip_path(card_box)

        # Editorial card header text (no heavy saturated header block)
        ax_b.text(
            x0 + 0.014,
            card_top - bar_2p5_h - 0.028,
            c["title"],
            ha="left",
            va="top",
            fontsize=7.0,
            fontweight="bold",
            color=c["title_col"],
            zorder=4,
        )
        # Subtle hairline divider beneath title
        ax_b.plot(
            [x0 + 0.014, x0 + w - 0.014],
            [card_top - 0.115, card_top - 0.115],
            color=CARD_BORDER,
            lw=0.5,
            zorder=3,
        )
        # Recommended action
        ax_b.text(
            x0 + 0.014,
            card_top - 0.145,
            c["action"],
            ha="left",
            va="top",
            fontsize=6.9,
            linespacing=1.12,
            fontweight="bold",
            color=INK_CHARCOAL,
            zorder=4,
        )
        # Clean semantic metric pill
        ax_b.add_patch(
            mpatches.FancyBboxPatch(
                (x0 + 0.014, card_y0 + 0.160),
                w - 0.028,
                0.088,
                boxstyle="round,pad=0.0,rounding_size=0.012",
                fc=c["pill_bg"],
                ec="none",
                zorder=3,
            )
        )
        ax_b.text(
            x0 + w / 2.0,
            card_y0 + 0.204,
            c["metric"],
            ha="center",
            va="center",
            fontsize=6.9,
            fontweight="bold",
            color=INK_CHARCOAL,
            zorder=4,
        )
        # Concise explanatory note
        ax_b.text(
            x0 + 0.014,
            card_y0 + 0.143,
            c["note"],
            ha="left",
            va="top",
            fontsize=6.9,
            linespacing=1.24,
            color=MUTED_TEXT,
            zorder=4,
        )

    # Bottom caution strip: clean #FDF6EE wash with 2.5 pt #B84A24 left accent bar & #7C2D12 text
    banner_patch = mpatches.FancyBboxPatch(
        (0.018, 0.015),
        0.964,
        0.165,
        boxstyle="round,pad=0.0,rounding_size=0.010",
        fc=CAUTION_BG,
        ec=CAUTION_BORDER,
        lw=0.6,
        zorder=2,
    )
    ax_b.add_patch(banner_patch)
    accent_bar = mpatches.Rectangle(
        (0.018, 0.015),
        bar_2p5_w,
        0.165,
        fc=EDITORIAL_VERMILION,
        ec="none",
        zorder=3,
    )
    ax_b.add_patch(accent_bar)
    accent_bar.set_clip_path(banner_patch)

    ax_b.text(
        0.036,
        0.128,
        f"Skip post hoc fusion without labels: best of {n_fus} strategies {best_delta:+.2f} pp vs. SaProt "
        f"(p = {best_p:.2f}; {tbl1113})",
        ha="left",
        va="center",
        fontsize=6.9,
        fontweight="bold",
        color=CAUTION_TEXT,
        zorder=4,
    )
    ax_b.text(
        0.036,
        0.062,
        "Hold stability-first filter C4 for validated cutoffs (cutoff- and WT-anchoring sensitive).",
        ha="left",
        va="center",
        fontsize=6.9,
        color=CAUTION_TEXT,
        zorder=4,
    )

    save_nature_figure(
        fig,
        resolve_output_stem(args.out, Path(__file__)),
        expected_width_mm=183.0,
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
