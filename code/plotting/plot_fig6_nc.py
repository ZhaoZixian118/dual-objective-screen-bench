"""Fig. 6 (Nature Communications): Structural burial mechanism (v3 Editorial Redesign).

Layout (183 mm x 138 mm):
  - Top-left  (A): Activity diagnostic vs correlation-only null (24 proteins from canonical_results.json["mechanical"]["per_gene"])
  - Top-right (B): Paired C-alpha burial slopegraph (24 proteins from cluster_swap_tests.json["per_protein"]) + adjacent dual-positive bar pair
  - Bottom    (C): Full-width mechanism panel supporting dual CYP2C9 + cutaway mode or centered cutaway mode

Usage:
    python code/plotting/plot_fig6_nc.py \
        --asset-6c figures/assets/fig6c_cutaway.jpg \
        --out figures/final/06_mechanism

Data sources:
    - results/canonical_results.json ("mechanical")
    - results/cluster_swap_tests.json
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from typing import Any, Optional

import matplotlib as mpl
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.offsetbox import AnnotationBbox, HPacker, TextArea
import numpy as np

from nature_style import (
    DOUBLE_COL_IN,
    MM_TO_INCH,
    OKABE_ITO,
    apply_nature_style,
    embed_clean_illustration,
    get_repo_root,
    get_with_warn,
    resolve_output_stem,
    save_nature_figure,
    set_panel_title,
)

# Unified Nature Communications v3 Editorial Palette (decoupled Tier vs. Method channels)
TIER1_SLATE: str = "#334E68"        # Panel A: Tier 1 (Deep Slate, circle)
TIER2_SAND: str = "#B8A389"         # Panel A: Tier 2 (Warm Sand, diamond)
ESM2_BLUE: str = "#165B8C"          # Panels B-C: Displaced / ESM-2 only
FUSION_VERMILION: str = "#B84A24"   # Panels B-C: Promoted / C2 RRF only
POS164_MAGENTA: str = "#C2185B"     # Panel C key: CYP2C9 pos. 164 marker
CARD_BG: str = "#F7F9FB"            # Sleek editorial callout card fill
CARD_EDGE: str = "#E2E8F0"          # Subtle editorial card hairline

# 7 non-MAPK Tier 1 proteins (singleton clusters); remaining 17 are Tier 2 MAPK pathway proteins.
TIER1_GENES: frozenset[str] = frozenset({
    "CYP2C9",
    "G6PD",
    "GCK",
    "NUDT15",
    "PRKN",
    "PTEN",
    "VKORC1",
})


def _format_p_sci(p_val: float) -> str:
    """Format small p-values in Nature Communications notation: e.g. 'p = 4.5 × 10⁻⁴'."""
    if p_val <= 0.0:
        return "p < 1.0 × 10⁻¹⁶"
    if p_val >= 0.01:
        return f"p = {p_val:.2f}"
    exp = int(math.floor(math.log10(p_val)))
    mant = p_val / (10.0 ** exp)
    if round(mant, 1) >= 10.0:
        mant /= 10.0
        exp += 1
    sup_map = str.maketrans("-0123456789", "\u207b\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079")
    exp_sup = str(exp).translate(sup_map)
    return f"p = {mant:.1f} \u00d7 10{exp_sup}"


def _load_fig6_data(repo: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load verified mechanism statistics from results/canonical_results.json & cluster_swap_tests.json."""
    canon_path = repo / "results/canonical_results.json"
    swap_path = repo / "results/cluster_swap_tests.json"
    if not canon_path.exists():
        raise FileNotFoundError(f"Missing canonical results file: {canon_path}")
    if not swap_path.exists():
        raise FileNotFoundError(f"Missing cluster swap tests file: {swap_path}")
    canon = json.loads(canon_path.read_text(encoding="utf-8"))
    swap = json.loads(swap_path.read_text(encoding="utf-8"))
    return canon, swap


def _extract_mechanical_records(canon: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Extract and validate canonical_results.json['mechanical'] and its 24 per_gene dicts."""
    mech = get_with_warn(canon, "mechanical", "canonical_results.json")
    per_gene = get_with_warn(mech, "per_gene", "canonical_results.json['mechanical']")
    if not isinstance(per_gene, list) or len(per_gene) != 24:
        raise RuntimeError(
            f"Expected canonical_results.json['mechanical']['per_gene'] to be a list of 24 dicts, "
            f"got {type(per_gene).__name__} of length {len(per_gene) if isinstance(per_gene, list) else 'N/A'}."
        )
    for idx, rec in enumerate(per_gene):
        for key in ("gene", "rho_act", "rho_abn", "observed", "mechanical"):
            get_with_warn(rec, key, f"canonical_results.json['mechanical']['per_gene'][{idx}]")
    return mech, per_gene


def _extract_swap_records(swap: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Extract and validate cluster_swap_tests.json['per_protein'] (24-gene dict)."""
    per_protein = get_with_warn(swap, "per_protein", "cluster_swap_tests.json")
    if not isinstance(per_protein, dict) or len(per_protein) != 24:
        raise RuntimeError(
            f"Expected cluster_swap_tests.json['per_protein'] to be a dict of 24 proteins, "
            f"got {type(per_protein).__name__} of length {len(per_protein) if isinstance(per_protein, dict) else 'N/A'}."
        )
    req_keys = (
        "cluster",
        "nbr10_median_esm_only",
        "nbr10_median_c2_only",
        "delta_burial",
        "dual_rate_esm_only",
        "dual_rate_c2_only",
        "delta_dp",
    )
    for gene, rec in per_protein.items():
        for key in req_keys:
            get_with_warn(rec, key, f"cluster_swap_tests.json['per_protein']['{gene}']")
    return per_protein


def _compute_cluster14_dual_rates(per_protein: dict[str, dict[str, Any]]) -> tuple[float, float]:
    """Compute 14-cluster equal-weighted mean dual-positive rates (%) for ESM-only vs C2-only."""
    by_cluster: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in per_protein.values():
        by_cluster[str(rec["cluster"])].append(rec)
    if len(by_cluster) != 14:
        raise RuntimeError(f"Expected 14 clusters in cluster_swap_tests.json, found {len(by_cluster)}.")
    esm_cluster_means = [
        float(np.mean([float(r["dual_rate_esm_only"]) for r in recs])) for recs in by_cluster.values()
    ]
    c2_cluster_means = [
        float(np.mean([float(r["dual_rate_c2_only"]) for r in recs])) for recs in by_cluster.values()
    ]
    return float(np.mean(esm_cluster_means) * 100.0), float(np.mean(c2_cluster_means) * 100.0)


def _resolve_cyp_asset(repo: Path, rel_path: str) -> Optional[Path]:
    """Resolve a CYP2C9 view PNG checking explicit path and standard repo figure/view directories."""
    p = Path(rel_path)
    candidates = [
        p if p.is_absolute() else repo / p,
        repo / "manuscript/tex/figures" / p.name,
        repo / "manuscript/figures" / p.name,
        repo / "manuscript" / p.name,
        repo / "figures/final" / p.name,
        repo / "figures/assets" / p.name,
        repo / "figures" / p.name,
        repo / "views" / p.name,
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    return None


def _draw_editorial_card(
    ax: mpl.axes.Axes,
    x0: float,
    y0: float,
    width: float,
    height: float,
    accent_color: str,
    header: str,
    body_lines: list[str],
) -> None:
    """Draw a sleek Nature editorial #F7F9FB card with a crisp 2 pt left accent bar."""
    card = mpatches.FancyBboxPatch(
        (x0, y0),
        width,
        height,
        boxstyle="round,pad=0.0,rounding_size=0.012",
        fc=CARD_BG,
        ec=CARD_EDGE,
        lw=0.55,
        transform=ax.transAxes,
        zorder=4,
    )
    ax.add_patch(card)

    # Crisp 2 pt left accent bar inset cleanly along the left edge
    ax.plot(
        [x0 + 0.002, x0 + 0.002],
        [y0 + 0.012, y0 + height - 0.012],
        color=accent_color,
        lw=2.0,
        solid_capstyle="butt",
        transform=ax.transAxes,
        zorder=5,
    )

    pad_x = x0 + 0.014
    ax.text(
        pad_x,
        y0 + height - 0.042,
        header,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.0,
        fontweight="bold",
        color=accent_color,
        zorder=6,
    )
    ax.text(
        pad_x,
        y0 + height - 0.125,
        "\n".join(body_lines),
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=6.9,
        linespacing=1.35,
        color=OKABE_ITO["black"],
        zorder=6,
    )


def _draw_cyp_color_key(ax: mpl.axes.Axes, center_x: float = 0.24, y: float = 0.025) -> None:
    """Draw a crisp 1-line color key directly below the two CYP2C9 structural views."""
    items = [
        ("\u25cf", ESM2_BLUE, " Blue: ESM-2 only   "),
        ("\u25cf", FUSION_VERMILION, " Orange: C2 only   "),
        ("\u25cf", POS164_MAGENTA, " Magenta: pos. 164"),
    ]
    children = []
    for dot, col, label in items:
        children.append(
            TextArea(
                dot,
                textprops=dict(color=col, fontsize=7.2, fontweight="bold", va="center"),
            )
        )
        children.append(
            TextArea(
                label,
                textprops=dict(color=OKABE_ITO["dark_grey"], fontsize=6.9, va="center"),
            )
        )
    packer = HPacker(children=children, align="center", pad=0, sep=0.5)
    ab = AnnotationBbox(
        packer,
        (center_x, y),
        xycoords=ax.transAxes,
        frameon=False,
        box_alignment=(0.5, 0.5),
        zorder=6,
    )
    ax.add_artist(ab)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--asset-6c", default="figures/assets/fig6c_cutaway.jpg")
    parser.add_argument("--out", default="figures/final/06_mechanism")
    parser.add_argument(
        "--c-mode",
        choices=["auto", "dual", "cutaway"],
        default="auto",
        help="Panel C layout mode: dual (CYP2C9 views + cutaway), cutaway (centered), or auto.",
    )
    parser.add_argument("--cyp-view1", default="figures/fig4c_view1.png")
    parser.add_argument("--cyp-view2", default="figures/fig4c_view2.png")
    args = parser.parse_args()

    apply_nature_style()
    mpl.rcParams["hatch.linewidth"] = 0.65
    repo = get_repo_root(Path(__file__))
    canon, swap = _load_fig6_data(repo)

    # --- 1. Panel A data: canonical_results.json["mechanical"] ---
    mech, per_gene = _extract_mechanical_records(canon)
    r_diag = float(get_with_warn(mech, "r_mech_vs_obs", "canonical_results.json['mechanical']"))

    genes_a = [str(rec["gene"]) for rec in per_gene]
    rho_act = np.array([float(rec["rho_act"]) for rec in per_gene], dtype=float)
    observed = np.array([float(rec["observed"]) for rec in per_gene], dtype=float)
    mechanical_null = np.array([float(rec["mechanical"]) for rec in per_gene], dtype=float)
    t1_mask = np.array([g in TIER1_GENES for g in genes_a], dtype=bool)
    n_t1 = int(t1_mask.sum())
    n_t2 = int((~t1_mask).sum())

    order_null = np.argsort(rho_act)
    null_x = rho_act[order_null]
    null_y = mechanical_null[order_null]

    # --- 2. Panel B data: cluster_swap_tests.json ---
    per_protein = _extract_swap_records(swap)
    genes_b = sorted(per_protein.keys())
    disp_ca = np.array([float(per_protein[g]["nbr10_median_esm_only"]) for g in genes_b], dtype=float)
    prom_ca = np.array([float(per_protein[g]["nbr10_median_c2_only"]) for g in genes_b], dtype=float)
    med_disp = float(np.median(disp_ca))
    med_prom = float(np.median(prom_ca))

    c14 = get_with_warn(swap, "cluster14", "cluster_swap_tests.json")
    c14_burial = get_with_warn(c14, "delta_burial", "cluster_swap_tests.json['cluster14']")
    delta_ca = float(get_with_warn(c14_burial, "estimate", "cluster14.delta_burial"))
    ci_burial = get_with_warn(c14_burial, "ci95_boot_t", "cluster14.delta_burial")
    ci_lo, ci_hi = float(ci_burial[0]), float(ci_burial[1])
    p_ca = float(get_with_warn(c14_burial, "p_wild", "cluster14.delta_burial"))
    p_ca_str = _format_p_sci(p_ca)

    c14_dp = get_with_warn(c14, "delta_dp", "cluster_swap_tests.json['cluster14']")
    delta_dpp = float(get_with_warn(c14_dp, "estimate", "cluster14.delta_dp")) * 100.0
    delta_dpp_str = f"{delta_dpp:+.1f}".replace("-", "\u2212")
    p_dpp = float(get_with_warn(c14_dp, "p_wild", "cluster14.delta_dp"))
    dpp_disp, dpp_prom = _compute_cluster14_dual_rates(per_protein)

    vlc = get_with_warn(swap, "variant_level_check", "cluster_swap_tests.json")
    replaced_pct = float(get_with_warn(vlc, "slot_replacement_fraction", "variant_level_check")) * 100.0

    # --- Figure geometry: 183 mm x 138 mm double-column layout ---
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 138.0 * MM_TO_INCH))
    gs_outer = gridspec.GridSpec(
        2, 1, figure=fig, height_ratios=[1.05, 1.00], hspace=0.30,
        left=0.075, right=0.98, top=0.94, bottom=0.035,
    )
    gs_top = gridspec.GridSpecFromSubplotSpec(
        1, 3, subplot_spec=gs_outer[0], width_ratios=[1.25, 1.25, 0.58], wspace=0.32
    )

    # --- Panel A: Activity diagnostic (decoupled Slate/Sand tier palette) ---
    ax_a = fig.add_subplot(gs_top[0, 0])
    set_panel_title(ax_a, "A", f"Activity diagnostic vs. null (r = {r_diag:.2f})")
    ax_a.axhline(0.5, color=OKABE_ITO["mid_grey"], ls=":", lw=0.75, zorder=1)

    ax_a.plot(
        null_x, null_y, color=OKABE_ITO["mid_grey"], ls="--", lw=1.1,
        label="Correlation-only null", zorder=2,
    )
    ax_a.scatter(
        rho_act[t1_mask], observed[t1_mask], s=28, marker="o",
        c=TIER1_SLATE, edgecolors="white", lw=0.45,
        label=f"Tier 1 (n = {n_t1})", zorder=4,
    )
    ax_a.scatter(
        rho_act[~t1_mask], observed[~t1_mask], s=25, marker="D",
        c=TIER2_SAND, edgecolors="white", lw=0.45,
        label=f"Tier 2 (n = {n_t2})", zorder=4,
    )

    # Non-overlapping callouts for the three negative-rho_act MAPK outliers
    callout_offsets = {
        "KSR1": (0.01, 0.11),
        "KSR2": (0.08, 0.11),
        "GRB2": (0.14, -0.01),
    }
    for g, x, y in zip(genes_a, rho_act, observed):
        if g in callout_offsets:
            dx, dy = callout_offsets[g]
            ax_a.annotate(
                g, (x, y), xytext=(x + dx, y + dy),
                fontsize=7.0, color=OKABE_ITO["black"], ha="center", va="center",
                arrowprops=dict(arrowstyle="-", lw=0.55, color=OKABE_ITO["mid_grey"]),
                zorder=5,
            )

    ax_a.set_xlim(-0.56, 0.84)
    ax_a.set_ylim(0.16, 0.94)
    ax_a.set_xlabel(r"Model–activity correlation ($\rho_{\mathrm{act}}$)")
    ax_a.set_ylabel("Median percentile of dual hits")
    ax_a.legend(loc="upper left", fontsize=7.0, handletextpad=0.4, borderaxespad=0.35)

    # --- Panel B-left: Burial slopegraph (24 paired proteins) ---
    ax_b = fig.add_subplot(gs_top[0, 1])
    set_panel_title(ax_b, "B", "Fusion shifts selections into buried core")

    # Surface vs buried background bands
    ax_b.axhspan(4.5, 14.0, color=ESM2_BLUE, alpha=0.045, zorder=0)
    ax_b.axhspan(16.0, 29.5, color=FUSION_VERMILION, alpha=0.045, zorder=0)
    ax_b.text(1.34, 9.5, "Surface", fontsize=7.0, color=ESM2_BLUE, ha="right", va="center", alpha=0.88)
    ax_b.text(1.34, 24.5, "Buried\ncore", fontsize=7.0, color=FUSION_VERMILION, ha="right", va="center", alpha=0.88)

    for d, p in zip(disp_ca, prom_ca):
        col = "#D6B098" if p > d else "#94A3B8"
        ax_b.plot([0, 1], [d, p], color=col, lw=0.75, alpha=0.82, zorder=2)
    ax_b.scatter(np.zeros_like(disp_ca), disp_ca, s=16, c=ESM2_BLUE, edgecolors="white", lw=0.35, zorder=3)
    ax_b.scatter(np.ones_like(prom_ca), prom_ca, s=16, c=FUSION_VERMILION, edgecolors="white", lw=0.35, zorder=3)

    # Bold median line with non-overlapping outer labels
    ax_b.plot([0, 1], [med_disp, med_prom], color=OKABE_ITO["black"], lw=1.9, zorder=5)
    ax_b.scatter([0, 1], [med_disp, med_prom], marker="D", s=38, c=OKABE_ITO["black"], zorder=6)
    ax_b.text(-0.10, med_disp, f"med.\n{med_disp:.1f}", ha="right", va="center", fontsize=7.2, fontweight="bold", linespacing=1.05)
    ax_b.text(1.10, med_prom, f"med.\n{med_prom:.1f}", ha="left", va="center", fontsize=7.2, fontweight="bold", linespacing=1.05)

    ax_b.text(
        0.02, 0.97,
        f"14-cl. $\\Delta$ = +{delta_ca:.1f} C$\\alpha$ (95% CI {ci_lo:.1f}\u2013{ci_hi:.1f})\n"
        f"wild-bootstrap {p_ca_str} \u00b7 {replaced_pct:.0f}% replaced",
        transform=ax_b.transAxes, ha="left", va="top", fontsize=6.9, color=OKABE_ITO["black"],
        zorder=7,
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="none", alpha=0.88),
    )
    ax_b.set_xlim(-0.34, 1.38)
    ax_b.set_ylim(4.5, 29.5)
    ax_b.set_xticks([0, 1])
    ax_b.set_xticklabels(["Displaced\n(ESM-2 only)", "Promoted\n(C2 RRF only)"])
    ax_b.set_ylabel(r"C$\alpha$ neighbors within 10 Å")

    # --- Panel B-right: Dual-positive rate drop comparison ---
    ax_bar = fig.add_subplot(gs_top[0, 2])
    ax_bar.bar(
        0, dpp_disp, width=0.58,
        color=ESM2_BLUE,
        edgecolor="none", linewidth=0.0, zorder=3,
    )
    ax_bar.bar(
        1, dpp_prom, width=0.58,
        color=FUSION_VERMILION,
        edgecolor="white", linewidth=0.0, hatch="////", zorder=3,
    )
    ax_bar.text(0, dpp_disp + 0.4, f"{dpp_disp:.2f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax_bar.text(1, dpp_prom + 0.4, f"{dpp_prom:.2f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax_bar.annotate(
        f"{delta_dpp_str} pp\n(p = {p_dpp:.2f}, n.s.)",
        xy=(1, dpp_prom + 1.5), xytext=(0.5, 13.2),
        ha="center", va="center", fontsize=6.9, color=OKABE_ITO["dark_grey"],
        arrowprops=dict(arrowstyle="->", lw=0.8, color=OKABE_ITO["dark_grey"], ls="--"),
    )
    ax_bar.set_ylim(0, 15.2)
    ax_bar.set_xticks([0, 1])
    ax_bar.set_xticklabels(["Displaced", "Promoted"], fontsize=7.0)
    ax_bar.set_ylabel("Dual-positive rate (%)")
    ax_bar.set_title("Dual-positive rate", loc="left", fontsize=7.8, pad=4.5)

    # --- Panel C: Full-width structural mechanism panel (dual / cutaway modes via inset_axes) ---
    ax_c = fig.add_subplot(gs_outer[1])
    ax_c.set_axis_off()
    ax_c.set_xlim(0, 1)
    ax_c.set_ylim(0, 1)
    set_panel_title(
        ax_c, "C",
        "Structural mechanism: stability fusion shifts selections from surface to buried core sites",
    )

    view1_path = _resolve_cyp_asset(repo, args.cyp_view1)
    view2_path = _resolve_cyp_asset(repo, args.cyp_view2)
    if args.c_mode == "dual":
        use_dual = True
    elif args.c_mode == "cutaway":
        use_dual = False
    else:
        use_dual = (view1_path is not None) and (view2_path is not None)
        if not use_dual:
            print(
                f"[WARN] Panel C (--c-mode auto) did not find both CYP2C9 views "
                f"({Path(args.cyp_view1).name}, {Path(args.cyp_view2).name}) in "
                f"manuscript/tex/figures/, manuscript/figures/, manuscript/, figures/final/, figures/assets/, figures/, or views/; "
                f"falling back to 'cutaway' mode. "
                f"NOTE: The frozen Fig. 6C caption mentions CYP2C9 two views (pos. 164) — "
                f"provide both PNGs or reconcile the caption before submission."
            )

    cutaway_path = Path(args.asset_6c) if Path(args.asset_6c).is_absolute() else repo / args.asset_6c

    if use_dual:
        # Left half: enlarged, cleanly framed CYP2C9 structural views + 1-line color key below
        v1_target = view1_path if view1_path is not None else (repo / args.cyp_view1)
        v2_target = view2_path if view2_path is not None else (repo / args.cyp_view2)

        ax_v1 = ax_c.inset_axes([0.005, 0.10, 0.26, 0.82])
        embed_clean_illustration(ax_v1, v1_target, aspect="equal")
        ax_c.add_patch(mpatches.FancyBboxPatch(
            (0.005, 0.10), 0.26, 0.82, boxstyle="round,pad=0.004",
            fc="none", ec=OKABE_ITO["light_grey"], lw=0.65, transform=ax_c.transAxes, zorder=4
        ))
        ax_c.text(
            0.135, 0.962, "CYP2C9 (pos. 164): view 1",
            transform=ax_c.transAxes, ha="center", va="center",
            fontsize=7.0, fontweight="bold", color=OKABE_ITO["dark_grey"], zorder=5,
        )

        ax_v2 = ax_c.inset_axes([0.28, 0.10, 0.20, 0.82])
        embed_clean_illustration(ax_v2, v2_target, aspect="equal")
        ax_c.add_patch(mpatches.FancyBboxPatch(
            (0.28, 0.10), 0.20, 0.82, boxstyle="round,pad=0.004",
            fc="none", ec=OKABE_ITO["light_grey"], lw=0.65, transform=ax_c.transAxes, zorder=4
        ))
        ax_c.text(
            0.380, 0.962, "CYP2C9 (pos. 164): view 2",
            transform=ax_c.transAxes, ha="center", va="center",
            fontsize=7.0, fontweight="bold", color=OKABE_ITO["dark_grey"], zorder=5,
        )

        # Crisp 1-line color key directly below the two CYP2C9 views (keys magenta pos. 164)
        _draw_cyp_color_key(ax_c, center_x=0.24, y=0.025)

        # Middle-right: enlarged cutaway illustration
        ax_cut = ax_c.inset_axes([0.49, 0.08, 0.275, 0.84])
        embed_clean_illustration(ax_cut, cutaway_path, aspect="equal")

        # Far-right: sleek editorial #F7F9FB cards with 2 pt left accent bars (x=0.77..0.995)
        _draw_editorial_card(
            ax_c,
            x0=0.77,
            y0=0.525,
            width=0.225,
            height=0.39,
            accent_color=ESM2_BLUE,
            header="Displaced (ESM-2 only)",
            body_lines=[
                "\u2022 Surface & pocket rim",
                f"\u2022 Median: {med_disp:.1f} C$\\alpha$",
                f"\u2022 Dual-pos: {dpp_disp:.2f}%",
            ],
        )
        _draw_editorial_card(
            ax_c,
            x0=0.77,
            y0=0.085,
            width=0.225,
            height=0.39,
            accent_color=FUSION_VERMILION,
            header="Promoted (C2 RRF only)",
            body_lines=[
                "\u2022 Buried core ($\\Delta\\Delta G$ bias)",
                f"\u2022 Median: {med_prom:.1f} C$\\alpha$",
                f"\u2022 Dual-pos: {dpp_prom:.2f}%",
            ],
        )
    else:
        # Cutaway fallback mode: centered cutaway + clean left/right editorial cards
        ax_cut = ax_c.inset_axes([0.32, 0.08, 0.36, 0.84])
        embed_clean_illustration(ax_cut, cutaway_path, aspect="equal")

        _draw_editorial_card(
            ax_c,
            x0=0.005,
            y0=0.24,
            width=0.295,
            height=0.52,
            accent_color=ESM2_BLUE,
            header="Displaced (ESM-2 only)",
            body_lines=[
                "\u2022 Solvent-exposed surface",
                "  & functional pocket rim",
                f"\u2022 Median: {med_disp:.1f} C$\\alpha$ neighbors",
                f"\u2022 Dual-positive: {dpp_disp:.2f}%",
            ],
        )
        _draw_editorial_card(
            ax_c,
            x0=0.70,
            y0=0.24,
            width=0.295,
            height=0.52,
            accent_color=FUSION_VERMILION,
            header="Promoted (C2 RRF only)",
            body_lines=[
                "\u2022 Deep buried hydrophobic",
                "  core ($\\Delta\\Delta G$ bias)",
                f"\u2022 Median: {med_prom:.1f} C$\\alpha$ neighbors",
                f"\u2022 Dual-positive: {dpp_prom:.2f}%",
            ],
        )

    save_nature_figure(
        fig,
        resolve_output_stem(args.out, Path(__file__)),
        expected_width_mm=183.0,
    )


if __name__ == "__main__":
    main()
