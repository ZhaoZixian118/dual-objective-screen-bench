"""Unified Nature Communications plotting style, QA gates, and hybrid illustration helper.

Drop into: code/plotting/nature_style.py
Constraints enforced:
  - Exact physical print width: 89 mm (single) or 183 mm (double), height <= 225 mm
  - Sans-serif DejaVu Sans, every text element >= 6.9 pt (6.0 pt for <100 mm figures)
  - Editorial Okabe-Ito colorblind-safe palette (NC_PALETTE + legacy OKABE_ITO)
    + automatic BT.709 grayscale QA export
  - Vector PDF with Type 42 embedded fonts (zero Type 3) + 300 dpi PNG preview
  - Inline panel titles matching manuscript convention (e.g., "B  G6PD (positive coupling)")
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any, Mapping, Optional, Tuple

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.text import Text
from PIL import Image

MM_TO_INCH: float = 1.0 / 25.4
SINGLE_COL_IN: float = 89.0 * MM_TO_INCH   # 3.5039 in
DOUBLE_COL_IN: float = 183.0 * MM_TO_INCH  # 7.2047 in
MAX_HEIGHT_IN: float = 225.0 * MM_TO_INCH  # 8.8583 in
MIN_FONT_PT: float = 6.9

# Unified Nature Communications editorial Okabe-Ito colorblind-safe & grayscale-staircase palette
NC_PALETTE = {
    "esm2": "#165B8C",
    "esm2_tint": "#E8F1F8",
    "fusion": "#B84A24",
    "fusion_tint": "#FBF0EC",
    "mpnn": "#1B8A6B",
    "mpnn_tint": "#E8F5F0",
    "saprot": "#C580A4",
    "saprot_text": "#8E4468",
    "saprot_tint": "#F8EFF4",
    "thermo": "#DDA032",
    "thermo_text": "#9E6600",
    "thermo_tint": "#FDF6E7",
    "if1": "#8EC5E8",
    "if1_edge": "#4A8BB8",
    "if1_text": "#005A8D",
    "if1_tint": "#EFF7FC",
    "tier1": "#334E68",
    "tier2": "#B8A389",
    "tier2_edge": "#7B6852",
    "ink": "#1F2933",
    "muted": "#52606D",
    "border": "#D9E2EC",
    "card_bg": "#F7F9FB",
    "pos_wash": "#EFF6F3",
    "warn_wash": "#FDF6EE",
}

# Legacy Okabe-Ito palette retained for 100% backward compatibility
OKABE_ITO = {
    "blue": "#0072B2",            # ESM-2 / Sequence LM / Tier 1 / Surface
    "vermilion": "#D55E00",       # C2 RRF / Buried core / Empty-plate risk / +5 pp threshold
    "orange": "#E69F00",          # ThermoMPNN / Supervised ddG / Tier 2
    "bluish_green": "#009E73",    # Dual-positive hit / ProteinMPNN / C4
    "sky_blue": "#56B4E9",        # ESM-IF1 / Geometric inverse folding
    "reddish_purple": "#CC79A7",  # SaProt / Joint Seq-3Di / C1
    "yellow": "#F0E442",
    "black": "#1A1A1A",
    "dark_grey": "#4D4D4D",
    "mid_grey": "#8C8C8C",
    "light_grey": "#D9D9D9",
    "pale_grey": "#F4F6F8",
}

PARADIGM_COLORS = {
    "ESM-2": NC_PALETTE["esm2"],
    "SaProt": NC_PALETTE["saprot"],
    "ProteinMPNN": NC_PALETTE["mpnn"],
    "ESM-IF1": NC_PALETTE["if1"],
    "ThermoMPNN": NC_PALETTE["thermo"],
}

PARADIGM_MARKERS = {
    "ESM-2": "o",
    "SaProt": "D",
    "ProteinMPNN": "s",
    "ESM-IF1": "o",       # rendered hollow in plots for grayscale distinction
    "ThermoMPNN": "^",
}


def get_repo_root(anchor: Optional[str | Path] = None) -> Path:
    """Resolve repository root via PARETOENZ_ROOT env var or upward directory search."""
    env_root = os.environ.get("PARETOENZ_ROOT")
    if env_root:
        return Path(env_root).resolve()
    start = (Path(anchor) if anchor is not None else Path(__file__)).resolve()
    for p in [start] + list(start.parents):
        if (p / "results").is_dir() and (p / "code").is_dir():
            return p
    return Path.cwd().resolve()


def resolve_output_stem(out_stem: str | Path, script_file: Optional[str | Path] = None) -> Path:
    """Anchor relative output stems to get_repo_root(script_file) / out_stem."""
    p = Path(out_stem)
    if p.is_absolute():
        return p
    return get_repo_root(script_file) / p


def get_with_warn(mapping: Mapping[str, Any], key: str, source_name: str) -> Any:
    """Strict dictionary lookup that raises KeyError loudly instead of silently returning defaults."""
    if not isinstance(mapping, Mapping) or key not in mapping:
        avail = sorted(mapping.keys())[:20] if isinstance(mapping, Mapping) else type(mapping).__name__
        raise KeyError(
            f"Missing required key '{key}' in {source_name}. Available keys: {avail}"
        )
    return mapping[key]


def apply_nature_style() -> None:
    """Apply consistent Nature Communications editorial matplotlib rcParams."""
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "font.size": 7.6,
        "axes.titlesize": 8.6,
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.2,
        "legend.fontsize": 7.0,
        "legend.title_fontsize": 7.6,
        "text.color": NC_PALETTE["ink"],
        "axes.labelcolor": NC_PALETTE["ink"],
        "axes.edgecolor": NC_PALETTE["muted"],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "lines.linewidth": 1.1,
        "lines.markersize": 4.0,
        "patch.linewidth": 0.0,
        "xtick.color": NC_PALETTE["muted"],
        "ytick.color": NC_PALETTE["muted"],
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 2.8,
        "ytick.major.size": 2.8,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.major.pad": 2.2,
        "ytick.major.pad": 2.2,
        "legend.frameon": False,
        "legend.handlelength": 1.4,
        "legend.handletextpad": 0.45,
        "figure.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.dpi": 300,
        "savefig.transparent": False,
        "savefig.facecolor": "white",
        "axes.unicode_minus": True,
    })


def set_panel_title(
    ax: mpl.axes.Axes,
    letter: str,
    title: str,
    pad: float = 4.5,
    fontsize: float = 8.6,
) -> None:
    """Render inline NC panel title: bold panel letter + double space + regular title."""
    ax.set_title(
        rf"$\mathbf{{{letter}}}$  {title}",
        loc="left",
        fontsize=fontsize,
        pad=pad,
        color=NC_PALETTE["ink"],
    )


def load_matted_image(path: str | Path, white_threshold: int = 248) -> np.ndarray:
    """Load an RGB raster image and clip near-white background pixels to exact (255, 255, 255)."""
    img = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8).copy()
    near_white = (
        (img[..., 0] >= white_threshold)
        & (img[..., 1] >= white_threshold)
        & (img[..., 2] >= white_threshold)
    )
    img[near_white] = 255
    return img


def load_clean_white_asset(img_path: str | Path, white_threshold: int = 247) -> np.ndarray:
    """Backward-compatible wrapper around load_matted_image."""
    return load_matted_image(img_path, white_threshold=white_threshold)


def embed_clean_illustration(
    ax: mpl.axes.Axes,
    img_path: str | Path,
    letter: Optional[str] = None,
    title: Optional[str] = None,
    white_threshold: int = 248,
    aspect: str = "equal",
) -> bool:
    """Embed a text-free illustration into an axes; returns False if asset is missing."""
    p = Path(img_path)
    ax.set_axis_off()
    if letter and title:
        set_panel_title(ax, letter, title)
    if not p.exists():
        ax.add_patch(
            mpl.patches.FancyBboxPatch(
                (0.03, 0.08),
                0.94,
                0.84,
                boxstyle="round,pad=0.02",
                fc=NC_PALETTE["card_bg"],
                ec=NC_PALETTE["border"],
                ls="--",
                lw=0.8,
                transform=ax.transAxes,
            )
        )
        ax.text(
            0.5,
            0.5,
            f"Place semi-finished artwork at:\n{p.name}",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=7.2,
            color=NC_PALETTE["muted"],
        )
        return False

    img = load_matted_image(p, white_threshold=white_threshold)
    ax.imshow(img, interpolation="lanczos", aspect=aspect, zorder=0)
    return True


def enforce_min_font_scale(
    fig: mpl.figure.Figure,
    min_pt: float = 6.9,
    base_floor: float = 6.0,
    ceiling_pt: float = 7.8,
    target_ceiling: float = 8.2,
) -> None:
    """Smoothly rescale any Text artist with fs < min_pt into [min_pt, target_ceiling].

    Skips figures narrower than 100.0 mm so 82.5 mm ACS TOC figures stay 1:1.
    """
    w_mm = float(fig.get_size_inches()[0]) / MM_TO_INCH
    if w_mm < 100.0:
        return

    span_in = max(ceiling_pt - base_floor, 1e-6)
    span_out = max(target_ceiling - min_pt, 0.0)
    for txt in fig.findobj(Text):
        if not txt.get_visible():
            continue
        if not txt.get_text().strip():
            continue
        fs = float(txt.get_fontsize())
        if fs < min_pt:
            t = min(max((fs - base_floor) / span_in, 0.0), 1.0)
            new_fs = min_pt + t * span_out
            txt.set_fontsize(round(new_fs, 2))


def audit_font_sizes(fig: mpl.figure.Figure, min_pt: float = MIN_FONT_PT) -> None:
    """Raise ValueError if any visible Text element is smaller than min_pt."""
    violations = []
    for txt in fig.findobj(Text):
        if not txt.get_visible():
            continue
        content = txt.get_text().strip()
        if not content:
            continue
        size = float(txt.get_fontsize())
        if size < min_pt - 1e-6:
            violations.append((content[:40], round(size, 2)))
    if violations:
        raise ValueError(f"Font size violation (< {min_pt} pt): {violations}")


def generate_grayscale_check(png_path: Path) -> Path:
    """Save BT.709 perceptual luminance grayscale copy for print contrast QA."""
    arr = np.asarray(Image.open(png_path).convert("RGB"), dtype=np.float32)
    luma = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
    gray = Image.fromarray(np.clip(luma, 0, 255).astype(np.uint8), mode="L")
    gray_path = png_path.with_name(f"{png_path.stem}_graycheck.png")
    gray.save(gray_path, dpi=(300, 300))
    return gray_path


def audit_pdf_type42(pdf_path: Path) -> None:
    """Verify exported PDF contains zero Type 3 fonts."""
    try:
        out = subprocess.check_output(
            ["pdffonts", str(pdf_path)], text=True, stderr=subprocess.STDOUT
        )
        if "Type 3" in out:
            raise ValueError(f"Type 3 font detected in {pdf_path}:\n{out}")
    except FileNotFoundError:
        if b"/Subtype /Type3" in pdf_path.read_bytes():
            raise ValueError(f"Type 3 font stream detected in {pdf_path}")


def save_nature_figure(
    fig: mpl.figure.Figure,
    out_stem: str | Path,
    expected_width_mm: float = 183.0,
    check_gray: bool = True,
    script_file: Optional[str | Path] = None,
) -> Tuple[Path, Path]:
    """Audit geometry, minimum font size, Type 42 fonts, and export PDF + 300 dpi PNG."""
    w_mm, h_mm = fig.get_size_inches() / MM_TO_INCH
    if abs(w_mm - expected_width_mm) > 0.6:
        raise ValueError(f"Width mismatch: {w_mm:.2f} mm != {expected_width_mm:.2f} mm")
    if h_mm > 225.0:
        raise ValueError(f"Height {h_mm:.2f} mm exceeds 225 mm NC single-page limit")

    min_pt = MIN_FONT_PT if expected_width_mm >= 100.0 else 6.0
    enforce_min_font_scale(fig, min_pt=min_pt)
    audit_font_sizes(fig, min_pt=min_pt)

    stem = resolve_output_stem(out_stem, script_file=script_file)
    stem.parent.mkdir(parents=True, exist_ok=True)
    pdf_path = stem.with_suffix(".pdf")
    png_path = stem.with_suffix(".png")

    # Do NOT pass bbox_inches='tight' so exact 183/89 mm width is preserved.
    fig.savefig(pdf_path, format="pdf")
    fig.savefig(png_path, format="png", dpi=300)
    audit_pdf_type42(pdf_path)

    if check_gray:
        generate_grayscale_check(png_path)
    print(f"[OK] Saved {pdf_path.name} & {png_path.name} ({w_mm:.1f} x {h_mm:.1f} mm)")
    return pdf_path, png_path
