#!/usr/bin/env python3
"""Lightweight Round-2.3 + v3.1 preflight verifier for Nature Communications + ACS JCIM figures.

Checks:
  (a)  All 11 required output stems exist in figures/final/ (.pdf and .png, non-empty):
         00_TOC_acs, 01_figure1_combined, 02_benchmark, 03_correlation, 04_ceiling,
         05_diversity, 06_mechanism, 07_risk_return, 08_biological, 09_four_paradigm,
         10_framework
  (a2) Warns if any stale legacy `fig8_nc.*` file exists in figures/final/.
  (b)  Every PDF uses embedded Type 42 / TrueType fonts with zero Type 3 fonts.
  (c)  Fig. 2 log/output confirms 24 proteins (via explicit 24-protein text, Tier 1=7 +
       Tier 2=17 proteins, or all 24 canonical gene symbols in 02_benchmark.pdf) and
       accepts 173,023 paired / 173,005 scored variants.
  (d)  No matplotlib 'No artists with labels' (empty-legend) warnings appear in generation logs.
  (e)  Fig. 1A model-name regression guard: fails loudly if 'GEMME' appears in
       01_figure1_combined.pdf.
  (f)  Fig. 6C CYP2C9 dual-mode guard: scans 06_mechanism.pdf text and fails (or warns
       with --allow-cutaway-6c) if 'CYP2C9' does not appear (preventing silent cutaway
       fallback against the frozen Fig. 6C caption).
  (g)  Stale output freshness guard: compares mtime of each output .pdf in figures/final/
       against its corresponding plot_fig*_nc.py / plot_toc_acs.py script in code/plotting/
       (if present) and fails (or warns with --ignore-mtime) if any PDF is older than its script.
  (h)  Gate 8 (`check_v3_palette`): v3 editorial palette compliance — scans all 11 plotting
       scripts for banned legacy Okabe-Ito hexes (#0072B2, #D55E00, #E69F00, #009E73) or
       chromatic `OKABE_ITO` lookups (ignoring comments/docstrings), and scans all 11 output
       PDFs via pypdf content streams (or pdfplumber fallback) for legacy RGB tuples.
  (i)  Gate 9 (`check_native_font_floor`): AST scan of all 10 main scripts (`plot_fig1..10_nc.py`)
       verifying no explicit `fontsize`/`labelsize` literal < 6.9 pt (and < 6.0 pt for
       `plot_toc_acs.py`), preventing silent `enforce_min_font_scale` layout distortion.

Usage:
    python3 verify_round2.py [--repo-root PATH] [--fig-dir PATH] [--plot-dir PATH]
                             [--fig2-log PATH] [--log-dir PATH]
                             [--allow-cutaway-6c] [--ignore-mtime]
"""

from __future__ import annotations

import argparse
import ast
import os
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

EXPECTED_STEMS: Tuple[str, ...] = (
    "00_TOC_acs",
    "01_figure1_combined",
    "02_benchmark",
    "03_correlation",
    "04_ceiling",
    "05_diversity",
    "06_mechanism",
    "07_risk_return",
    "08_biological",
    "09_four_paradigm",
    "10_framework",
)

STEM_TO_SCRIPT: Dict[str, str] = {
    "00_TOC_acs": "plot_toc_acs.py",
    "01_figure1_combined": "plot_fig1_nc.py",
    "02_benchmark": "plot_fig2_nc.py",
    "03_correlation": "plot_fig3_nc.py",
    "04_ceiling": "plot_fig4_nc.py",
    "05_diversity": "plot_fig5_nc.py",
    "06_mechanism": "plot_fig6_nc.py",
    "07_risk_return": "plot_fig7_nc.py",
    "08_biological": "plot_fig8_nc.py",
    "09_four_paradigm": "plot_fig9_nc_v4.py",
    "10_framework": "plot_fig10_nc.py",
}

CANONICAL_24_GENES: Tuple[str, ...] = (
    "CYP2C9",
    "G6PD",
    "NUDT15",
    "PTEN",
    "PRKN",
    "VKORC1",
    "GCK",
    "ERBB2",
    "MRAS",
    "KRAS",
    "EGFR",
    "RAF1",
    "PTPN11",
    "MAP2K2",
    "MAP2K1",
    "ARAF",
    "GRB2",
    "SOS1",
    "MET",
    "BRAF",
    "RET",
    "SOS2",
    "KSR2",
    "KSR1",
)

# Gate 8 (v3.1 palette compliance) constants
BANNED_LEGACY_HEXES: Tuple[str, ...] = (
    "#0072B2",
    "#D55E00",
    "#E69F00",
    "#009E73",
)
_RE_BANNED_HEX = re.compile(
    r"(?:" + "|".join(re.escape(h) for h in BANNED_LEGACY_HEXES) + r")\b",
    re.IGNORECASE,
)
ALLOWED_OKABE_ITO_NEUTRALS: Set[str] = {
    "black",
    "dark_grey",
    "mid_grey",
    "light_grey",
    "pale_grey",
}
BANNED_LEGACY_RGB: Tuple[Tuple[str, Tuple[float, float, float]], ...] = (
    ("#0072B2 (0.000 0.447 0.698)", (0.000, 0.447, 0.698)),
    ("#D55E00 (0.835 0.369 0.000)", (0.835, 0.369, 0.000)),
    ("#E69F00 (0.902 0.624 0.000)", (0.902, 0.624, 0.000)),
    ("#009E73 (0.000 0.620 0.451)", (0.000, 0.620, 0.451)),
)
_RGB_TOL: float = 0.003
_RE_PDF_RGB = re.compile(
    r"(?<![\d.])([01](?:\.\d+)?)\s+([01](?:\.\d+)?)\s+([01](?:\.\d+)?)\s+(?:rg|RG|sc|SC|scn|SCN)\b"
)

# Gate 9 (native font floor) constants
MAIN_SCRIPT_FONT_FLOOR_PT: float = 6.9
TOC_SCRIPT_FONT_FLOOR_PT: float = 6.0


def resolve_repo_root(explicit: Optional[Path]) -> Path:
    if explicit is not None:
        return explicit.resolve()
    env_root = os.environ.get("PARETOENZ_ROOT")
    if env_root:
        return Path(env_root).resolve()
    here = Path(__file__).resolve()
    for p in [Path.cwd().resolve(), here] + list(here.parents):
        if (p / "figures" / "final").is_dir() or ((p / "results").is_dir() and (p / "code").is_dir()):
            return p
    return Path.cwd().resolve()


def check_stems(fig_dir: Path) -> Tuple[bool, List[str]]:
    """(a) Verify all 11 output stems exist (.pdf + .png, non-empty)."""
    errors: List[str] = []
    for stem in EXPECTED_STEMS:
        for ext in (".pdf", ".png"):
            p = fig_dir / f"{stem}{ext}"
            if not p.is_file():
                errors.append(f"Missing: {p}")
            elif p.stat().st_size == 0:
                errors.append(f"Empty file: {p}")
    return len(errors) == 0, errors


def check_stale_fig8(fig_dir: Path) -> List[Path]:
    """(a2) Detect any stale legacy `fig8_nc.*` files in fig_dir (superseded by 08_biological.*)."""
    if not fig_dir.is_dir():
        return []
    return sorted(p for p in fig_dir.glob("fig8_nc*") if p.is_file())


def _audit_single_pdf_fonts(pdf_path: Path) -> Optional[str]:
    """Return error string if PDF contains Type 3 or lacks embedded TrueType/Type 42 fonts."""
    try:
        out = subprocess.check_output(
            ["pdffonts", str(pdf_path)], text=True, stderr=subprocess.STDOUT
        )
        lines = [ln for ln in out.splitlines() if ln.strip()]
        # Skip 2 header lines if present
        data_lines = lines[2:] if len(lines) >= 2 and lines[1].startswith("---") else lines
        if any("Type 3" in ln for ln in data_lines):
            return f"Type 3 font detected in {pdf_path.name}"
        if not data_lines:
            return f"No fonts listed by pdffonts in {pdf_path.name}"
        has_embedded_tt = any(
            ("TrueType" in ln or "Type 42" in ln) and (" yes " in f" {ln} ")
            for ln in data_lines
        )
        if not has_embedded_tt:
            return f"No embedded TrueType/Type 42 font confirmed in {pdf_path.name}"
        return None
    except FileNotFoundError:
        raw = pdf_path.read_bytes()
        if b"/Subtype /Type3" in raw or b"/Subtype/Type3" in raw:
            return f"Type 3 font stream detected in {pdf_path.name}"
        if b"/Subtype /TrueType" not in raw and b"/FontFile2" not in raw:
            return f"No TrueType/Type 42 font object detected in {pdf_path.name}"
        return None
    except subprocess.CalledProcessError as exc:
        return f"pdffonts failed on {pdf_path.name}: {exc.output.strip()}"


def check_pdf_fonts(fig_dir: Path) -> Tuple[bool, List[str]]:
    """(b) Verify every PDF in EXPECTED_STEMS has embedded Type 42 fonts and zero Type 3."""
    errors: List[str] = []
    for stem in EXPECTED_STEMS:
        pdf_path = fig_dir / f"{stem}.pdf"
        if not pdf_path.is_file():
            errors.append(f"Cannot audit fonts (missing PDF): {pdf_path.name}")
            continue
        err = _audit_single_pdf_fonts(pdf_path)
        if err:
            errors.append(err)
    return len(errors) == 0, errors


def _extract_pdf_text(pdf_path: Path) -> str:
    """Extract readable text from a PDF via pdftotext, pypdf, or Latin-1 fallback."""
    try:
        return subprocess.check_output(
            ["pdftotext", str(pdf_path), "-"], text=True, stderr=subprocess.DEVNULL
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        pass
    try:
        from pypdf import PdfReader  # type: ignore

        reader = PdfReader(str(pdf_path))
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    except Exception:
        return pdf_path.read_bytes().decode("latin-1", errors="ignore")


def _discover_log_files(repo: Path, fig_dir: Path, log_dir: Optional[Path]) -> List[Path]:
    candidates: List[Path] = []
    search_dirs = [d for d in (log_dir, fig_dir, repo / "logs", repo) if d and d.is_dir()]
    seen = set()
    for d in search_dirs:
        for p in sorted(d.glob("*.log")):
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                candidates.append(rp)
    return candidates


def check_fig2_counts(
    fig_dir: Path, fig2_log: Optional[Path], log_files: List[Path]
) -> Tuple[bool, List[str], str]:
    """(c) Confirm Fig. 2 log/output reports 24 proteins and 173,023 paired / 173,005 scored."""
    texts: List[Tuple[str, str]] = []
    if fig2_log is not None:
        if not fig2_log.is_file():
            return False, [f"Specified --fig2-log does not exist: {fig2_log}"], ""
        texts.append((str(fig2_log), fig2_log.read_text(encoding="utf-8", errors="ignore")))
    else:
        for lf in log_files:
            if "fig2" in lf.name.lower() or "02_" in lf.name.lower() or "round2" in lf.name.lower():
                texts.append((lf.name, lf.read_text(encoding="utf-8", errors="ignore")))

    fig2_pdf = fig_dir / "02_benchmark.pdf"
    fig2_pdf_text: Optional[str] = None
    if fig2_pdf.is_file():
        fig2_pdf_text = _extract_pdf_text(fig2_pdf)
        texts.append((fig2_pdf.name, fig2_pdf_text))

    if not texts:
        return (
            False,
            [
                "Neither 02_benchmark.pdf nor a Fig. 2 log file was found to verify "
                "24 proteins and 173,023 paired / 173,005 scored variants."
            ],
            "",
        )

    re_proteins = re.compile(r"\b24(?:/24)?\s+proteins?\b|\bn\s*=\s*24\b", re.IGNORECASE)
    re_tier1 = re.compile(r"Tier\s*1[\s\S]{0,40}\b7\b", re.IGNORECASE)
    re_tier2 = re.compile(r"Tier\s*2[\s\S]{0,50}\b17\s+proteins?\b", re.IGNORECASE)
    re_paired = re.compile(r"\b173[,\s]?023\b")
    re_scored = re.compile(r"\b173[,\s]?005\b")

    found_proteins_src: Optional[str] = None
    found_proteins_mode: Optional[str] = None
    found_paired_src: Optional[str] = None
    found_scored_src: Optional[str] = None

    for src, body in texts:
        if found_proteins_src is None:
            if re_proteins.search(body):
                found_proteins_src = src
                found_proteins_mode = "explicit 24-protein count"
            elif re_tier1.search(body) and re_tier2.search(body):
                found_proteins_src = src
                found_proteins_mode = "Tier 1 (7) + Tier 2 (17 proteins)"
        if found_paired_src is None and re_paired.search(body):
            found_paired_src = src
        if found_scored_src is None and re_scored.search(body):
            found_scored_src = src

    # Fallback (3): all 24 canonical gene symbols present in 02_benchmark.pdf
    if found_proteins_src is None and fig2_pdf_text is not None:
        missing_genes = [
            g for g in CANONICAL_24_GENES if not re.search(rf"\b{re.escape(g)}\b", fig2_pdf_text)
        ]
        if not missing_genes:
            found_proteins_src = fig2_pdf.name
            found_proteins_mode = "all 24 canonical gene symbols"

    errors: List[str] = []
    if found_proteins_src is None:
        errors.append(
            "Did not confirm 24 proteins in Fig. 2 log/PDF output "
            "(checked explicit '24 proteins'/'n=24', Tier 1=7 + Tier 2=17, and all 24 canonical gene symbols)."
        )
    if found_paired_src is None and found_scored_src is None:
        errors.append(
            "Did not find '173,023' (paired) or '173,005' (scored) variant counts in Fig. 2 log/PDF output."
        )

    matched_parts: List[str] = []
    if found_proteins_mode is not None:
        matched_parts.append(f"24 proteins via {found_proteins_mode}")
    if found_paired_src is not None:
        matched_parts.append("173,023 paired")
    if found_scored_src is not None:
        matched_parts.append("173,005 scored")
    summary = ", ".join(matched_parts)
    return len(errors) == 0, errors, summary


def check_matplotlib_warnings(log_files: List[Path], fig2_log: Optional[Path]) -> Tuple[bool, List[str], int]:
    """(d) Verify zero 'No artists with labels' (empty-legend) warnings in scanned log files."""
    files_to_scan = list(log_files)
    if fig2_log and fig2_log.is_file() and fig2_log.resolve() not in {p.resolve() for p in files_to_scan}:
        files_to_scan.append(fig2_log.resolve())

    errors: List[str] = []
    needle = re.compile(r"No artists with labels", re.IGNORECASE)
    for lf in files_to_scan:
        content = lf.read_text(encoding="utf-8", errors="ignore")
        for lineno, line in enumerate(content.splitlines(), start=1):
            if needle.search(line):
                errors.append(f"{lf.name}:{lineno}: {line.strip()}")
    return len(errors) == 0, errors, len(files_to_scan)


def check_fig1_no_gemme(fig_dir: Path) -> Tuple[bool, List[str]]:
    """(e) Regression guard: fail loudly if legacy model name 'GEMME' appears in 01_figure1_combined.pdf."""
    fig1_pdf = fig_dir / "01_figure1_combined.pdf"
    if not fig1_pdf.is_file():
        return False, [f"Cannot run Fig. 1A GEMME regression check (missing PDF): {fig1_pdf.name}"]

    text = _extract_pdf_text(fig1_pdf)
    needle = re.compile(r"\bGEMME\b", re.IGNORECASE)
    hits: List[str] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        if needle.search(line):
            hits.append(f"{fig1_pdf.name} (text line {lineno}): {line.strip()}")

    if hits:
        return False, [
            "REGRESSION: Forbidden legacy model name 'GEMME' detected in 01_figure1_combined.pdf!"
        ] + hits
    return True, []


def check_fig6c_cyp2c9(fig_dir: Path) -> Tuple[bool, List[str]]:
    """(f) Dual-mode guard: fail if 'CYP2C9' is missing from 06_mechanism.pdf (silent cutaway fallback)."""
    fig6_pdf = fig_dir / "06_mechanism.pdf"
    if not fig6_pdf.is_file():
        return False, [f"Cannot run Fig. 6C CYP2C9 guard (missing PDF): {fig6_pdf.name}"]

    text = _extract_pdf_text(fig6_pdf)
    if re.search(r"\bCYP2C9\b", text, re.IGNORECASE):
        return True, []

    return False, [
        "'CYP2C9' not found in 06_mechanism.pdf text — likely silent cutaway fallback "
        "against the frozen Fig. 6C caption (pass --allow-cutaway-6c to downgrade to WARN)."
    ]


def _fmt_mtime(ts: float) -> str:
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")


def check_output_freshness(
    fig_dir: Path, plot_dir: Path, explicit_plot_dir: bool
) -> Tuple[str, List[str], int]:
    """(g) Compare mtime of each output PDF against its plotting script.

    Returns (status, messages, checked_count) where status is 'PASS', 'STALE', 'SKIP', or 'MISSING'.
    """
    if not plot_dir.is_dir():
        if explicit_plot_dir:
            return "MISSING", [f"Specified --plot-dir does not exist: {plot_dir}"], 0
        return "SKIP", [], 0

    stale: List[str] = []
    checked = 0
    for stem in EXPECTED_STEMS:
        script_name = STEM_TO_SCRIPT[stem]
        pdf_path = fig_dir / f"{stem}.pdf"
        script_path = plot_dir / script_name
        if not pdf_path.is_file() or not script_path.is_file():
            continue
        checked += 1
        pdf_mtime = pdf_path.stat().st_mtime
        script_mtime = script_path.stat().st_mtime
        if pdf_mtime < script_mtime:
            delta = script_mtime - pdf_mtime
            stale.append(
                f"{pdf_path.name} ({_fmt_mtime(pdf_mtime)}) is older than "
                f"{script_path.name} ({_fmt_mtime(script_mtime)}) by {delta:.1f}s"
            )

    if stale:
        return "STALE", stale, checked
    return "PASS", [], checked


def _collect_docstring_node_ids(tree: ast.AST) -> Set[int]:
    """Return object ids of AST Constant nodes that serve as module/class/function docstrings."""
    doc_ids: Set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.body and isinstance(node.body[0], ast.Expr):
                val = node.body[0].value
                if isinstance(val, ast.Constant) and isinstance(val.value, str):
                    doc_ids.add(id(val))
    return doc_ids


def _scan_script_palette(script_path: Path) -> List[str]:
    """Scan a single plotting script AST for banned legacy Okabe-Ito hexes or chromatic lookups."""
    try:
        source = script_path.read_text(encoding="utf-8", errors="ignore")
        tree = ast.parse(source, filename=str(script_path))
    except SyntaxError as exc:
        return [f"{script_path.name}:{exc.lineno}: SyntaxError during palette AST scan ({exc.msg})"]

    doc_ids = _collect_docstring_node_ids(tree)
    hits: List[Tuple[int, str]] = []

    for node in ast.walk(tree):
        # 1. String literals (comments are excluded by AST; docstrings excluded via doc_ids)
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if id(node) in doc_ids:
                continue
            for m in _RE_BANNED_HEX.finditer(node.value):
                hits.append(
                    (
                        node.lineno,
                        f"{script_path.name}:{node.lineno}: banned legacy Okabe-Ito hex {m.group(0).upper()}",
                    )
                )
        # 2. OKABE_ITO[...] subscript lookups (chromatic keys banned; neutral greys allowed)
        elif isinstance(node, ast.Subscript):
            if isinstance(node.value, ast.Name) and node.value.id == "OKABE_ITO":
                sl = node.slice
                if isinstance(sl, ast.Constant) and isinstance(sl.value, str):
                    if sl.value not in ALLOWED_OKABE_ITO_NEUTRALS:
                        hits.append(
                            (
                                node.lineno,
                                f'{script_path.name}:{node.lineno}: banned legacy OKABE_ITO["{sl.value}"] lookup',
                            )
                        )
                else:
                    hits.append(
                        (
                            node.lineno,
                            f"{script_path.name}:{node.lineno}: dynamic OKABE_ITO[...] lookup",
                        )
                    )
        # 3. OKABE_ITO.get(...) lookups
        elif isinstance(node, ast.Call):
            if (
                isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "OKABE_ITO"
                and node.func.attr == "get"
            ):
                first_arg = node.args[0] if node.args else None
                if (
                    isinstance(first_arg, ast.Constant)
                    and isinstance(first_arg.value, str)
                    and first_arg.value in ALLOWED_OKABE_ITO_NEUTRALS
                ):
                    continue
                key_repr = (
                    f'"{first_arg.value}"'
                    if isinstance(first_arg, ast.Constant) and isinstance(first_arg.value, str)
                    else "..."
                )
                hits.append(
                    (
                        node.lineno,
                        f"{script_path.name}:{node.lineno}: banned legacy OKABE_ITO.get({key_repr}) lookup",
                    )
                )

    hits.sort(key=lambda item: (item[0], item[1]))
    return [msg for _, msg in hits]


def _match_banned_rgb(r: float, g: float, b: float) -> Optional[str]:
    for label, (br, bg, bb) in BANNED_LEGACY_RGB:
        if abs(r - br) <= _RGB_TOL and abs(g - bg) <= _RGB_TOL and abs(b - bb) <= _RGB_TOL:
            return label
    return None


def _scan_pdf_palette_pypdf(pdf_path: Path) -> List[str]:
    """Scan a PDF's content streams via pypdf for banned legacy Okabe-Ito RGB tuples."""
    from pypdf import PdfReader  # type: ignore

    reader = PdfReader(str(pdf_path))
    matched: Set[str] = set()
    for page in reader.pages:
        contents = page.get_contents()
        if contents is None:
            continue
        raw = contents.get_data()
        text = raw.decode("latin-1", errors="ignore")
        for m in _RE_PDF_RGB.finditer(text):
            r, g, b = float(m.group(1)), float(m.group(2)), float(m.group(3))
            label = _match_banned_rgb(r, g, b)
            if label:
                matched.add(label)
    return sorted(matched)


def _scan_pdf_palette_pdfplumber(pdf_path: Path) -> List[str]:
    """Fallback PDF RGB scanner via pdfplumber if pypdf is unavailable."""
    import pdfplumber  # type: ignore

    matched: Set[str] = set()
    with pdfplumber.open(str(pdf_path)) as pdf:
        for page in pdf.pages:
            for obj_group in (page.rects, page.lines, page.curves, page.chars):
                for obj in obj_group:
                    for key in ("non_stroking_color", "stroking_color"):
                        col = obj.get(key)
                        if isinstance(col, (tuple, list)) and len(col) == 3:
                            try:
                                label = _match_banned_rgb(float(col[0]), float(col[1]), float(col[2]))
                                if label:
                                    matched.add(label)
                            except (TypeError, ValueError):
                                continue
    return sorted(matched)


def check_v3_palette(
    fig_dir: Path, plot_dir: Path, explicit_plot_dir: bool = False
) -> Tuple[bool, List[str], str]:
    """(h) Gate 8: Verify zero legacy Okabe-Ito colors in plotting scripts and output PDFs.

    Returns (ok, errors, detail_summary).
    """
    errors: List[str] = []
    scripts_checked = 0

    # Part 1: AST scan of all 11 plotting scripts
    if plot_dir.is_dir():
        for stem in EXPECTED_STEMS:
            script_path = plot_dir / STEM_TO_SCRIPT[stem]
            if not script_path.is_file():
                continue
            scripts_checked += 1
            errors.extend(_scan_script_palette(script_path))
    elif explicit_plot_dir:
        errors.append(f"Specified --plot-dir does not exist: {plot_dir}")

    # Part 2: PDF content-stream RGB scan across all 11 output PDFs
    pdf_backend = "none"
    pdf_scanner = None
    try:
        import pypdf  # type: ignore  # noqa: F401

        pdf_backend = "pypdf"
        pdf_scanner = _scan_pdf_palette_pypdf
    except ImportError:
        try:
            import pdfplumber  # type: ignore  # noqa: F401

            pdf_backend = "pdfplumber"
            pdf_scanner = _scan_pdf_palette_pdfplumber
        except ImportError:
            pdf_backend = "skipped"

    pdfs_checked = 0
    if pdf_scanner is not None and fig_dir.is_dir():
        for stem in EXPECTED_STEMS:
            pdf_path = fig_dir / f"{stem}.pdf"
            if not pdf_path.is_file():
                continue
            pdfs_checked += 1
            try:
                bad_rgbs = pdf_scanner(pdf_path)
            except Exception as exc:
                errors.append(f"{pdf_path.name}: failed to inspect PDF RGB stream ({exc})")
                continue
            if bad_rgbs:
                errors.append(
                    f"{pdf_path.name}: legacy Okabe-Ito RGB tuple(s) detected: {', '.join(bad_rgbs)}"
                )

    script_note = (
        f"{scripts_checked}/{len(EXPECTED_STEMS)} scripts"
        if plot_dir.is_dir()
        else "scripts skipped"
    )
    pdf_note = (
        f"{pdfs_checked}/{len(EXPECTED_STEMS)} PDFs via {pdf_backend}"
        if pdf_scanner is not None
        else "PDF RGB scan skipped (pypdf/pdfplumber not installed)"
    )
    return len(errors) == 0, errors, f"{script_note}; {pdf_note}"


def _is_numeric_literal(node: ast.AST) -> Optional[float]:
    """Return float value if node is an int/float Constant (excluding bool), else None."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    return None


def _is_font_size_key(name: str) -> bool:
    low = name.lower()
    return "fontsize" in low or "labelsize" in low or low == "font.size"


def check_native_font_floor(
    plot_dir: Path, explicit_plot_dir: bool = False
) -> Tuple[str, List[str], int]:
    """(i) Gate 9: Verify no explicit fontsize/labelsize literal below native print floor.

    Floor is 6.9 pt for plot_fig1..10_nc.py and 6.0 pt for plot_toc_acs.py.
    Returns (status, errors, scripts_checked) where status is 'PASS', 'FAIL', 'SKIP', or 'MISSING'.
    """
    if not plot_dir.is_dir():
        if explicit_plot_dir:
            return "MISSING", [f"Specified --plot-dir does not exist: {plot_dir}"], 0
        return "SKIP", [], 0

    errors: List[str] = []
    checked = 0

    for stem in EXPECTED_STEMS:
        script_name = STEM_TO_SCRIPT[stem]
        script_path = plot_dir / script_name
        if not script_path.is_file():
            continue
        checked += 1
        floor = TOC_SCRIPT_FONT_FLOOR_PT if script_name == "plot_toc_acs.py" else MAIN_SCRIPT_FONT_FLOOR_PT

        try:
            source = script_path.read_text(encoding="utf-8", errors="ignore")
            tree = ast.parse(source, filename=str(script_path))
        except SyntaxError as exc:
            errors.append(
                f"{script_name}:{exc.lineno}: SyntaxError during font-floor AST scan ({exc.msg})"
            )
            continue

        script_hits: List[Tuple[int, str]] = []
        for node in ast.walk(tree):
            # 1. Keyword arguments: fontsize=..., labelsize=..., title_fontsize=...
            if isinstance(node, ast.keyword) and node.arg and _is_font_size_key(node.arg):
                val = _is_numeric_literal(node.value)
                if val is not None and val < floor - 1e-9:
                    script_hits.append(
                        (
                            node.value.lineno,
                            f"{script_name}:{node.value.lineno}: {node.arg}={val:g} < {floor:.1f} pt",
                        )
                    )
            # 2. Dict entries: {"fontsize": ..., "labelsize": ..., "xtick.labelsize": ...}
            elif isinstance(node, ast.Dict):
                for k_node, v_node in zip(node.keys, node.values):
                    if (
                        isinstance(k_node, ast.Constant)
                        and isinstance(k_node.value, str)
                        and _is_font_size_key(k_node.value)
                    ):
                        val = _is_numeric_literal(v_node)
                        if val is not None and val < floor - 1e-9:
                            script_hits.append(
                                (
                                    v_node.lineno,
                                    f'{script_name}:{v_node.lineno}: "{k_node.value}": {val:g} < {floor:.1f} pt',
                                )
                            )
            # 3. Direct variable assignments: fontsize = 6.2 / labelsize = 6.0
            elif isinstance(node, ast.Assign):
                val = _is_numeric_literal(node.value)
                if val is not None and val < floor - 1e-9:
                    for tgt in node.targets:
                        if isinstance(tgt, ast.Name) and tgt.id.lower() in ("fontsize", "labelsize"):
                            script_hits.append(
                                (
                                    node.lineno,
                                    f"{script_name}:{node.lineno}: {tgt.id}={val:g} < {floor:.1f} pt",
                                )
                            )
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                val = _is_numeric_literal(node.value)
                if (
                    val is not None
                    and val < floor - 1e-9
                    and isinstance(node.target, ast.Name)
                    and node.target.id.lower() in ("fontsize", "labelsize")
                ):
                    script_hits.append(
                        (
                            node.lineno,
                            f"{script_name}:{node.lineno}: {node.target.id}={val:g} < {floor:.1f} pt",
                        )
                    )

        script_hits.sort(key=lambda item: (item[0], item[1]))
        errors.extend(msg for _, msg in script_hits)

    if errors:
        return "FAIL", errors, checked
    return "PASS", [], checked


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Round-2.3 + v3.1 figure preflight verifier.")
    parser.add_argument("--repo-root", type=Path, default=None, help="Repository root directory.")
    parser.add_argument(
        "--fig-dir",
        type=Path,
        default=None,
        help="Directory containing final figures (default: <repo_root>/figures/final).",
    )
    parser.add_argument(
        "--plot-dir",
        type=Path,
        default=None,
        help="Directory containing plot_fig*_nc.py / plot_toc_acs.py (default: <repo_root>/code/plotting).",
    )
    parser.add_argument(
        "--fig2-log",
        type=Path,
        default=None,
        help="Optional explicit log file from plot_fig2_nc.py.",
    )
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=None,
        help="Optional directory of generation *.log files to scan for matplotlib warnings.",
    )
    parser.add_argument(
        "--allow-cutaway-6c",
        action="store_true",
        help="Downgrade Check (f) missing 'CYP2C9' in 06_mechanism.pdf from [FAIL] to [WARN].",
    )
    parser.add_argument(
        "--ignore-mtime",
        action="store_true",
        help="Downgrade Check (g) stale output PDF mtime mismatches from [FAIL] to [WARN].",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    repo = resolve_repo_root(args.repo_root)
    fig_dir = (args.fig_dir or (repo / "figures" / "final")).resolve()
    plot_dir = (args.plot_dir or (repo / "code" / "plotting")).resolve()
    log_files = _discover_log_files(repo, fig_dir, args.log_dir)

    all_ok = True
    print(f"Round-2.3 / v3.1 Preflight Check | fig_dir={fig_dir}")

    # (a) 11 output stems + stale fig8_nc.* warning
    ok_a, errs_a = check_stems(fig_dir)
    all_ok &= ok_a
    print(f"[{'PASS' if ok_a else 'FAIL'}] (a) All {len(EXPECTED_STEMS)} output stems (.pdf + .png) exist")
    for e in errs_a:
        print(f"       - {e}")

    stale_fig8 = check_stale_fig8(fig_dir)
    if stale_fig8:
        names = ", ".join(p.name for p in stale_fig8)
        print(f"[WARN] (a2) Stale legacy fig8_nc.* file(s) present (superseded by 08_biological.*): {names}")
    else:
        print("[PASS] (a2) No stale legacy fig8_nc.* files in figure directory")

    # (b) Type 42 fonts, zero Type 3
    ok_b, errs_b = check_pdf_fonts(fig_dir)
    all_ok &= ok_b
    print(f"[{'PASS' if ok_b else 'FAIL'}] (b) All PDFs use embedded Type 42 / TrueType fonts (zero Type 3)")
    for e in errs_b:
        print(f"       - {e}")

    # (c) Fig. 2 confirms 24 proteins & 173,023 paired / 173,005 scored variants
    ok_c, errs_c, matched_c = check_fig2_counts(fig_dir, args.fig2_log, log_files)
    all_ok &= ok_c
    detail_c = f" (confirmed: {matched_c})" if ok_c and matched_c else ""
    print(
        f"[{'PASS' if ok_c else 'FAIL'}] (c) Fig. 2 confirms 24 proteins and "
        f"173,023 paired / 173,005 scored variants{detail_c}"
    )
    for e in errs_c:
        print(f"       - {e}")

    # (d) No matplotlib 'No artists with labels' warnings
    ok_d, errs_d, n_logs = check_matplotlib_warnings(log_files, args.fig2_log)
    all_ok &= ok_d
    note = f" ({n_logs} log file(s) scanned)" if n_logs > 0 else " (0 *.log files found; pass --log-dir to scan logs)"
    print(f"[{'PASS' if ok_d else 'FAIL'}] (d) Zero matplotlib 'No artists with labels' warnings{note}")
    for e in errs_d:
        print(f"       - {e}")

    # (e) Fig. 1A model-name regression check (no 'GEMME' in 01_figure1_combined.pdf)
    ok_e, errs_e = check_fig1_no_gemme(fig_dir)
    all_ok &= ok_e
    print(f"[{'PASS' if ok_e else 'FAIL'}] (e) Fig. 1A model-name regression guard (no 'GEMME' in 01_figure1_combined.pdf)")
    for e in errs_e:
        print(f"       - {e}")

    # (f) Fig. 6C CYP2C9 dual-mode guard
    ok_f, errs_f = check_fig6c_cyp2c9(fig_dir)
    if ok_f:
        print("[PASS] (f) Fig. 6C CYP2C9 dual-mode guard ('CYP2C9' present in 06_mechanism.pdf)")
    elif args.allow_cutaway_6c:
        print("[WARN] (f) Fig. 6C CYP2C9 dual-mode guard (--allow-cutaway-6c active)")
        for e in errs_f:
            print(f"       - {e}")
    else:
        all_ok = False
        print("[FAIL] (f) Fig. 6C CYP2C9 dual-mode guard ('CYP2C9' present in 06_mechanism.pdf)")
        for e in errs_f:
            print(f"       - {e}")

    # (g) Stale output freshness guard (PDF mtime vs code/plotting/ script mtime)
    status_g, errs_g, n_checked_g = check_output_freshness(
        fig_dir, plot_dir, explicit_plot_dir=(args.plot_dir is not None)
    )
    if status_g == "PASS":
        print(
            f"[PASS] (g) Stale output freshness guard "
            f"({n_checked_g}/{len(EXPECTED_STEMS)} PDFs newer than or equal to plotting scripts in {plot_dir})"
        )
    elif status_g == "SKIP":
        print(
            f"[PASS] (g) Stale output freshness guard "
            f"(skipped: {plot_dir} not found; pass --plot-dir to check against scripts)"
        )
    elif status_g == "STALE" and args.ignore_mtime:
        print(
            f"[WARN] (g) Stale output freshness guard "
            f"(--ignore-mtime active; {len(errs_g)}/{n_checked_g} stale PDF(s))"
        )
        for e in errs_g:
            print(f"       - {e}")
    else:
        all_ok = False
        print(
            f"[FAIL] (g) Stale output freshness guard "
            f"({len(errs_g)}/{n_checked_g} PDF(s) older than their plotting script)"
        )
        for e in errs_g:
            print(f"       - {e}")

    # (h) Gate 8: v3 editorial palette compliance (scripts + output PDFs)
    ok_h, errs_h, detail_h = check_v3_palette(
        fig_dir, plot_dir, explicit_plot_dir=(args.plot_dir is not None)
    )
    all_ok &= ok_h
    print(f"[{'PASS' if ok_h else 'FAIL'}] (h) Gate 8 v3 palette guard ({detail_h})")
    for e in errs_h:
        print(f"       - {e}")

    # (i) Gate 9: native font floor guard (main >= 6.9 pt, TOC >= 6.0 pt)
    status_i, errs_i, n_checked_i = check_native_font_floor(
        plot_dir, explicit_plot_dir=(args.plot_dir is not None)
    )
    if status_i == "PASS":
        print(
            f"[PASS] (i) Gate 9 native font floor guard "
            f"({n_checked_i}/{len(EXPECTED_STEMS)} scripts >= {MAIN_SCRIPT_FONT_FLOOR_PT:.1f} pt / "
            f"TOC >= {TOC_SCRIPT_FONT_FLOOR_PT:.1f} pt)"
        )
    elif status_i == "SKIP":
        print(
            f"[PASS] (i) Gate 9 native font floor guard "
            f"(skipped: {plot_dir} not found; pass --plot-dir to scan scripts)"
        )
    else:
        all_ok = False
        print(
            f"[FAIL] (i) Gate 9 native font floor guard "
            f"({len(errs_i)} violation(s) across {n_checked_i} script(s))"
        )
        for e in errs_i:
            print(f"       - {e}")

    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
