#!/usr/bin/env python3
"""Drop the 10 in-range WT-mismatch rows silently scored by GEMME (78a) to match VespaG/ESM-C (n_skipped=16).

Pure CPU (< 2 s). Supports --dry-run (default), --apply, and --selftest.
"""
from __future__ import annotations

import argparse
import csv
import json
import tempfile
from pathlib import Path
from typing import Dict, List

WT_MISMATCH_DROP: Dict[str, List[str]] = {
    "MAP2K1": ["P367N"],
    "MAP2K2": ["G258N"],
    "PTPN11": ["G258N"],
    "RAF1": ["K601D"],
    "KSR2": ["G258N"],
    "RET": ["G258N"],
    "EGFR": ["P367N"],
    "ERBB2": ["G258N", "P367N"],
    "MET": ["G258N"],
}


def clean_gene_csv(path: Path, drop_variants: List[str], apply: bool) -> int:
    if not path.exists():
        raise FileNotFoundError(f"Missing GEMME score CSV: {path}")
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        fieldnames = reader.fieldnames or []
        rows = list(reader)

    drop_set = set(drop_variants)
    kept = [r for r in rows if (r.get("variant") or "").strip() not in drop_set]
    removed = len(rows) - len(kept)

    if apply and removed > 0:
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(kept)
    return removed


def run_selftest() -> int:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "gemme_ERBB2.csv"
        p.write_text("variant,score\nA10V,-1.2\nG258N,-3.4\nP367N,-2.1\n", encoding="utf-8")
        rem_dry = clean_gene_csv(p, ["G258N", "P367N"], apply=False)
        assert rem_dry == 2 and len(p.read_text().splitlines()) == 4
        rem_app = clean_gene_csv(p, ["G258N", "P367N"], apply=True)
        assert rem_app == 2 and len(p.read_text().splitlines()) == 2
        rem_again = clean_gene_csv(p, ["G258N", "P367N"], apply=True)
        assert rem_again == 0
    print("PASS: 85_fix_gemme_wt_mismatch.py selftest passed (dry-run, apply, idempotent).")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Remove 10 in-range WT-mismatch rows from GEMME score CSVs.")
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--apply", action="store_true", help="Write cleaned CSVs and update gemme_qc.json.")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        return run_selftest()

    root = args.root.resolve()
    scores_dir = root / "results" / "scores"
    qc_path = root / "results" / "aggregate" / "gemme_qc.json"

    total_removed = 0
    per_gene_removed: Dict[str, int] = {}
    for gene, drops in WT_MISMATCH_DROP.items():
        csv_path = scores_dir / f"gemme_{gene}.csv"
        rem = clean_gene_csv(csv_path, drops, apply=args.apply)
        per_gene_removed[gene] = rem
        total_removed += rem
        mode = "APPLIED" if args.apply else "DRY-RUN"
        print(f"[{mode}] {gene}: dropped {rem}/{len(drops)} WT-mismatch rows ({drops})")

    if args.apply and qc_path.exists():
        qc = json.loads(qc_path.read_text(encoding="utf-8"))
        genes_block = qc.get("genes", {})
        for gene, rem in per_gene_removed.items():
            if gene in genes_block and rem > 0:
                genes_block[gene]["n_scored"] = int(genes_block[gene].get("n_scored", 0)) - rem
                genes_block[gene]["n_skipped"] = int(genes_block[gene].get("n_skipped", 0)) + rem
        qc["wt_mismatch_cleanup_v10_phase2"] = {
            "total_dropped": total_removed,
            "per_gene_dropped": per_gene_removed,
            "expected_total_skipped": 16,
        }
        qc_path.write_text(json.dumps(qc, indent=2), encoding="utf-8")
        print(f"[APPLIED] Updated {qc_path} (+{total_removed} skipped -> expected 16 total).")

    print(f"Summary: total_removed={total_removed} (expected 10 on uncleaned v10.0, 0 if already cleaned).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
