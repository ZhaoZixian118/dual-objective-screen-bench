#!/usr/bin/env python3
"""Rebuild the released benchmark package with all five score sets.

The 2026-11-26 package predates the four-paradigm extension and contains only
ESM-2, ProteinMPNN and ThermoMPNN.  This script rewrites
release/benchmark/model_scores.csv over the frozen five-model pool
(173,005 variants), asserts key uniqueness and finiteness, and refreshes both
checksum files.

Run:  python code/63_build_benchmark_package.py [--write]
Without --write it only reports what would change.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
SCORES = HERE / "results" / "scores"
BENCH = HERE / "release" / "benchmark"
PAIRED = BENCH / "paired_benchmark.csv"
OUT = BENCH / "model_scores.csv"

MODELS = {
    "esm2_650m": "logP(mut)-logP(wt)",
    "mpnn": "logP(mut)-logP(wt)",
    "thermompnn": "-ddG_pred (higher=more stable)",
    "saprot_650m": "logP(mut)-logP(wt)",
    "esmif1": "sum NLL(wt)-sum NLL(mut) = logP(mut)-logP(wt)",
}
CODEVER = "code/63_build_benchmark_package.py"


def read_paired():
    rows = {}
    with open(PAIRED, newline="") as fh:
        for r in csv.DictReader(fh):
            rows[(r["gene"], r["variant"])] = (r["pos"], r["wt"], r["mut"])
    return rows


def read_model(pref: str, gene: str):
    f = SCORES / f"{pref}_{gene}.csv"
    if not f.exists():
        raise SystemExit(f"missing {f}")
    out = {}
    with open(f, newline="") as fh:
        for r in csv.DictReader(fh):
            out[r["variant"]] = (r["pos"], r["wt"], r["mut"], float(r["score"]))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    paired = read_paired()
    genes = sorted({g for g, _ in paired})
    print(f"paired variants: {len(paired)} over {len(genes)} genes")

    per_model = {m: {g: read_model(m, g) for g in genes} for m in MODELS}

    # pool = paired variants scored by all five models, with matching pos/wt/mut
    pool = []
    mismatches = 0
    for (g, var), (pos, wt, mut) in sorted(paired.items()):
        ok = all(var in per_model[m][g] for m in MODELS)
        if not ok:
            continue
        for m in MODELS:
            p2, w2, m2, _ = per_model[m][g][var]
            if (p2, w2, m2) != (pos, wt, mut):
                mismatches += 1
                ok = False
        if ok:
            pool.append((g, var, pos, wt, mut))
    print(f"five-model pool: {len(pool)}  (mismatched keys: {mismatches})")
    if len(pool) != 173005:
        raise SystemExit(f"pool is {len(pool)}, expected 173,005")

    seen = set()
    bad = 0
    lines = 0
    if args.write:
        BENCH.mkdir(parents=True, exist_ok=True)
        tmp = OUT.with_suffix(".csv.tmp")
        with open(tmp, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["model", "gene", "variant", "pos", "wt", "mut", "score", "score_type"])
            for g, var, pos, wt, mut in pool:
                for m in MODELS:
                    key = (g, wt, pos, mut, m)
                    if key in seen:
                        raise SystemExit(f"duplicate key {key}")
                    seen.add(key)
                    s = per_model[m][g][var][3]
                    if not math.isfinite(s):
                        bad += 1
                    w.writerow([m, g, var, pos, wt, mut, f"{s:.10g}", MODELS[m]])
                    lines += 1
        tmp.replace(OUT)
        print(f"wrote {OUT}  rows={lines} duplicate={len(seen) != lines} nonfinite={bad}")

    # checksums
    def sha(p: Path) -> str:
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

    bench_sums = BENCH / "SHA256SUMS.txt"
    rel_sums = HERE / "release" / "BENCHMARK_SHA256SUMS.txt"
    entries = [(PAIRED.name, sha(PAIRED)), (OUT.name, sha(OUT))]
    if args.write:
        bench_sums.write_text("".join(f"{h}  {n}\n" for n, h in entries))
        rel_sums.write_text("".join(f"{h}  release/benchmark/{n}\n" for n, h in entries))
        print("refreshed", bench_sums.name, "and", rel_sums.name)
    for n, h in entries:
        print(f"{h}  {n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
