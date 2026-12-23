#!/usr/bin/env python3
"""79_run_foldx_twotier.py — Track 06 (Paradigm 6B): FoldX 5 two-tier physics ddG baseline (WSL2 CPU).

Implements:
  1. 15-min Pilot Gate on KRAS (188 aa), PTEN (403 aa), EGFR (1210 aa) with wall-clock ETA printout.
  2. Atomic RepairPDB caching in `data/processed/foldx_repaired/` (SHP2 reuses PTPN11).
  3. Tier A complete scan on the 15 proteins <= 700 aa + BglB (offset +3) + SHP2 (offset 0, private dir).
  4. Tier B hybrid scan on the 9 proteins > 700 aa:
       union(top-200 per available neural model) + 500 stratified controls (5 quantile bins).
  5. Strict repo sign convention: `score = -foldx_ddg` (higher = more stabilizing), saved to
     `results/scores/foldx5_<GENE>.csv` (matching Track 08 `foldx5` prefix).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
PROC = HERE / "data" / "processed" / "paired"
TIER3_CSV = HERE / "data" / "processed" / "tier3" / "tier3_paired.csv"
STRUCT_CSV_CANDIDATES = [
    HERE / "data" / "processed" / "structure_check.csv",
    HERE / "data" / "processed" / "structure_check.csv",
]
TIER3_RAW = HERE / "data" / "raw" / "tier3"
SCORES_DIR = HERE / "results" / "scores"
PRIVATE_SHP2_DIR = HERE / "data" / "private_shp2" / "scores"
REPAIR_CACHE = HERE / "data" / "processed" / "foldx_repaired"
WORK_DIR = HERE / "results" / "foldx_work"
CHUNK_DIR = WORK_DIR / "chunks"
QC_OUT = HERE / "results" / "foldx5_qc.json"

NEURAL_MODELS = ("esm2_650m", "mpnn", "thermompnn", "saprot_650m", "esmif1")
PILOT_GENES = ("KRAS", "PTEN", "EGFR")
TIER_A_CUTOFF = 700
SEED = 20261126

AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}

TIER3_SPEC = {
    "BglB": {"pdb": TIER3_RAW / "2JIE.pdb", "chain": "A", "offset": 3, "reuse_repair": None, "private": False},
    "SHP2": {"pdb": HERE / "data" / "raw" / "structures" / "AF-Q06124-F1-model_v6.pdb",
             "chain": "A", "offset": 0, "reuse_repair": "PTPN11", "private": True},
}


WINDOWS_FOLDX = os.environ.get("FOLDX_BIN", "foldx")


def find_foldx_bin(explicit: str | None) -> Path:
    for c in (explicit, os.environ.get("FOLDX_BIN"), shutil.which("foldx"),
              WINDOWS_FOLDX, str(HERE / "third_party" / "foldx" / "foldx")):
        if c and Path(c).is_file() and os.access(c, os.X_OK):
            return Path(c).resolve()
    raise SystemExit("FoldX binary not found. Pass --foldx-bin or export FOLDX_BIN=/path/to/foldx")


def prepare_foldx_workdir(td_p: Path, foldx_bin: str) -> None:
    """FoldX (Windows exe via WSL interop) requires relative paths in cwd;
    copy/hardlink its rotabase.txt and molecules/ next to the local PDB."""
    src_dir = Path(foldx_bin).parent
    for name in ("rotabase.txt",):
        src = src_dir / name
        if src.exists() and not (td_p / name).exists():
            try:
                os.link(src, td_p / name)
            except OSError:
                shutil.copy2(src, td_p / name)
    mol_src = src_dir / "molecules"
    if mol_src.is_dir() and not (td_p / "molecules").exists():
        try:
            os.symlink(mol_src, td_p / "molecules")
        except OSError:
            shutil.copytree(mol_src, td_p / "molecules")


def parse_pdb_ca_seq(pdb_path: Path, chain: str) -> dict[int, str]:
    seq: dict[int, str] = {}
    with open(pdb_path, "r", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("ATOM") and line[12:16].strip() == "CA" and line[21] == chain:
                seq.setdefault(int(line[22:26]), AA3_TO_1.get(line[17:20].strip(), "X"))
    return seq


def load_structure_table() -> dict[str, dict]:
    p = next((c for c in STRUCT_CSV_CANDIDATES if c.exists()), None)
    if p is None:
        raise SystemExit(f"structure_check.csv not found in {STRUCT_CSV_CANDIDATES}")
    out = {}
    with open(p, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            pdb = Path(r["pdb"])
            if not pdb.is_absolute():
                pdb = HERE / pdb
            L = int(r["struct_len"])
            out[r["gene"]] = {
                "gene": r["gene"], "uniprot": r["uniprot"], "struct_len": L,
                "pdb": pdb, "chain": "A", "offset": 0,
                "tier": "A" if L <= TIER_A_CUTOFF else "B",
                "reuse_repair": None, "is_tier3": False, "private": False,
            }
    for ds, sp in TIER3_SPEC.items():
        L = len(parse_pdb_ca_seq(sp["pdb"], sp["chain"])) if sp["pdb"].exists() else 0
        out[ds] = {
            "gene": ds, "uniprot": "2JIE" if ds == "BglB" else "Q06124", "struct_len": L,
            "pdb": sp["pdb"], "chain": sp["chain"], "offset": sp["offset"],
            "tier": "A", "reuse_repair": sp["reuse_repair"], "is_tier3": True, "private": sp["private"],
        }
    return out


def read_variants(gene: str, is_tier3: bool) -> list[dict]:
    if is_tier3:
        with open(TIER3_CSV, newline="", encoding="utf-8") as fh:
            return [r for r in csv.DictReader(fh) if r["dataset"] == gene]
    for prefix in ("T1", "T2"):
        p = PROC / f"{prefix}_{gene}.csv"
        if p.exists():
            with open(p, newline="", encoding="utf-8") as fh:
                return list(csv.DictReader(fh))
    raise FileNotFoundError(f"Paired CSV not found for {gene}")


def load_model_scores(model: str, gene: str) -> dict[str, float]:
    p = SCORES_DIR / f"{model}_{gene}.csv"
    if not p.exists():
        return {}
    with open(p, newline="", encoding="utf-8") as fh:
        return {r["variant"]: float(r["score"]) for r in csv.DictReader(fh)}


def select_tier_b_variants(gene: str, valid_rows: list[dict], top_k: int = 200, n_ctrl: int = 500, n_bins: int = 5) -> list[dict]:
    valid_map = {r["variant"]: r for r in valid_rows if r["wt"] != r["mut"]}
    top_union: set[str] = set()
    for m in NEURAL_MODELS:
        sc = load_model_scores(m, gene)
        if sc:
            ranked = sorted((v for v in valid_map if v in sc), key=lambda v: (-sc[v], v))
            top_union.update(ranked[:top_k])

    remaining = sorted(v for v in valid_map if v not in top_union)
    strat = load_model_scores("thermompnn", gene) or load_model_scores("esm2_650m", gene)
    rng = random.Random(SEED + sum(ord(c) for c in gene))
    controls: list[str] = []
    if strat and remaining:
        scored_rem = sorted((v for v in remaining if v in strat), key=lambda v: (strat[v], v))
        per_bin = n_ctrl // n_bins
        for b in range(n_bins):
            bucket = scored_rem[b * len(scored_rem) // n_bins:(b + 1) * len(scored_rem) // n_bins]
            controls.extend(rng.sample(bucket, min(per_bin, len(bucket))))
        left = [v for v in remaining if v not in set(controls)]
        controls.extend(rng.sample(left, min(max(0, n_ctrl - len(controls)), len(left))))
    else:
        controls = rng.sample(remaining, min(n_ctrl, len(remaining)))

    selected = [{**valid_map[v], "selection_tier": "top200_union"} for v in sorted(top_union)]
    selected += [{**valid_map[v], "selection_tier": "stratified_ctrl"} for v in sorted(set(controls))]
    return selected


def run_repair_one(args: tuple[str, str, str, str | None]) -> dict:
    foldx_bin, gene, pdb_str, reuse_gene = args
    REPAIR_CACHE.mkdir(parents=True, exist_ok=True)
    dst_pdb = REPAIR_CACHE / f"{gene}_Repair.pdb"
    if dst_pdb.exists() and dst_pdb.stat().st_size > 1000:
        return {"gene": gene, "cached": True, "elapsed_s": 0.0}
    if reuse_gene and (REPAIR_CACHE / f"{reuse_gene}_Repair.pdb").exists():
        shutil.copy2(REPAIR_CACHE / f"{reuse_gene}_Repair.pdb", dst_pdb)
        return {"gene": gene, "cached": True, "reused_from": reuse_gene, "elapsed_s": 0.0}

    pdb_path = Path(pdb_str)
    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix=f"fxrep_{gene}_") as td:
        td_p = Path(td)
        prepare_foldx_workdir(td_p, foldx_bin)
        shutil.copy2(pdb_path, td_p / "wt.pdb")
        cmd = [foldx_bin, "--command=RepairPDB", "--pdb=wt.pdb"]
        proc = subprocess.run(cmd, cwd=td_p, capture_output=True, text=True)
        rep_cands = sorted(td_p.glob("*_Repair.pdb"))
        if proc.returncode != 0 or not rep_cands:
            raise RuntimeError(f"RepairPDB failed for {gene}: {proc.stderr[-600:]}")
        tmp = dst_pdb.with_suffix(".pdb.tmp")
        shutil.copy2(rep_cands[0], tmp)
        tmp.replace(dst_pdb)
    return {"gene": gene, "cached": False, "elapsed_s": round(time.time() - t0, 1)}


def parse_dif_fxout(path: Path) -> list[float]:
    lines = path.read_text(encoding="utf-8").splitlines()
    hdr_idx, col_idx = None, 1
    for i, ln in enumerate(lines):
        if ln.startswith("Pdb\t") or ("total energy" in ln.lower() and "\t" in ln):
            hdr_idx = i
            for j, c in enumerate(ln.split("\t")):
                if c.strip().lower() == "total energy":
                    col_idx = j
                    break
            break
    vals = []
    for ln in lines[(hdr_idx + 1 if hdr_idx is not None else 0):]:
        parts = ln.split("\t")
        if len(parts) > col_idx:
            try:
                v = float(parts[col_idx])
                if math.isfinite(v):
                    vals.append(v)
            except ValueError:
                pass
    return vals


def run_buildmodel_chunk(args: tuple[str, str, str, str, list[dict], int, str]) -> dict:
    foldx_bin, gene, rep_pdb_str, chain, chunk_rows, offset, ckpt_str = args
    ckpt = Path(ckpt_str)
    if ckpt.exists() and ckpt.stat().st_size > 0:
        return {"gene": gene, "chunk": ckpt.name, "n": len(chunk_rows), "cached": True, "elapsed_s": 0.0}

    rep_pdb = Path(rep_pdb_str)
    tag = ckpt.stem
    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix=f"fxbm_{gene}_") as td:
        td_p = Path(td)
        prepare_foldx_workdir(td_p, foldx_bin)
        shutil.copy2(rep_pdb, td_p / "rep.pdb")
        ind_file = td_p / f"individual_list_{tag}.txt"
        # FoldX requires the file name to start with individual_list/mutant_file
        # and plain mutation lines (no header), e.g. LA89A;
        ind_file.write_text("\n".join(f"{r['wt']}{chain}{int(r['pos']) + offset}{r['mut']};" for r in chunk_rows) + "\n")
        out_sub = td_p / f"out_{tag}"
        out_sub.mkdir()
        cmd = [
            foldx_bin, "--command=BuildModel", "--pdb=rep.pdb",
            f"--mutant-file={ind_file.name}", f"--output-dir=./out_{tag}",
            "--numberOfRuns=1", "--moveNeighbours=true", "--screen=false",
        ]
        proc = subprocess.run(cmd, cwd=td_p, capture_output=True, text=True)
        dif_cands = sorted(out_sub.glob("Dif_*.fxout"))
        dif_path = dif_cands[0] if dif_cands else out_sub / "Dif_rep.fxout"
        if proc.returncode != 0 or not dif_path.exists():
            raise RuntimeError(f"BuildModel failed {gene}/{tag}: {proc.stderr[-600:]}")
        ddgs = parse_dif_fxout(dif_path)
        if len(ddgs) != len(chunk_rows):
            raise RuntimeError(f"{gene}/{tag}: expected {len(chunk_rows)} ddG rows, got {len(ddgs)}")

    ckpt.parent.mkdir(parents=True, exist_ok=True)
    tmp = ckpt.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["variant", "pos", "wt", "mut", "foldx_ddg", "score", "selection_tier"])
        for r, ddg in zip(chunk_rows, ddgs):
            w.writerow([r["variant"], r["pos"], r["wt"], r["mut"], f"{ddg:.6f}", f"{-ddg:.6f}", r.get("selection_tier", "full")])
    tmp.replace(ckpt)
    return {"gene": gene, "chunk": ckpt.name, "n": len(chunk_rows), "cached": False, "elapsed_s": round(time.time() - t0, 1)}


def main() -> int:
    default_workers = max(1, (os.cpu_count() or 4) - 4)
    ap = argparse.ArgumentParser(description="Track 06: FoldX 5 two-tier physics ddG baseline.")
    ap.add_argument("--mode", choices=["pilot", "repair", "tierA", "tierA_hybrid", "tierB", "all"], default="pilot")
    ap.add_argument("--foldx-bin", default=None)
    ap.add_argument("--workers", type=int, default=default_workers)
    ap.add_argument("--chunk-size", type=int, default=50)
    ap.add_argument("--pilot-n", type=int, default=50)
    ap.add_argument("--genes", default=None)
    args = ap.parse_args()

    foldx_bin = str(find_foldx_bin(args.foldx_bin))
    meta = load_structure_table()
    if args.genes:
        wanted = {g.strip() for g in args.genes.split(",") if g.strip()}
        targets = [g for g in meta if g in wanted]
    elif args.mode == "pilot":
        targets = list(PILOT_GENES)
    elif args.mode == "tierA":
        targets = [g for g, d in meta.items() if d["tier"] == "A"]
    elif args.mode == "tierA_hybrid":
        targets = [g for g, d in meta.items() if d["tier"] == "A"]
    elif args.mode == "tierB":
        targets = [g for g, d in meta.items() if d["tier"] == "B"]
    else:
        targets = list(meta)

    print(f"[FoldX 5] mode={args.mode} workers={args.workers} targets={len(targets)}", flush=True)

    # Step 1: RepairPDB (PTPN11 before SHP2)
    rep_order = sorted(targets, key=lambda g: (meta[g]["reuse_repair"] is not None, meta[g]["struct_len"]))
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for g in rep_order:
            if meta[g]["reuse_repair"] and meta[g]["reuse_repair"] in targets:
                continue
        futs = {ex.submit(run_repair_one, (foldx_bin, g, str(meta[g]["pdb"]), meta[g]["reuse_repair"])): g
                for g in rep_order if meta[g]["reuse_repair"] is None}
        for f in as_completed(futs):
            print(f"  [Repair] {f.result()}", flush=True)
        for g in rep_order:
            if meta[g]["reuse_repair"] is not None:
                print(f"  [Repair] {run_repair_one((foldx_bin, g, str(meta[g]['pdb']), meta[g]['reuse_repair']))}", flush=True)

    if args.mode == "repair":
        return 0

    # Step 2: BuildModel chunks
    qc = {"mode": args.mode, "workers": args.workers, "genes": {}}
    for g in targets:
        info = meta[g]
        rep_pdb = REPAIR_CACHE / f"{g}_Repair.pdb"
        seq = parse_pdb_ca_seq(rep_pdb, info["chain"])
        raw = read_variants(g, info["is_tier3"])
        valid, syn = [], []
        seen = set()
        for r in raw:
            v = r["variant"]
            if v in seen:
                continue
            seen.add(v)
            sp = int(r["pos"]) + info["offset"]
            if sp not in seq or seq[sp] != r["wt"]:
                continue
            if r["wt"] == r["mut"]:
                syn.append({**r, "selection_tier": "synonymous"})
            else:
                valid.append({**r, "selection_tier": "full"})
        if args.mode == "pilot":
            valid = valid[:args.pilot_n]
        elif info["tier"] == "B":
            valid = select_tier_b_variants(g, valid)
        elif args.mode == "tierA_hybrid" and not info["is_tier3"]:
            valid = select_tier_b_variants(g, valid)

        chunks = [valid[i:i + args.chunk_size] for i in range(0, len(valid), args.chunk_size)]
        ckpt_paths = [CHUNK_DIR / g / f"chunk_{idx:04d}.csv" for idx in range(len(chunks))]
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(run_buildmodel_chunk, (foldx_bin, g, str(rep_pdb), info["chain"], ch, info["offset"], str(cp)))
                    for ch, cp in zip(chunks, ckpt_paths)]
            for f in as_completed(futs):
                _ = f.result()
        elapsed = time.time() - t0
        sec_per_mut = elapsed / max(len(valid), 1)
        if args.mode == "pilot":
            print(f"  [PILOT {g}] {len(valid)} muts in {elapsed:.1f}s ({sec_per_mut:.3f} s/mut; est 8000 muts = {8000*sec_per_mut/3600:.2f} h)", flush=True)
        else:
            out_dir = PRIVATE_SHP2_DIR if info["private"] else SCORES_DIR
            out_dir.mkdir(parents=True, exist_ok=True)
            out_csv = out_dir / f"foldx5_{g}.csv"
            tmp = out_csv.with_suffix(".csv.tmp")
            with open(tmp, "w", newline="", encoding="utf-8") as out_fh:
                w = csv.writer(out_fh)
                w.writerow(["variant", "pos", "wt", "mut", "foldx_ddg", "score", "selection_tier"])
                for cp in ckpt_paths:
                    with open(cp, newline="", encoding="utf-8") as cf:
                        for row in csv.reader(cf):
                            if row and row[0] != "variant":
                                w.writerow(row)
                for r in syn:
                    w.writerow([r["variant"], r["pos"], r["wt"], r["mut"], "0.000000", "0.000000", "synonymous"])
            tmp.replace(out_csv)
            print(f"  [FoldX 5] {g} (Tier {info['tier']}): {len(valid)+len(syn)} rows in {elapsed:.1f}s -> {out_csv}", flush=True)
        qc["genes"][g] = {"tier": info["tier"], "n_mut": len(valid), "n_syn": len(syn), "elapsed_s": round(elapsed, 1), "sec_per_mut": round(sec_per_mut, 4)}

    qc_out = (HERE / "results" / "foldx5_tierA_hybrid_qc.json") if args.mode == "tierA_hybrid" else QC_OUT
    qc_out.parent.mkdir(parents=True, exist_ok=True)
    qc_out.write_text(json.dumps(qc, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
