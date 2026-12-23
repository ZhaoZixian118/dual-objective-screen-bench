#!/usr/bin/env python3
"""78b_run_vespag.py — Track 05B / Wave 2 W6: VespaG (distilled GEMME) on the 24 benchmark proteins.

Wave 2 ruling 5 adaptations (2026-12-21):
  * Embeddings are precomputed by `code/78c_extract_vespag_embeddings.py` (ESM-2 3B fp16/bf16, with
    <=1,022-aa centred windows for the six >1,022-aa chains) into `results/vespag_work/embeddings/esm2_3b_<GENE>.h5`.
    Upstream `Embedder` would load the 11.4 GB fp32 checkpoint onto the 8 GB GPU (OOM).
  * Upstream `vespag predict` loads `model_weights/v2/esm2.pt` relative to the CURRENT WORKING DIRECTORY,
    so we run it with cwd=`results/vespag_work` (contains model_weights/v2/esm2.pt) and `-e <emb.h5>`.
  * The VespaG FNN head (2560 -> 256 -> 20) is tiny: `vespag predict` is run with CUDA_VISIBLE_DEVICES=""
    on CPU, so no GPU lock is needed for the head.
  * `--dont-normalize` returns raw distilled-GEMME scale (higher = more tolerated, same direction as GEMME);
    within-protein Spearman / top-k metrics are invariant to the optional min-max normalisation anyway.
  * `--single-csv` output (`vespag_scores_all.csv`: Protein, Mutation, VespaG) is parsed and matched to the
    paired variant table (`variant` strings like T2A; 1-based residue index of the chain-A PDB sequence);
    synonymous rows (wt==mut, VKORC1 only) are written as 0.0.

Run inside the isolated `vespag_env` (created 2026-12-21; never modify phstab/esmfold_env):
  python code/78b_run_vespag.py --genes VKORC1
  python code/78b_run_vespag.py
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
PROC = HERE / "data" / "processed" / "paired"
STRUCT_CSV_CANDIDATES = [
    HERE / "data" / "processed" / "structure_check.csv",
    HERE / "data" / "processed" / "structure_check.csv",
]
SCORES_DIR = HERE / "results" / "scores"
WORK_DIR = HERE / "results" / "vespag_work"
EMB_DIR = WORK_DIR / "embeddings"
PRED_DIR = WORK_DIR / "predict"
FASTA_DIR = WORK_DIR / "fasta"
QC_JSON = HERE / "results" / "vespag_qc.json"
DEFAULT_VESPAG_BIN = os.environ.get("VESPAG_BIN", "vespag")

AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}


def load_structure_map() -> dict[str, dict]:
    p = next((c for c in STRUCT_CSV_CANDIDATES if c.exists()), None)
    if p is None:
        raise SystemExit(f"structure_check.csv not found in {STRUCT_CSV_CANDIDATES}")
    out = {}
    with open(p, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            pdb = Path(r["pdb"])
            if not pdb.is_absolute():
                pdb = HERE / pdb
            out[r["gene"]] = {"gene": r["gene"], "pdb": pdb, "struct_len": int(r["struct_len"])}
    return out


def parse_pdb_seq(pdb_path: Path) -> str:
    res: dict[int, str] = {}
    with open(pdb_path, "r", encoding="utf-8") as fh:
        for line in fh:
            if (
                line.startswith("ATOM")
                and line[12:16].strip() == "CA"
                and line[21] == "A"
                and line[16] in (" ", "A")
            ):
                res.setdefault(int(line[22:26]), AA3_TO_1.get(line[17:20].strip(), "X"))
    return "".join(res[k] for k in sorted(res))


def read_paired(gene: str) -> list[dict]:
    for prefix in ("T1", "T2"):
        p = PROC / f"{prefix}_{gene}.csv"
        if p.exists():
            with open(p, newline="", encoding="utf-8") as fh:
                return list(csv.DictReader(fh))
    raise FileNotFoundError(f"Paired CSV not found for {gene}")


def parse_vespag_csv(csv_path: Path) -> tuple[dict[str, float], int]:
    """Parse VespaG single-csv output (Protein, Mutation, VespaG) -> {mutation: score}."""
    out: dict[str, float] = {}
    n_rows = 0
    with open(csv_path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        fields = reader.fieldnames or []
        mcol = next((c for c in ("Mutation", "mutant", "variant") if c in fields), None)
        scol = next((c for c in ("VespaG", "score") if c in fields), None)
        if mcol is None or scol is None:
            raise ValueError(f"Unexpected VespaG CSV header {fields} in {csv_path}")
        for r in reader:
            n_rows += 1
            try:
                val = float(r[scol])
            except Exception:
                continue
            if math.isfinite(val):
                out[r[mcol].strip()] = val
    return out, n_rows


def find_vespag_bin(arg: str | None) -> str:
    if arg:
        return arg
    env = os.environ.get("VESPAG_BIN")
    if env:
        return env
    if Path(DEFAULT_VESPAG_BIN).exists():
        return DEFAULT_VESPAG_BIN
    which = shutil.which("vespag")
    if which:
        return which
    raise SystemExit("vespag binary not found; pass --vespag-bin or set VESPAG_BIN")


def main() -> int:
    ap = argparse.ArgumentParser(description="Track 05B: Run VespaG across the 24 benchmark proteins.")
    ap.add_argument("--genes", default=None)
    ap.add_argument("--vespag-bin", default=None)
    ap.add_argument("--emb-dir", default=str(EMB_DIR))
    ap.add_argument("--work-dir", default=str(WORK_DIR))
    ap.add_argument("--qc", default=str(QC_JSON))
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--no-normalize", dest="no_normalize", action="store_true", default=True,
                    help="Pass --dont-normalize (raw distilled-GEMME scale; default on)")
    ap.add_argument("--normalize", dest="no_normalize", action="store_false",
                    help="Let VespaG min-max normalise each protein to [0,1]")
    ap.add_argument("--predict-timeout", type=int, default=3600)
    args = ap.parse_args()

    vespag_bin = find_vespag_bin(args.vespag_bin)
    work_dir = Path(args.work_dir)
    emb_dir = Path(args.emb_dir)
    qc_path = Path(args.qc)
    pred_dir = work_dir / "predict"
    fasta_dir = work_dir / "fasta"
    for d in (pred_dir, fasta_dir, SCORES_DIR):
        d.mkdir(parents=True, exist_ok=True)
    # upstream load_model() uses cwd/model_weights/v2/esm2.pt
    weights = work_dir / "model_weights" / "v2" / "esm2.pt"
    if not weights.exists():
        raise SystemExit(
            f"Missing VespaG weights {weights}. Download: curl -sL "
            "https://raw.githubusercontent.com/JSchlensok/VespaG/main/model_weights/v2/esm2.pt -o "
            f"{weights}"
        )

    smap = load_structure_map()
    genes = (
        [g.strip() for g in args.genes.split(",")]
        if args.genes
        else sorted(smap, key=lambda g: smap[g]["struct_len"])
    )

    qc: dict = {"vespag_bin": vespag_bin, "normalize": (not args.no_normalize), "genes": {}}
    if qc_path.exists() and not args.overwrite:
        try:
            old = json.loads(qc_path.read_text(encoding="utf-8"))
            if isinstance(old.get("genes"), dict):
                qc["genes"].update(old["genes"])
        except Exception:
            pass

    failures: list[str] = []
    for g in genes:
        out_csv = SCORES_DIR / f"vespag_{g}.csv"
        if out_csv.exists() and not args.overwrite:
            print(f"[SKIP] {g}: {out_csv.name} exists", flush=True)
            qc["genes"].setdefault(g, {"cached": True})
            continue

        t0 = time.time()
        seq = parse_pdb_seq(smap[g]["pdb"])
        L = len(seq)
        emb_h5 = emb_dir / f"esm2_3b_{g}.h5"
        if not emb_h5.exists():
            failures.append(f"{g}: missing embeddings {emb_h5} (run code/78c_extract_vespag_embeddings.py)")
            print("[FAIL]", failures[-1], flush=True)
            continue

        fasta = fasta_dir / f"{g}.fasta"
        fasta.write_text(f">{g}\n{seq}\n", encoding="utf-8")

        gene_out = pred_dir / g
        if gene_out.exists():
            if args.overwrite:
                shutil.rmtree(gene_out)
            else:
                # clear stale CSV/H5 from previous attempts of this gene
                for p in gene_out.glob("*.csv"):
                    p.unlink()
                for p in gene_out.glob("*.h5"):
                    p.unlink()
        gene_out.mkdir(parents=True, exist_ok=True)

        cmd = [
            vespag_bin, "predict",
            "-i", str(fasta),
            "-e", str(emb_h5),
            "-o", str(gene_out),
            "--single-csv",
        ]
        if args.no_normalize:
            cmd.append("--dont-normalize")
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ""  # FNN head on CPU -> no GPU lock needed
        env.setdefault("OMP_NUM_THREADS", "4")
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
        env["TOKENIZERS_PARALLELISM"] = "false"
        proc = subprocess.run(cmd, cwd=str(work_dir), env=env, capture_output=True, text=True,
                              timeout=args.predict_timeout)
        csv_out = gene_out / "vespag_scores_all.csv"
        if proc.returncode != 0 or not csv_out.exists():
            msg = f"{g}: vespag predict rc={proc.returncode}, csv_exists={csv_out.exists()}; stderr_tail={proc.stderr[-500:]}"
            failures.append(msg)
            print("[FAIL]", msg, flush=True)
            continue

        vmap, n_landscape = parse_vespag_csv(csv_out)
        rows = read_paired(g)
        tmp = out_csv.with_suffix(".csv.tmp")
        n_scored = 0
        n_syn = 0
        missing: list[str] = []
        with open(tmp, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["variant", "pos", "wt", "mut", "score"])
            for r in rows:
                v = r["variant"].strip()
                if v in vmap:
                    w.writerow([v, r["pos"], r["wt"], r["mut"], f"{vmap[v]:.8f}"])
                    n_scored += 1
                elif r["wt"] == r["mut"]:
                    w.writerow([v, r["pos"], r["wt"], r["mut"], "0.0"])
                    n_syn += 1
                else:
                    missing.append(v)
        tmp.replace(out_csv)
        n_skipped = len(missing)
        sec = time.time() - t0
        qc["genes"][g] = {
            "L": L,
            "n_scored": n_scored,
            "n_syn": n_syn,
            "n_skipped": n_skipped,
            "missing_examples": missing[:5],
            "n_landscape_rows": n_landscape,
            "score_scale": "raw (--dont-normalize)" if args.no_normalize else "minmax[0,1]",
            "seconds": round(sec, 1),
        }
        qc_path.parent.mkdir(parents=True, exist_ok=True)
        qc_path.write_text(json.dumps(qc, indent=2), encoding="utf-8")
        print(
            f"[VespaG] {g:7s} L={L:4d} n={n_scored} syn={n_syn} skipped={n_skipped} "
            f"landscape={n_landscape} {sec:.1f}s -> {out_csv.name}",
            flush=True,
        )

    if failures:
        print(f"[DONE with FAILURES] {len(failures)} gene(s) failed:", flush=True)
        for f in failures:
            print("  -", f, flush=True)
        return 1
    print(f"[DONE] VespaG QC written -> {qc_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
