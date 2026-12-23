#!/usr/bin/env python3
"""78a_fetch_msas_and_run_gemme.py — Track 05A (Paradigm 6A: GEMME Evolutionary Coupling).

Automates MSA degapping (ProteinGym v1.3 A3M or ColabFold `--msa-only` fallback) -> FASTA ->
GEMME Docker (`elodielaine/gemme:gemme`) -> standardized repo CSVs `results/scores/gemme_<GENE>.csv`
(`variant,pos,wt,mut,score`, higher = more tolerated, synonymous = 0.0).

Prerequisites:
  docker pull elodielaine/gemme:gemme
  # Optional ProteinGym v1.3 precomputed MSAs:
  # wget -c https://marks.hms.harvard.edu/proteingym/ProteinGym_v1.3/DMS_msa_files.zip -P data/raw/msa/
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
PROC = HERE / "data" / "processed" / "paired"
STRUCT_CSV_CANDIDATES = [
    HERE / "data" / "processed" / "structure_check.csv",
    HERE / "data" / "processed" / "structure_check.csv",
]
MSA_DIR = HERE / "data" / "raw" / "msa"
GEMME_WORK = HERE / "results" / "gemme_work"
SCORES_DIR = HERE / "results" / "scores"
QC_JSON = HERE / "results" / "gemme_qc.json"

AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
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
            out[r["gene"]] = {"gene": r["gene"], "uniprot": r["uniprot"], "pdb": pdb, "struct_len": int(r["struct_len"])}
    return out


def parse_pdb_seq(pdb_path: Path) -> str:
    res = {}
    with open(pdb_path, "r", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("ATOM") and line[12:16].strip() == "CA" and line[21] == "A":
                res.setdefault(int(line[22:26]), AA3_TO_1.get(line[17:20].strip(), "X"))
    return "".join(res[k] for k in sorted(res))


def read_paired(gene: str) -> list[dict]:
    for prefix in ("T1", "T2"):
        p = PROC / f"{prefix}_{gene}.csv"
        if p.exists():
            with open(p, newline="", encoding="utf-8") as fh:
                return list(csv.DictReader(fh))
    raise FileNotFoundError(f"Paired CSV not found for {gene}")


def load_msa_map(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if r.get("gene") and r.get("msa_path"):
                out[r["gene"].strip()] = r["msa_path"].strip()
    return out


def degap_a3m_to_fasta(a3m_path: Path, fasta_out: Path, expected_wt: str, max_seqs: int = 50000) -> int:
    """Convert ProteinGym A2M/ColabFold A3M to query-aligned GEMME FASTA.

    Handles both:
      * ProteinGym v1.3 .a2m files: aligned rows with equal length, dots as gaps,
        and soft-masked lowercase letters inside the query (not insertions).
      * ColabFold .a3m files: standard A3M insertion columns (lowercase removed),
        query ungapped.
    """
    records: list[tuple[str, str]] = []
    hdr, chunks = None, []
    with open(a3m_path, "r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith(">"):
                if hdr is not None:
                    records.append((hdr, "".join(chunks)))
                hdr, chunks = line[1:], []
            else:
                chunks.append(line)
        if hdr is not None:
            records.append((hdr, "".join(chunks)))

    if not records:
        raise RuntimeError(f"Empty MSA/A2M file: {a3m_path}")

    q_raw = records[0][1]
    aligned_mode = all(len(s) == len(q_raw) for _, s in records)

    def norm(c: str) -> str:
        c = c.upper()
        return "-" if c == "." else c

    fasta_out.parent.mkdir(parents=True, exist_ok=True)
    n_written = 0
    if aligned_mode:
        q = "".join(norm(c) for c in q_raw)
        keep_cols = [i for i, c in enumerate(q) if c != "-"]
        q_clean = "".join(q[i] for i in keep_cols)
        if len(q_clean) != len(expected_wt):
            raise ValueError(f"MSA query length {len(q_clean)} != PDB WT length {len(expected_wt)} for {a3m_path.name}")
        with open(fasta_out, "w", encoding="utf-8") as out:
            # query first, ungapped
            out.write(f">query\n{q_clean}\n")
            n_written = 1
            for idx, (h, s) in enumerate(records[1:max_seqs], start=1):
                aligned = "".join(norm(s[i]) for i in keep_cols)
                if not aligned.strip("-"):
                    continue
                # Use clean unique identifiers here too (same reason as A3M mode):
                # ColabFold/ProteinGym headers can carry tabs or duplicate names.
                out.write(f">seq{n_written:06d}\n{aligned}\n")
                n_written += 1
        return n_written

    # Standard A3M mode: remove lowercase insertions, keep query columns
    q_raw_clean = "".join(c for c in q_raw if not c.islower())
    keep_cols = [i for i, c in enumerate(q_raw_clean) if c != "-"]
    q_clean = "".join(q_raw_clean[i] for i in keep_cols)
    if len(q_clean) != len(expected_wt):
        raise ValueError(f"MSA query length {len(q_clean)} != PDB WT length {len(expected_wt)} for {a3m_path.name}")
    with open(fasta_out, "w", encoding="utf-8") as out:
        for idx, (h, s) in enumerate(records[:max_seqs]):
            no_ins = "".join(c for c in s if not c.islower())
            if len(no_ins) < len(q_raw_clean):
                continue
            aligned = "".join(no_ins[i] for i in keep_cols)
            # ColabFold A3M headers carry tab-separated metadata and repeat names across
            # uniref/bfd; GEMME's JET/muscle aborts on such headers (Exit value 134 -> all-zero
            # scores). Use clean unique identifiers (query first, then seq000001...).
            name = "query" if n_written == 0 else f"seq{n_written:06d}"
            out.write(f">{name}\n{aligned}\n")
            n_written += 1
    return n_written


def parse_gemme_evolcombi(txt_path: Path) -> dict[tuple[int, str], float]:
    """Parse GEMME *_normPred_evolCombi.txt (20 AA rows x L position columns; higher = more tolerated)."""
    scores: dict[tuple[int, str], float] = {}
    lines = [ln.strip() for ln in txt_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    for line in lines[1:]:
        parts = line.split()
        aa = parts[0].strip('"').upper()
        if aa not in AA_ORDER:
            continue
        for pos1, tok in enumerate(parts[1:], start=1):
            if tok.upper() in ("NA", "NAN"):
                continue
            val = float(tok)
            if math.isfinite(val):
                scores[(pos1, aa)] = val
    return scores


def run_one_gene(args: tuple[str, str, str, str, bool]) -> dict:
    gene, pdb_str, a3m_str, docker_img, overwrite = args
    out_csv = SCORES_DIR / f"gemme_{gene}.csv"
    if out_csv.exists() and not overwrite:
        return {"gene": gene, "cached": True}

    t0 = time.time()
    wt_seq = parse_pdb_seq(Path(pdb_str))
    work_dir = GEMME_WORK / gene
    work_dir.mkdir(parents=True, exist_ok=True)
    fasta_path = work_dir / f"{gene}.fasta"

    n_msa = degap_a3m_to_fasta(Path(a3m_str), fasta_path, wt_seq)
    uid_gid = f"{os.getuid()}:{os.getgid()}"
    cmd = [
        "docker", "run", "--rm",
        "-u", uid_gid,
        "-e", "HOME=/tmp",
        "-v", f"{work_dir.resolve()}:/work",
        "-w", "/work",
        docker_img,
        "bash", "-c",
        f'python2.7 "$GEMME_PATH/gemme.py" {gene}.fasta -r input -f {gene}.fasta',
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    evol_files = sorted(work_dir.rglob("*normPred_evolCombi.txt"))
    if proc.returncode != 0 or not evol_files:
        raise RuntimeError(
            f"GEMME failed for {gene} (rc={proc.returncode}):\n"
            f"stdout={proc.stdout[-400:]}\nstderr={proc.stderr[-600:]}"
        )

    score_map = parse_gemme_evolcombi(evol_files[0])
    rows = read_paired(gene)
    SCORES_DIR.mkdir(parents=True, exist_ok=True)
    tmp = out_csv.with_suffix(".csv.tmp")
    n_scored, n_skipped = 0, 0
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["variant", "pos", "wt", "mut", "score"])
        for r in rows:
            pos1 = int(r["pos"])
            if pos1 < 1 or pos1 > len(wt_seq) or wt_seq[pos1 - 1] != r["wt"]:
                n_skipped += 1
                continue
            if r["wt"] == r["mut"]:
                w.writerow([r["variant"], pos1, r["wt"], r["mut"], "0.0"])
                n_scored += 1
            elif (pos1, r["mut"]) in score_map:
                w.writerow([r["variant"], pos1, r["wt"], r["mut"], f"{score_map[(pos1, r['mut'])]:.8f}"])
                n_scored += 1
            else:
                n_skipped += 1
    tmp.replace(out_csv)
    return {"gene": gene, "n_msa": n_msa, "n_scored": n_scored, "n_skipped": n_skipped, "seconds": round(time.time() - t0, 1)}


def main() -> int:
    default_workers = max(1, (os.cpu_count() or 4) - 4)
    ap = argparse.ArgumentParser(description="Track 05A: Run GEMME via Docker across 24 proteins.")
    ap.add_argument("--msa-dir", type=Path, default=MSA_DIR)
    ap.add_argument("--msa-map", type=Path, default=MSA_DIR / "msa_map.tsv")
    ap.add_argument("--docker-image", default="gemme:local")
    ap.add_argument("--workers", type=int, default=default_workers)
    ap.add_argument("--genes", default=None)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    smap = load_structure_map()
    genes = [g.strip() for g in args.genes.split(",")] if args.genes else sorted(smap)
    msa_map = load_msa_map(args.msa_map)
    tasks, missing_msa = [], []
    for g in genes:
        cands = []
        if g in msa_map:
            p = Path(msa_map[g])
            if not p.is_absolute():
                p = HERE / p
            if p.is_file():
                cands.append(p)
        for p in (args.msa_dir / f"{g}.a3m", args.msa_dir / f"{g}.a2m"):
            if p.is_file() and p not in cands:
                cands.append(p)
        if not cands:
            missing_msa.append(g)
            continue
        tasks.append((g, str(smap[g]["pdb"]), str(cands[0]), args.docker_image, args.overwrite))

    if missing_msa:
        print(f"[WARN] Missing A3M MSAs for {len(missing_msa)} genes: {', '.join(missing_msa)}", flush=True)
        print("       Run `colabfold_batch --msa-only` on data/raw/msa/missing_queries.fasta or unpack ProteinGym v1.3.", flush=True)

    qc = {"docker_image": args.docker_image, "missing_msa": missing_msa, "genes": {}}
    if QC_JSON.exists() and not args.overwrite:
        try:
            old = json.loads(QC_JSON.read_text(encoding="utf-8"))
            if isinstance(old.get("genes"), dict):
                qc["genes"].update(old["genes"])
        except Exception:
            pass
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_one_gene, t): t[0] for t in tasks}
        for f in as_completed(futs):
            g = futs[f]
            res = f.result()
            qc["genes"][g] = res
            print(f"[GEMME] {g}: {res}", flush=True)

    QC_JSON.parent.mkdir(parents=True, exist_ok=True)
    QC_JSON.write_text(json.dumps(qc, indent=2), encoding="utf-8")
    print(f"[DONE] GEMME QC written -> {QC_JSON}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
