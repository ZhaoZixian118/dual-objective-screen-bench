#!/usr/bin/env python3
"""Score single substitutions with SaProt-650M-AF2 (AA x 3Di joint PLM).

For each protein, Foldseek extracts the full-length 3Di string; pLDDT < 70 is
replaced by '#'.  A masked-marginal score is computed by masking only the amino
acid (token '#' + the wild-type 3Di) and summing the 21 structural states (20 3Di plus `#`) for each
candidate amino acid:
    score = log P(mut) - log P(wt), higher = more favorable.

Proteins longer than 1022 aa are tiled with two 1022-aa windows (N-terminal and
C-terminal, overlapping); each variant is scored in the window where it is
closest to the centre.  Run under the shared GPU lock:
    GPU_TAG=29-saprot bash ../scripts/with_gpu.sh \
        python code/56_score_saprot.py
"""
from __future__ import annotations

import os

import argparse
import csv
import json
import math
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent.parent
PROC = HERE / "data" / "processed" / "paired"
STRUCT = HERE / "data" / "raw" / "structures"
CACHE = HERE / "data" / "processed" / "3di"
OUT = HERE / "results" / "scores"
MODEL_DIR = HERE / "data" / "models" / "SaProt_650M_AF2"
FOLDSEEK = Path(os.environ.get("FOLDSEEK_BIN", "foldseek"))
STRUCT_CSV = HERE / "data" / "processed" / "structure_check.csv"
GENES = [
    "CYP2C9", "VKORC1", "NUDT15", "PTEN", "GCK", "G6PD", "PRKN",
    "ARAF", "BRAF", "EGFR", "ERBB2", "GRB2", "KRAS", "KSR1", "KSR2",
    "MAP2K1", "MAP2K2", "MET", "MRAS", "PTPN11", "RAF1", "RET", "SOS1", "SOS2",
]
AA = "ACDEFGHIKLMNPQRSTVWY"
STRUC = "pynwrqhgdlvtmfsaeikc#"
MAXLEN = 1022


def load_map():
    m = {}
    with open(STRUCT_CSV) as fh:
        for r in csv.DictReader(fh):
            m[r["gene"]] = str(HERE / r["pdb"]) if not r["pdb"].startswith("/") else r["pdb"]
    return m


def read_variants(gene):
    for tier in ("T1", "T2"):
        p = PROC / f"{tier}_{gene}.csv"
        if p.exists():
            return list(csv.DictReader(open(p)))
    raise FileNotFoundError(gene)


def get_3di(gene, pdb):
    CACHE.mkdir(parents=True, exist_ok=True)
    cf = CACHE / f"{gene}.json"
    if cf.exists():
        return json.loads(cf.read_text())
    with tempfile.TemporaryDirectory() as td:
        tsv = Path(td) / "x.tsv"
        subprocess.run([str(FOLDSEEK), "structureto3didescriptor", "-v", "0",
                        "--threads", "1", pdb, str(tsv)], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        line = tsv.read_text().splitlines()[0].split("\t")
    aa_seq, struc = line[1], line[2]
    plddt = []
    for l in open(pdb):
        if l.startswith("ATOM") and l[12:16].strip() == "CA":
            plddt.append(float(l[60:66]))
    assert len(aa_seq) == len(struc) == len(plddt), (gene, len(aa_seq), len(struc), len(plddt))
    struc = "".join(c if p >= 70 else "#" for c, p in zip(struc, plddt))
    rec = {"gene": gene, "aa": aa_seq, "struc": struc, "plddt": plddt,
           "n_low_plddt": int(sum(p < 70 for p in plddt))}
    cf.write_text(json.dumps(rec))
    return rec


def windows_for(L):
    if L <= MAXLEN:
        return [(0, L)]
    return [(0, MAXLEN), (L - MAXLEN, L)]


def assign_window(pos0, wins):
    # pos0 is 0-based; pick the window containing it with the smallest distance
    # to the window centre.
    ok = [w for w in wins if w[0] <= pos0 < w[1]]
    if not ok:
        return None
    return min(ok, key=lambda w: abs(pos0 - (w[0] + w[1] - 1) / 2))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--genes", default=",".join(GENES))
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out-dir", default=str(OUT))
    ap.add_argument("--qc", default=str(HERE / "results" / "saprot_qc.json"))
    args = ap.parse_args()
    genes = [g.strip() for g in args.genes.split(",") if g.strip()]
    outdir = Path(args.out_dir); outdir.mkdir(parents=True, exist_ok=True)

    from transformers import EsmTokenizer, EsmForMaskedLM
    tok = EsmTokenizer.from_pretrained(MODEL_DIR)
    vocab = tok.get_vocab()
    # 21 token ids per amino acid: AA + each 3Di symbol (including `#`)
    aa_ids = {a: [vocab[a + c] for c in STRUC] for a in AA}
    t0 = time.time()
    model = EsmForMaskedLM.from_pretrained(MODEL_DIR, torch_dtype=torch.bfloat16)
    model.eval().to(torch.device(args.device))
    print(f"[load] {time.time()-t0:.1f}s", flush=True)

    smap = load_map()
    qc = {"model": str(MODEL_DIR), "genes": {}}
    for gene in genes:
        tg = time.time()
        rec = get_3di(gene, smap[gene])
        L = len(rec["aa"])
        wins = windows_for(L)
        variants = read_variants(gene)
        # assign each non-syn variant to a window
        by_win = {w: {} for w in wins}  # win -> pos0 -> list of rows
        syn, skipped = [], []
        for r in variants:
            pos = int(r["pos"])
            if pos < 1 or pos > L or rec["aa"][pos - 1] != r["wt"]:
                skipped.append({"variant": r["variant"], "reason": "wt/pos"})
                continue
            if r["wt"] == r["mut"]:
                syn.append(r); continue
            w = assign_window(pos - 1, wins)
            if w is None:
                skipped.append({"variant": r["variant"], "reason": "window"})
                continue
            by_win[w].setdefault(pos - 1, []).append(r)

        scores = {}
        for w, posmap in by_win.items():
            if not posmap:
                continue
            s, e = w
            aa_win = rec["aa"][s:e]
            st_win = rec["struc"][s:e]
            full = "".join(a + b.lower() for a, b in zip(aa_win, st_win))
            local = {p - s: rows for p, rows in posmap.items()}
            positions = sorted(local)
            bs = min(args.batch_size, 2) if (e - s) > 800 else args.batch_size
            for i in range(0, len(positions), bs):
                chunk = positions[i:i + bs]
                seqs = [full[:2 * p] + "#" + full[2 * p + 1:] for p in chunk]
                inp = tok(seqs, return_tensors="pt", padding=True)
                inp = {k: v.to(torch.device(args.device)) for k, v in inp.items()}
                with torch.inference_mode():
                    logits = model(**inp).logits.float()
                for j, p in enumerate(chunk):
                    probs = torch.softmax(logits[j, p + 1], dim=-1)
                    wt_aa = aa_win[p]
                    p_wt = sum(float(probs[k]) for k in aa_ids[wt_aa])
                    for r in local[p]:
                        p_mut = sum(float(probs[k]) for k in aa_ids[r["mut"]])
                        scores[r["variant"]] = math.log(max(p_mut, 1e-30) / max(p_wt, 1e-30))

        out = outdir / f"saprot_650m_{gene}.csv"
        with open(out, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["variant", "pos", "wt", "mut", "score"])
            for r in variants:
                if r["variant"] in scores:
                    w.writerow([r["variant"], r["pos"], r["wt"], r["mut"],
                                f"{scores[r['variant']]:.10g}"])
            for r in syn:
                w.writerow([r["variant"], r["pos"], r["wt"], r["mut"], "0.0"])
        allv = list(scores.values()) + [0.0] * len(syn)
        qc["genes"][gene] = {
            "n_seq": L, "n_windows": len(wins), "windows": wins,
            "n_variants": len(scores) + len(syn), "n_synonymous": len(syn),
            "n_skipped": len(skipped), "skipped": skipped[:20],
            "n_low_plddt": rec["n_low_plddt"],
            "score_min": float(min(allv)) if allv else None,
            "score_max": float(max(allv)) if allv else None,
            "seconds": round(time.time() - tg, 1),
        }
        print(f"[{gene}] L={L} wins={wins} variants={len(scores)+len(syn)} "
              f"skipped={len(skipped)} {time.time()-tg:.1f}s -> {out}", flush=True)
    Path(args.qc).write_text(json.dumps(qc, indent=1))
    print(f"[done] {time.time()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
