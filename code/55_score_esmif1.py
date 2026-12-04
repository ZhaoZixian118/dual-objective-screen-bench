#!/usr/bin/env python3
"""Score single substitutions with ESM-IF1 (GVP geometric inverse folding).

Output rows match results/scores/{esm2_650m,mpnn,thermompnn}_<GENE>.csv:
    variant,pos,wt,mut,score
score = sum_loss(WT) - sum_loss(mutant) on the full chain; higher = more favorable.

The encoder is run once per protein and its output is reused for every mutant
decoder pass.  Run under the shared GPU lock:
    GPU_TAG=29-esmif1 bash ../scripts/with_gpu.sh \
        python code/55_score_esmif1.py
"""
from __future__ import annotations

import argparse
import argparse as _argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

torch.serialization.add_safe_globals([_argparse.Namespace])

import esm  # noqa: E402
from esm.inverse_folding import util  # noqa: E402

HERE = Path(__file__).resolve().parent.parent
PROC = HERE / "data" / "processed" / "paired"
STRUCT = HERE / "data" / "raw" / "structures"
OUT = HERE / "results" / "scores"
MODEL = HERE / "data" / "models" / "esm_if1_gvp4_t16_142M_UR50.pt"
STRUCT_CSV = HERE / "data" / "processed" / "structure_check.csv"
GENES = [
    "CYP2C9", "VKORC1", "NUDT15", "PTEN", "GCK", "G6PD", "PRKN",
    "ARAF", "BRAF", "EGFR", "ERBB2", "GRB2", "KRAS", "KSR1", "KSR2",
    "MAP2K1", "MAP2K2", "MET", "MRAS", "PTPN11", "RAF1", "RET", "SOS1", "SOS2",
]


def load_map():
    m = {}
    with open(STRUCT_CSV) as fh:
        for r in csv.DictReader(fh):
            m[r["gene"]] = r["pdb"] if r["pdb"].startswith("data/") else str(HERE / r["pdb"])
    return m


def read_variants(gene):
    for tier in ("T1", "T2"):
        p = PROC / f"{tier}_{gene}.csv"
        if p.exists():
            rows = list(csv.DictReader(open(p)))
            return [{k: r[k] for k in ("variant", "pos", "wt", "mut")} for r in rows]
    raise FileNotFoundError(gene)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--genes", default=",".join(GENES))
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="debug: max variants per gene")
    ap.add_argument("--out-dir", default=str(OUT))
    ap.add_argument("--qc", default=str(HERE / "results" / "esmif1_qc.json"))
    args = ap.parse_args()
    genes = [g.strip() for g in args.genes.split(",") if g.strip()]
    outdir = Path(args.out_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    model, alphabet = esm.pretrained.load_model_and_alphabet_local(str(MODEL))
    model.eval().cuda()
    bc = util.CoordBatchConverter(alphabet)
    print(f"[load] {time.time()-t0:.1f}s", flush=True)

    smap = load_map()
    qc = {"model": str(MODEL), "genes": {}, "torch": torch.__version__,
          "cuda": torch.cuda.get_device_name(0)}

    for gene in genes:
        tg = time.time()
        pdb = smap[gene]
        coords, seq = util.load_coords(pdb, "A")
        n = len(seq)
        variants = read_variants(gene)
        if args.limit:
            variants = variants[: args.limit]

        # tokenize WT once and cache the encoder output
        c, conf, _, tok, pad = bc([(coords, None, seq)])
        c = c.cuda(); conf = conf.cuda(); pad = pad.cuda(); tok = tok.cuda()
        with torch.inference_mode():
            enc = model.encoder(c, pad, conf)
            logits, _ = model.decoder(tok[:, :-1], encoder_out=enc)
            wt_loss = float(F.cross_entropy(
                logits, tok[:, 1:], reduction="none").sum().cpu())
        enc1 = enc["encoder_out"][0]
        mask1 = enc["encoder_padding_mask"][0]

        rows, syn, skipped = [], [], []
        for r in variants:
            pos = int(r["pos"])
            wt, mut = r["wt"], r["mut"]
            if pos < 1 or pos > n or seq[pos - 1] != wt:
                skipped.append({"variant": r["variant"], "reason": "wt/pos"})
                continue
            if wt == mut:
                syn.append(r)
            else:
                rows.append(r)
        mut_seqs = []
        for r in rows:
            s = list(seq)
            s[int(r["pos"]) - 1] = r["mut"]
            mut_seqs.append("".join(s))

        losses = np.empty(len(mut_seqs), dtype=np.float64)
        # long chains use a smaller decoder batch on the 8 GB card
        bs = min(args.batch_size, 8) if n > 1022 else args.batch_size
        for i in range(0, len(mut_seqs), bs):
            chunk = mut_seqs[i:i + bs]
            B = len(chunk)
            _, _, _, t, p = bc([(coords, None, s) for s in chunk])
            t = t.cuda(); p = p.cuda()
            e = {"encoder_out": [enc1.expand(-1, B, -1).contiguous()],
                 "encoder_padding_mask": [mask1.expand(B, -1).contiguous()]}
            with torch.inference_mode():
                lg, _ = model.decoder(t[:, :-1], encoder_out=e)
                loss = F.cross_entropy(lg, t[:, 1:], reduction="none").sum(1)
            losses[i:i + B] = loss.cpu().numpy()

        out = outdir / f"esmif1_{gene}.csv"
        with open(out, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["variant", "pos", "wt", "mut", "score"])
            for r, ml in zip(rows, losses):
                w.writerow([r["variant"], r["pos"], r["wt"], r["mut"],
                            f"{wt_loss - float(ml):.10g}"])
            for r in syn:
                w.writerow([r["variant"], r["pos"], r["wt"], r["mut"], "0.0"])
        allscores = list(wt_loss - losses) + [0.0] * len(syn)
        qc["genes"][gene] = {
            "n_seq": n, "n_variants": len(rows) + len(syn), "n_synonymous": len(syn),
            "n_skipped": len(skipped), "skipped": skipped[:20],
            "wt_sum_loss": wt_loss,
            "score_min": float(min(allscores)) if allscores else None,
            "score_max": float(max(allscores)) if allscores else None,
            "seconds": round(time.time() - tg, 1),
        }
        print(f"[{gene}] n={n} variants={len(rows)} skipped={len(skipped)} "
              f"{time.time()-tg:.1f}s -> {out}", flush=True)

    Path(args.qc).write_text(json.dumps(qc, indent=1))
    print(f"[done] {time.time()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
