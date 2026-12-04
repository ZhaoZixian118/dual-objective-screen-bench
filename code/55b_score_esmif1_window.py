#!/usr/bin/env python3
"""ESM-IF1 scoring for proteins longer than the 1024-position limit.

Two overlapping 1022-aa windows (N-terminal and C-terminal); each variant is
scored in the window where it lies closest to the centre.  Output format is
identical to code/55_score_esmif1.py.  Run under the shared GPU lock.
"""
from __future__ import annotations

import argparse
import argparse as _argparse
import csv
import json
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
OUT = HERE / "results" / "scores"
MODEL = HERE / "data" / "models" / "esm_if1_gvp4_t16_142M_UR50.pt"
STRUCT_CSV = HERE / "data" / "processed" / "structure_check.csv"
LONG = ["EGFR", "ERBB2", "MET", "RET", "SOS1", "SOS2"]
MAXLEN = 1022


def load_map():
    m = {}
    for r in csv.DictReader(open(STRUCT_CSV)):
        m[r["gene"]] = str(HERE / r["pdb"]) if not r["pdb"].startswith("/") else r["pdb"]
    return m


def read_variants(gene):
    for tier in ("T1", "T2"):
        p = PROC / f"{tier}_{gene}.csv"
        if p.exists():
            return list(csv.DictReader(open(p)))
    raise FileNotFoundError(gene)


def windows(L, maxlen=MAXLEN):
    return [(0, maxlen), (L - maxlen, L)] if L > maxlen else [(0, L)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--genes", default=",".join(LONG))
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--maxlen", type=int, default=MAXLEN)
    ap.add_argument("--out-dir", default=str(OUT))
    ap.add_argument("--qc", default=str(HERE / "results" / "esmif1_window_qc.json"))
    args = ap.parse_args()
    genes = [g.strip() for g in args.genes.split(",") if g.strip()]
    outdir = Path(args.out_dir); outdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    model, alphabet = esm.pretrained.load_model_and_alphabet_local(str(MODEL))
    model.eval().cuda()
    bc = util.CoordBatchConverter(alphabet)
    smap = load_map()
    qc = {}
    for gene in genes:
        tg = time.time()
        coords, seq = util.load_coords(smap[gene], "A")
        L = len(seq); wins = windows(L, args.maxlen)
        variants = read_variants(gene)
        by = {w: {} for w in wins}
        syn, skipped = [], []
        for r in variants:
            pos = int(r["pos"])
            if pos < 1 or pos > L or seq[pos - 1] != r["wt"]:
                skipped.append({"variant": r["variant"], "reason": "wt/pos"}); continue
            if r["wt"] == r["mut"]:
                syn.append(r); continue
            ok = [w for w in wins if w[0] <= pos - 1 < w[1]]
            if not ok:
                skipped.append({"variant": r["variant"], "reason": "window"}); continue
            w = min(ok, key=lambda q: abs(pos - 1 - (q[0] + q[1] - 1) / 2))
            by[w].setdefault(pos - 1, []).append(r)

        scores = {}
        for w, posmap in by.items():
            if not posmap:
                continue
            s, e = w
            sub_coords = coords[s:e, :, :]
            sub_seq = seq[s:e]
            c, conf, _, tok, pad = bc([(sub_coords, None, sub_seq)])
            c = c.cuda(); conf = conf.cuda(); pad = pad.cuda(); tok = tok.cuda()
            with torch.inference_mode():
                enc = model.encoder(c, pad, conf)
                logits, _ = model.decoder(tok[:, :-1], encoder_out=enc)
                wt_loss = float(F.cross_entropy(logits, tok[:, 1:], reduction="none").sum().cpu())
            enc1 = enc["encoder_out"][0]; mask1 = enc["encoder_padding_mask"][0]
            positions = sorted(posmap)
            # build one sequence per (pos, mut)
            rows = []
            for p in positions:
                for r in posmap[p]:
                    sseq = list(sub_seq); sseq[p - s] = r["mut"]
                    rows.append((r, "".join(sseq)))
            bs = args.batch_size
            for i in range(0, len(rows), bs):
                chunk = rows[i:i + bs]; B = len(chunk)
                _, _, _, t, pp = bc([(sub_coords, None, x[1]) for x in chunk])
                t = t.cuda(); pp = pp.cuda()
                eo = {"encoder_out": [enc1.expand(-1, B, -1).contiguous()],
                      "encoder_padding_mask": [mask1.expand(B, -1).contiguous()]}
                with torch.inference_mode():
                    lg, _ = model.decoder(t[:, :-1], encoder_out=eo)
                    loss = F.cross_entropy(lg, t[:, 1:], reduction="none").sum(1)
                for (r, _), ml in zip(chunk, loss.cpu().numpy()):
                    scores[r["variant"]] = wt_loss - float(ml)
        out = outdir / f"esmif1_{gene}.csv"
        with open(out, "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(["variant", "pos", "wt", "mut", "score"])
            for r in variants:
                if r["variant"] in scores:
                    w.writerow([r["variant"], r["pos"], r["wt"], r["mut"], f"{scores[r['variant']]:.10g}"])
            for r in syn:
                w.writerow([r["variant"], r["pos"], r["wt"], r["mut"], "0.0"])
        qc[gene] = {"L": L, "windows": wins, "n": len(scores) + len(syn),
                    "n_syn": len(syn), "skipped": skipped[:20], "seconds": round(time.time() - tg, 1)}
        print(f"[{gene}] L={L} wins={wins} n={len(scores)+len(syn)} skipped={len(skipped)} {time.time()-tg:.1f}s -> {out}", flush=True)
    Path(args.qc).write_text(json.dumps(qc, indent=1))
    print(f"[done] {time.time()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
