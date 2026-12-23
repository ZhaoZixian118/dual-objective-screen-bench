#!/usr/bin/env python3
"""77_score_esmc_600m.py — Track 04: ESM-C 600M native 2,048-token whole-chain scoring on RTX 5070 8 GB.

Scores all 24 benchmark proteins (173,005 variants) with ZERO windowing (max L = 1,390 <= 2,048),
plus optional Tier 3 BglB (offset +3) and SHP2 (offset 0, routed strictly to private gitignored dir).

Run inside isolated `esmc_env` (PyTorch CUDA 12.8 for Blackwell sm_120 + `esm>=3.1.1`):
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  GPU_TAG=29-esmc-600m-t04 GPU_WAIT=14400 \
  bash scripts/with_gpu.sh \
    python code/77_score_esmc_600m.py
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
PROC = HERE / "data" / "processed" / "paired"
TIER3_CSV = HERE / "data" / "processed" / "tier3" / "tier3_paired.csv"
STRUCT_CSV_CANDIDATES = [
    HERE / "data" / "processed" / "structure_check.csv",
    HERE / "data" / "processed" / "structure_check.csv",
]
OUT_PUBLIC = HERE / "results" / "scores"
OUT_PRIVATE_SHP2 = HERE / "data" / "private_shp2" / "scores"
QC_JSON = HERE / "results" / "esmc_600m_qc.json"
VRAM_HARD_CAP_GB = 6.8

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
            out[r["gene"]] = {"gene": r["gene"], "pdb": pdb, "struct_len": int(r["struct_len"]), "offset": 0, "private": False}
    return out


def parse_pdb_ca_map(pdb_path: Path, chain: str = "A") -> tuple[str, dict[int, int]]:
    resseqs, aas = [], []
    seen = set()
    with open(pdb_path, "r", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("ATOM") and line[12:16].strip() == "CA" and line[21] == chain and line[16] in (" ", "A"):
                rnum = int(line[22:26])
                if rnum in seen:
                    continue
                seen.add(rnum)
                resseqs.append(rnum)
                aas.append(AA3_TO_1.get(line[17:20].strip(), "X"))
    return "".join(aas), {rs: i for i, rs in enumerate(resseqs)}


def adaptive_bs(L: int) -> int:
    if L <= 250:
        return 16
    if L <= 500:
        return 8
    if L <= 750:
        return 4
    if L <= 1050:
        return 2
    return 1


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


def score_gene_esmc(model, tokenizer, gene: str, pdb: Path, offset: int, is_tier3: bool, private: bool,
                    device, overwrite: bool) -> dict:
    import torch

    out_dir = OUT_PRIVATE_SHP2 if private else OUT_PUBLIC
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / f"esmc_600m_{gene}.csv"
    if out_csv.exists() and not overwrite:
        print(f"[SKIP] {gene}: {out_csv} exists", flush=True)
        return {"gene": gene, "cached": True}

    t0 = time.time()
    seq, idx_by_resseq = parse_pdb_ca_map(pdb, "A")
    L = len(seq)
    assert L <= 2046, f"{gene}: L={L} exceeds ESM-C 2048 token limit!"
    rows = read_variants(gene, is_tier3)

    pos_groups: dict[int, list[dict]] = {}
    syn: list[dict] = []
    skipped = 0
    for r in rows:
        pos0 = idx_by_resseq.get(int(r["pos"]) + offset)
        if pos0 is None or pos0 < 0 or pos0 >= L or seq[pos0] != r["wt"]:
            skipped += 1
            continue
        if r["wt"] == r["mut"]:
            syn.append(r)
        else:
            pos_groups.setdefault(pos0, []).append(r)

    positions = sorted(pos_groups)
    base_tokens = tokenizer.encode(seq)
    assert len(base_tokens) == L + 2, f"{gene}: expected {L + 2} tokens, got {len(base_tokens)}"
    mask_id = tokenizer.mask_token_id
    aa_tok = {a: tokenizer.convert_tokens_to_ids(a) for a in "ACDEFGHIKLMNPQRSTVWY"}
    assert mask_id is not None and all(v != getattr(tokenizer, 'unk_token_id', -1) for v in aa_tok.values()), f"{gene}: bad tokenizer IDs"

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    scores: dict[str, float] = {}
    bs = adaptive_bs(L)
    i = 0
    while i < len(positions):
        cur_bs = min(bs, len(positions) - i)
        chunk = positions[i:i + cur_bs]
        batch_toks = []
        for p in chunk:
            t_arr = list(base_tokens)
            t_arr[p + 1] = mask_id  # +1 for BOS token
            batch_toks.append(t_arr)
        inp = torch.tensor(batch_toks, dtype=torch.long, device=device)
        try:
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(sequence_tokens=inp)
                logits = out.sequence_logits.float()  # [B, L+2, V]
            for j, p in enumerate(chunk):
                logp = torch.log_softmax(logits[j, p + 1], dim=-1)
                lp_wt = float(logp[aa_tok[seq[p]]])
                for r in pos_groups[p]:
                    scores[r["variant"]] = float(logp[aa_tok[r["mut"]]]) - lp_wt
            i += cur_bs
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and bs > 1:
                bs = max(1, bs // 2)
                torch.cuda.empty_cache()
                print(f"  [OOM backoff] {gene}: batch_size -> {bs}", flush=True)
            else:
                raise

    tmp = out_csv.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["variant", "pos", "wt", "mut", "score"])
        for r in rows:
            v = r["variant"]
            if v in scores:
                w.writerow([v, r["pos"], r["wt"], r["mut"], f"{scores[v]:.10g}"])
        for r in syn:
            w.writerow([r["variant"], r["pos"], r["wt"], r["mut"], "0.0"])
    tmp.replace(out_csv)

    peak_gb = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
    sec = time.time() - t0
    print(f"[ESM-C 600M] {gene} (L={L}): n={len(scores)+len(syn)} skipped={skipped} peak={peak_gb:.2f}GB {sec:.1f}s -> {out_csv}", flush=True)
    if peak_gb > VRAM_HARD_CAP_GB:
        print(f"  [WARN] {gene} peak VRAM {peak_gb:.2f} GB exceeded {VRAM_HARD_CAP_GB} GB guardrail!", flush=True)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {"gene": gene, "L": L, "n_scored": len(scores) + len(syn), "n_skipped": skipped,
            "peak_vram_gb": round(peak_gb, 3), "seconds": round(sec, 1), "private": private}


def main() -> int:
    ap = argparse.ArgumentParser(description="Track 04: ESM-C 600M whole-chain scoring (RTX 5070 8 GB).")
    ap.add_argument("--genes", default=None, help="Comma-separated subset (default: all 24)")
    ap.add_argument("--include-tier3", action="store_true", help="Also score BglB (public) and SHP2 (private)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    import torch
    from esm.models.esmc import ESMC

    dev = torch.device(args.device)
    model = ESMC.from_pretrained("esmc_600m").to(dev, dtype=torch.bfloat16)
    model.eval()
    tokenizer = getattr(model, 'tokenizer', None) or __import__('esm.tokenization', fromlist=['get_esmc_model_tokenizers']).get_esmc_model_tokenizers()

    smap = load_structure_map()
    genes = [g.strip() for g in args.genes.split(",")] if args.genes else sorted(smap, key=lambda g: smap[g]["struct_len"])

    qc = {"model": "esmc_600m", "dtype": "bfloat16", "genes": {}}
    for g in genes:
        info = smap[g]
        qc["genes"][g] = score_gene_esmc(model, tokenizer, g, info["pdb"], 0, False, False, dev, args.overwrite)

    if args.include_tier3 and TIER3_CSV.exists():
        qc["genes"]["BglB"] = score_gene_esmc(
            model, tokenizer, "BglB", HERE / "data" / "raw" / "tier3" / "2JIE.pdb", 3, True, False, dev, args.overwrite
        )
        qc["genes"]["SHP2"] = score_gene_esmc(
            model, tokenizer, "SHP2", HERE / "data" / "raw" / "structures" / "AF-Q06124-F1-model_v6.pdb", 0, True, True, dev, args.overwrite
        )

    QC_JSON.parent.mkdir(parents=True, exist_ok=True)
    QC_JSON.write_text(json.dumps(qc, indent=2), encoding="utf-8")
    print(f"[DONE] ESM-C 600M QC written -> {QC_JSON}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
