#!/usr/bin/env python3
"""75_extract_esm2_embeddings.py — Track 03A: ESM-2 (650M) variant embeddings for Round-2 MLDE.

Extracts last-layer (layer 33, dim=1280) float16 representations for all 24 proteins (173,005 variants)
from the local checkpoint `data/models/esm2_t33_650M_UR50D.pt` on RTX 5070 8 GB.

Repo-native guarantees:
  - Reads exact WT sequences from `data/processed/structure_check.csv` AFDB v6 PDBs
    (automatically using KRAS isoform `P01116-2`, 188 aa).
  - Centered 1,022-aa windows for the 6 long chains (> 1,022 aa).
  - Length-adaptive batching (<=250: 16, <=500: 8, <=750: 4, <=1022: 2, >1022: 1) + automatic OOM halving.
  - Synonymous variants (`wt == mut`) reuse cached WT forward pass (zero redundant GPU work).
  - Atomic `.tmp.npz -> .npz` write per gene (`results/embeddings/esm2_650m_<GENE>.npz`) with keys:
      `variants` (str[N]), `mut_pos` (float16[N, 1280]), `mut_delta` (float16[N, 1280]),
      `mean_pool` (float16[N, 1280]), `embeddings` (alias of `mut_pos` for Track 03B compatibility).

RTX 5070 (8 GB) execution (~1.5–2.2 h total, peak VRAM <= 5.5 GB):
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  GPU_TAG=29-esm2-emb-t03a GPU_WAIT=14400 \
  bash scripts/with_gpu.sh \
    python code/75_extract_esm2_embeddings.py
"""
from __future__ import annotations

import argparse
import argparse as _argparse
import csv
import gc
import json
import os
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
PROC = HERE / "data" / "processed" / "paired"
STRUCT_CSV_CANDIDATES = [
    HERE / "data" / "processed" / "structure_check.csv",
    HERE / "data" / "processed" / "structure_check.csv",
]
MODEL_PT = HERE / "data" / "models" / "esm2_t33_650M_UR50D.pt"
OUT_DIR = HERE / "results" / "embeddings"
QC_JSON = HERE / "results" / "esm2_embeddings_qc.json"
MAX_WINDOW = 1022
EMBED_DIM = 1280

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
    out: dict[str, dict] = {}
    with open(p, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            pdb = Path(r["pdb"])
            if not pdb.is_absolute():
                pdb = HERE / pdb
            out[r["gene"]] = {"gene": r["gene"], "uniprot": r["uniprot"], "pdb": pdb, "struct_len": int(r["struct_len"])}
    return out


def parse_pdb_seq(pdb_path: Path) -> str:
    res: dict[int, str] = {}
    with open(pdb_path, "r", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("ATOM") and line[12:16].strip() == "CA" and line[21] == "A":
                rnum = int(line[22:26])
                res.setdefault(rnum, AA3_TO_1.get(line[17:20].strip(), "X"))
    return "".join(res[k] for k in sorted(res))


def read_paired(gene: str) -> list[dict]:
    for prefix in ("T1", "T2"):
        p = PROC / f"{prefix}_{gene}.csv"
        if p.exists():
            with open(p, newline="", encoding="utf-8") as fh:
                return list(csv.DictReader(fh))
    raise FileNotFoundError(f"Paired CSV not found for {gene} under {PROC}")


def adaptive_bs(seq_len: int) -> int:
    if seq_len <= 250:
        return 16
    if seq_len <= 500:
        return 8
    if seq_len <= 750:
        return 4
    if seq_len <= 1022:
        return 2
    return 1


def centered_window(seq: str, pos0: int, max_len: int = MAX_WINDOW) -> tuple[str, int]:
    L = len(seq)
    if L <= max_len:
        return seq, pos0
    half = max_len // 2
    start = max(0, min(pos0 - half, L - max_len))
    return seq[start:start + max_len], pos0 - start


def forward_batch(model, batch_converter, seqs: list[str], local_pos: list[int], device, use_bf16: bool):
    import torch
    data = [(str(i), s) for i, s in enumerate(seqs)]
    _, _, tokens = batch_converter(data)
    tokens = tokens.to(device, non_blocking=True)
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        out = model(tokens, repr_layers=[33], return_contacts=False)
        reps = out["representations"][33]  # [B, T, 1280]
    B = len(seqs)
    mut_pos = np.empty((B, EMBED_DIM), dtype=np.float16)
    mean_pool = np.empty((B, EMBED_DIM), dtype=np.float16)
    for i, (s, lp) in enumerate(zip(seqs, local_pos)):
        seq_rep = reps[i, 1:1 + len(s)]
        mut_pos[i] = seq_rep[lp].float().cpu().numpy().astype(np.float16)
        mean_pool[i] = seq_rep.float().mean(dim=0).cpu().numpy().astype(np.float16)
    return mut_pos, mean_pool


def extract_gene(gene: str, info: dict, model, batch_converter, device, use_bf16: bool, overwrite: bool) -> dict:
    import torch
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_npz = OUT_DIR / f"esm2_650m_{gene}.npz"
    if out_npz.exists() and not overwrite:
        print(f"[SKIP] {gene}: {out_npz.name} already exists", flush=True)
        return {"gene": gene, "cached": True}

    t0 = time.time()
    wt_seq = parse_pdb_seq(info["pdb"])
    L = len(wt_seq)
    rows = read_paired(gene)

    valid_variants: list[str] = []
    mut_items: list[tuple[int, str, int]] = []  # (idx_in_valid, mut_win_seq, local_pos)
    wt_win_needed: dict[tuple[int, int], str] = {}
    win_coords: list[tuple[int, int, int]] = []  # (win_start, win_end, local_pos)
    syn_indices: list[int] = []
    skipped = 0

    for r in rows:
        pos0 = int(r["pos"]) - 1
        if pos0 < 0 or pos0 >= L or wt_seq[pos0] != r["wt"]:
            skipped += 1
            continue
        idx = len(valid_variants)
        valid_variants.append(r["variant"])
        w_wt, lp = centered_window(wt_seq, pos0, MAX_WINDOW)
        w_start = pos0 - lp
        w_end = w_start + len(w_wt)
        wt_win_needed[(w_start, w_end)] = w_wt
        win_coords.append((w_start, w_end, lp))
        if r["wt"] == r["mut"]:
            syn_indices.append(idx)
        else:
            m_seq = w_wt[:lp] + r["mut"] + w_wt[lp + 1:]
            mut_items.append((idx, m_seq, lp))

    N = len(valid_variants)
    mut_pos_arr = np.zeros((N, EMBED_DIM), dtype=np.float16)
    mean_pool_arr = np.zeros((N, EMBED_DIM), dtype=np.float16)
    mut_delta_arr = np.zeros((N, EMBED_DIM), dtype=np.float16)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    # 1. Cache WT representations per unique window
    wt_pos_cache: dict[tuple[int, int], np.ndarray] = {}
    wt_mean_cache: dict[tuple[int, int], np.ndarray] = {}
    for wk, wseq in wt_win_needed.items():
        data = [("wt", wseq)]
        _, _, tokens = batch_converter(data)
        tokens = tokens.to(device)
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            reps = model(tokens, repr_layers=[33], return_contacts=False)["representations"][33][0, 1:1 + len(wseq)]
        wt_pos_cache[wk] = reps.float().cpu().numpy().astype(np.float16)
        wt_mean_cache[wk] = reps.float().mean(dim=0).cpu().numpy().astype(np.float16)

    for idx in syn_indices:
        ws, we, lp = win_coords[idx]
        mut_pos_arr[idx] = wt_pos_cache[(ws, we)][lp]
        mean_pool_arr[idx] = wt_mean_cache[(ws, we)]
        mut_delta_arr[idx] = 0.0

    # 2. Forward mutant batches with OOM halving
    bs = adaptive_bs(min(L, MAX_WINDOW))
    i = 0
    while i < len(mut_items):
        cur_bs = min(bs, len(mut_items) - i)
        batch = mut_items[i:i + cur_bs]
        try:
            mp, mn = forward_batch(
                model, batch_converter,
                [b[1] for b in batch], [b[2] for b in batch],
                device, use_bf16,
            )
            for j, (vidx, _, _) in enumerate(batch):
                ws, we, lp = win_coords[vidx]
                mut_pos_arr[vidx] = mp[j]
                mean_pool_arr[vidx] = mn[j]
                mut_delta_arr[vidx] = (mp[j].astype(np.float32) - wt_pos_cache[(ws, we)][lp].astype(np.float32)).astype(np.float16)
            i += cur_bs
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and bs > 1:
                bs = max(1, bs // 2)
                torch.cuda.empty_cache()
                print(f"  [OOM backoff] {gene}: reducing batch_size -> {bs}", flush=True)
            else:
                raise

    # Atomic save (note: `embeddings` aliases `mut_pos` for direct Track 03B compatibility)
    tmp_npz = out_npz.with_name(out_npz.stem + ".tmp.npz")
    np.savez(
        tmp_npz,
        variants=np.array(valid_variants, dtype=str),
        embeddings=mut_pos_arr,
        mut_pos=mut_pos_arr,
        mut_delta=mut_delta_arr,
        mean_pool=mean_pool_arr,
    )
    os.replace(tmp_npz, out_npz)

    peak_gb = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
    sec = time.time() - t0
    print(f"[ESM-2 Emb] {gene} (L={L}): N={N} skipped={skipped} peak={peak_gb:.2f}GB {sec:.1f}s -> {out_npz.name}", flush=True)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {
        "gene": gene, "L": L, "n_variants": N, "n_skipped": skipped,
        "peak_vram_gb": round(peak_gb, 3), "seconds": round(sec, 1),
        "n_nonfinite": int((~np.isfinite(mut_pos_arr)).sum() + (~np.isfinite(mean_pool_arr)).sum()),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Track 03A: Extract ESM-2 (650M) variant embeddings.")
    ap.add_argument("--genes", default=None, help="Comma-separated subset (default: all 24)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()

    smap = load_structure_map()
    genes = [g.strip() for g in args.genes.split(",")] if args.genes else sorted(smap, key=lambda g: smap[g]["struct_len"])

    if args.verify_only:
        ok = 0
        for g in genes:
            p = OUT_DIR / f"esm2_650m_{g}.npz"
            assert p.exists(), f"Missing {p}"
            d = np.load(p, allow_pickle=False)
            for k in ("variants", "embeddings", "mut_pos", "mut_delta", "mean_pool"):
                assert k in d, f"{p}: missing key {k}"
            n = len(d["variants"])
            assert d["embeddings"].shape == (n, EMBED_DIM)
            assert np.isfinite(d["embeddings"]).all() and np.isfinite(d["mean_pool"]).all()
            ok += 1
        print(f"[VERIFY PASS] {ok}/{len(genes)} ESM-2 embedding files verified (finite, dim={EMBED_DIM}).")
        return 0

    import torch
    torch.serialization.add_safe_globals([_argparse.Namespace])
    import esm

    dev = torch.device(args.device)
    use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    model, alphabet = esm.pretrained.load_model_and_alphabet_local(str(MODEL_PT))
    model.eval().to(dev)
    bc = alphabet.get_batch_converter()

    qc = {"model": str(MODEL_PT), "bf16": use_bf16, "genes": {}}
    for g in genes:
        qc["genes"][g] = extract_gene(g, smap[g], model, bc, dev, use_bf16, args.overwrite)

    QC_JSON.parent.mkdir(parents=True, exist_ok=True)
    QC_JSON.write_text(json.dumps(qc, indent=2), encoding="utf-8")
    print(f"[DONE] QC written -> {QC_JSON}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
