#!/usr/bin/env python3
"""78c_extract_vespag_embeddings.py — Precompute ESM-2 3B (esm2_t36_3B_UR50D) embeddings for VespaG.

Track 05B / Wave 2 W6 helper, written 2026-12-21.

Why this script exists (two upward incompatibilities with upstream `vespag predict`):
  1. Upstream `vespag.data.embeddings.Embedder` loads the fp32 checkpoint (11.4 GB) with
     `AutoModel.from_pretrained(...).to(device)` -> 11.4 GB on the 8 GB RTX 5070 = OOM.  Here we load
     directly in fp16 (CUDA) / bf16 (CPU) with `low_cpu_mem_usage=True` (weights ~5.7 GB).
  2. For the six chains > 1,022 aa (RET, EGFR, ERBB2, SOS2, SOS1, MET), the analysis plan specifies to
     extract embeddings from <=1,022-aa centred windows and stitch them (VespaG's FNN head is per-residue,
     so stitched per-residue embeddings are exact inputs for `vespag predict -e <emb.h5>`).

Tokenisation / slicing replicate `vespag.data.embeddings.Embedder.embed` exactly:
  * space-separated residues, `[UZOB] -> X`
  * add_special_tokens=True -> [<cls>] + L + [<eos>]
  * take last_hidden_state[0, 1:L+1] -> float32 [L, 2560]

H5 layout expected by `vespag predict -e`: one dataset per FASTA id, float32 [L, 2560] (key = gene).

Usage:
  python3 code/78c_extract_vespag_embeddings.py --plan-only
  python3 code/78c_extract_vespag_embeddings.py --genes VKORC1 --device cpu --dtype bfloat16
  python3 code/78c_extract_vespag_embeddings.py            # all 24 genes
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
STRUCT_CSV_CANDIDATES = [
    HERE / "data" / "processed" / "structure_check.csv",
    HERE / "data" / "processed" / "structure_check.csv",
]
WORK_DIR = HERE / "results" / "vespag_work"
EMB_DIR = WORK_DIR / "embeddings"
QC_JSON = WORK_DIR / "esm2_3b_embeddings_qc.json"
MODEL_ID = "facebook/esm2_t36_3B_UR50D"
EXPECTED_HIDDEN = 2560  # VespaG esm2 FNN input_dim
DEFAULT_MAX_LEN = 1022   # ruling 5: 1,022-aa centred windows
VRAM_CAP_GB = 6.8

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
    """Chain-A CA sequence in residue-number order (same convention as paired pos = 1-based index)."""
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


def plan_windows(L: int, max_len: int) -> list[tuple[int, int]]:
    """Cover 0..L-1 with windows of length <= max_len (50% overlap, last window right-anchored)."""
    if L <= max_len:
        return [(0, L)]
    step = max(1, max_len // 2)
    starts = list(range(0, L - max_len + 1, step))
    if not starts or starts[-1] != L - max_len:
        starts.append(L - max_len)
    windows: list[tuple[int, int]] = []
    seen = set()
    for s in starts:
        s = max(0, min(s, L - max_len))
        if s not in seen:
            seen.add(s)
            windows.append((s, s + max_len))
    return windows


def assign_positions(L: int, windows: list[tuple[int, int]]) -> list[np.ndarray]:
    """For each window return the 0-based sequence positions (global) assigned to it.

    Each position goes to the window whose centre is nearest (most flanking context), ties -> earlier.
    """
    assign: list[list[int]] = [[] for _ in windows]
    for p in range(L):
        best_i, best_d = 0, None
        for i, (s, e) in enumerate(windows):
            center2 = s + e - 1  # 2 * centre
            d = abs(2 * p - center2)
            if best_d is None or d < best_d:
                best_i, best_d = i, d
        assign[best_i].append(p)
    return [np.asarray(a, dtype=np.int64) for a in assign]


def clean_seq(seq: str) -> str:
    return re.sub(r"[UZOB]", "X", seq)


def main() -> int:
    ap = argparse.ArgumentParser(description="Precompute ESM-2 3B embeddings for VespaG (24 benchmark genes).")
    ap.add_argument("--genes", default=None, help="Comma-separated subset (default: all 24)")
    ap.add_argument("--out-dir", default=str(EMB_DIR))
    ap.add_argument("--qc", default=str(QC_JSON))
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--dtype", default="auto", choices=["auto", "float16", "bfloat16", "float32"])
    ap.add_argument("--max-len", type=int, default=DEFAULT_MAX_LEN, help="max residues per ESM-2 window (default 1022)")
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = leave default)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--plan-only", action="store_true", help="print window plan and exit (no model load)")
    ap.add_argument("--model-id", default=MODEL_ID, help="HF model id (default: facebook/esm2_t36_3B_UR50D)")
    args = ap.parse_args()

    smap = load_structure_map()
    genes = (
        [g.strip() for g in args.genes.split(",")]
        if args.genes
        else sorted(smap, key=lambda g: smap[g]["struct_len"])
    )
    out_dir = Path(args.out_dir)
    qc_path = Path(args.qc)
    out_dir.mkdir(parents=True, exist_ok=True)
    qc_path.parent.mkdir(parents=True, exist_ok=True)

    seqs: dict[str, str] = {}
    plans: dict[str, list[tuple[int, int]]] = {}
    for g in genes:
        if g not in smap:
            raise SystemExit(f"Unknown gene {g}; known: {sorted(smap)}")
        seq = parse_pdb_seq(smap[g]["pdb"])
        L = len(seq)
        assert L == smap[g]["struct_len"], f"{g}: parsed L={L} != struct_len={smap[g]['struct_len']}"
        seqs[g] = seq
        plans[g] = plan_windows(L, args.max_len)

    if args.plan_only:
        for g in genes:
            L = len(seqs[g])
            print(f"{g:7s} L={L:4d} windows={plans[g]} n_win={len(plans[g])}")
        return 0

    import torch
    from transformers import AutoModel, AutoTokenizer

    use_cuda = args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
    device = torch.device("cuda" if use_cuda else "cpu")
    if args.dtype == "auto":
        dtype_str = "float16" if use_cuda else "bfloat16"
    else:
        dtype_str = args.dtype
    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[dtype_str]
    if args.threads > 0:
        torch.set_num_threads(args.threads)

    qc = {
        "model": args.model_id,
        "device": str(device),
        "dtype": dtype_str,
        "max_len": args.max_len,
        "hidden_size": EXPECTED_HIDDEN,
        "tokeniser": "space-separated residues, [UZOB]->X, add_special_tokens=True, slice [1:L+1] (matches vespag Embedder)",
        "window_rule": "single window if L<=max_len else 50%-overlap max_len windows, each residue assigned to nearest-centre window",
        "genes": {},
    }
    if qc_path.exists() and not args.overwrite:
        try:
            old = json.loads(qc_path.read_text(encoding="utf-8"))
            if isinstance(old.get("genes"), dict):
                qc["genes"].update(old["genes"])
        except Exception:
            pass

    if args.threads > 0:
        print(f"[setup] torch threads={torch.get_num_threads()}", flush=True)
    print(f"[setup] loading {args.model_id} on {device} dtype={dtype_str} ...", flush=True)
    t_load = time.time()
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    try:
        model = AutoModel.from_pretrained(args.model_id, torch_dtype=dtype, low_cpu_mem_usage=True)
    except TypeError:
        model = AutoModel.from_pretrained(args.model_id, dtype=dtype, low_cpu_mem_usage=True)
    model = model.to(device).eval()
    hidden = int(getattr(model.config, "hidden_size", -1))
    if args.model_id == MODEL_ID and hidden != EXPECTED_HIDDEN:
        raise SystemExit(f"Unexpected hidden_size={hidden} (expected {EXPECTED_HIDDEN})")
    qc["hidden_size"] = hidden
    print(f"[setup] model loaded in {time.time()-t_load:.1f}s", flush=True)
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()
        print(f"[setup] cuda allocated {torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    overall_peak = 0.0
    for g in genes:
        out_h5 = out_dir / f"esm2_3b_{g}.h5"
        if out_h5.exists() and not args.overwrite:
            print(f"[SKIP] {g}: {out_h5.name} exists", flush=True)
            continue
        import h5py

        seq = seqs[g]
        L = len(seq)
        windows = plans[g]
        assign = assign_positions(L, windows)
        t0 = time.time()
        arr = np.zeros((L, EXPECTED_HIDDEN), dtype=np.float32)
        if use_cuda:
            torch.cuda.reset_peak_memory_stats()
        win_meta = []
        for (s, e), pos_global in zip(windows, assign):
            sub = clean_seq(seq[s:e])
            text = " ".join(list(sub))
            enc = tokenizer([text], add_special_tokens=True, padding="longest", return_tensors="pt")
            ids = enc["input_ids"]
            assert ids.shape[1] == len(sub) + 2, f"{g}: token len {ids.shape[1]} != L+2 ({len(sub)+2})"
            enc = {k: v.to(device) for k, v in enc.items()}
            with torch.inference_mode():
                out = model(**enc)
            h = out.last_hidden_state[0, 1: 1 + len(sub)].detach().float().cpu().numpy().astype(np.float32)
            assert h.shape == (len(sub), EXPECTED_HIDDEN), f"{g}: hidden shape {h.shape}"
            if pos_global.size:
                local = pos_global - s
                arr[pos_global] = h[local]
            win_meta.append({"start": int(s), "end": int(e), "n_assigned": int(pos_global.size)})
            del out, h, enc
        assert np.isfinite(arr).all(), f"{g}: non-finite embedding(s)"
        zero_rows = int((np.abs(arr).sum(axis=1) == 0).sum())
        assert zero_rows == 0, f"{g}: {zero_rows} zero rows in stitched embeddings"
        tmp_h5 = out_h5.with_suffix(".h5.tmp")
        with h5py.File(tmp_h5, "w") as f:
            dset = f.create_dataset(g, data=arr, dtype="float32")
            dset.attrs["L"] = L
            dset.attrs["model"] = args.model_id
            dset.attrs["max_len"] = args.max_len
            f.attrs["windows"] = json.dumps(win_meta)
        tmp_h5.replace(out_h5)
        peak_gb = torch.cuda.max_memory_allocated() / 1e9 if use_cuda else 0.0
        overall_peak = max(overall_peak, peak_gb)
        sec = time.time() - t0
        qc["genes"][g] = {
            "L": L,
            "n_windows": len(windows),
            "windows": win_meta,
            "shape": [L, EXPECTED_HIDDEN],
            "finite": True,
            "zero_rows": zero_rows,
            "row_l2_mean": float(np.linalg.norm(arr, axis=1).mean()),
            "peak_vram_gb": round(peak_gb, 3),
            "seconds": round(sec, 1),
            "h5": str(out_h5.relative_to(HERE)) if out_h5.is_relative_to(HERE) else str(out_h5),
        }
        qc_path.write_text(json.dumps(qc, indent=2), encoding="utf-8")
        print(
            f"[EMB] {g:7s} L={L:4d} windows={len(windows)} {sec:.1f}s peak={peak_gb:.2f}GB -> {out_h5}",
            flush=True,
        )
        if peak_gb > VRAM_CAP_GB:
            print(f"  [WARN] {g}: peak VRAM {peak_gb:.2f} GB exceeded {VRAM_CAP_GB} GB guardrail!", flush=True)

    qc["overall_peak_vram_gb"] = round(overall_peak, 3)
    qc_path.write_text(json.dumps(qc, indent=2), encoding="utf-8")
    print(f"[DONE] {len(genes)} genes processed; QC -> {qc_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
