#!/usr/bin/env python3
"""10_score_mpnn.py — 用 ProteinMPNN 的 --conditional_probs_only 给单点突变打分。

协议（见 PREREG §4b）：
  固定 WT 骨架 + 其余全部 WT 残基，取 logP(mut) − logP(wt)。
  ProteinMPNN 是随机顺序自回归解码器，同一位点在不同解码顺序下概率不同，
  所以跑 num_seq_per_target 次取平均（默认 10），消除解码顺序方差。

输入：data/raw/structures/AF-<ACC>-F1-model_v6.pdb（单链 A）+ data/processed/paired/*.csv
输出：results/scores/mpnn_<GENE>.csv（variant,pos,wt,mut,score）

用法：
  bash scripts/with_gpu.sh python3 code/10_score_mpnn.py --genes VKORC1 CYP2C9
"""
from __future__ import annotations

import os

import argparse
import csv
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
PROC = HERE / "data" / "processed" / "paired"
STRUCT = HERE / "data" / "raw" / "structures"
OUT = HERE / "results" / "scores"
MPNN_DIR = Path(os.environ.get("PROTEINMPNN_DIR", "third_party/ProteinMPNN"))
ALPHABET = "ACDEFGHIKLMNPQRSTVWYX"

ACC = {
    "CYP2C9": "P11712", "VKORC1": "Q9BQB6", "NUDT15": "Q9NV35", "PTEN": "P60484",
    "GCK": "P35557", "G6PD": "P11413", "PRKN": "O60260",
    "ARAF": "P10398", "BRAF": "P15056", "EGFR": "P00533", "ERBB2": "P04626",
    "GRB2": "P62993", "KRAS": "P01116-2", "KSR1": "Q8IVT5", "KSR2": "Q6VAB6",
    "MAP2K1": "Q02750", "MAP2K2": "P36507", "MET": "P08581", "MRAS": "O14807",
    "PTPN11": "Q06124", "RAF1": "P04049", "RET": "P07949", "SOS1": "Q07889",
    "SOS2": "Q07890",
}


def run_mpnn(pdb: Path, workdir: Path, n_seq: int, seed: int) -> Path:
    cmd = [
        "python",
        str(MPNN_DIR / "protein_mpnn_run.py"),
        "--pdb_path", str(pdb),
        "--pdb_path_chains", "A",
        "--out_folder", str(workdir),
        "--model_name", "v_48_020",
        "--path_to_model_weights", str(MPNN_DIR / "vanilla_model_weights"),
        "--conditional_probs_only", "1",
        "--num_seq_per_target", str(n_seq),
        "--batch_size", "1",
        "--seed", str(seed),
        "--suppress_print", "1",
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    npz = workdir / "conditional_probs_only" / (pdb.stem + ".npz")
    if not npz.exists():
        raise RuntimeError(f"ProteinMPNN 未产出 {npz}")
    return npz


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--genes", nargs="*", default=None)
    ap.add_argument("--n-seq", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default=str(OUT))
    args = ap.parse_args()
    outdir = Path(args.out_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    genes = args.genes or list(ACC)
    t0 = time.time()
    for gene in genes:
        outp = outdir / f"mpnn_{gene}.csv"
        if outp.exists():
            print(f"{gene}: 已存在，跳过", flush=True)
            continue
        paired = next((PROC / f"{t}_{gene}.csv" for t in ("T1", "T2")
                       if (PROC / f"{t}_{gene}.csv").exists()), None)
        if paired is None:
            print(f"{gene}: 无配对数据，跳过", flush=True)
            continue
        pdb = STRUCT / f"AF-{ACC[gene]}-F1-model_v6.pdb"
        if not pdb.exists():
            print(f"{gene}: 缺结构 {pdb.name}，跳过", flush=True)
            continue
        rows = list(csv.DictReader(open(paired)))
        with tempfile.TemporaryDirectory() as td:
            npz = run_mpnn(pdb, Path(td), args.n_seq, args.seed)
            d = np.load(npz)
            log_p = d["log_p"]                       # [n_seq, L, 21]
            mean_log_p = log_p.mean(axis=0)          # 消除解码顺序方差
        L = mean_log_p.shape[0]
        recs, skipped = [], 0
        for r in rows:
            pos = int(r["pos"])
            if not (1 <= pos <= L):
                skipped += 1
                continue
            wt, mut = r["wt"], r["mut"]
            if wt not in ALPHABET or mut not in ALPHABET:
                skipped += 1
                continue
            recs.append(dict(variant=r["variant"], pos=pos, wt=wt, mut=mut,
                             score=float(mean_log_p[pos - 1, ALPHABET.index(mut)]
                                         - mean_log_p[pos - 1, ALPHABET.index(wt)])))
        with open(outp, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["variant", "pos", "wt", "mut", "score"])
            w.writeheader()
            w.writerows(recs)
        print(f"{gene}: L={L} 打分 {len(recs)} 条（越界/异常跳过 {skipped}） "
              f"({time.time() - t0:.0f}s 累计)", flush=True)
    print(f"总耗时 {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
