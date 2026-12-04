#!/usr/bin/env python3
"""19_score_tier3.py — 给 Tier 3 的两个体外数据集打 ESM-2 与 ProteinMPNN 分数。

为什么必须补这一步：主基准的冻结规则是「ESM-2 × ThermoMPNN（+ ProteinMPNN 对照）」。
如果 Tier 3 只有序列模型分数，就没法在体外体系上复现冻结的 C2/C4 级联——
那这个"外部验证轨"验证的就不是主基准的规则，而是另一套东西。

坐标陷阱（已实测）：
- **BglB**：数据集位置 N 对应 2JIE 链 A 的残基 **N+3**（78/78 一致率 1.000；不偏移只有 7.7%）。
- **SHP2**：数据集位置直接用全长 PTPN11（Q06124）编号，**偏移 0**（87/87 一致率 1.000）。

用法（esmfold_env）：
  bash scripts/with_gpu.sh python3 code/19_score_tier3.py --which all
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
RAW = HERE / "data" / "raw"
STRUCT = RAW / "structures"
TIER3 = HERE / "data" / "processed" / "tier3" / "tier3_paired.csv"
OUT = HERE / "results" / "scores"
MPNN_DIR = Path(os.environ.get("PROTEINMPNN_DIR", "third_party/ProteinMPNN"))
ALPHABET = "ACDEFGHIKLMNPQRSTVWYX"

SPEC = {
    "BglB": dict(pdb=RAW / "tier3" / "2JIE.pdb", chain="A", offset=3),
    "SHP2": dict(pdb=STRUCT / "AF-Q06124-F1-model_v6.pdb", chain="A", offset=0),
}


def seq_from_pdb(p: Path, chain: str | None = None) -> dict[int, str]:
    AA3 = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E",
           "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F",
           "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V"}
    out: dict[int, str] = {}
    for line in p.read_text().splitlines():
        if line.startswith("ATOM") and line[12:16].strip() == "CA":
            if chain and line[21] != chain:
                continue
            out.setdefault(int(line[22:26]), AA3.get(line[17:20].strip(), "X"))
    return out


def load_variants(gene: str) -> list[dict]:
    return [r for r in csv.DictReader(open(TIER3)) if r["dataset"] == gene]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", default="all", choices=["all", "esm2", "mpnn"])
    ap.add_argument("--genes", nargs="*", default=list(SPEC))
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--n-seq", type=int, default=10)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    if args.which in ("all", "esm2"):
        import torch
        from transformers import AutoModelForMaskedLM, AutoTokenizer
        import esm as fair_esm
        ckpt = HERE / "data" / "models" / "esm2_t33_650M_UR50D.pt"
        _o = torch.load
        import functools
        try:
            import argparse as _ap
            torch.serialization.add_safe_globals([_ap.Namespace])
        except Exception:
            torch.load = functools.partial(_o, weights_only=False)
        model, alphabet = fair_esm.pretrained.load_model_and_alphabet_local(str(ckpt))
        model = model.half().cuda().eval()
        mask_idx = alphabet.mask_idx
        aa_idx = {a: alphabet.get_idx(a) for a in "ACDEFGHIKLMNPQRSTVWY"}
        t0 = time.time()
        for gene in args.genes:
            spec = SPEC[gene]
            outp = OUT / f"esm2_650m_{gene}.csv"
            if outp.exists():
                print(f"{gene}: ESM-2 已存在，跳过", flush=True)
                continue
            seqd = seq_from_pdb(spec["pdb"], spec["chain"])
            seq = "".join(seqd[k] for k in sorted(seqd))
            by_pos: dict[int, dict[str, str]] = {}
            for r in load_variants(gene):
                by_pos.setdefault(int(r["pos"]), {})[r["mut"]] = r["variant"]
            toks = [alphabet.cls_idx] + alphabet.encode(seq) + [alphabet.eos_idx]
            pos_list = sorted(p for p, _ in by_pos.items() if 1 <= p <= len(seq))
            recs = []
            for i in range(0, len(pos_list), args.batch):
                chunk = pos_list[i:i + args.batch]
                t = torch.tensor([toks] * len(chunk), dtype=torch.long)
                for j, pos in enumerate(chunk):
                    t[j, pos] = mask_idx
                with torch.inference_mode():
                    out = model(t.cuda(), repr_layers=[], return_contacts=False)
                logp = torch.log_softmax(out["logits"].float(), dim=-1)
                for j, pos in enumerate(chunk):
                    row = logp[j, pos]
                    for mut, variant in by_pos[pos].items():
                        wt = variant[0]
                        recs.append(dict(variant=variant, pos=pos, wt=wt, mut=mut,
                                         score=float(row[aa_idx[mut]] - row[aa_idx[wt]])))
            with open(outp, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["variant", "pos", "wt", "mut", "score"])
                w.writeheader(); w.writerows(recs)
            print(f"{gene}: ESM-2 打分 {len(recs)} 条（{time.time()-t0:.0f}s）", flush=True)

    if args.which in ("all", "mpnn"):
        t0 = time.time()
        for gene in args.genes:
            spec = SPEC[gene]
            outp = OUT / f"mpnn_{gene}.csv"
            if outp.exists():
                print(f"{gene}: ProteinMPNN 已存在，跳过", flush=True)
                continue
            with tempfile.TemporaryDirectory() as td:
                subprocess.run([
                    "python",
                    str(MPNN_DIR / "protein_mpnn_run.py"),
                    "--pdb_path", str(spec["pdb"]), "--pdb_path_chains", spec["chain"],
                    "--out_folder", td, "--model_name", "v_48_020",
                    "--path_to_model_weights", str(MPNN_DIR / "vanilla_model_weights"),
                    "--conditional_probs_only", "1", "--num_seq_per_target", str(args.n_seq),
                    "--batch_size", "1", "--seed", "42", "--suppress_print", "1",
                ], check=True, capture_output=True, text=True)
                npz = Path(td) / "conditional_probs_only" / (spec["pdb"].stem + ".npz")
                mean_log_p = np.load(npz)["log_p"].mean(axis=0)
            L = mean_log_p.shape[0]
            recs = []
            for r in load_variants(gene):
                pos = int(r["pos"]) + spec["offset"]      # 数据集位置 → 结构位置
                if not (1 <= pos <= L):
                    continue
                wt, mut = r["wt"], r["mut"]
                if wt not in ALPHABET or mut not in ALPHABET:
                    continue
                recs.append(dict(variant=r["variant"], pos=pos, wt=wt, mut=mut,
                                 score=float(mean_log_p[pos - 1, ALPHABET.index(mut)]
                                             - mean_log_p[pos - 1, ALPHABET.index(wt)])))
            with open(outp, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["variant", "pos", "wt", "mut", "score"])
                w.writeheader(); w.writerows(recs)
            print(f"{gene}: ProteinMPNN 打分 {len(recs)} 条（{time.time()-t0:.0f}s）", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
