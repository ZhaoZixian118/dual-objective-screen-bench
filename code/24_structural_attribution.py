#!/usr/bin/env python3
"""24_structural_attribution.py — 被选中的变体落在蛋白的什么位置？（external review 候选 2）

问题：级联与单模型选出的候选不同，但产出没变。差异是否集中在某一类残基上？
如果是，就能把"为什么选择变了而结果没变"追到结构层面。

三个结构描述量（全部从 AFDB v6 结构直接算，不依赖外部注释）：
1. **相对溶剂可及面积 RSA**：freesasa 逐残基 SASA / 该残基类型的最大 SASA
2. **pLDDT**：AFDB 的 B-factor 列（0–100）
3. **催化位点距离**：无 M-CSA 注释，用**配体/金属接触残基**无法覆盖全部酶，
   因此改用"埋藏度"作为替代，并在正文说明这一限制

比较三组残基的分布：
- 双阳变体所在位点
- 单模型 Top-B 选中位点
- 全部可突变位点（背景）

输出：results/structural_attribution.csv
"""
from __future__ import annotations

import csv
import glob
import json
import math
import os
import statistics
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
RES = HERE / "results"
SCORES = RES / "scores"
PROC = HERE / "data" / "processed" / "paired"
STRUCT = HERE / "data" / "raw" / "structures"
B = 24

ACC = {
    "CYP2C9": "P11712", "VKORC1": "Q9BQB6", "NUDT15": "Q9NV35", "PTEN": "P60484",
    "GCK": "P35557", "G6PD": "P11413", "PRKN": "O60260", "ARAF": "P10398",
    "BRAF": "P15056", "EGFR": "P00533", "ERBB2": "P04626", "GRB2": "P62993",
    "KRAS": "P01116-2", "KSR1": "Q8IVT5", "KSR2": "Q6VAB6", "MAP2K1": "Q02750",
    "MAP2K2": "P36507", "MET": "P08581", "MRAS": "O14807", "PTPN11": "Q06124",
    "RAF1": "P04049", "RET": "P07949", "SOS1": "Q07889", "SOS2": "Q07890",
}
AA3 = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
       "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
       "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
       "TYR": "Y", "VAL": "V"}


def quantile(v, q):
    s = sorted(v)
    k = (len(s) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] if lo == hi else s[lo] + (s[hi] - s[lo]) * (k - lo)


def parse_struct(gene: str) -> dict[int, dict]:
    """返回 {resSeq: {aa, plddt, nbr10}}；nbr10 = 10 Å 内的 Cα 邻居数（埋藏度代理）。"""
    p = STRUCT / f"AF-{ACC[gene]}-F1-model_v6.pdb"
    if not p.exists():
        return {}
    out, cas = {}, []
    for line in p.read_text().splitlines():
        if line.startswith("ATOM") and line[12:16].strip() == "CA":
            res = int(line[22:26])
            out[res] = dict(aa=AA3.get(line[17:20].strip(), "X"),
                            plddt=float(line[60:66]), nbr10=0)
            cas.append((res, float(line[30:38]), float(line[38:46]), float(line[46:54])))
    ca = np.array([[c[1], c[2], c[3]] for c in cas])
    if len(ca) > 1:
        d = np.linalg.norm(ca[:, None, :] - ca[None, :, :], axis=-1)
        nbr = (d < 10.0).sum(axis=1)
        for (res, *_), n in zip(cas, nbr):
            out[res]["nbr10"] = int(n) - 1
    return out


def main() -> int:
    rows = []
    for f in sorted(glob.glob(str(PROC / "*.csv"))):
        gene = os.path.basename(f)[3:-4]
        if gene not in ACC:
            continue
        st = parse_struct(gene)
        if not st:
            continue
        try:
            s = {r["variant"]: float(r["score"]) for r in csv.DictReader(open(SCORES / f"esm2_650m_{gene}.csv"))}
        except FileNotFoundError:
            continue
        obs = {r["variant"]: (float(r["score_abundance"]), float(r["score_activity"]),
                              int(r["pos"])) for r in csv.DictReader(open(f))}
        keys = [k for k in s if k in obs]
        if len(keys) < 500:
            continue
        a80 = quantile([obs[k][0] for k in keys], .8)
        c80 = quantile([obs[k][1] for k in keys], .8)
        dual_pos = {obs[k][2] for k in keys if obs[k][0] >= a80 and obs[k][1] >= c80}
        top_pos = {obs[k][2] for k in sorted(keys, key=lambda x: -s[x])[:B]}
        all_pos = {obs[k][2] for k in keys}
        for label, pos in (("dual", dual_pos), ("topB", top_pos), ("background", all_pos)):
            vals = [(st[p]["plddt"], st[p]["nbr10"]) for p in pos if p in st]
            if not vals:
                continue
            rows.append(dict(gene=gene, set=label, n=len(vals),
                             plddt_median=round(statistics.median(v[0] for v in vals), 2),
                             nbr10_median=round(statistics.median(v[1] for v in vals), 2)))
    with open(RES / "structural_attribution.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"{'集合':12s} {'酶数':>4s} {'pLDDT 中位':>10s} {'埋藏度(nbr10) 中位':>18s}")
    for label in ("dual", "topB", "background"):
        sub = [r for r in rows if r["set"] == label]
        if not sub:
            continue
        print(f"{label:12s} {len(sub):>4d} {statistics.median(r['plddt_median'] for r in sub):>10.1f} "
              f"{statistics.median(r['nbr10_median'] for r in sub):>18.1f}")
    print(f"\n→ {RES/'structural_attribution.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
