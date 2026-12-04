#!/usr/bin/env python3
"""05_fetch_structures.py — 下载 AFDB v6 结构并用「实测 WT 残基」验证坐标一致。

为什么这么做：MaveDB 的突变编号是相对某个转录本/构建体的，AFDB 的编号是相对 UniProt 的。
两者错位会静默地毁掉全部打分（不报错、分数照出）。这里用配对数据里已知的 wt 残基
逐位比对结构序列，把错位变成可见的数字。

输出：
- data/raw/structures/AF-<ACC>-F1-model_v6.pdb
- data/processed/structure_check.csv  （每个酶：比对位点数、一致率、最大突变位置、结构长度）
"""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent.parent
STRUCT = HERE / "data" / "raw" / "structures"
PROC = HERE / "data" / "processed"
STRUCT.mkdir(parents=True, exist_ok=True)
S = requests.Session()
S.headers.update({"User-Agent": "screenbench/0.1"})

# 基因 -> UniProt（由 UniProt REST 按 gene_exact + reviewed 解析，人工核对过长度的为准）
ACC = {
    "CYP2C9": "P11712", "VKORC1": "Q9BQB6", "NUDT15": "Q9NV35", "PTEN": "P60484",
    "GCK": "P35557", "G6PD": "P11413", "PRKN": "O60260",
    "ARAF": "P10398", "BRAF": "P15056", "EGFR": "P00533", "ERBB2": "P04626",
    "GRB2": "P62993", "KRAS": "P01116", "KSR1": "Q8IVT5", "KSR2": "Q6VAB6",
    "MAP2K1": "Q02750", "MAP2K2": "P36507", "MET": "P08581", "MRAS": "O14807",
    "PTPN11": "Q06124", "RAF1": "P04049", "RET": "P07949", "SOS1": "Q07889",
    "SOS2": "Q07890",
}
AA3TO1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E",
    "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F",
    "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}


def fetch(acc: str, tries: int = 4) -> Path | None:
    """按 accession 取 AFDB v6 模型。acc 可以是 P01116 也可以是 P01116-2（isoform）。"""
    out = STRUCT / f"AF-{acc}-F1-model_v6.pdb"
    if out.exists() and out.stat().st_size > 1000:
        return out
    url = f"https://alphafold.ebi.ac.uk/files/AF-{acc}-F1-model_v6.pdb"
    for i in range(tries):
        try:
            r = S.get(url, timeout=120)
            if r.status_code == 200 and len(r.content) > 1000:
                out.write_bytes(r.content)
                return out
        except Exception as e:  # noqa: BLE001
            print(f"  {acc} try {i+1}: {type(e).__name__}")
        time.sleep(2 * (i + 1))
    return None


def pick_isomer(gene: str, acc: str) -> tuple[str, Path, dict[int, str]]:
    """在 canonical 与 -2/-3 isoform 里选 WT 残基一致率最高的那个。

    KRAS 就是栽在这上面：MaveDB 的 target 是 isoform 2B（P01116-2，188 aa），
    而 AFDB 的 P01116 是 isoform 2A（189 aa），两者从第 151 位起全部不同。
    只看「下载成功」会静默拿到一个错的结构。
    """
    paired = PROC / "paired" / f"T1_{gene}.csv"
    if not paired.exists():
        paired = PROC / "paired" / f"T2_{gene}.csv"
    obs = []
    with open(paired) as f:
        for r in csv.DictReader(f):
            obs.append((int(r["pos"]), r["wt"]))
    best = None
    for cand in (acc, f"{acc}-2", f"{acc}-3"):
        p = fetch(cand)
        if p is None:
            continue
        s = seq_from_pdb(p)
        ok = sum(1 for pos, wt in obs if s.get(pos) == wt)
        ident = ok / len(obs) if obs else 0
        if best is None or ident > best[3]:
            best = (cand, p, s, ident, ok)
        if ident >= 0.999:
            break
    if best is None:
        raise SystemExit(f"{gene}: 所有 AFDB 候选都下载失败")
    cand, p, s, ident, ok = best
    return cand, p, s, dict(identity=round(ident, 4), n_match=ok, n_checked=len(obs))


def seq_from_pdb(p: Path) -> dict[int, str]:
    """取第一条链的 CA 残基序列（resSeq -> 一字母）。"""
    seq: dict[int, str] = {}
    for line in p.read_text().splitlines():
        if line.startswith("ATOM") and line[12:16].strip() == "CA":
            seq.setdefault(int(line[22:26]), AA3TO1.get(line[17:20].strip(), "X"))
    return seq


def main() -> int:
    rows = []
    for gene, acc in ACC.items():
        paired = PROC / "paired" / f"T1_{gene}.csv"
        if not paired.exists():
            paired = PROC / "paired" / f"T2_{gene}.csv"
        if not paired.exists():
            print(f"{gene}: 无配对文件，跳过")
            continue
        p = fetch(acc)
        if p is None:
            rows.append(dict(gene=gene, uniprot=acc, status="download_failed"))
            print(f"{gene:7s} 下载失败")
            continue
        acc_used, p, s, chk = pick_isomer(gene, acc)
        tot = chk["n_checked"]; ok = chk["n_match"]; ident = chk["identity"]
        maxpos = 0
        out_of_range = 0
        with open(paired) as f:
            for r in csv.DictReader(f):
                pos = int(r["pos"])
                maxpos = max(maxpos, pos)
                if pos > len(s):
                    out_of_range += 1
        rows.append(dict(gene=gene, uniprot=acc_used, status="ok", struct_len=len(s),
                         max_mut_pos=maxpos, n_checked=tot, n_match=ok,
                         identity=ident, out_of_range=out_of_range,
                         pdb=str(p.relative_to(HERE))))
        flag = "OK " if ident >= 0.95 else "!! "
        print(f"{flag}{gene:7s} {acc_used:10s} len={len(s):5d} maxpos={maxpos:5d} "
              f"wt 一致率={ident:.4f} ({ok}/{tot}) 越界位置={out_of_range}")
    with open(PROC / "structure_check.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["gene"])
        w.writeheader()
        w.writerows(rows)
    bad = [r["gene"] for r in rows if r.get("status") != "ok" or r.get("identity", 0) < 0.95]
    warn = [r["gene"] for r in rows if r.get("status") == "ok" and 0.95 <= r.get("identity", 0) < 0.98]
    print(f"\n一致率 <95%（中止该蛋白）：{bad or '无'}")
    print(f"95%–98%（警告，需人工确认是否局部 isoform 差异）：{warn or '无'}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
