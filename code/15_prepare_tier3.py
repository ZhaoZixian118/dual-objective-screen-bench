#!/usr/bin/env python3
"""15_prepare_tier3.py — 把 Tier 3 两个数据集的原始表规范化成统一格式。

BglB（PLOS ONE 2017 S1）：列 `mutant, sequence_pos, tm, kcatkm`
SHP2（OSF SHP2_data.csv）：列 `MutantID, DiFMUP_kcat_over_KM_median_M-1s-1, CD_urea_delta_G_median`

统一输出列：dataset, variant, pos, wt, mut, stability, stability_kind, activity, activity_kind
**符号约定**：stability 统一成"越大越稳"
  - Tm（越大越稳）→ 直接用
  - ΔG_unfold（越负越稳）→ 取负

只保留三条都齐的行（单点错义 + 有稳定性 + 有活性），并报告丢弃原因。
"""
from __future__ import annotations

import csv
import re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
RAW = HERE / "data" / "raw" / "tier3"
OUT = HERE / "data" / "processed" / "tier3"
OUT.mkdir(parents=True, exist_ok=True)

SINGLE = re.compile(r"^([ACDEFGHIKLMNPQRSTVWY])(\d+)([ACDEFGHIKLMNPQRSTVWY])$")


def parse_mut(s: str):
    m = SINGLE.match((s or "").strip())
    return (m.group(1), int(m.group(2)), m.group(3)) if m else None


def num(v):
    try:
        f = float(v)
        return f if f == f else None
    except (TypeError, ValueError):
        return None


def load_bglb(path: Path) -> tuple[list[dict], Counter]:
    rows, drops = [], Counter()
    for r in csv.DictReader(open(path)):
        p = parse_mut(r.get("mutant", ""))
        if p is None:
            drops["non_single_or_parse"] += 1
            continue
        tm, kk = num(r.get("tm")), num(r.get("kcatkm"))
        if tm is None or kk is None:
            drops["missing_value"] += 1
            continue
        rows.append(dict(dataset="BglB", variant=f"{p[0]}{p[1]}{p[2]}", pos=p[1],
                         wt=p[0], mut=p[2],
                         stability=tm, stability_kind="Tm",
                         activity=kk, activity_kind="kcat/Km"))
    return rows, drops


def load_shp2(path: Path) -> tuple[list[dict], Counter]:
    rows, drops = [], Counter()
    for r in csv.DictReader(open(path)):
        mid = r.get("MutantID", "")
        if mid.strip().upper() == "WT":
            drops["WT"] += 1
            continue
        p = parse_mut(mid)
        if p is None:
            drops["non_single_or_parse"] += 1
            continue
        dg = num(r.get("CD_urea_delta_G_median"))
        kk = num(r.get("DiFMUP_kcat_over_KM_median_M-1s-1"))
        if dg is None or kk is None:
            drops["missing_value"] += 1
            continue
        rows.append(dict(dataset="SHP2", variant=f"{p[0]}{p[1]}{p[2]}", pos=p[1],
                         wt=p[0], mut=p[2],
                         # 符号由两端实测锚定（不是靠 ρ 的符号猜）：
                         #   ΔG 最负的 I282V (−2.75) → folded fraction 0.99（最稳）
                         #   ΔG 最正的 R501K (+1.81) → folded fraction 0.04（最不稳）
                         # → 该列是**折叠自由能**，越负越稳。故 stability = −ΔG。
                         # （曾一度按"ρ=−1 且正向更稳"改成 +ΔG，导致三个模型与稳定性全部呈 −0.6 负相关，
                         #   才回头发现方向搞反。教训：ρ 只给单调性，方向必须用两端锚点确认。）
                         stability=-dg, stability_kind="folding_dG(negative=stable)",
                         activity=kk, activity_kind="kcat/Km"))
    return rows, drops


def main() -> int:
    allrows = []
    for name, fn in (("BglB_PLOSONE2017_S1.csv", load_bglb), ("SHP2_data.csv", load_shp2)):
        p = RAW / name
        if not p.exists():
            print(f"缺文件：{p}")
            continue
        rows, drops = fn(p)
        allrows += rows
        print(f"{name}: 保留 {len(rows)} 条；丢弃 {dict(drops)}")

    with open(OUT / "tier3_paired.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["dataset", "variant", "pos", "wt", "mut",
                                          "stability", "stability_kind",
                                          "activity", "activity_kind"])
        w.writeheader()
        w.writerows(allrows)

    by_ds = Counter(r["dataset"] for r in allrows)
    print(f"\n合计 {len(allrows)} 条 → {OUT/'tier3_paired.csv'}")
    for d, n in by_ds.items():
        sub = [r for r in allrows if r["dataset"] == d]
        print(f"  {d}: {n} 条，位点 {min(r['pos'] for r in sub)}–{max(r['pos'] for r in sub)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
