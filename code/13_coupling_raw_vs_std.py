#!/usr/bin/env python3
"""13_coupling_raw_vs_std.py — 标准化 vs 未标准化的双目标耦合度对比。

目的：检验 Tier 2 里"丰度与通路活性系统性负耦合"是**生物学**还是**标准化引入的技术假象**。

判据（PREREG §2c，三条一起看，缺一不可）：
1. 符号是否翻正；
2. 绝对值是否也变——若翻正后只剩 ~0.05，说明标准化把噪声放大成了"负耦合"（第三种情况）；
3. 每酶交集数——若 <500，本检验不成立，如实写"无法区分"。

输入：
- 标准化：data/processed/paired/T2_<gene>.csv（主基准用）
- 未标准化：data/raw/mavedb/scores/T2raw_<gene>_{abundance,activity}.csv
输出：results/coupling_raw_vs_std.csv
"""
from __future__ import annotations

import csv
import importlib.util
import sys
from pathlib import Path

from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent.parent
PROC = HERE / "data" / "processed" / "paired"
RAW = HERE / "data" / "raw" / "mavedb" / "scores"
RES = HERE / "results"

# 复用 03 的 hgvs 解析（含剥基因前缀的逻辑），避免两套解析器行为不一致
spec = importlib.util.spec_from_file_location("pair03", HERE / "code" / "03_pair_variants.py")
pair03 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pair03)


def load_raw(path: Path) -> dict[str, float]:
    out = {}
    if not path.exists():
        return out
    for r in csv.DictReader(open(path)):
        key, _ = pair03.parse_hgvs_pro(r.get("hgvs_pro", ""))
        if key is None:
            continue
        try:
            out[key] = float(r["score"])
        except (TypeError, ValueError):
            continue
    return out


def main() -> int:
    rows = []
    genes = sorted({p.stem.split("_", 1)[1] for p in PROC.glob("T2_*.csv")})
    for gene in genes:
        raw_a = load_raw(RAW / f"T2raw_{gene}_abundance.csv")
        raw_c = load_raw(RAW / f"T2raw_{gene}_activity.csv")
        if not raw_a or not raw_c:
            rows.append(dict(gene=gene, status="raw_missing"))
            continue
        inter = sorted(set(raw_a) & set(raw_c))
        std = {r["variant"]: (float(r["score_abundance"]), float(r["score_activity"]))
               for r in csv.DictReader(open(PROC / f"T2_{gene}.csv"))}
        std_common = [k for k in inter if k in std]
        rho_raw = rho_std = float("nan")
        if len(inter) >= 50:
            rho_raw = float(spearmanr([raw_a[k] for k in inter],
                                      [raw_c[k] for k in inter])[0])
        if len(std_common) >= 50:
            rho_std = float(spearmanr([std[k][0] for k in std_common],
                                      [std[k][1] for k in std_common])[0])
        flip = (rho_raw > 0) != (rho_std > 0) if (rho_raw == rho_raw and rho_std == rho_std) else None
        rows.append(dict(gene=gene, status="ok", n_raw_intersect=len(inter),
                         n_std_intersect=len(std_common),
                         rho_raw=round(rho_raw, 4) if rho_raw == rho_raw else "",
                         rho_std=round(rho_std, 4) if rho_std == rho_std else "",
                         sign_flip=("yes" if flip else ("no" if flip is False else "")),
                         abs_shift=round(abs(rho_raw) - abs(rho_std), 4)
                         if (rho_raw == rho_raw and rho_std == rho_std) else "",
                         usable=("yes" if len(inter) >= 500 else "no_<500")))

    with open(RES / "coupling_raw_vs_std.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    ok = [r for r in rows if r["status"] == "ok"]
    print(f"{'gene':8s} {'n_raw':>7s} {'n_std':>7s} {'rho_raw':>8s} {'rho_std':>8s} {'翻转':>5s} {'可用':>6s}")
    for r in ok:
        print(f"{r['gene']:8s} {r['n_raw_intersect']:>7d} {r['n_std_intersect']:>7d} "
              f"{str(r['rho_raw']):>8s} {str(r['rho_std']):>8s} {r['sign_flip']:>5s} {r['usable']:>6s}")
    usable = [r for r in ok if r["usable"] == "yes"]
    flips = [r for r in usable if r["sign_flip"] == "yes"]
    print(f"\n可做检验的酶：{len(usable)}/{len(ok)}（每酶原始交集 ≥500）")
    print(f"其中符号翻转：{len(flips)} 个 → {[r['gene'] for r in flips]}")
    both = [r for r in usable if r["rho_raw"] not in ("", None) and r["rho_std"] not in ("", None)]
    if both:
        import statistics
        print(f"可直接对比的酶 {len(both)} 个："
              f"中位 |rho_raw| = {statistics.median(abs(float(r['rho_raw'])) for r in both):.3f}；"
              f"中位 |rho_std| = {statistics.median(abs(float(r['rho_std'])) for r in both):.3f}；"
              f"最大 |Δ| = {max(abs(float(r['abs_shift'])) for r in both):.4f}")
    no_std = [r["gene"] for r in usable if r["rho_std"] in ("", None)]
    if no_std:
        print(f"⚠ 标准化版本与原始版本交集不足、无法对比：{no_std}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
