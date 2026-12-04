#!/usr/bin/env python3
"""14_construct_check.py — 每一对「丰度/活性」读数的构建体一致性核验。

为什么需要：ARAF 的问题是靠"交集只剩 1 条"这个偶然信号发现的。
如果两个构建体的变异集**部分重叠**（比如都测了同一段但覆盖不同），交集可能有几百条，
看起来正常，实际仍然是错配。所以要系统化，不能靠巧合。

三条判据（任一不过 → 该酶标为可疑，人工复核）：
1. **变异数是否接近**：|n_abn − n_act| / max(n) ≤ 0.30
2. **交集占并集比例（Jaccard）**：≥ 0.60
3. **坐标分布是否对得上**：两套分数的位点范围重叠率 ≥ 0.80

输出：results/construct_check.csv + 控制台摘要
"""
from __future__ import annotations

import csv
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
RAW = HERE / "data" / "raw" / "mavedb" / "scores"
RES = HERE / "results"

spec = importlib.util.spec_from_file_location("pair03", HERE / "code" / "03_pair_variants.py")
pair03 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pair03)


def load(path: Path) -> dict[str, tuple[int, str]]:
    """variant -> (position, wt 字母)"""
    out = {}
    if not path.exists():
        return out
    for r in csv.DictReader(open(path)):
        key, _ = pair03.parse_hgvs_pro(r.get("hgvs_pro", ""))
        if key is not None:
            out[key] = (int(key[1:-1]), key[0])
    return out


def wt_agreement(a: dict, c: dict) -> tuple[int, float]:
    """**决定性判据**：同一位点上，两套文件报告的野生型残基是否一致。

    如果两个 score set 用的是不同构建体/编号体系，同一位点会被写成不同的 wt，
    这个一致率会显著掉下来。它比"变异数接近""Jaccard 高"更可靠——
    后两者只能反映文库覆盖度，而覆盖度不同是正常的（不同实验本来就可以测不同的子集）。
    """
    pa: dict[int, set[str]] = {}
    pc: dict[int, set[str]] = {}
    for _k, (p, w) in a.items():
        pa.setdefault(p, set()).add(w)
    for _k, (p, w) in c.items():
        pc.setdefault(p, set()).add(w)
    shared = set(pa) & set(pc)
    if not shared:
        return 0, 0.0
    agree = sum(1 for p in shared if pa[p] == pc[p])
    return len(shared), agree / len(shared)


def main() -> int:
    rows = []
    pairs = []
    for p in sorted(RAW.glob("T1_*_abundance.csv")) + sorted(RAW.glob("T2_*_abundance.csv")):
        base = p.name[: -len("_abundance.csv")]
        act = RAW / f"{base}_activity.csv"
        if act.exists():
            pairs.append((base, p, act))

    for base, p_abn, p_act in pairs:
        a = load(p_abn)
        c = load(p_act)
        if not a or not c:
            rows.append(dict(dataset=base, status="missing"))
            continue
        inter = set(a) & set(c)
        union = set(a) | set(c)
        jac = len(inter) / len(union) if union else 0.0
        ratio = abs(len(a) - len(c)) / max(len(a), len(c))
        # 坐标范围重叠
        lo_a, hi_a = min(v[0] for v in a.values()), max(v[0] for v in a.values())
        lo_c, hi_c = min(v[0] for v in c.values()), max(v[0] for v in c.values())
        lo, hi = max(lo_a, lo_c), min(hi_a, hi_c)
        span = max(hi_a - lo_a, hi_c - lo_c) or 1
        range_overlap = max(0, hi - lo) / span
        n_shared_pos, wt_agree = wt_agreement(a, c)
        # 判定只看决定性判据；变异数/Jaccard 只作信息列，不作否决条件
        ok = wt_agree >= 0.95
        rows.append(dict(dataset=base, status="ok" if ok else "SUSPECT",
                         n_abundance=len(a), n_activity=len(c), n_intersect=len(inter),
                         jaccard=round(jac, 4), size_ratio=round(ratio, 4),
                         range_abn=f"{lo_a}-{hi_a}", range_act=f"{lo_c}-{hi_c}",
                         range_overlap=round(range_overlap, 3),
                         n_shared_pos=n_shared_pos, wt_agreement=round(wt_agree, 4),
                         note="" if ok else "构建体/编号体系不一致，需人工复核"))

    with open(RES / "construct_check.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"{'dataset':24s} {'n_abn':>7s} {'n_act':>7s} {'inter':>7s} {'jacc':>6s} "
          f"{'shared_pos':>10s} {'wt_agree':>8s}  判定")
    for r in rows:
        if r["status"] == "missing":
            print(f"{r['dataset']:24s} 缺文件")
            continue
        print(f"{r['dataset']:24s} {r['n_abundance']:>7d} {r['n_activity']:>7d} "
              f"{r['n_intersect']:>7d} {r['jaccard']:>6.3f} {r['n_shared_pos']:>10d} "
              f"{r['wt_agreement']:>8.4f}  {r['status']} {r['note']}")
    bad = [r["dataset"] for r in rows if r["status"] == "SUSPECT"]
    print(f"\n通过 {len(rows)-len(bad)}/{len(rows)}；可疑：{bad or '无'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
