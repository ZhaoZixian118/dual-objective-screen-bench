#!/usr/bin/env python3
"""12_validate_scores.py — 每个模型 × 每个酶的方向校验。

为什么要这一步：模型"跑通"和"跑对"是两件事。一个管道错误（位点错位、符号反了、
索引 0/1 混用）照样会给出一个"看起来合理"的相关系数。只有拿一个**已知方向**的关系去验，
才抓得住。

已知方向（先验，不是从数据里挑的）：
- 稳定性类模型（ThermoMPNN、ProteinMPNN、ESM-2 的似然）应当与**丰度**相关性高于与**活性**的相关性
- 若某酶上 MPNN/ESM-2 与活性的相关高于丰度，单列出来查，不混进总体

输出：
- results/score_validation.csv   每行一个 (model, gene)：rho_abn, rho_act, 方向标记
- 控制台摘要：异常酶清单
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent.parent
PROC = HERE / "data" / "processed" / "paired"
RES = HERE / "results"
DOMAINS = HERE / "data" / "raw" / "uniprot_domains.json"


def load_domains() -> dict[str, list[tuple[int, int]]]:
    """{gene: [(start, end), ...]}，来自 UniProt 的 Domain/Region/Repeat 注释。

    多结构域蛋白上算整体 Spearman 会把"域间组成差异"误当成"模型相关性"——
    MET 的整体 −0.102 就是域间差异造出来的，域内其实都在零附近。
    """
    if not DOMAINS.exists():
        return {}
    raw = json.loads(DOMAINS.read_text())
    out = {}
    for gene, d in raw.items():
        segs = sorted({(int(x[1]), int(x[2])) for x in d.get("domains", [])})
        if segs:
            out[gene] = segs
    return out


def load_obs(gene: str) -> dict[str, tuple[float, float]]:
    for tier in ("T1", "T2"):
        p = PROC / f"{tier}_{gene}.csv"
        if p.exists():
            return {r["variant"]: (float(r["score_abundance"]), float(r["score_activity"]))
                    for r in csv.DictReader(open(p))}
    return {}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores-dir", default=str(RES / "scores"))
    ap.add_argument("--out", default=str(RES / "score_validation.csv"))
    args = ap.parse_args()
    sdir = Path(args.scores_dir)

    domains = load_domains()
    rows = []
    for f in sorted(sdir.glob("*.csv")):
        model, _, gene = f.stem.rpartition("_")
        if not model or not gene:
            continue
        obs = load_obs(gene)
        if not obs:
            continue
        sc = {r["variant"]: float(r["score"]) for r in csv.DictReader(open(f))}
        keys = [k for k in sc if k in obs]
        if len(keys) < 100:
            continue
        a = [sc[k] for k in keys]
        abn = [obs[k][0] for k in keys]
        act = [obs[k][1] for k in keys]
        r_abn, p_abn = spearmanr(a, abn)
        r_act, p_act = spearmanr(a, act)
        # 两个读数本身的相关：如果丰度与活性高度相关，任何模型都会对两者都相关，
        # 方向差个 0.01 属于噪声，不该报"异常"。阈值取 0.05。
        r_aa, _ = spearmanr(abn, act)
        # 分域相关：只在注释域内算，取中位；每域至少 50 条
        dom_rhos = []
        for (lo, hi) in domains.get(gene, []):
            sub = [(a[i], abn[i]) for i in range(len(keys))
                   if lo <= int(keys[i][1:-1]) <= hi]
            if len(sub) >= 50:
                rr = spearmanr([x[0] for x in sub], [x[1] for x in sub])[0]
                if rr == rr:
                    dom_rhos.append(float(rr))
        dom_med = statistics.median(dom_rhos) if dom_rhos else float("nan")
        # 取"变异数最多的那个注释域"的相关（通常是催化域/主结构域）。
        # 中位数会被一堆小片段拉偏（EGFR 整体 0.387 却因多数小片段相关低被判无信号），
        # 所以判定用"最大域"，中位数只作参考列。
        best_r, best_n = float("nan"), 0
        for (lo, hi) in domains.get(gene, []):
            sub = [(a[i], abn[i]) for i in range(len(keys)) if lo <= int(keys[i][1:-1]) <= hi]
            if len(sub) >= 50:
                rr = spearmanr([x[0] for x in sub], [x[1] for x in sub])[0]
                if rr == rr and len(sub) > best_n:
                    best_r, best_n = float(rr), len(sub)
        is_multi = best_n > 0
        flag = ""
        # 三类要分开：
        #   NO_SIGNAL  —— 与丰度几乎不相关（|rho|<0.10）：模型在该蛋白上无信息，
        #                 属适用边界，不是 bug；级联里要单独处理
        #   REVERSED   —— 与活性相关明显高于与丰度（差 >0.05）：需要查是否坐标/符号错
        #   WEAK       —— 有信号但偏弱（0.10–0.20）
        # 多结构域蛋白用"域内相关中位"判定；单域用整体值
        # 判定仍用整体 ρ；域内值只作补充。
        # 理由：UniProt 的域注释并不总是完整（KRAS 只标了 166-185 的 hypervariable region，
        # 真正的 Ras 域没被标出来），拿"最大注释域"当判据会把小片段当主域，反而制造假阳性。
        judge = float(r_abn)
        domain_discrepancy = (best_r == best_r and abs(abs(float(r_abn)) - abs(best_r)) > 0.15)
        if model.startswith(("thermompnn", "mpnn", "esm2")):
            if abs(judge) < 0.10:
                flag = "NO_SIGNAL"
            elif (r_act - r_abn) > 0.05:
                flag = "REVERSED"
            elif abs(r_abn) < 0.20:
                flag = "WEAK"
        rows.append(dict(model=model, gene=gene, n=len(keys),
                         rho_abundance=round(float(r_abn), 4), p_abundance=float(p_abn),
                         rho_activity=round(float(r_act), 4), p_activity=float(p_act),
                         rho_abn_act=round(float(r_aa), 4),
                         n_domains=len(dom_rhos),
                         rho_domain_median=round(dom_med, 4) if dom_med == dom_med else "",
                         rho_largest_domain=round(best_r, 4) if best_r == best_r else "",
                         n_largest_domain=best_n,
                         judge_by="overall",
                         domain_discrepancy=("yes" if domain_discrepancy else ""),
                         delta=round(float(r_abn - r_act), 4), flag=flag))

    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    if rows:
        by_model = {}
        for r in rows:
            by_model.setdefault(r["model"], []).append(r)
        print(f"{'model':14s} {'n_enzymes':>9s} {'rho_abn 中位':>12s} {'rho_act 中位':>12s} {'异常数':>6s}")
        for m, rs in sorted(by_model.items()):
            med_a = statistics.median(r["rho_abundance"] for r in rs)
            med_c = statistics.median(r["rho_activity"] for r in rs)
            n_bad = sum(1 for r in rs if r["flag"])
            print(f"{m:14s} {len(rs):>9d} {med_a:>12.3f} {med_c:>12.3f} {n_bad:>6d}")
        for tag, label in (("NO_SIGNAL", "无信号（|ρ_abn|<0.10，属适用边界，需在级联里单独处理）"),
                           ("REVERSED", "方向可疑（活性相关明显高于丰度，需查坐标/符号）"),
                           ("WEAK", "信号偏弱（0.10≤|ρ_abn|<0.20）")):
            sub = [r for r in rows if r["flag"] == tag]
            if sub:
                print(f"\n{label}：")
                for r in sub:
                    print(f"  {r['model']} {r['gene']}: abn={r['rho_abundance']:.3f} "
                          f"act={r['rho_activity']:.3f}")
        if not any(r["flag"] for r in rows):
            print("\n方向全部符合预期（稳定性类模型与丰度相关更高）")
    print(f"→ {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
