#!/usr/bin/env python3
"""29_strict_analysis.py — 预注册 §7c(c) 承诺但此前未做的 Strict 双阳口径。

问题：P80×P80 在部分 Tier 1 酶上把**低于野生型**的变异也算作双阳
（PREREG §7c(c) 已实测：CYP2C9 两轴、G6PD 活性、GCK 丰度、PTEN 丰度；
NUDT15/PRKN/VKORC1 无同义锚点）。C4 是唯一阳性结果，若它的增益只来自
这些亚野生型变异，C4 就不该保留。

Strict 定义（PREREG §7c(c)）：
  双阳 = 丰度 > WT 代理 且 活性 > WT 代理
  WT 代理 = 同一 score set 中同义突变（hgvs_pro 以 '=' 结尾）分数的中位数
  无锚点的酶：不参与 Strict 分析（不插补）

输出：
  results/strict_analysis.csv   逐酶逐策略的 strict DP-P（B=24 与全部预算）
  results/strict_summary.json   集合层面的 C4−S_act / C2−S_act（簇加权与酶加权）
"""
from __future__ import annotations

import csv
import importlib.util
import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
RAW = HERE / "data" / "raw" / "mavedb" / "scores"
PLAN = HERE / "data" / "raw" / "mavedb" / "meta" / "plan.json"
PROC = HERE / "data" / "processed" / "paired"
SCORES = HERE / "results" / "scores"
RES = HERE / "results"

spec = importlib.util.spec_from_file_location("cascades", HERE / "code" / "07_cascades.py")
cascades = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cascades)

MAPK = {"ARAF", "BRAF", "EGFR", "ERBB2", "GRB2", "KRAS", "KSR1", "KSR2", "MAP2K1",
        "MAP2K2", "MET", "MRAS", "PTPN11", "RAF1", "RET", "SOS1", "SOS2"}
BUDGETS = (12, 24, 48, 96)


def synonymous_median(path: Path) -> tuple[float | None, int]:
    """返回 (同义突变分数中位数, 同义突变条数)。"""
    vals = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            h = (row.get("hgvs_pro") or "").strip()
            if h.endswith("=") or h in ("p.=", ""):
                try:
                    vals.append(float(row["score"]))
                except (TypeError, ValueError):
                    pass
    if not vals:
        return None, 0
    return statistics.median(vals), len(vals)


def load_pair(gene: str) -> dict[str, tuple[float, float]]:
    for tier in ("T1", "T2"):
        p = PROC / f"{tier}_{gene}.csv"
        if p.exists():
            return {r["variant"]: (float(r["score_abundance"]), float(r["score_activity"]))
                    for r in csv.DictReader(open(p))}
    return {}


def load_model(model: str, gene: str) -> dict[str, float]:
    p = SCORES / f"{model}_{gene}.csv"
    if not p.exists():
        return {}
    return {r["variant"]: float(r["score"]) for r in csv.DictReader(open(p))}


def main() -> int:
    plan = json.load(open(PLAN))["rows"]
    files = {(r["tier"], r["gene"], r["readout"]): r["urn"] for r in plan}
    genes = sorted({r["gene"] for r in plan})

    anchors = {}
    for (tier, gene, readout), urn in files.items():
        f = RAW / f"{tier}_{gene}_{readout}.csv"
        med, n = synonymous_median(f)
        anchors.setdefault(gene, {})[readout] = dict(wt=med, n_syn=n)

    rows = []
    summary = {}
    for gene in genes:
        a = anchors[gene]
        wt_abn, wt_act = a["abundance"]["wt"], a["activity"]["wt"]
        # 至少 10 条同义突变才配当锚点（VKORC1 只有 1 条，与 PREREG 的 UNKNOWN 一致）
        has_anchor = (wt_abn is not None and wt_act is not None
                      and a["abundance"]["n_syn"] >= 10 and a["activity"]["n_syn"] >= 10)
        obs = load_pair(gene)
        act = load_model("esm2_650m", gene)
        stb = load_model("thermompnn", gene)
        if not obs or not act or not stb:
            continue
        keys = [k for k in obs if k in act and k in stb]
        n = len(keys)
        if n < 500:
            continue
        import numpy as _np
        _a = _np.array([obs[k][0] for k in keys]); _c = _np.array([obs[k][1] for k in keys])
        a80, c80 = _np.quantile(_a, .8), _np.quantile(_c, .8)
        dual80 = {k for i, k in enumerate(keys) if _a[i] >= a80 and _c[i] >= c80}
        if has_anchor:
            strict = {k for k in keys if obs[k][0] > wt_abn and obs[k][1] > wt_act}
            strict80 = {k for k in dual80 if obs[k][0] > wt_abn and obs[k][1] > wt_act}
        else:
            strict = set()
            strict80 = dual80
        a_s = {k: act[k] for k in keys}
        s_s = {k: stb[k] for k in keys}
        for B in BUDGETS:
            for strat in ("S_act", "C2", "C4"):
                sel = cascades.select(strat, a_s, s_s, B)
                rate = sum(1 for k in sel if k in strict) / len(sel) if has_anchor else float("nan")
                rate80 = sum(1 for k in sel if k in strict80) / len(sel)
                rows.append(dict(gene=gene, tier=("T2" if gene in MAPK else "T1"),
                                 has_anchor=int(has_anchor), n=n,
                                 wt_abn=wt_abn, wt_act=wt_act,
                                 n_syn_abn=a["abundance"]["n_syn"],
                                 n_syn_act=a["activity"]["n_syn"],
                                 budget=B, strategy=strat,
                                 n_dual80=len(dual80), base80=len(dual80) / n,
                                 n_strict=len(strict),
                                 strict_base=len(strict) / n if has_anchor else float("nan"),
                                 dp_p_strict=rate,
                                 n_strict80=len(strict80),
                                 strict80_base=len(strict80) / n,
                                 dp_p_strict80=rate80))

    with open(RES / "strict_analysis.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # ---- 集合层面：只在有锚点的酶上 ----
    B = 24
    sub = {}
    sub80 = {}
    for r in rows:
        if r["budget"] == B and r["has_anchor"]:
            sub.setdefault(r["gene"], {})[r["strategy"]] = r["dp_p_strict"]
    for r in rows:
        if r["budget"] == B:
            sub80.setdefault(r["gene"], {})[r["strategy"]] = r["dp_p_strict80"]
    dC4 = {g: s["C4"] - s["S_act"] for g, s in sub.items()}
    dC2 = {g: s["C2"] - s["S_act"] for g, s in sub.items()}
    dC4_80 = {g: s["C4"] - s["S_act"] for g, s in sub80.items()}
    dC2_80 = {g: s["C2"] - s["S_act"] for g, s in sub80.items()}

    def clusters(genes):
        c = {g: {g} for g in genes if g not in MAPK}
        c["__MAPK__"] = {g for g in genes if g in MAPK}
        return {k: v for k, v in c.items() if v}

    def cmean(d, cl):
        return statistics.mean(statistics.mean(d[g] for g in m) for m in cl.values())

    cl = clusters(list(sub))
    summary["n_genes_with_anchor"] = len(sub)
    summary["anchored_genes"] = sorted(sub)
    summary["unanchored"] = sorted(g for g in anchors if g in {r["gene"] for r in rows}
                                   and not any(r["has_anchor"] for r in rows if r["gene"] == g))
    for name, d in (("C4", dC4), ("C2", dC2)):
        summary[f"{name}_mean_enzyme"] = statistics.mean(d.values())
        summary[f"{name}_mean_cluster"] = cmean(d, cl)
        t1 = [v for g, v in d.items() if g not in MAPK]
        t2 = [v for g, v in d.items() if g in MAPK]
        summary[f"{name}_tier1_mean"] = statistics.mean(t1) if t1 else None
        summary[f"{name}_tier2_mean"] = statistics.mean(t2) if t2 else None
        summary[f"{name}_pos_genes"] = sorted(g for g, v in d.items() if v > 0)
        summary[f"{name}_neg_genes"] = sorted(g for g, v in d.items() if v < 0)
    summary["per_gene"] = {g: {k: round(v, 4) for k, v in s.items()} for g, s in sub.items()}
    summary["anchors"] = {g: anchors[g] for g in genes}

    # strict80：P80 ∧ >WT（只对锚点酶收紧，其余保持 P80）
    cl80 = clusters(list(sub80))
    for name, d in (("C4", dC4_80), ("C2", dC2_80)):
        summary[f"strict80_{name}_mean_enzyme"] = statistics.mean(d.values())
        summary[f"strict80_{name}_mean_cluster"] = cmean(d, cl80)
        t1 = [v for g, v in d.items() if g not in MAPK]
        t2 = [v for g, v in d.items() if g in MAPK]
        summary[f"strict80_{name}_tier1_mean"] = statistics.mean(t1) if t1 else None
        summary[f"strict80_{name}_tier2_mean"] = statistics.mean(t2) if t2 else None
        summary[f"strict80_{name}_pos_genes"] = sorted(g for g, v in d.items() if v > 0)
        summary[f"strict80_{name}_neg_genes"] = sorted(g for g, v in d.items() if v < 0)
    summary["strict80_per_gene"] = {g: {k: round(v, 4) for k, v in s.items()}
                                    for g, s in sub80.items()}
    (RES / "strict_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))

    print("Strict 口径（两读数均 > 同义突变中位数）")
    print(f"有锚点的酶 {len(sub)}/24：{', '.join(sorted(sub))}")
    print(f"无锚点（不参与）：{', '.join(summary['unanchored'])}")
    print(f"\n{'基因':9s} {'n_strict':>8s} {'S_act':>7s} {'C2':>7s} {'C4':>7s}  ΔC4")
    for g in sorted(sub, key=lambda x: (x in MAPK, x)):
        s = sub[g]
        print(f"{g:9s} {next(r['n_strict'] for r in rows if r['gene']==g):>8d} "
              f"{s['S_act']:>7.4f} {s['C2']:>7.4f} {s['C4']:>7.4f}  {dC4[g]:+.4f}")
    print(f"\nC4−S_act  strict 酶加权 {summary['C4_mean_enzyme']:+.4f}  "
          f"簇加权 {summary['C4_mean_cluster']:+.4f}  "
          f"Tier1 {summary['C4_tier1_mean']:+.4f}  Tier2 {summary['C4_tier2_mean']:+.4f}")
    print(f"C2−S_act  strict 酶加权 {summary['C2_mean_enzyme']:+.4f}  "
          f"簇加权 {summary['C2_mean_cluster']:+.4f}")
    print("\nStrict80 口径（P80 ∧ >WT；无锚点酶保持 P80）")
    print(f"{'基因':9s} {'S_act':>7s} {'C2':>7s} {'C4':>7s}  ΔC4")
    for g in sorted(sub80, key=lambda x: (x in MAPK, x)):
        s = sub80[g]
        print(f"{g:9s} {s['S_act']:>7.4f} {s['C2']:>7.4f} {s['C4']:>7.4f}  {dC4_80[g]:+.4f}")
    print(f"C4−S_act  strict80 酶加权 {summary['strict80_C4_mean_enzyme']:+.4f}  "
          f"簇加权 {summary['strict80_C4_mean_cluster']:+.4f}  "
          f"Tier1 {summary['strict80_C4_tier1_mean']:+.4f}  "
          f"Tier2 {summary['strict80_C4_tier2_mean']:+.4f}")
    print(f"C2−S_act  strict80 酶加权 {summary['strict80_C2_mean_enzyme']:+.4f}  "
          f"簇加权 {summary['strict80_C2_mean_cluster']:+.4f}")
    print(f"C4 正增益(strict80): {', '.join(summary['strict80_C4_pos_genes'])}")
    print(f"C4 负增益(strict80): {', '.join(summary['strict80_C4_neg_genes'])}")
    print(f"→ {RES/'strict_analysis.csv'} / strict_summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
