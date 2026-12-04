#!/usr/bin/env python3
"""03_pair_variants.py — 把同一酶的两套读数按同一突变配对。

步骤
1. 读 plan.json 与 data/raw/mavedb/scores/*.csv
2. 用 hgvs_pro 解析成 (wt, pos, mut)；跳过同义、终止、多突变、缺失/插入、NA
3. 同一基因的丰度与活性取交集，写 data/processed/paired/<tier>_<gene>.csv
4. 汇总写 results/pairing_summary.csv（所有数字都从这里来）

注意坐标：MaveDB 不同 score set 的 target 可能是蛋白也可能是 cDNA，但 hgvs_pro
在有蛋白注释时都会给蛋白坐标（实测 PRKN 的 a-2 也是这样，且另带 wt_aa/position/variant_aa
三列可直接核对）。解析出的位置会与 wt_aa/position 列交叉核对，不一致的记入 drop 计数。
"""
from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
RAW = HERE / "data" / "raw" / "mavedb" / "scores"
META = HERE / "data" / "raw" / "mavedb" / "meta" / "plan.json"
OUT = HERE / "data" / "processed" / "paired"
RES = HERE / "results"
OUT.mkdir(parents=True, exist_ok=True)
RES.mkdir(parents=True, exist_ok=True)

AA3 = {
    "Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C", "Gln": "Q", "Glu": "E",
    "Gly": "G", "His": "H", "Ile": "I", "Leu": "L", "Lys": "K", "Met": "M", "Phe": "F",
    "Pro": "P", "Ser": "S", "Thr": "T", "Trp": "W", "Tyr": "Y", "Val": "V",
}
SINGLE = re.compile(r"^p\.([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2})$")


def parse_hgvs_pro(h: str) -> tuple[str | None, str]:
    """返回 (变异键 'A123V' 或 None, 丢弃原因)。

    LABEL-seq 的 hgvs_pro 带基因前缀（`ARAF:p.Ala110del`），BRAF 的没有（`p.Ala481Ter`），
    先剥掉前缀再解析。
    """
    h = (h or "").strip()
    m0 = re.match(r"^[A-Za-z0-9]+:(p\..*)$", h)
    if m0:
        h = m0.group(1)
    if h in ("", "NA", "p.="):
        return None, "na"
    if "_" in h:
        return None, "multi"
    if h.endswith("="):
        return None, "synonymous"
    if "Ter" in h or h.endswith("*"):
        return None, "stop"
    m = SINGLE.match(h)
    if not m:
        return None, "other"  # del/dup/ins/fs 等
    wt, pos, mut = m.groups()
    if wt not in AA3 or mut not in AA3:
        return None, "other"
    return f"{AA3[wt]}{pos}{AA3[mut]}", ""


def load_scores(path: Path) -> tuple[dict[str, float], Counter]:
    out: dict[str, float] = {}
    drops: Counter = Counter()
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            key, why = parse_hgvs_pro(row.get("hgvs_pro", ""))
            if key is None:
                drops[why] += 1
                continue
            # 与显式的 position / variant_aa 列交叉核对（若存在）
            pos_col, mut_col = row.get("position"), row.get("variant_aa")
            if pos_col and mut_col and mut_col in set(AA3.values()):
                if str(key[1:-1]) != str(pos_col) or key[-1] != mut_col:
                    drops["coordinate_mismatch"] += 1
                    continue
            try:
                out[key] = float(row["score"])
            except (TypeError, ValueError):
                drops["bad_score"] += 1
    return out, drops


def main() -> int:
    plan = json.loads(META.read_text())
    by_enzyme: dict[tuple[str, str], dict[str, Path]] = defaultdict(dict)
    for r in plan["rows"]:
        by_enzyme[(r["tier"], r["gene"])][r["readout"]] = RAW / f"{r['tier']}_{r['gene']}_{r['readout']}.csv"

    summary = []
    for (tier, gene), files in sorted(by_enzyme.items()):
        if set(files) != {"abundance", "activity"}:
            continue
        if not all(p.exists() for p in files.values()):
            summary.append(dict(tier=tier, gene=gene, status="missing_files"))
            continue
        abn, d1 = load_scores(files["abundance"])
        act, d2 = load_scores(files["activity"])
        # 硬失败而不是静默空结果：格式变了会让整批解析成 0，看起来像"这个基因没数据"
        for readout, parsed in (("abundance", abn), ("activity", act)):
            if not parsed:
                raise SystemExit(
                    f"[致命] {tier} {gene} 的 {readout} 解析出 0 个变异。"
                    f"丢弃原因：{dict(d1 if readout == 'abundance' else d2)}。"
                    f"先查 hgvs_pro 格式是否变了（是否新增基因前缀/改用 cDNA 坐标）。")
        inter = sorted(set(abn) & set(act), key=lambda k: (int(k[1:-1]), k))
        outp = OUT / f"{tier}_{gene}.csv"
        with open(outp, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["variant", "pos", "wt", "mut", "score_abundance", "score_activity"])
            for k in inter:
                w.writerow([k, k[1:-1], k[0], k[-1], abn[k], act[k]])
        summary.append(dict(
            tier=tier, gene=gene, status="ok",
            n_abundance_rows=sum(1 for _ in open(files["abundance"])) - 1,
            n_activity_rows=sum(1 for _ in open(files["activity"])) - 1,
            n_abundance_parsed=len(abn), n_activity_parsed=len(act),
            n_intersection=len(inter),
            drop_abundance=dict(d1), drop_activity=dict(d2),
            paired_file=str(outp.relative_to(HERE)),
        ))
        print(f"{tier} {gene:7s} abn={len(abn):6d} act={len(act):6d} intersect={len(inter):6d}")

    with open(RES / "pairing_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["tier", "gene", "status", "n_abundance_rows",
                                          "n_activity_rows", "n_abundance_parsed",
                                          "n_activity_parsed", "n_intersection",
                                          "drop_abundance", "drop_activity", "paired_file"])
        w.writeheader()
        for r in summary:
            r = dict(r)
            for k in ("drop_abundance", "drop_activity"):
                if isinstance(r.get(k), dict):
                    r[k] = json.dumps(r[k], ensure_ascii=False)
            w.writerow({k: r.get(k, "") for k in w.fieldnames})
    ok = [r for r in summary if r.get("status") == "ok"]
    print(f"\n{len(ok)} 个酶配对完成；交集 <200 的："
          f"{[r['gene'] for r in ok if r['n_intersection'] < 200] or '无'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
