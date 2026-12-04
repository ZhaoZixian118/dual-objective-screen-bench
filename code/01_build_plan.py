#!/usr/bin/env python3
"""01_build_plan.py — 构建 29 的 MaveDB score-set 下载计划并核验元数据。

规则（写死在代码里，改规则要改这个文件并记进 PREREG）：
- Tier 1：7 个代谢/疾病酶，每酶一条丰度读数 + 一条功能活性读数。
- Tier 2：LABEL-seq MAPK 图谱里所有同时具备「丰度」与「活性」读数的基因，
  统一取 standardized (-0-) 系列、baseline/DMSO 条件（无 baseline 时取 DMSO）。
- 每个 score set 用 GET /api/v1/score-sets/{urn} 单条核验基因名与变异数。
- 搜索用 POST /api/v1/score-sets/search（GET 的 /search 是把 "search" 当 URN，
  会返回固定一条，不能用）。

输出：
- data/raw/mavedb/meta/plan.json   （下载器读它）
- data/raw/mavedb/meta/plan.csv    （人看）
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import requests

API = "https://api.mavedb.org/api/v1"
HERE = Path(__file__).resolve().parent.parent
OUT = HERE / "data" / "raw" / "mavedb" / "meta"
OUT.mkdir(parents=True, exist_ok=True)

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "screenbench/0.1 (academic benchmark)"})


CACHE = OUT / "meta_cache"
CACHE.mkdir(parents=True, exist_ok=True)

# 同一蛋白在不同 score set 里的基因符号可能不同（VKORC1 在某些条目里写作 VKOR）
GENE_ALIASES = {"VKORC1": {"VKORC1", "VKOR"}}


def get_meta(urn: str, tries: int = 5) -> dict:
    cache = CACHE / f"{urn.replace(':', '_')}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    last = None
    for i in range(tries):
        try:
            r = SESSION.get(f"{API}/score-sets/{urn}", timeout=60)
            if r.status_code == 200:
                cache.write_text(json.dumps(r.json(), ensure_ascii=False))
                return r.json()
            last = f"HTTP {r.status_code}"
        except Exception as e:  # noqa: BLE001
            last = f"{type(e).__name__}: {e}"
        time.sleep(3 * (i + 1))
    raise RuntimeError(f"{urn}: {last}")


# Tier 1：基因 -> (丰度/稳定性 URN, 功能活性 URN)
TIER1 = {
    "CYP2C9": ("urn:mavedb:00000095-b-1", "urn:mavedb:00000095-a-1"),
    "VKORC1": ("urn:mavedb:00000078-b-1", "urn:mavedb:00000078-a-1"),
    "NUDT15": ("urn:mavedb:00000055-a-1", "urn:mavedb:00000055-b-1"),
    "PTEN":   ("urn:mavedb:00000013-a-1", "urn:mavedb:00000054-a-1"),
    "GCK":    ("urn:mavedb:00000096-b-1", "urn:mavedb:00000096-a-1"),
    "G6PD":   ("urn:mavedb:00001266-b-1", "urn:mavedb:00001266-a-1"),
    "PRKN":   ("urn:mavedb:00001281-a-1", "urn:mavedb:00001281-a-2"),
}

# Tier 2：LABEL-seq 每基因的 standardized 丰度 / 活性读数（baseline 或 DMSO）
TIER2 = {
    "ARAF":   ("urn:mavedb:00001314-0-3", "urn:mavedb:00001314-0-4"),
    "BRAF":   ("urn:mavedb:00001315-0-3", "urn:mavedb:00001315-0-4"),
    "EGFR":   ("urn:mavedb:00001308-0-1", "urn:mavedb:00001308-0-3"),
    "ERBB2":  ("urn:mavedb:00001309-0-1", "urn:mavedb:00001309-0-2"),
    "GRB2":   ("urn:mavedb:00001305-0-1", "urn:mavedb:00001305-0-2"),
    "KRAS":   ("urn:mavedb:00001302-0-4", "urn:mavedb:00001302-0-6"),
    "KSR1":   ("urn:mavedb:00001317-0-1", "urn:mavedb:00001317-0-2"),
    "KSR2":   ("urn:mavedb:00001318-0-2", "urn:mavedb:00001318-0-3"),
    "MAP2K1": ("urn:mavedb:00001306-0-1", "urn:mavedb:00001306-0-3"),
    "MAP2K2": ("urn:mavedb:00001307-0-1", "urn:mavedb:00001307-0-3"),
    "MET":    ("urn:mavedb:00001310-0-1", "urn:mavedb:00001310-0-3"),
    "MRAS":   ("urn:mavedb:00001303-0-1", "urn:mavedb:00001303-0-2"),
    "PTPN11": ("urn:mavedb:00001304-0-1", "urn:mavedb:00001304-0-2"),
    "RAF1":   ("urn:mavedb:00001316-0-2", "urn:mavedb:00001316-0-3"),
    "RET":    ("urn:mavedb:00001311-0-2", "urn:mavedb:00001311-0-3"),
    "SOS1":   ("urn:mavedb:00001312-0-1", "urn:mavedb:00001312-0-2"),
    "SOS2":   ("urn:mavedb:00001313-0-1", "urn:mavedb:00001313-0-3"),
}


def main() -> int:
    rows = []
    for tier, table in (("T1", TIER1), ("T2", TIER2)):
        for gene, (abn, act) in table.items():
            for readout, urn in (("abundance", abn), ("activity", act)):
                meta = get_meta(urn)
                targets = meta.get("targetGenes") or []
                # LABEL-seq 的 targetGenes 里 BRAF 是报告基因，不算被测基因
                names = [t.get("name") for t in targets if t.get("name") != "BRAF" or gene == "BRAF"]
                aliases = GENE_ALIASES.get(gene, {gene})
                ok_gene = bool(aliases & set(names)) or meta.get("title", "").startswith(gene)
                rows.append(
                    dict(
                        tier=tier,
                        gene=gene,
                        readout=readout,
                        urn=urn,
                        title=meta.get("title", ""),
                        num_variants=meta.get("numVariants"),
                        targets=";".join(n for n in names if n),
                        gene_ok=bool(ok_gene),
                        license=(meta.get("license") or {}).get("shortName", ""),
                        published=meta.get("publishedDate", ""),
                    )
                )
                print(f"{tier} {gene:7s} {readout:9s} {urn:26s} n={meta.get('numVariants'):>6} "
                      f"gene_ok={ok_gene} {meta.get('title','')[:50]}", flush=True)

    bad = [r for r in rows if not r["gene_ok"]]
    plan = dict(
        generated=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        n_score_sets=len(rows),
        n_genes=len({(r["tier"], r["gene"]) for r in rows}),
        total_variants=sum(r["num_variants"] or 0 for r in rows),
        rows=rows,
    )
    (OUT / "plan.json").write_text(json.dumps(plan, indent=1, ensure_ascii=False))
    with open(OUT / "plan.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\n{plan['n_score_sets']} score sets / {plan['n_genes']} enzymes / "
          f"{plan['total_variants']:,} variants")
    if bad:
        print(f"!! {len(bad)} 条基因名对不上，检查后重跑", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
