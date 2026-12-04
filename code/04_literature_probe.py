#!/usr/bin/env python3
"""04_literature_probe.py — 用 PubMed E-utilities 与 Crossref 做自查检索。

检索式只使用通用概念，不写入本基准的具体数字（score set 数、变异数、
交集大小），以免把结果泄漏进检索式。

用法：python3 code/04_literature_probe.py
输出：refs/lit_probe_<date>.json + 控制台摘要
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent.parent
OUT = HERE / "refs"
OUT.mkdir(parents=True, exist_ok=True)
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
S = requests.Session()
S.headers.update({"User-Agent": "screenbench/0.1 (mailto:anonymous@example.org)"})

QUERIES = {
    "cascade_budget": '("protein language model" OR "zero-shot") AND (screen* OR "screening budget" OR "experimental budget") AND (variant OR mutation)',
    "multiproperty": '("multi-objective" OR "Pareto") AND ("protein engineering" OR "enzyme engineering") AND (predict* OR rank*)',
    "abundance_vs_stability": '(VAMP-seq OR "variant abundance" OR "protein abundance") AND ("thermodynamic stability" OR "folding stability" OR ddG) AND (correlat* OR compar*)',
    "hit_rate_design": '("hit rate" OR "hit rate enrichment") AND ("library design" OR "screening") AND (probability OR "statistical")',
    "zero_shot_benchmark": '("zero-shot" OR "unsupervised") AND ("fitness prediction" OR "variant effect") AND (benchmark OR evaluat*)',
}


def pubmed(q: str, retmax: int = 25) -> dict:
    r = S.get(f"{EUTILS}/esearch.fcgi", params=dict(
        db="pubmed", term=q, retmode="json", retmax=retmax, sort="relevance"), timeout=60)
    r.raise_for_status()
    ids = r.json()["esearchresult"].get("idlist", [])
    if not ids:
        return dict(count=0, items=[])
    time.sleep(0.4)
    s = S.get(f"{EUTILS}/esummary.fcgi", params=dict(
        db="pubmed", id=",".join(ids), retmode="json"), timeout=60)
    s.raise_for_status()
    res = s.json()["result"]
    items = []
    for pid in ids:
        d = res.get(pid, {})
        doi = ""
        for aid in d.get("articleids", []):
            if aid.get("idtype") == "doi":
                doi = aid.get("value", "")
        items.append(dict(pmid=pid, title=d.get("title", ""), journal=d.get("fulljournalname", ""),
                          year=(d.get("pubdate", "") or "")[:4], doi=doi,
                          authors=[a.get("name") for a in d.get("authors", [])][:3]))
    return dict(count=int(r.json()["esearchresult"].get("count", 0)), items=items)


def crossref(q: str, rows: int = 15) -> list[dict]:
    r = S.get("https://api.crossref.org/works", params=dict(
        query=q, rows=rows, select="DOI,title,container-title,issued,author"), timeout=60)
    r.raise_for_status()
    out = []
    for it in r.json()["message"]["items"]:
        out.append(dict(doi=it.get("DOI"), title=(it.get("title") or [""])[0],
                        journal=(it.get("container-title") or [""])[0],
                        year=(it.get("issued", {}).get("date-parts", [[None]])[0][0])))
    return out


def main() -> int:
    payload = {"date": time.strftime("%Y-%m-%d"), "note": "generic queries only"}
    for name, q in QUERIES.items():
        try:
            pm = pubmed(q)
        except Exception as e:  # noqa: BLE001
            pm = {"error": f"{type(e).__name__}: {e}"}
        try:
            cr = crossref(q)
        except Exception as e:  # noqa: BLE001
            cr = [{"error": f"{type(e).__name__}: {e}"}]
        payload[name] = dict(query=q, pubmed=pm, crossref=cr)
        n = pm.get("count", "ERR")
        print(f"\n== {name} == PubMed hits={n}")
        for it in pm.get("items", [])[:8]:
            print(f"  {it['year']} | {it['title'][:90]} | {it['journal'][:40]} | PMID {it['pmid']}")
        time.sleep(0.4)
    (OUT / f"lit_probe_{time.strftime('%Y-%m-%d')}.json").write_text(
        json.dumps(payload, indent=1, ensure_ascii=False))
    print(f"\n→ {OUT}/lit_probe_{time.strftime('%Y-%m-%d')}.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
