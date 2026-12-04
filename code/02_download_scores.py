#!/usr/bin/env python3
"""02_download_scores.py — 批量下载 MaveDB score set 变异分数。

端点：GET /api/v1/score-sets/{urn}/scores  →  CSV（accession,hgvs_nt,hgvs_pro,score,...）
端点不支持 Range（实测：带 Range 头仍返回 200 全量），所以不做续传，
改为「整文件重试 + 原子改名」：失败就删掉半截文件从头再来，避免写出重复行。

用法：
  python3 code/02_download_scores.py --plan data/raw/mavedb/meta/plan.json --jobs 3
  python3 code/02_download_scores.py --only urn:mavedb:00000095-a-1
  python3 code/02_download_scores.py --plan ... --dry-run
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

API = "https://api.mavedb.org/api/v1"
HERE = Path(__file__).resolve().parent.parent
DEST = HERE / "data" / "raw" / "mavedb" / "scores"
DEST.mkdir(parents=True, exist_ok=True)

MAX_TRIES = 6


def fetch_one(row: dict, dry_run: bool = False) -> dict:
    urn = row["urn"]
    out = DEST / f"{row['tier']}_{row['gene']}_{row['readout']}.csv"
    if out.exists() and out.stat().st_size > 0:
        return dict(urn=urn, status="exists", path=str(out), bytes=out.stat().st_size)

    if dry_run:
        return dict(urn=urn, status="dry-run", path=str(out), bytes=0)

    url = f"{API}/score-sets/{urn}/scores"
    part = out.with_suffix(".csv.part")
    last_err = None
    for attempt in range(MAX_TRIES):
        try:
            if part.exists():
                part.unlink()  # 不支持 Range，半截文件没有价值
            with requests.get(url, stream=True, timeout=(15, 180),
                              headers={"User-Agent": "screenbench/0.1"}) as r:
                if r.status_code != 200:
                    raise RuntimeError(f"HTTP {r.status_code}")
                h = hashlib.sha256()
                nbytes = 0
                with open(part, "wb") as f:
                    for chunk in r.iter_content(1 << 16):
                        if chunk:
                            f.write(chunk)
                            h.update(chunk)
                            nbytes += len(chunk)
            if nbytes == 0:
                raise RuntimeError("空文件")
            # 校验行数：header + 变异行（部分 score set 含 *=/NA 行，只做粗略核对）
            with open(part, "rb") as f:
                nlines = sum(1 for _ in f)
            part.rename(out)
            return dict(urn=urn, status="ok", path=str(out), bytes=nbytes,
                        sha256=h.hexdigest(), lines=nlines,
                        num_variants=row.get("num_variants"),
                        line_ok=abs((nlines - 1) - (row.get("num_variants") or 0)) <= 2)
        except Exception as e:  # noqa: BLE001
            last_err = f"{type(e).__name__}: {e}"
            if part.exists():
                part.unlink()
            sleep = min(60, 3 * (2 ** attempt)) + random.random()
            print(f"  [{row['gene']} {row['readout']}] try {attempt + 1}/{MAX_TRIES} "
                  f"失败: {last_err}; {sleep:.0f}s 后重试", flush=True)
            time.sleep(sleep)
    return dict(urn=urn, status="failed", path=str(out), error=last_err)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", default=str(HERE / "data/raw/mavedb/meta/plan.json"))
    ap.add_argument("--jobs", type=int, default=3, help="并发下载数（默认 3，别把代理压满）")
    ap.add_argument("--only", action="append", help="只下这几条 URN")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    plan = json.loads(Path(args.plan).read_text())
    rows = plan["rows"]
    if args.only:
        want = set(args.only)
        rows = [r for r in rows if r["urn"] in want]
    print(f"计划 {len(rows)} 条 score set，并发 {args.jobs}", flush=True)

    done, failed = [], []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        futs = {ex.submit(fetch_one, r, args.dry_run): r for r in rows}
        for i, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            (failed if res["status"] == "failed" else done).append(res)
            mb = res.get("bytes", 0) / 1e6
            print(f"[{i}/{len(rows)}] {res['status']:7s} {res['urn']} {mb:.2f} MB", flush=True)

    report = dict(
        when=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        n_ok=len(done), n_failed=len(failed),
        seconds=round(time.time() - t0, 1),
        total_bytes=sum(r.get("bytes", 0) for r in done),
        results=done + failed,
    )
    rp = HERE / "data/raw/mavedb/meta/download_report.json"
    rp.write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(f"\n完成 {len(done)}/{len(rows)}，失败 {len(failed)}，"
          f"{report['total_bytes'] / 1e6:.1f} MB，{report['seconds']:.0f}s → {rp}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
