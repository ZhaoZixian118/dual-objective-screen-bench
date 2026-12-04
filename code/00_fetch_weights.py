#!/usr/bin/env python3
"""00_fetch_weights.py — 分块并行下载大权重，带真正可用的断点续传与完整性双检。

为什么不用 curl 单连接：本机到 dl.fbaipublicfiles.com 单连接实测仅 ~14 KB/s，
2.6 GB 要 50 小时。该站支持 Range（HTTP 206），所以按块并行。

为什么这里的续传是安全的：每个块**只从自己已经落盘的字节数往后请求**，
请求头写明 `Range: bytes=<已有>-<块尾>`，写入时用 `r+b` 定位而不是追加，
所以重试不会像 `curl --retry` + `>>` 那样写出重复数据。

完整性两关（都要过才写 `.md5ok`）：
  1. 拼完的大小 == 服务器声明的总长，且 md5 记录到 `.md5`
  2. `torch.load` 能真正读出 dict（防止"大小对、内容是空洞"的稀疏文件）

用法：
  python3 code/00_fetch_weights.py --url <URL> --out data/models/x.pt --chunks 24
  python3 code/00_fetch_weights.py --url <URL> --out data/models/x.pt --verify-only
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

S = requests.Session()
# 必须显式要求 identity：有些站点对 Range 请求仍回 Content-Encoding: gzip，
# requests 解压时会报 "incorrect header check"，这在分块下载里是致命的。
S.headers.update({"User-Agent": "screenbench/0.1", "Accept-Encoding": "identity"})


def probe(url: str) -> tuple[int, bool]:
    """返回 (总字节数, 是否支持 Range)。"""
    r = S.get(url, headers={"Range": "bytes=0-0"}, stream=True, timeout=60)
    r.close()
    total = r.headers.get("Content-Range", "").split("/")[-1]
    if r.status_code == 206 and total.isdigit():
        return int(total), True
    r2 = S.head(url, timeout=60)
    return int(r2.headers.get("Content-Length", 0)), r2.headers.get("Accept-Ranges") == "bytes"


def download_chunk(url: str, start: int, end: int, path: Path, tries: int = 12) -> int:
    """下载 [start, end] 闭区间到独立文件；文件内偏移是**相对块头**的。

    注意：这里必须用相对偏移写入。早期版本用绝对偏移 seek，会在块文件里造出空洞，
    块大小看起来比实际拿到的字节多，校验就被骗过去了（实测拼出 105 MB 的坏文件）。
    返回该块应有的字节数。
    """
    want = end - start + 1
    for attempt in range(tries):
        have = path.stat().st_size if path.exists() else 0
        if have >= want:
            return want
        try:
            headers = {"Range": f"bytes={start + have}-{end}"}
            with S.get(url, headers=headers, stream=True, timeout=(15, 120)) as r:
                if r.status_code not in (200, 206):
                    raise RuntimeError(f"HTTP {r.status_code}")
                mode = "r+b" if path.exists() else "wb"
                with open(path, mode) as f:
                    f.seek(have)          # ← 相对块头，不是绝对偏移
                    for buf in r.iter_content(1 << 16):
                        if buf:
                            f.write(buf)
            if path.stat().st_size >= want:
                return want
            raise RuntimeError(f"只拿到 {path.stat().st_size}/{want}")
        except Exception as e:  # noqa: BLE001
            print(f"    chunk {start}-{end} try {attempt+1}/{tries}: {type(e).__name__}: {e}",
                  flush=True)
            time.sleep(min(30, 2 * (attempt + 1)))
    raise SystemExit(f"块 {start}-{end} 下载失败")


def verify(out: Path, total: int) -> bool:
    size = out.stat().st_size
    print(f"  大小 {size:,} / 期望 {total:,}")
    if size != total:
        print("  ✗ 大小不符，不写 marker")
        return False
    h = hashlib.md5()
    with open(out, "rb") as f:
        for buf in iter(lambda: f.read(1 << 20), b""):
            h.update(buf)
    (out.with_suffix(out.suffix + ".md5")).write_text(h.hexdigest() + "\n")
    print(f"  md5 {h.hexdigest()}")
    try:
        import subprocess
        # 用带 torch 的解释器做真实加载检查（当前进程可能没有 torch）
        py = os.environ.get("TORCH_PY", "python")
        code = ("import torch,sys;o=torch.load(sys.argv[1],map_location='cpu',weights_only=False);"
                "print(type(o).__name__, len(o) if hasattr(o,'__len__') else -1)")
        r = subprocess.run([py, "-c", code, str(out)], capture_output=True, text=True, timeout=900)
        if r.returncode != 0:
            print(f"  ✗ torch.load 失败：{r.stderr.strip().splitlines()[-1][:200]}")
            return False
        print(f"  torch.load ✓（{r.stdout.strip()}）")
    except Exception as e:  # noqa: BLE001
        print(f"  ✗ torch.load 检查异常：{type(e).__name__}: {e}")
        return False
    (out.with_suffix(out.suffix + ".md5ok")).write_text(
        f"size={total}\nmd5={h.hexdigest()}\nverified={time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n")
    print("  ✓ 已写 .md5ok")
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--chunks", type=int, default=24)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    parts = out.parent / (out.name + ".chunks")
    parts.mkdir(exist_ok=True)

    total, range_ok = probe(args.url)
    print(f"总长 {total:,} 字节，Range 支持：{range_ok}")
    if not range_ok:
        raise SystemExit("服务器不支持 Range，本脚本不适用")
    if args.verify_only:
        return 0 if verify(out, total) else 1

    if out.exists() and out.stat().st_size == total and verify(out, total):
        print("已存在且校验通过，直接返回")
        return 0

    span = (total + args.chunks - 1) // args.chunks
    jobs = []
    for i in range(args.chunks):
        s = i * span
        e = min(total - 1, s + span - 1)
        jobs.append((i, s, e, parts / f"part_{i:03d}"))

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(download_chunk, args.url, s, e, p): (i, s, e) for i, s, e, p in jobs}
        for fut in as_completed(futs):
            i, s, e = futs[fut]
            got = fut.result()
            print(f"  块 {i:03d} 完成 {got:,}/{e - s + 1:,}  "
                  f"[{time.time() - t0:.0f}s]", flush=True)

    print("拼接…")
    with open(out, "wb") as f:
        for i, s, e, p in jobs:
            with open(p, "rb") as pf:
                while True:
                    buf = pf.read(1 << 20)
                    if not buf:
                        break
                    f.write(buf)
    ok = verify(out, total)
    if ok:
        for _, _, _, p in jobs:
            p.unlink(missing_ok=True)
        parts.rmdir()
    print(f"总耗时 {time.time() - t0:.0f}s，结果 {'成功' if ok else '失败'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
