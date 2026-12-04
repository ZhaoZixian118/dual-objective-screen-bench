#!/usr/bin/env python3
"""06_score_plm.py — ESM-2 / SaProt 的 masked-marginal 零样本打分。

口径（预注册，见 logs/PREREG.md §4）：
  对每个**唯一突变位置**遮罩一次，取该位置上的 logP(mut) - logP(wt)。
  同一位置的 19 种替换共用这一次前向，所以 24 个酶只需约「突变位点数」次前向，
  而不是「变异数」次。

输入：data/processed/paired/<T>_<GENE>.csv + data/raw/structures/AF-<ACC>-F1-model_v6.pdb
输出：results/scores/<model>_<GENE>.csv（variant, pos, wt, mut, score）

用法：
  bash scripts/with_gpu.sh python3 code/06_score_plm.py --model esm2 --genes CYP2C9 KRAS
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent.parent
PROC = HERE / "data" / "processed"
STRUCT = HERE / "data" / "raw" / "structures"
OUT = HERE / "results" / "scores"
OUT.mkdir(parents=True, exist_ok=True)

ACC = {
    "CYP2C9": "P11712", "VKORC1": "Q9BQB6", "NUDT15": "Q9NV35", "PTEN": "P60484",
    "GCK": "P35557", "G6PD": "P11413", "PRKN": "O60260",
    "ARAF": "P10398", "BRAF": "P15056", "EGFR": "P00533", "ERBB2": "P04626",
    "GRB2": "P62993", "KRAS": "P01116", "KSR1": "Q8IVT5", "KSR2": "Q6VAB6",
    "MAP2K1": "Q02750", "MAP2K2": "P36507", "MET": "P08581", "MRAS": "O14807",
    "PTPN11": "Q06124", "RAF1": "P04049", "RET": "P07949", "SOS1": "Q07889",
    "SOS2": "Q07890",
}
AA3TO1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E",
    "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F",
    "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}


def read_sequence(gene: str) -> str:
    p = STRUCT / f"AF-{ACC[gene]}-F1-model_v6.pdb"
    seq: dict[int, str] = {}
    for line in p.read_text().splitlines():
        if line.startswith("ATOM") and line[12:16].strip() == "CA":
            seq.setdefault(int(line[22:26]), AA3TO1.get(line[17:20].strip(), "X"))
    return "".join(seq[k] for k in sorted(seq))


def load_paired(gene: str) -> tuple[list[dict], dict[int, dict]]:
    for tier in ("T1", "T2"):
        p = PROC / "paired" / f"{tier}_{gene}.csv"
        if p.exists():
            rows = list(csv.DictReader(open(p)))
            by_pos: dict[int, dict] = {}
            for r in rows:
                by_pos.setdefault(int(r["pos"]), {})[r["mut"]] = r["variant"]
            return rows, by_pos
    raise SystemExit(f"找不到 {gene} 的配对文件")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="esm2", choices=["esm2", "saprot"])
    ap.add_argument("--model-id", default=None,
                    help="覆盖 HF 模型 id，例如 facebook/esm2_t12_35M_UR50D（仅用于流程验证，"
                         "正式结果必须用 650M）")
    ap.add_argument("--ckpt", default=None,
                    help="fair-esm 的 .pt 权重路径；给了就走 fair-esm 后端（推荐，"
                         "本机已有 esm2_t33_650M_UR50D.pt）")
    ap.add_argument("--out-tag", default=None, help="输出文件名前缀，默认用 --model")
    ap.add_argument("--out-dir", default=None,
                    help="输出目录，默认 results/scores/。冒烟测试必须指到独立目录，"
                         "不要和正式分数混")
    ap.add_argument("--genes", nargs="*", default=None)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=1600)
    args = ap.parse_args()

    from transformers import AutoModelForMaskedLM, AutoTokenizer

    out_dir = Path(args.out_dir) if args.out_dir else OUT
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = args.out_tag or args.model
    if args.ckpt:
        # ---- fair-esm 后端：直接用本机 2.6 GB 的 esm2_t33_650M_UR50D.pt ----
        import esm

        # torch >= 2.6 默认 weights_only=True。fair-esm 的 checkpoint 里存了
        # argparse.Namespace，会被拒。用**窄口径白名单**只放行这一个类型，
        # 而不是 weights_only=False 全放开——后者等于关掉整个反序列化保护。
        # 注意：这里**不能**再写 `import argparse`——那会把它变成 main() 的局部变量，
        # 导致前面 `ap = argparse.ArgumentParser()` 报 UnboundLocalError（已经踩过一次）。
        import functools as _ft
        try:
            torch.serialization.add_safe_globals([argparse.Namespace])
        except Exception:                      # 老版本 torch 没有这个 API
            _orig_load = torch.load
            torch.load = _ft.partial(_orig_load, weights_only=False)
        _t_load0 = time.time()
        model_esm, alphabet = esm.pretrained.load_model_and_alphabet_local(args.ckpt)
        model_esm = model_esm.half().cuda().eval()
        print(f"[timing] 模型加载 {time.time() - _t_load0:.1f}s", flush=True)
        mask_idx = alphabet.mask_idx
        aa_idx = {a: alphabet.get_idx(a) for a in "ACDEFGHIKLMNPQRSTVWY"}

        def score_positions(seq: str, pos_list: list[int], batch: int):
            toks = [alphabet.cls_idx] + alphabet.encode(seq) + [alphabet.eos_idx]
            for i in range(0, len(pos_list), batch):
                chunk = pos_list[i:i + batch]
                t = torch.tensor([toks] * len(chunk), dtype=torch.long)
                for j, pos in enumerate(chunk):
                    t[j, pos] = mask_idx       # 0-based：cls 占 0，故蛋白第 pos 位就在下标 pos
                with torch.inference_mode():
                    out = model_esm(t.cuda(), repr_layers=[], return_contacts=False)
                logp = torch.log_softmax(out["logits"].float(), dim=-1)
                for j, pos in enumerate(chunk):
                    yield pos, logp[j, pos]
    else:
        mid = args.model_id or {"esm2": "facebook/esm2_t33_650M_UR50D"}.get(args.model)
        if mid is None:
            raise SystemExit("SaProt 需要专用实现，先用 ESM-2")
        tok = AutoTokenizer.from_pretrained(mid)
        model = AutoModelForMaskedLM.from_pretrained(mid, torch_dtype=torch.float16).cuda().eval()
        mask_id = tok.mask_token_id
        aa_idx = {a: tok.convert_tokens_to_ids(a) for a in "ACDEFGHIKLMNPQRSTVWY"}

        def score_positions(seq: str, pos_list: list[int], batch: int):
            ids = tok(seq, return_tensors="pt")["input_ids"][0]
            for i in range(0, len(pos_list), batch):
                chunk = pos_list[i:i + batch]
                t = ids.repeat(len(chunk), 1).clone()
                for j, pos in enumerate(chunk):
                    t[j, pos] = mask_id
                with torch.inference_mode():
                    logits = model(t.cuda()).logits.float()
                logp = torch.log_softmax(logits, dim=-1)
                for j, pos in enumerate(chunk):
                    yield pos, logp[j, pos]

    t0 = time.time()
    genes = args.genes or [g for g in ACC if any(
        (PROC / "paired" / f"{t}_{g}.csv").exists() for t in ("T1", "T2"))]
    for gene in genes:
        outp = out_dir / f"{tag}_{gene}.csv"
        if outp.exists():
            print(f"{gene}: 已存在，跳过", flush=True); continue
        seq = read_sequence(gene)
        if len(seq) > args.max_len:
            print(f"{gene}: 长度 {len(seq)} 超上限，跳过", flush=True); continue
        rows, by_pos = load_paired(gene)
        pos_list = sorted(p for p in by_pos if 1 <= p <= len(seq))
        dropped = len(by_pos) - len(pos_list)
        if dropped:
            print(f"{gene}: 剔除 {dropped} 个越界位置（> 蛋白长度 {len(seq)}）", flush=True)
        recs = []
        for pos, row in score_positions(seq, pos_list, args.batch):
            for mut, variant in by_pos[pos].items():
                wt = variant[0]
                recs.append(dict(variant=variant, pos=pos, wt=wt, mut=mut,
                                 score=float(row[aa_idx[mut]] - row[aa_idx[wt]])))
        # 覆盖率断言：写入行数必须等于该酶应打分的变异数（缺一个就报错，不静默变小）
        expected = sum(len(v) for p_, v in by_pos.items() if 1 <= p_ <= len(seq))
        if len(recs) != expected:
            raise SystemExit(f"{gene}: 覆盖率不符 —— 写出 {len(recs)} 行，预期 {expected} 行")
        with open(outp, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["variant", "pos", "wt", "mut", "score"])
            w.writeheader()
            w.writerows(recs)
        print(f"{gene}: {len(rows)} 变异 / {len(pos_list)} 位置 → {outp.name} "
              f"({time.time() - t0:.0f}s 累计)", flush=True)
    print(f"总耗时 {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
