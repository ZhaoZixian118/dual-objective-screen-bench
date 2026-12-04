#!/usr/bin/env python3
"""20_score_tier3_thermompnn.py — Tier 3 两个体外数据集的 ThermoMPNN ΔΔG 打分。

没有这一步，Tier 3 就无法复现主基准冻结的 ESM-2 × ThermoMPNN 级联——
"外部验证轨"验证的就会是另一套模型组合，而不是主基准的规则。

坐标：BglB 数据集位置 +3 = 2JIE 链 A 残基（实测一致率 1.000）；SHP2 偏移 0。
（ThermoMPNN 的 Mutation.position 是链内 0 基索引，必须用 alt_parse_PDB 的序列反查核对。）

用法（phstab）：
  bash scripts/with_gpu.sh python code/20_score_tier3_thermompnn.py
"""
from __future__ import annotations

import os

import argparse
import csv
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent.parent
RAW = HERE / "data" / "raw"
STRUCT = RAW / "structures"
TIER3 = HERE / "data" / "processed" / "tier3" / "tier3_paired.csv"
OUT = HERE / "results" / "scores"
THERMO = Path(os.environ.get("THERMOMPNN_DIR", "third_party/ThermoMPNN"))
sys.path.insert(0, str(THERMO))

import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
from train_thermompnn import TransferModelPL  # noqa: E402
from protein_mpnn_utils import alt_parse_PDB  # noqa: E402
from datasets import Mutation  # noqa: E402

SPEC = {
    "BglB": dict(pdb=RAW / "tier3" / "2JIE.pdb", chain="A", offset=3),
    "SHP2": dict(pdb=STRUCT / "AF-Q06124-F1-model_v6.pdb", chain="A", offset=0),
}


def preflight() -> None:
    import hashlib
    w = THERMO / "models" / "thermoMPNN_default.pt"
    if not w.exists():
        raise SystemExit(f"权重不存在：{w}")
    h = hashlib.md5()
    with open(w, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    if h.hexdigest() != "da6f7cf27d921e26af832b112b83cebb":
        raise SystemExit(f"权重 md5 不符：{h.hexdigest()}")


def load_model():
    cfg = OmegaConf.create({
        "platform": {"accel": "gpu", "cache_dir": "/tmp", "thermompnn_dir": str(THERMO)},
        "training": {"num_workers": 0, "learn_rate": 0.001, "epochs": 100, "lr_schedule": True},
        "model": {"hidden_dims": [64, 32], "subtract_mut": True, "num_final_layers": 2,
                  "freeze_weights": True, "load_pretrained": True, "lightattn": True,
                  "lr_schedule": True},
    })
    m = TransferModelPL.load_from_checkpoint(
        str(THERMO / "models" / "thermoMPNN_default.pt"), cfg=cfg, weights_only=False).model
    return m.eval().to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--genes", nargs="*", default=list(SPEC))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    preflight()
    model = load_model()
    t0 = time.time()
    for gene in args.genes:
        spec = SPEC[gene]
        outp = OUT / f"thermompnn_{gene}.csv"
        if outp.exists():
            print(f"{gene}: 已存在，跳过", flush=True); continue
        parsed = alt_parse_PDB(str(spec["pdb"]), [spec["chain"]])
        if not parsed:
            print(f"{gene}: 解析失败", flush=True); continue
        pdbf = parsed[0]
        seq = pdbf["seq"]
        # 结构 resSeq -> 链内 0 基索引
        import gemmi
        st = gemmi.read_structure(str(spec["pdb"]))
        m0 = st[0]
        idx, i = {}, 0
        for res in m0[spec["chain"]]:
            if res.het_flag == "H":
                continue
            if {"N", "CA", "C"} <= {a.name for a in res}:
                idx[res.seqid.num] = i
                i += 1
        muts, meta, mism = [], [], 0
        for r in csv.DictReader(open(TIER3)):
            if r["dataset"] != gene:
                continue
            sp = int(r["pos"]) + spec["offset"]
            j = idx.get(sp)
            if j is None or j >= len(seq) or seq[j] != r["wt"]:
                mism += 1; continue
            muts.append(Mutation(position=j, wildtype=r["wt"], mutation=r["mut"],
                                 ddG=None, pdb=pdbf["name"]))
            meta.append(r["variant"])
        if not muts:
            print(f"{gene}: 无可用突变（错配 {mism}）", flush=True); continue
        with torch.inference_mode():
            preds, _ = model([pdbf], muts)
        recs = []
        for variant, m, out in zip(meta, muts, preds):
            v = out.get("ddG") if isinstance(out, dict) else out
            if v is None:
                continue
            recs.append(dict(variant=variant, pos=m.position + 1, wt=m.wildtype,
                             mut=m.mutation, ddg=float(v), score=-float(v)))
        with open(outp, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["variant", "pos", "wt", "mut", "ddg", "score"])
            w.writeheader(); w.writerows(recs)
        print(f"{gene}: ThermoMPNN 打分 {len(recs)} 条（位点错配 {mism}）（{time.time()-t0:.0f}s）",
              flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
