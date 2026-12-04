#!/usr/bin/env python3
"""11_score_thermompnn.py — ThermoMPNN 零样本 ΔΔG 打分。

协议（PREREG §4b）：
- 输入统一用 AFDB v6 单链结构（chain A），四模型看到同样的信息
- 输出 `ddG_pred`（kcal/mol，越负越稳）；入级联前统一取 `-ddG` 使"越大越好"
- **`Mutation.position` 是链内 0 基序列索引，不是 PDB 作者编号**。
  用作者编号会静默地在错误残基上打分——不报错、分数照出。所以每个位点都断言 `seq[i] == wt`。

复用：ThermoMPNN 仓库与权重由 27 下载并在 phstab 环境里跑通（
`TOPICS/27_ph_stabcalib/third_party/ThermoMPNN`），本脚本只读引用，不复制。
`transfer_model.py` 的 `weights_only=False` 补丁已由 27 打上。

用法：
  bash scripts/with_gpu.sh python code/11_score_thermompnn.py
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
PROC = HERE / "data" / "processed" / "paired"
STRUCT = HERE / "data" / "raw" / "structures"
OUT = HERE / "results" / "scores"
THERMO = Path(os.environ.get("THERMOMPNN_DIR", "third_party/ThermoMPNN"))
sys.path.insert(0, str(THERMO))

import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from train_thermompnn import TransferModelPL  # noqa: E402
from protein_mpnn_utils import alt_parse_PDB  # noqa: E402
from datasets import Mutation  # noqa: E402

ACC = {
    "CYP2C9": "P11712", "VKORC1": "Q9BQB6", "NUDT15": "Q9NV35", "PTEN": "P60484",
    "GCK": "P35557", "G6PD": "P11413", "PRKN": "O60260",
    "ARAF": "P10398", "BRAF": "P15056", "EGFR": "P00533", "ERBB2": "P04626",
    "GRB2": "P62993", "KRAS": "P01116-2", "KSR1": "Q8IVT5", "KSR2": "Q6VAB6",
    "MAP2K1": "Q02750", "MAP2K2": "P36507", "MET": "P08581", "MRAS": "O14807",
    "PTPN11": "Q06124", "RAF1": "P04049", "RET": "P07949", "SOS1": "Q07889",
    "SOS2": "Q07890",
}


def preflight() -> None:
    """前置检查：权重存在且 md5 与登记值一致。3 秒内失败，而不是跑到一半才炸。

    md5 那一行不能省：如果 27 之后换了一个不同版本，路径还在、md5 变了，
    那是最危险的静默替换——脚本会照常跑完，给出另一套分数。
    """
    import hashlib
    weight = THERMO / "models" / "thermoMPNN_default.pt"
    expected = "da6f7cf27d921e26af832b112b83cebb"
    if not weight.exists():
        raise SystemExit(f"权重不存在：{weight}（权威副本在 27，见 logs/INSTALLED_TOOLS.md）")
    h = hashlib.md5()
    with open(weight, "rb") as f:
        for buf in iter(lambda: f.read(1 << 20), b""):
            h.update(buf)
    if h.hexdigest() != expected:
        raise SystemExit(f"权重 md5 不符：{h.hexdigest()} != {expected}"
                         f"（可能被替换成别的版本，停下来查）")


def load_model():
    cfg = OmegaConf.create({
        "platform": {"accel": "gpu", "cache_dir": "/tmp", "thermompnn_dir": str(THERMO)},
        "training": {"num_workers": 0, "learn_rate": 0.001, "epochs": 100, "lr_schedule": True},
        "model": {"hidden_dims": [64, 32], "subtract_mut": True, "num_final_layers": 2,
                  "freeze_weights": True, "load_pretrained": True, "lightattn": True,
                  "lr_schedule": True},
    })
    model = TransferModelPL.load_from_checkpoint(
        str(THERMO / "models" / "thermoMPNN_default.pt"), cfg=cfg, weights_only=False).model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return model.eval().to(device), device


def chain_index_map(pdb_path: Path, chain_name: str = "A") -> dict[int, int]:
    """{author resnum: 0-based index in chain order}，与 alt_parse_PDB 的排序一致。"""
    import gemmi
    st = gemmi.read_structure(str(pdb_path))
    model = st[0]
    if chain_name not in [c.name for c in model]:
        return {}
    idx, i = {}, 0
    for res in model[chain_name]:
        if res.het_flag == "H":
            continue
        if {"N", "CA", "C"} <= {a.name for a in res}:
            idx[res.seqid.num] = i
            i += 1
    return idx


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--genes", nargs="*", default=None)
    ap.add_argument("--out-dir", default=str(OUT))
    args = ap.parse_args()
    outdir = Path(args.out_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    preflight()
    model, device = load_model()
    print(f"device={device}", flush=True)

    genes = args.genes or list(ACC)
    t0 = time.time()
    for gene in genes:
        outp = outdir / f"thermompnn_{gene}.csv"
        if outp.exists():
            print(f"{gene}: 已存在，跳过", flush=True)
            continue
        pdb = STRUCT / f"AF-{ACC[gene]}-F1-model_v6.pdb"
        paired = next((PROC / f"{t}_{gene}.csv" for t in ("T1", "T2")
                       if (PROC / f"{t}_{gene}.csv").exists()), None)
        if not pdb.exists() or paired is None:
            print(f"{gene}: 缺结构或配对，跳过", flush=True)
            continue
        parsed = alt_parse_PDB(str(pdb), ["A"])
        if not parsed:
            print(f"{gene}: 解析失败", flush=True)
            continue
        pdbfile = parsed[0]
        idx_map = chain_index_map(pdb, "A")
        seq = pdbfile["seq"]

        muts, meta, mismatched = [], [], 0
        for r in csv.DictReader(open(paired)):
            pos = int(r["pos"])
            i = idx_map.get(pos)
            if i is None or i >= len(seq) or seq[i] != r["wt"]:
                mismatched += 1
                continue
            muts.append(Mutation(position=i, wildtype=r["wt"], mutation=r["mut"],
                                 ddG=None, pdb=pdbfile["name"]))
            meta.append(r["variant"])
        if not muts:
            print(f"{gene}: 无可用突变（错配 {mismatched}）", flush=True)
            continue
        with torch.inference_mode():
            preds, _ = model([pdbfile], muts)
        # ThermoMPNN 返回的是每个突变一个 dict（含 'ddG' 等字段），不是裸浮点
        vals, skipped_no_ddg = [], 0
        for out in preds:
            v = out.get("ddG") if isinstance(out, dict) else out
            if v is None:
                vals.append(float("nan"))
                skipped_no_ddg += 1
            else:
                vals.append(float(v))
        recs = []
        for variant, m, ddg in zip(meta, muts, vals):
            if ddg != ddg:            # NaN
                continue
            recs.append(dict(variant=variant, pos=m.position + 1, wt=m.wildtype,
                             mut=m.mutation, ddg=ddg, score=-ddg))
        if skipped_no_ddg:
            print(f"{gene}: {skipped_no_ddg} 个突变无 ddG，已丢弃", flush=True)
        with open(outp, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["variant", "pos", "wt", "mut", "ddg", "score"])
            w.writeheader()
            w.writerows(recs)
        print(f"{gene}: L={len(seq)} 打分 {len(recs)} 条（位点错配跳过 {mismatched}） "
              f"({time.time() - t0:.0f}s 累计)", flush=True)
    print(f"总耗时 {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
