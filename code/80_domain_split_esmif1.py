#!/usr/bin/env python3
"""80_domain_split_esmif1.py — Track 07: Long-Chain (>1,022 aa) Intact-Domain ESM-IF1 Control.

Splits the 6 long chains (EGFR, ERBB2, MET, RET, SOS1, SOS2) at low-pLDDT (<70, 15-aa smoothed)
disordered linkers while protecting UniProt catalytic domains and PAE <= 12 A blocks, re-scores
each intact domain (< 1,022 aa) using the exact audited `code/55_score_esmif1.py` cached-encoder
logic (`score = wt_loss - mut_loss`), writes `results/scores/esmif1_domain_<GENE>.csv`, and
compares against midpoint-windowed `esmif1_<GENE>.csv` (Spearman rho, DP-P@24, ZHR@24).

Step 1 (CPU preflight, 5 sec):
  python3 code/80_domain_split_esmif1.py --plan-only
Step 2 (RTX 5070 8 GB, ~45–60 min, peak VRAM <= 4.5 GB):
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  GPU_TAG=29-esmif1-domain-t07 GPU_WAIT=7200 \
  bash scripts/with_gpu.sh \
    python code/80_domain_split_esmif1.py
"""
from __future__ import annotations

import argparse
import argparse as _argparse
import csv
import gc
import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent.parent
PROC = HERE / "data" / "processed" / "paired"
RAW_STRUCT = HERE / "data" / "raw" / "structures"
PAE_DIR = HERE / "data" / "raw" / "afdb_pae"
DOMAIN_PDB_DIR = HERE / "data" / "processed" / "domain_pdbs"
SCORES_DIR = HERE / "results" / "scores"
ESMIF1_PT = HERE / "data" / "models" / "esm_if1_gvp4_t16_142M_UR50.pt"
PLAN_JSON = HERE / "results" / "longchain_domain_plan.json"
EVAL_JSON = HERE / "results" / "longchain_domain_eval.json"

MAX_DOMAIN_LEN = 900
SMOOTH_WIN = 15
PLDDT_CUT = 70.0
PAE_GUARD_A = 12.0

LONG_CHAINS = {
    "EGFR":  {"uniprot": "P00533", "L": 1210, "protected": [(712, 979)]},
    "ERBB2": {"uniprot": "P04626", "L": 1255, "protected": [(720, 987)]},
    "MET":   {"uniprot": "P08581", "L": 1390, "protected": [(1078, 1345)]},
    "RET":   {"uniprot": "P07949", "L": 1114, "protected": [(724, 1016)]},
    "SOS1":  {"uniprot": "Q07889", "L": 1333, "protected": [(597, 741), (780, 1019)]},
    "SOS2":  {"uniprot": "Q07890", "L": 1332, "protected": [(595, 739), (778, 1017)]},
}

AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}


def parse_pdb_plddt(pdb_path: Path) -> tuple[list[int], str, np.ndarray]:
    resseqs, aas, plddts = [], [], []
    seen = set()
    with open(pdb_path, "r", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("ATOM") and line[12:16].strip() == "CA" and line[21] == "A":
                r = int(line[22:26])
                if r in seen:
                    continue
                seen.add(r)
                resseqs.append(r)
                aas.append(AA3_TO_1.get(line[17:20].strip(), "X"))
                plddts.append(float(line[60:66]))
    return resseqs, "".join(aas), np.array(plddts, dtype=float)


def load_pae_matrix(uniprot: str) -> np.ndarray | None:
    p = PAE_DIR / f"AF-{uniprot}-F1-predicted_aligned_error_v6.json"
    if not p.exists():
        return None
    raw = json.loads(p.read_text(encoding="utf-8"))
    obj = raw[0] if isinstance(raw, list) else raw
    if "predicted_aligned_error" in obj:
        return np.asarray(obj["predicted_aligned_error"], dtype=float)
    return None


def find_safe_cutpoints(L: int, plddt: np.ndarray, protected: list[tuple[int, int]], pae: np.ndarray | None) -> list[tuple[int, int]]:
    """Return contiguous 1-based inclusive segments [start, end], each <= MAX_DOMAIN_LEN, never splitting protected domains."""
    kernel = np.ones(SMOOTH_WIN) / SMOOTH_WIN
    smooth = np.convolve(np.pad(plddt, (SMOOTH_WIN // 2, SMOOTH_WIN // 2), mode="edge"), kernel, mode="valid")[:L]

    def is_protected(cut1: int) -> bool:
        return any(s <= cut1 < e for s, e in protected)

    def pae_cost(cut1: int) -> float:
        if pae is None or pae.shape[0] != L:
            return 0.0
        lo = max(0, cut1 - 40)
        hi = min(L, cut1 + 40)
        block = pae[lo:cut1, cut1:hi]
        return float(np.mean(block < PAE_GUARD_A)) if block.size else 0.0

    # Recursive split for any segment > MAX_DOMAIN_LEN
    segments = [(1, L)]
    final_segs: list[tuple[int, int]] = []
    while segments:
        s, e = segments.pop(0)
        if (e - s + 1) <= MAX_DOMAIN_LEN:
            final_segs.append((s, e))
            continue
        # Search best cut in [s + 150, e - 150] preferring smooth pLDDT < 70, low PAE coupling, and outside protected ranges
        lo_c, hi_c = max(s + 150, e - MAX_DOMAIN_LEN), min(e - 150, s + MAX_DOMAIN_LEN - 1)
        if lo_c >= hi_c:
            lo_c, hi_c = s + 100, e - 100
        best_cut, best_score = (s + e) // 2, float("inf")
        for c in range(lo_c, hi_c + 1):
            if is_protected(c):
                continue
            sc = float(smooth[c - 1]) + 100.0 * pae_cost(c)
            if sc < best_score:
                best_score, best_cut = sc, c
        segments.insert(0, (best_cut + 1, e))
        segments.insert(0, (s, best_cut))
    return sorted(final_segs)


def slice_domain_pdb(src_pdb: Path, dst_pdb: Path, start1: int, end1: int) -> None:
    dst_pdb.parent.mkdir(parents=True, exist_ok=True)
    kept = []
    with open(src_pdb, "r", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("ATOM") and line[21] == "A":
                r = int(line[22:26])
                if start1 <= r <= end1:
                    kept.append(line)
    dst_pdb.write_text("".join(kept) + "END\n", encoding="utf-8")


def read_paired(gene: str) -> list[dict]:
    for prefix in ("T1", "T2"):
        p = PROC / f"{prefix}_{gene}.csv"
        if p.exists():
            with open(p, newline="", encoding="utf-8") as fh:
                return list(csv.DictReader(fh))
    raise FileNotFoundError(f"Paired CSV not found for {gene}")


def evaluate_before_after(gene: str) -> dict:
    rows = read_paired(gene)
    obs = {r["variant"]: (float(r["score_abundance"]), float(r["score_activity"])) for r in rows}
    ab_all = np.array([v[0] for v in obs.values()])
    ac_all = np.array([v[1] for v in obs.values()])
    dual80 = {v for v, (a, b) in obs.items() if a >= np.quantile(ab_all, 0.8) and b >= np.quantile(ac_all, 0.8)}

    res = {}
    for label, fname in (("windowed_esmif1", f"esmif1_{gene}.csv"), ("domain_esmif1", f"esmif1_domain_{gene}.csv")):
        p = SCORES_DIR / fname
        if not p.exists():
            continue
        with open(p, newline="", encoding="utf-8") as fh:
            sc = {r["variant"]: float(r["score"]) for r in csv.DictReader(fh)}
        keys = [v for v in obs if v in sc]
        x = np.array([sc[v] for v in keys])
        ya = np.array([obs[v][0] for v in keys])
        yc = np.array([obs[v][1] for v in keys])
        top24 = sorted(keys, key=lambda v: (-sc[v], v))[:24]
        hits = sum(v in dual80 for v in top24)
        res[label] = {
            "n": len(keys),
            "rho_ab": round(float(spearmanr(x, ya).statistic), 4),
            "rho_act": round(float(spearmanr(x, yc).statistic), 4),
            "dp_p24": round(hits / 24.0, 4),
            "zhr24": 1.0 if hits == 0 else 0.0,
        }
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description="Track 07: Intact-domain ESM-IF1 scoring for 6 long chains.")
    ap.add_argument("--plan-only", action="store_true", help="CPU preflight: compute domain cuts and slice PDBs only")
    ap.add_argument("--genes", default=None)
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    genes = [g.strip() for g in args.genes.split(",")] if args.genes else list(LONG_CHAINS)
    plan = {}
    for g in genes:
        spec = LONG_CHAINS[g]
        pdb = RAW_STRUCT / f"AF-{spec['uniprot']}-F1-model_v6.pdb"
        resseqs, seq, plddt = parse_pdb_plddt(pdb)
        pae = load_pae_matrix(spec["uniprot"])
        segs = find_safe_cutpoints(len(seq), plddt, spec["protected"], pae)
        dom_files = []
        for idx, (s, e) in enumerate(segs):
            dp = DOMAIN_PDB_DIR / f"{g}_dom{idx}_{s}_{e}.pdb"
            slice_domain_pdb(pdb, dp, s, e)
            dom_files.append({"dom_idx": idx, "start": s, "end": e, "len": e - s + 1, "pdb": str(dp)})
        plan[g] = {"uniprot": spec["uniprot"], "L": len(seq), "pae_used": pae is not None,
                   "protected": spec["protected"], "domains": dom_files}
        print(f"[PLAN] {g} (L={len(seq)}): {[(d['start'], d['end']) for d in dom_files]} (PAE={pae is not None})", flush=True)

    PLAN_JSON.parent.mkdir(parents=True, exist_ok=True)
    PLAN_JSON.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    if args.plan_only:
        print(f"[DONE] Domain plan saved -> {PLAN_JSON}", flush=True)
        return 0

    import torch
    import torch.nn.functional as F
    torch.serialization.add_safe_globals([_argparse.Namespace])
    import esm
    from esm.inverse_folding import util

    dev = torch.device(args.device)
    use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    model, alphabet = esm.pretrained.load_model_and_alphabet_local(str(ESMIF1_PT))
    model.eval().to(dev)
    bc = util.CoordBatchConverter(alphabet)

    eval_out = {}
    for g in genes:
        out_csv = SCORES_DIR / f"esmif1_domain_{g}.csv"
        if not out_csv.exists() or args.overwrite:
            t0 = time.time()
            rows = read_paired(g)
            scores: dict[str, float] = {}
            syn: list[dict] = []
            for dom in plan[g]["domains"]:
                s1, e1, dp = dom["start"], dom["end"], dom["pdb"]
                coords, seq = util.load_coords(dp, "A")
                dom_rows = [r for r in rows if s1 <= int(r["pos"]) <= e1]
                non_syn = []
                for r in dom_rows:
                    p0 = int(r["pos"]) - s1
                    if 0 <= p0 < len(seq) and seq[p0] == r["wt"]:
                        if r["wt"] == r["mut"]:
                            syn.append(r)
                        else:
                            non_syn.append((r, p0))
                if not non_syn:
                    continue

                c, conf, _, tok, pad = bc([(coords, None, seq)])
                c, conf, pad, tok = c.to(dev), conf.to(dev), pad.to(dev), tok.to(dev)
                with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    enc = model.encoder(c, pad, conf)
                    lg_wt, _ = model.decoder(tok[:, :-1], encoder_out=enc)
                    wt_loss = float(F.cross_entropy(lg_wt.float(), tok[:, 1:], reduction="none").sum().cpu())
                enc1, mask1 = enc["encoder_out"][0], enc["encoder_padding_mask"][0]

                mut_seqs = [seq[:p0] + r["mut"] + seq[p0 + 1:] for r, p0 in non_syn]
                bs = args.batch_size
                for i in range(0, len(mut_seqs), bs):
                    chunk = mut_seqs[i:i + bs]
                    B = len(chunk)
                    _, _, _, t, _ = bc([(coords, None, ms) for ms in chunk])
                    t = t.to(dev)
                    e_in = {"encoder_out": [enc1.expand(-1, B, -1).contiguous()],
                            "encoder_padding_mask": [mask1.expand(B, -1).contiguous()]}
                    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        lg, _ = model.decoder(t[:, :-1], encoder_out=e_in)
                        loss = F.cross_entropy(lg.float(), t[:, 1:], reduction="none").sum(1).cpu().numpy()
                    for (r, _), ml in zip(non_syn[i:i + B], loss):
                        scores[r["variant"]] = wt_loss - float(ml)

                del c, conf, pad, tok, enc, enc1, mask1
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            tmp = out_csv.with_suffix(".csv.tmp")
            with open(tmp, "w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["variant", "pos", "wt", "mut", "score"])
                for r in rows:
                    v = r["variant"]
                    if v in scores:
                        w.writerow([v, r["pos"], r["wt"], r["mut"], f"{scores[v]:.10g}"])
                for r in syn:
                    w.writerow([r["variant"], r["pos"], r["wt"], r["mut"], "0.0"])
            tmp.replace(out_csv)
            print(f"[Domain ESM-IF1] {g}: scored={len(scores)+len(syn)} in {time.time()-t0:.1f}s -> {out_csv.name}", flush=True)
        eval_out[g] = evaluate_before_after(g)
        print(f"  [Compare {g}] {eval_out[g]}", flush=True)

    EVAL_JSON.write_text(json.dumps(eval_out, indent=2), encoding="utf-8")
    print(f"[DONE] Comparison saved -> {EVAL_JSON}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
