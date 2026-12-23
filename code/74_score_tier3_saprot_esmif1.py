#!/usr/bin/env python3
"""74_score_tier3_saprot_esmif1.py — Track 02: Tier 3 (BglB, SHP2) SaProt-650M-AF2 & ESM-IF1 scoring.

100% repo-native drop-in script reusing the exact audited logic of:
  - code/56_score_saprot.py       (Foldseek 3Di extraction, AA x 3Di vocab, 21-state masked-marginal sum)
  - code/55_score_esmif1.py       (cached encoder WT loss - mutant loss, CoordBatchConverter)
  - code/19_score_tier3.py        (BglB +3 offset on 2JIE chain A; SHP2 offset 0 on AF-Q06124-F1-model_v6.pdb)

Bug fixes over generic script:
  1. BglB coordinate offset: dataset_pos + 3 == 2JIE chain A resSeq (78/78 = 100.0% WT match).
  2. Crystal B-factor vs. pLDDT: 2JIE.pdb is a crystal structure; B-factor is Debye-Waller (lower = ordered),
     NOT AlphaFold pLDDT. Apply `pLDDT < 70 -> '#'` ONLY when `is_alphafold=True` (SHP2).
  3. SaProt 3Di alphabet & logits indexing: exact `STRUC = "pynwrqhgdlvtmfsaeikc#"`, 21-state sum,
     mask only AA (`full[:2*p] + "#" + full[2*p+1:]`), read `logits[j, p + 1]` (+1 for `<cls>`).
  4. CC-BY-NC-ND 4.0 compliance: SHP2 per-variant scores written strictly to gitignored
     `data/private_shp2/scores/`; public summary JSON/CSV hold aggregates only.

RTX 5070 (8 GB) execution (~1.5 min total, peak VRAM <= 3.5 GB):
  GPU_TAG=29-tier3-t02 GPU_WAIT=7200 bash scripts/with_gpu.sh \
    python code/74_score_tier3_saprot_esmif1.py
"""
from __future__ import annotations

import argparse
import argparse as _argparse
import csv
import gc
import json
import math
import os
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu, spearmanr

HERE = Path(__file__).resolve().parent.parent
RAW = HERE / "data" / "raw"
STRUCT = RAW / "structures"
TIER3_DEFAULT = HERE / "data" / "processed" / "tier3" / "tier3_paired.csv"
TIER3_BGLB_ONLY = HERE / "data" / "processed" / "tier3" / "tier3_BglB_only.csv"
CACHE_3DI = HERE / "data" / "processed" / "3di_tier3"
OUT_PUBLIC_SCORES = HERE / "results" / "scores"
OUT_PRIVATE_SHP2_DEFAULT = HERE / "data" / "private_shp2" / "scores"
OUT_SUMMARY_JSON = HERE / "results" / "tier3_saprot_esmif1_summary.json"
OUT_SUMMARY_CSV = HERE / "results" / "tier3_saprot_esmif1_summary.csv"
OUT_QC_JSON = HERE / "results" / "tier3_saprot_esmif1_qc.json"

SAPROT_DIR = HERE / "data" / "models" / "SaProt_650M_AF2"
ESMIF1_PT = HERE / "data" / "models" / "esm_if1_gvp4_t16_142M_UR50.pt"
FOLDSEEK = Path(os.environ.get("FOLDSEEK_BIN", "foldseek"))

AA = "ACDEFGHIKLMNPQRSTVWY"
STRUC = "pynwrqhgdlvtmfsaeikc#"
MAXLEN = 1022

AA3 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}

SPEC = {
    "BglB": {
        "pdb": RAW / "tier3" / "2JIE.pdb",
        "chain": "A",
        "offset": 3,
        "is_alphafold": False,
        "private": False,
    },
    "SHP2": {
        "pdb": STRUCT / "AF-Q06124-F1-model_v6.pdb",
        "chain": "A",
        "offset": 0,
        "is_alphafold": True,
        "private": True,
    },
}


def extract_chain_pdb(src_pdb: Path, chain: str, dst_pdb: Path) -> tuple[list[int], list[str], list[float]]:
    resseqs: list[int] = []
    aas: list[str] = []
    bfacs: list[float] = []
    seen_res: set[tuple[int, str]] = set()
    kept_lines: list[str] = []

    with open(src_pdb, "r", encoding="utf-8") as fh:
        for line in fh:
            if not line.startswith("ATOM") or line[21] != chain or line[16] not in (" ", "A"):
                continue
            kept_lines.append(line)
            if line[12:16].strip() == "CA":
                key = (int(line[22:26]), line[26])
                if key in seen_res:
                    continue
                seen_res.add(key)
                resseqs.append(key[0])
                aas.append(AA3.get(line[17:20].strip(), "X"))
                bfacs.append(float(line[60:66]))

    if not kept_lines:
        raise RuntimeError(f"No ATOM records for chain {chain} in {src_pdb}")
    dst_pdb.write_text("".join(kept_lines) + "END\n", encoding="utf-8")
    return resseqs, aas, bfacs


def load_tier3_variants(tier3_csv: Path, dataset: str) -> list[dict]:
    with open(tier3_csv, newline="", encoding="utf-8") as fh:
        return [r for r in csv.DictReader(fh) if r["dataset"] == dataset]


def get_3di_tier3(dataset: str, spec: dict, foldseek_bin: Path, force: bool = False) -> dict:
    CACHE_3DI.mkdir(parents=True, exist_ok=True)
    cf = CACHE_3DI / f"{dataset}.json"
    if cf.exists() and not force:
        return json.loads(cf.read_text(encoding="utf-8"))

    pdb = Path(spec["pdb"])
    chain = spec["chain"]
    is_af = bool(spec["is_alphafold"])

    with tempfile.TemporaryDirectory() as td:
        chain_pdb = Path(td) / f"{dataset}_chain{chain}.pdb"
        resseqs, ca_aas, bfacs = extract_chain_pdb(pdb, chain, chain_pdb)
        tsv = Path(td) / "x.tsv"
        subprocess.run(
            [str(foldseek_bin), "structureto3didescriptor", "-v", "0",
             "--threads", "1", str(chain_pdb), str(tsv)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        lines = [ln for ln in tsv.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            raise RuntimeError(f"Foldseek returned empty 3Di output for {dataset}")
        parts = lines[0].split("\t")
        aa_seq, struc = parts[1], parts[2]

    assert len(aa_seq) == len(struc) == len(resseqs) == len(bfacs)
    assert sum(a != b for a, b in zip(aa_seq, ca_aas)) == 0

    if is_af:
        struc_masked = "".join(c if p >= 70.0 else "#" for c, p in zip(struc, bfacs))
        n_low_plddt = int(sum(p < 70.0 for p in bfacs))
    else:
        struc_masked = struc
        n_low_plddt = 0

    rec = {
        "gene": dataset,
        "pdb": str(pdb),
        "chain": chain,
        "is_alphafold": is_af,
        "aa": aa_seq,
        "struc": struc_masked,
        "resseqs": resseqs,
        "plddt": bfacs if is_af else None,
        "b_factor_raw": bfacs if not is_af else None,
        "n_low_plddt": n_low_plddt,
    }
    cf.write_text(json.dumps(rec), encoding="utf-8")
    return rec


def windows_for(L: int) -> list[tuple[int, int]]:
    return [(0, L)] if L <= MAXLEN else [(0, MAXLEN), (L - MAXLEN, L)]


def assign_window(pos0: int, wins: list[tuple[int, int]]) -> tuple[int, int] | None:
    ok = [w for w in wins if w[0] <= pos0 < w[1]]
    return min(ok, key=lambda w: abs(pos0 - (w[0] + w[1] - 1) / 2)) if ok else None


def release_vram(*objs) -> None:
    import torch
    for obj in objs:
        try:
            del obj
        except Exception:
            pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def check_gitignore_guard(private_dir: Path) -> None:
    try:
        res = subprocess.run(
            ["git", "-C", str(HERE), "check-ignore", "-q", str(private_dir)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        if res.returncode != 0:
            print(f"[WARN] SHP2 private dir NOT gitignored: {private_dir} (add to .gitignore!)", flush=True)
    except FileNotFoundError:
        pass


def output_path_for(model_prefix: str, dataset: str, private_shp2_dir: Path) -> Path:
    if SPEC[dataset]["private"]:
        private_shp2_dir.mkdir(parents=True, exist_ok=True)
        return private_shp2_dir / f"{model_prefix}_{dataset}.csv"
    OUT_PUBLIC_SCORES.mkdir(parents=True, exist_ok=True)
    return OUT_PUBLIC_SCORES / f"{model_prefix}_{dataset}.csv"


def write_score_csv(outp: Path, variants: list[dict], scores: dict[str, float], syn: list[dict]) -> None:
    outp.parent.mkdir(parents=True, exist_ok=True)
    tmp = outp.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["variant", "pos", "wt", "mut", "score"])
        for r in variants:
            v = r["variant"]
            if v in scores:
                w.writerow([v, r["pos"], r["wt"], r["mut"], f"{scores[v]:.10g}"])
        for r in syn:
            w.writerow([r["variant"], r["pos"], r["wt"], r["mut"], "0.0"])
    tmp.replace(outp)


def score_saprot_all(
    datasets: list[str],
    tier3_csv: Path,
    private_shp2_dir: Path,
    batch_size: int,
    device: str,
    foldseek_bin: Path,
    force_3di: bool,
    overwrite: bool,
) -> dict:
    import torch
    from transformers import EsmForMaskedLM, EsmTokenizer

    tok = EsmTokenizer.from_pretrained(SAPROT_DIR)
    vocab = tok.get_vocab()
    aa_ids = {a: [vocab[a + c] for c in STRUC] for a in AA}

    t0 = time.time()
    model = EsmForMaskedLM.from_pretrained(SAPROT_DIR, torch_dtype=torch.bfloat16)
    model.eval().to(torch.device(device))
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    print(f"[SaProt] loaded in {time.time() - t0:.1f}s (bf16 on {device})", flush=True)

    qc: dict = {"model": str(SAPROT_DIR), "dtype": "bfloat16", "datasets": {}}
    for ds in datasets:
        spec = SPEC[ds]
        outp = output_path_for("saprot_650m", ds, private_shp2_dir)
        if outp.exists() and not overwrite:
            print(f"[SaProt] {ds}: exists at {outp}, skipping", flush=True)
            continue

        tg = time.time()
        variants = load_tier3_variants(tier3_csv, ds)
        if not variants:
            continue

        rec = get_3di_tier3(ds, spec, foldseek_bin, force=force_3di)
        L = len(rec["aa"])
        wins = windows_for(L)
        idx_by_resseq = {rs: i for i, rs in enumerate(rec["resseqs"])}

        by_win: dict[tuple[int, int], dict[int, list[dict]]] = {w: {} for w in wins}
        syn: list[dict] = []
        skipped = 0

        for r in variants:
            resseq = int(r["pos"]) + spec["offset"]
            pos0 = idx_by_resseq.get(resseq)
            if pos0 is None or pos0 < 0 or pos0 >= L or rec["aa"][pos0] != r["wt"]:
                skipped += 1
                continue
            if r["wt"] == r["mut"]:
                syn.append(r)
                continue
            w = assign_window(pos0, wins)
            if w is None:
                skipped += 1
                continue
            by_win[w].setdefault(pos0, []).append(r)

        assert skipped == 0, f"{ds}: WT/pos mismatch count={skipped} (check offset={spec['offset']})"

        scores: dict[str, float] = {}
        for w, posmap in by_win.items():
            if not posmap:
                continue
            s, e = w
            aa_win, st_win = rec["aa"][s:e], rec["struc"][s:e]
            full = "".join(a + b.lower() for a, b in zip(aa_win, st_win))
            local = {p - s: rows for p, rows in posmap.items()}
            positions = sorted(local)
            bs = min(batch_size, 2) if (e - s) > 800 else batch_size
            for i in range(0, len(positions), bs):
                chunk = positions[i:i + bs]
                seqs = [full[:2 * p] + "#" + full[2 * p + 1:] for p in chunk]
                inp = {k: v.to(torch.device(device)) for k, v in tok(seqs, return_tensors="pt", padding=True).items()}
                with torch.inference_mode():
                    logits = model(**inp).logits.float()
                for j, p in enumerate(chunk):
                    probs = torch.softmax(logits[j, p + 1], dim=-1)
                    p_wt = sum(float(probs[k]) for k in aa_ids[aa_win[p]])
                    for r in local[p]:
                        p_mut = sum(float(probs[k]) for k in aa_ids[r["mut"]])
                        scores[r["variant"]] = math.log(max(p_mut, 1e-30) / max(p_wt, 1e-30))

        write_score_csv(outp, variants, scores, syn)
        allv = list(scores.values()) + [0.0] * len(syn)
        peak_gb = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
        qc["datasets"][ds] = {
            "n_seq": L, "offset": spec["offset"], "is_alphafold": spec["is_alphafold"],
            "n_low_plddt": rec["n_low_plddt"], "n_variants": len(allv), "n_skipped": skipped,
            "score_min": float(min(allv)), "score_max": float(max(allv)),
            "n_nonfinite": int(sum(not math.isfinite(x) for x in allv)),
            "peak_vram_gb": round(peak_gb, 3), "seconds": round(time.time() - tg, 1),
            "private_output": bool(spec["private"]),
        }
        print(f"[SaProt] {ds}: n={len(allv)} low_plddt={rec['n_low_plddt']} peak={peak_gb:.2f}GB {time.time()-tg:.1f}s -> {outp}", flush=True)

    release_vram(model, tok)
    return qc


def score_esmif1_all(
    datasets: list[str],
    tier3_csv: Path,
    private_shp2_dir: Path,
    batch_size: int,
    device: str,
    overwrite: bool,
) -> dict:
    import torch
    import torch.nn.functional as F

    torch.serialization.add_safe_globals([_argparse.Namespace])
    import esm
    from esm.inverse_folding import util

    dev = torch.device(device)
    use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()

    t0 = time.time()
    model, alphabet = esm.pretrained.load_model_and_alphabet_local(str(ESMIF1_PT))
    model.eval().to(dev)
    bc = util.CoordBatchConverter(alphabet)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    print(f"[ESM-IF1] loaded in {time.time() - t0:.1f}s (bf16_amp={use_bf16} on {device})", flush=True)

    qc: dict = {"model": str(ESMIF1_PT), "bf16_amp": use_bf16, "datasets": {}}
    for ds in datasets:
        spec = SPEC[ds]
        outp = output_path_for("esmif1", ds, private_shp2_dir)
        if outp.exists() and not overwrite:
            print(f"[ESM-IF1] {ds}: exists at {outp}, skipping", flush=True)
            continue

        tg = time.time()
        variants = load_tier3_variants(tier3_csv, ds)
        if not variants:
            continue

        with tempfile.TemporaryDirectory() as td:
            chain_pdb = Path(td) / f"{ds}_chain{spec['chain']}.pdb"
            resseqs, ca_aas, _ = extract_chain_pdb(Path(spec["pdb"]), spec["chain"], chain_pdb)
            coords, seq = util.load_coords(str(chain_pdb), spec["chain"])

        n = len(seq)
        assert n == len(resseqs) and sum(a != b for a, b in zip(seq, ca_aas)) == 0
        idx_by_resseq = {rs: i for i, rs in enumerate(resseqs)}

        c, conf, _, tok, pad = bc([(coords, None, seq)])
        c, conf, pad, tok = c.to(dev), conf.to(dev), pad.to(dev), tok.to(dev)
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            enc = model.encoder(c, pad, conf)
            logits, _ = model.decoder(tok[:, :-1], encoder_out=enc)
            wt_loss = float(F.cross_entropy(logits.float(), tok[:, 1:], reduction="none").sum().cpu())
        enc1, mask1 = enc["encoder_out"][0], enc["encoder_padding_mask"][0]

        rows, pos0_list, syn = [], [], []
        skipped = 0
        for r in variants:
            pos0 = idx_by_resseq.get(int(r["pos"]) + spec["offset"])
            if pos0 is None or pos0 < 0 or pos0 >= n or seq[pos0] != r["wt"]:
                skipped += 1
                continue
            if r["wt"] == r["mut"]:
                syn.append(r)
            else:
                rows.append(r)
                pos0_list.append(pos0)
        assert skipped == 0, f"{ds}: WT/pos mismatch count={skipped}"

        mut_seqs = [seq[:p] + r["mut"] + seq[p + 1:] for r, p in zip(rows, pos0_list)]
        losses = np.empty(len(mut_seqs), dtype=np.float64)
        bs = min(batch_size, 8) if n > 1022 else batch_size
        for i in range(0, len(mut_seqs), bs):
            chunk = mut_seqs[i:i + bs]
            B = len(chunk)
            _, _, _, t, _ = bc([(coords, None, s) for s in chunk])
            t = t.to(dev)
            e = {
                "encoder_out": [enc1.expand(-1, B, -1).contiguous()],
                "encoder_padding_mask": [mask1.expand(B, -1).contiguous()],
            }
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                lg, _ = model.decoder(t[:, :-1], encoder_out=e)
                loss = F.cross_entropy(lg.float(), t[:, 1:], reduction="none").sum(1)
            losses[i:i + B] = loss.cpu().numpy()

        scores = {r["variant"]: wt_loss - float(ml) for r, ml in zip(rows, losses)}
        write_score_csv(outp, variants, scores, syn)

        allv = list(scores.values()) + [0.0] * len(syn)
        peak_gb = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
        qc["datasets"][ds] = {
            "n_seq": n, "offset": spec["offset"], "n_variants": len(allv), "n_skipped": skipped,
            "wt_sum_loss": round(wt_loss, 4), "score_min": float(min(allv)), "score_max": float(max(allv)),
            "n_nonfinite": int(sum(not math.isfinite(x) for x in allv)),
            "peak_vram_gb": round(peak_gb, 3), "seconds": round(time.time() - tg, 1),
            "private_output": bool(spec["private"]),
        }
        print(f"[ESM-IF1] {ds}: n={len(allv)} peak={peak_gb:.2f}GB {time.time()-tg:.1f}s -> {outp}", flush=True)

    release_vram(model, alphabet, bc)
    return qc


def quantile(v: list[float], q: float) -> float:
    s = sorted(v)
    k = (len(s) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] if lo == hi else s[lo] + (s[hi] - s[lo]) * (k - lo)


def load_scores_csv(path: Path) -> dict[str, float]:
    if not path.exists():
        return {}
    with open(path, newline="", encoding="utf-8") as fh:
        return {r["variant"]: float(r["score"]) for r in csv.DictReader(fh)}


def safe_auroc(pos: list[float], neg: list[float]) -> float | None:
    if not pos or not neg:
        return None
    u = mannwhitneyu(pos, neg, alternative="two-sided").statistic
    return float(u / (len(pos) * len(neg)))


def build_aggregate_summary(datasets: list[str], tier3_csv: Path, private_shp2_dir: Path) -> tuple[dict, list[dict]]:
    models = ["esm2_650m", "mpnn", "thermompnn", "saprot_650m", "esmif1"]
    summary: dict = {
        "generated_by": "code/74_score_tier3_saprot_esmif1.py",
        "cc_by_nc_nd_notice": "SHP2 statistics are aggregate-only; no per-variant records or scores are stored here.",
        "datasets": {},
    }
    flat_rows: list[dict] = []

    for ds in datasets:
        variants = load_tier3_variants(tier3_csv, ds)
        if not variants:
            continue
        obs = {r["variant"]: (float(r["stability"]), float(r["activity"])) for r in variants}
        s80 = quantile([v[0] for v in obs.values()], 0.80)
        a80 = quantile([v[1] for v in obs.values()], 0.80)
        dual_all = {k for k, (st, ac) in obs.items() if st >= s80 and ac >= a80}

        ds_out: dict = {"n_observed": len(obs), "n_dual_p80": len(dual_all), "models": {}}
        for m in models:
            if SPEC[ds]["private"] and m in ("saprot_650m", "esmif1"):
                p = private_shp2_dir / f"{m}_{ds}.csv"
            else:
                p = OUT_PUBLIC_SCORES / f"{m}_{ds}.csv"
                if not p.exists() and SPEC[ds]["private"]:
                    p = private_shp2_dir / f"{m}_{ds}.csv"
            sc = load_scores_csv(p)
            keys = [k for k in obs if k in sc]
            if not keys:
                continue
            x = np.array([sc[k] for k in keys], dtype=float)
            y_stab = np.array([obs[k][0] for k in keys], dtype=float)
            y_act = np.array([obs[k][1] for k in keys], dtype=float)
            r_stab, p_stab = spearmanr(x, y_stab)
            r_act, p_act = spearmanr(x, y_act)
            auc = safe_auroc([sc[k] for k in keys if k in dual_all], [sc[k] for k in keys if k not in dual_all])
            mrec = {
                "n": len(keys),
                "rho_stability": round(float(r_stab), 4), "p_stability": float(f"{p_stab:.3e}"),
                "rho_activity": round(float(r_act), 4), "p_activity": float(f"{p_act:.3e}"),
                "auroc_dual_p80": round(auc, 4) if auc is not None else None,
            }
            ds_out["models"][m] = mrec
            flat_rows.append({"dataset": ds, "model": m, **mrec})
        summary["datasets"][ds] = ds_out
    return summary, flat_rows


def main() -> int:
    ap = argparse.ArgumentParser(description="Track 02: Tier 3 (BglB, SHP2) SaProt-650M-AF2 & ESM-IF1 scoring.")
    ap.add_argument("--datasets", default="BglB,SHP2", help="Comma-separated subset: BglB,SHP2")
    ap.add_argument("--tier3-csv", type=Path, default=None)
    ap.add_argument("--shp2-private-dir", type=Path, default=OUT_PRIVATE_SHP2_DEFAULT)
    ap.add_argument("--foldseek-bin", type=Path, default=FOLDSEEK)
    ap.add_argument("--saprot-batch-size", type=int, default=4)
    ap.add_argument("--esmif1-batch-size", type=int, default=16)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--force-3di", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()

    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    for d in datasets:
        if d not in SPEC:
            raise SystemExit(f"Unknown dataset: {d} (expected BglB, SHP2)")

    tier3_csv = args.tier3_csv or (TIER3_DEFAULT if TIER3_DEFAULT.exists() else TIER3_BGLB_ONLY)
    if not tier3_csv.exists():
        raise SystemExit(f"Tier 3 paired CSV not found: {tier3_csv}")

    if "SHP2" in datasets:
        check_gitignore_guard(args.shp2_private_dir)

    qc_all: dict = {"tier3_csv": str(tier3_csv), "datasets": datasets}
    if not args.summary_only:
        qc_all["saprot_650m"] = score_saprot_all(
            datasets, tier3_csv, args.shp2_private_dir,
            args.saprot_batch_size, args.device, args.foldseek_bin,
            args.force_3di, args.overwrite,
        )
        qc_all["esmif1"] = score_esmif1_all(
            datasets, tier3_csv, args.shp2_private_dir,
            args.esmif1_batch_size, args.device, args.overwrite,
        )
        OUT_QC_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_QC_JSON.write_text(json.dumps(qc_all, indent=2), encoding="utf-8")

    summary, flat_rows = build_aggregate_summary(datasets, tier3_csv, args.shp2_private_dir)
    OUT_SUMMARY_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_SUMMARY_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with open(OUT_SUMMARY_CSV, "w", newline="", encoding="utf-8") as fh:
        cols = ["dataset", "model", "n", "rho_stability", "p_stability", "rho_activity", "p_activity", "auroc_dual_p80"]
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(flat_rows)

    print(f"[DONE] Wrote aggregate summary -> {OUT_SUMMARY_JSON} & {OUT_SUMMARY_CSV}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
