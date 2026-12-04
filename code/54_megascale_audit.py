#!/usr/bin/env python3
"""54_megascale_audit.py — MegaScale × 24-protein benchmark overlap audit.

What this answers
-----------------
1. Are any of the 298 MegaScale domains used to train ThermoMPNN homologous to
   the 24 benchmark proteins?  (Sequence-level audit, not structure.)
2. If so, which MegaScale split (train/val/test) are they in, and does excluding
   the overlapping benchmark protein(s) change the canonical primary contrast
   C2 - E_S_act at B=24 under 14-cluster weighting?

Data sources
------------
- ThermoMPNN GitHub `dataset_splits/mega_splits.pkl` (239/31/28 = 298 domains)
  and `dataset_splits/megascale_clusters.tsv` (cluster representatives).
- ThermoMPNN `data_all/{training,testing}/mega_{train,val,test}.csv`: the exact
  wild-type sequences used for training (column `aa_seq` on `mut_type == "wt"`).
- RCSB FASTA `https://www.rcsb.org/fasta/entry/<PDBID>` for the 181 domain names
  that are real PDB IDs.  The other 117 MegaScale entries are de novo designs
  (`EEHEE_rd3_...`, `r10_437_TrROS_Hall`, ...) with no PDB entry, so RCSB cannot
  supply them; their official ThermoMPNN/MegaScale WT sequences are used.

Alignment
---------
Primary: Biopython PairwiseAligner, local, BLOSUM62, open -11, extend -1.
Secondary (if installed): `mmseqs easy-search` with the work-order style settings
documented in MMSEQS_CMD below; union of both methods.

Flag (literal, as specified in the work order)
----------------------------------------------
pident >= 30% AND (target_coverage >= 0.50 OR alignment_length >= 30),
where pident = identities / aligned columns (both residues) and
target_coverage = aligned target residues / len(domain target).

Important calibration note
--------------------------
The 298 domains are only 32-72 aa long.  A 30%-identity / 30-column local hit
against a long human protein is common by chance: reversed and shuffled domain
targets pass the same literal flag for ~13% of all 24×298 pairs, and every one
of the 24 proteins acquires at least one such hit.  The literal criterion is
therefore reported in full but cannot by itself define a non-empty exclusion
set.  The high-confidence overlap set additionally requires an MMseqs2 hit at
E <= 1e-3, which is the calibrated criterion used for the contrast recomputation.

Outputs
-------
results/megascale_audit_202612.json

Run:  python3 code/54_megascale_audit.py
"""
from __future__ import annotations

import csv
import importlib.util
import io
import json
import math
import os
import pickle
import random
import re
import shutil
import statistics
import subprocess
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from Bio import Align
from Bio.Align import substitution_matrices

HERE = Path(__file__).resolve().parent.parent
CACHE = HERE / "data" / "raw" / "megascale_audit"
RCSB_DIR = CACHE / "rcsb_fasta"
RES = HERE / "results"
OUT = RES / "megascale_audit_202612.json"
MMSEQS = Path.home() / "miniconda3" / "envs" / "mmseqs" / "bin" / "mmseqs"
SEED = 20261126
B = 24
T0 = time.time()

# Work-order settings for MMseqs2.  The explicit format makes pident, alnlen,
# E-value and both sequence lengths available, so the same literal flag can be
# evaluated without relying on MMseqs2's own coverage filter.
MMSEQS_CMD = [
    "easy-search", "queries24.fasta", "targets298.fasta", "mm_hits.m8", "mm_tmp",
    "-s", "7.5", "-e", "1e-3", "--max-seqs", "3000", "--threads", "8",
    "--format-output",
    "query,target,pident,alnlen,mismatch,gapopen,qstart,qend,tstart,tend,evalue,bits,qlen,tlen",
]

URLS = {
    "mega_splits.pkl":
        "https://raw.githubusercontent.com/Kuhlman-Lab/ThermoMPNN/main/dataset_splits/mega_splits.pkl",
    "megascale_clusters.tsv":
        "https://raw.githubusercontent.com/Kuhlman-Lab/ThermoMPNN/main/dataset_splits/megascale_clusters.tsv",
    "mega_train.csv":
        "https://raw.githubusercontent.com/Kuhlman-Lab/ThermoMPNN/main/data_all/training/mega_train.csv",
    "mega_val.csv":
        "https://raw.githubusercontent.com/Kuhlman-Lab/ThermoMPNN/main/data_all/training/mega_val.csv",
    "mega_test.csv":
        "https://raw.githubusercontent.com/Kuhlman-Lab/ThermoMPNN/main/data_all/testing/mega_test.csv",
}

# UniProt accessions and AlphaFold PDB files used for scoring in code/06.
ACC = {
    "CYP2C9": "P11712", "VKORC1": "Q9BQB6", "NUDT15": "Q9NV35", "PTEN": "P60484",
    "GCK": "P35557", "G6PD": "P11413", "PRKN": "O60260", "ARAF": "P10398",
    "BRAF": "P15056", "EGFR": "P00533", "ERBB2": "P04626", "GRB2": "P62993",
    "KRAS": "P01116-2", "KSR1": "Q8IVT5", "KSR2": "Q6VAB6", "MAP2K1": "Q02750",
    "MAP2K2": "P36507", "MET": "P08581", "MRAS": "O14807", "PTPN11": "Q06124",
    "RAF1": "P04049", "RET": "P07949", "SOS1": "Q07889", "SOS2": "Q07890",
}
AA3 = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
       "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
       "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
       "TYR": "Y", "VAL": "V"}

# Same 14-cluster layout as code/31_canonical.py (7 MAPK families + 7 Tier-1
# enzymes).  We import the live functions from 31 rather than re-implementing
# them, so the recomputation uses the canonical estimator exactly.
FAM14 = {
    "RAS": {"KRAS", "MRAS"}, "RAF": {"ARAF", "BRAF", "RAF1"},
    "MEK": {"MAP2K1", "MAP2K2"}, "KSR": {"KSR1", "KSR2"},
    "RTK": {"EGFR", "ERBB2", "MET", "RET"},
    "adaptor/GEF": {"GRB2", "SOS1", "SOS2"}, "PTPN11": {"PTPN11"},
}


# ---------------------------------------------------------------- utilities
def download(url: str, path: Path) -> None:
    if path.exists() and path.stat().st_size > 0:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    with urllib.request.urlopen(url, timeout=300) as r, open(tmp, "wb") as fh:
        shutil.copyfileobj(r, fh)
    tmp.replace(path)


class RestrictedUnpickler(pickle.Unpickler):
    """Load the ThermoMPNN split pickle without executing arbitrary globals.

    The file is a plain dict of lists plus numpy arrays; only the three numpy
    reconstruction hooks are needed.  Everything else is refused.
    """
    ALLOWED = {}

    def find_class(self, module, name):
        import numpy.core.multiarray as mca
        allowed = {
            ("numpy.core.multiarray", "_reconstruct"): mca._reconstruct,
            ("numpy", "ndarray"): np.ndarray,
            ("numpy", "dtype"): np.dtype,
        }
        if (module, name) in allowed:
            return allowed[(module, name)]
        raise pickle.UnpicklingError(f"blocked pickle global {module}.{name}")


def load_splits():
    data = (CACHE / "mega_splits.pkl").read_bytes()
    obj = RestrictedUnpickler(io.BytesIO(data)).load()
    train = list(map(str, obj["train"]))
    val = list(map(str, obj["val"]))
    test = list(map(str, obj["test"]))
    return train, val, test


def load_megascale_sequences():
    """Exact WT sequences used by ThermoMPNN, one per domain.

    `mut_type == 'wt'` rows carry the construct sequence in `aa_seq`; this is
    the sequence the model's mutation indexing was built on.
    """
    seqs, split_of, cluster_of = {}, {}, {}
    file_split = {"mega_train.csv": "train", "mega_val.csv": "val", "mega_test.csv": "test"}
    for fname, lab in file_split.items():
        with open(CACHE / fname, newline="") as fh:
            for row in csv.DictReader(fh):
                if row["mut_type"] != "wt":
                    continue
                name = row["WT_name"]
                if name in seqs and seqs[name] != row["aa_seq"]:
                    raise SystemExit(f"WT sequence conflict for {name}")
                seqs[name] = row["aa_seq"]
                split_of[name] = lab
    # cluster table: column 1 = representative, column 2 = member
    with open(CACHE / "megascale_clusters.tsv", newline="") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2:
                cluster_of[parts[1]] = parts[0]
    return seqs, split_of, cluster_of


def read_af_sequence(gene: str) -> str:
    p = HERE / "data" / "raw" / "structures" / f"AF-{ACC[gene]}-F1-model_v6.pdb"
    seq: dict[int, str] = {}
    for line in p.read_text().splitlines():
        if line.startswith("ATOM") and line[12:16].strip() == "CA":
            seq.setdefault(int(line[22:26]), AA3.get(line[17:20].strip(), "X"))
    return "".join(seq[k] for k in sorted(seq))


def parse_fasta(text: str):
    records, header, chunks = [], None, []
    for line in text.splitlines():
        if line.startswith(">"):
            if header is not None:
                records.append((header, "".join(chunks)))
            header, chunks = line[1:].strip(), []
        elif line.strip():
            chunks.append(line.strip())
    if header is not None:
        records.append((header, "".join(chunks)))
    return records


def fetch_rcsb(pid: str) -> tuple[str, str]:
    """Return (status, fasta_text).  Cache on disk."""
    p = RCSB_DIR / f"{pid}.fasta"
    if p.exists() and p.stat().st_size > 20:
        return "cached", p.read_text()
    for attempt in range(3):
        try:
            with urllib.request.urlopen(
                    f"https://www.rcsb.org/fasta/entry/{pid}", timeout=45) as r:
                txt = r.read().decode("utf-8", errors="replace")
            if txt.startswith(">") and len(txt) > 20:
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(txt)
                return "ok", txt
        except Exception:
            time.sleep(1.5 * (attempt + 1))
    return "FAIL", ""


def make_aligner():
    al = Align.PairwiseAligner()
    al.substitution_matrix = substitution_matrices.load("BLOSUM62")
    al.open_gap_score = -11
    al.extend_gap_score = -1
    al.mode = "local"
    return al


def alignment_metrics(al, query: str, target: str) -> dict:
    """Best-scoring local alignment, with the work-order definitions."""
    a = al.align(query, target)[0]
    q_aln, t_aln = str(a[0]), str(a[1])
    aligned_cols = sum(1 for x, y in zip(q_aln, t_aln) if x != "-" and y != "-")
    identities = sum(1 for x, y in zip(q_aln, t_aln) if x == y and x != "-")
    target_aligned = sum(1 for y in t_aln if y != "-")
    pident = identities / aligned_cols if aligned_cols else 0.0
    tcov = target_aligned / len(target) if target else 0.0
    return dict(pident=pident, aln_len=aligned_cols, target_cov=tcov,
                target_len=len(target), score=float(a.score))


def literal_flag(m: dict) -> bool:
    return m["pident"] >= 0.30 and (m["target_cov"] >= 0.50 or m["aln_len"] >= 30)


def mmseqs_flag(row: dict) -> bool:
    tlen = int(row["tlen"])
    aln = int(row["alnlen"])
    tcov = (int(row["tend"]) - int(row["tstart"]) + 1) / tlen if tlen else 0.0
    return float(row["pident"]) / 100.0 >= 0.30 and (tcov >= 0.50 or aln >= 30)


def run_mmseqs(queries: dict, targets: dict):
    if not MMSEQS.exists():
        return None, None
    qfa, tfa = CACHE / "queries24.fasta", CACHE / "targets298.fasta"
    with open(qfa, "w") as fh:
        for g, s in queries.items():
            fh.write(f">{g}\n{s}\n")
    with open(tfa, "w") as fh:
        for n, s in targets.items():
            fh.write(f">{n}\n{s}\n")
    hits = CACHE / "mm_hits.m8"
    tmp = CACHE / "mm_tmp"
    for p in (hits,):
        if p.exists():
            p.unlink()
    if tmp.exists():
        shutil.rmtree(tmp)
    proc = subprocess.run([str(MMSEQS)] + MMSEQS_CMD, cwd=CACHE,
                          capture_output=True, text=True, timeout=600)
    if not hits.exists():
        return None, proc.stdout + proc.stderr
    rows = []
    with open(hits, newline="") as fh:
        reader = csv.reader(fh, delimiter="\t")
        for r in reader:
            if len(r) < 14:
                continue
            rows.append(dict(zip(
                ["query", "target", "pident", "alnlen", "mismatch", "gapopen",
                 "qstart", "qend", "tstart", "tend", "evalue", "bits", "qlen", "tlen"], r)))
    return rows, (proc.stdout + proc.stderr).strip()[-1000:]


# ---------------------------------------------------------------- canonical contrast
def load_canonical_module():
    spec = importlib.util.spec_from_file_location("canon31", HERE / "code" / "31_canonical.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def gene_deltas(canon):
    """C2 - S_act DP-P@24 per gene, exactly as in code/31_canonical.py."""
    plan = json.load(open(canon.PLAN))["rows"]
    genes = sorted({r["gene"] for r in plan})
    data = {}
    for g in genes:
        tier, obs, models = canon.load_gene(g)
        if obs and models["esm2_650m"] and models["thermompnn"] and len(obs) >= 500:
            data[g] = dict(tier=tier, obs=obs, models=models)
    deltas = {}
    for g, d in data.items():
        obs = d["obs"]
        keys = [k for k in obs if k in d["models"]["esm2_650m"]
                and k in d["models"]["thermompnn"]]
        ab = np.array([obs[k][0] for k in keys])
        ac = np.array([obs[k][1] for k in keys])
        a80, c80 = np.quantile(ab, .8), np.quantile(ac, .8)
        dual80 = {k for i, k in enumerate(keys) if ab[i] >= a80 and ac[i] >= c80}
        act = {k: d["models"]["esm2_650m"][k] for k in keys}
        stb = {k: d["models"]["thermompnn"][k] for k in keys}
        dp = {}
        for st in ("S_act", "C2"):
            sel = canon.cascades.select(st, act, stb, B)
            dp[st] = sum(1 for k in sel if k in dual80) / len(sel)
        deltas[g] = dp["C2"] - dp["S_act"]
    return genes, deltas


def contrast_for(canon, deltas, genes, exclude):
    keep = [g for g in genes if g not in exclude]
    if not keep:
        return dict(n_proteins=0, n_clusters=0, estimate=None,
                    note="all benchmark proteins excluded; contrast undefined")
    clusters = canon.cluster_sets(keep, 14)
    c = canon.contrast({g: deltas[g] for g in keep}, clusters)
    return dict(n_proteins=len(keep), n_clusters=len(clusters),
                delta_dp_p=c["estimate"], se=c["se"], t=c["t"],
                ci_t_95=c["ci_t"], ci_boot_t_95=c["ci_boot_t"],
                p_wild_bootstrap=c["p_wild"], p_two_sided_t=c["p_two_sided_t"],
                signflip_p_two=c["signflip_p_two"],
                unit_means=c["unit_means"],
                excluded=sorted(exclude),
                clusters_remaining=sorted(clusters))


# ---------------------------------------------------------------- main
def main() -> int:
    CACHE.mkdir(parents=True, exist_ok=True)
    RCSB_DIR.mkdir(parents=True, exist_ok=True)
    for name, url in URLS.items():
        download(url, CACHE / name)

    # ---- 1. splits and 298-domain assertion
    train, val, test = load_splits()
    all_domains = train + val + test
    assert len(all_domains) == 298, f"expected 298 domains, got {len(all_domains)}"
    assert len(set(all_domains)) == 298, "duplicate domain IDs in splits"
    split_of = {}
    for lab, names in (("train", train), ("val", val), ("test", test)):
        for n in names:
            split_of[n] = lab
    seqs, csv_split, cluster_of = load_megascale_sequences()
    assert set(seqs) == set(all_domains), "CSV sequences and split pickle disagree"
    assert csv_split == split_of, "CSV split labels and pickle split labels disagree"

    # ---- 2. RCSB FASTA for the natural PDB domains
    natural = sorted({n[:-4].upper() for n in all_domains
                      if re.fullmatch(r"[0-9A-Za-z]{4}\.pdb", n)})
    designs = sorted(set(all_domains) - {f"{p}.pdb" for p in natural})
    status = {}
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(fetch_rcsb, pid): pid for pid in natural}
        for fu in as_completed(futs):
            pid = futs[fu]
            st, _txt = fu.result()
            status[pid] = st
    rcsb_failed = sorted([p for p, s in status.items() if s == "FAIL"])
    rcsb_ok = sorted([p for p, s in status.items() if s != "FAIL"])

    # ---- 3. query sequences (24 benchmark proteins)
    queries = {g: read_af_sequence(g) for g in sorted(ACC)}
    assert len(queries) == 24

    # ---- 4. choose the RCSB chain that matches the MegaScale construct
    al = make_aligner()
    rcsb_choice, rcsb_agreement = {}, []
    for pid in rcsb_ok:
        records = parse_fasta((RCSB_DIR / f"{pid}.fasta").read_text())
        mega_name = f"{pid}.pdb"
        if mega_name not in seqs:
            continue
        mega = seqs[mega_name]
        best = None
        for header, rec in records:
            if not rec:
                continue
            # global alignment, to tolerate expression tags on either side
            glob = Align.PairwiseAligner()
            glob.substitution_matrix = al.substitution_matrix
            glob.open_gap_score, glob.extend_gap_score = -11, -1
            glob.mode = "global"
            try:
                ga = glob.align(rec, mega)[0]
            except Exception:
                continue
            r_aln, m_aln = str(ga[0]), str(ga[1])
            cols = sum(1 for x, y in zip(r_aln, m_aln) if x != "-" and y != "-")
            ident = sum(1 for x, y in zip(r_aln, m_aln) if x == y and x != "-")
            cov = sum(1 for y in m_aln if y != "-") / len(mega)
            pid_ = ident / cols if cols else 0.0
            key = (cov, pid_, float(ga.score))
            if best is None or key > best[0]:
                best = (key, header, rec, pid_, cov)
        if best is None:
            rcsb_choice[pid] = None
            continue
        _, header, rec, pid_, cov = best
        rcsb_choice[pid] = dict(header=header, sequence=rec,
                                match_pident=pid_, match_coverage=cov)
        rcsb_agreement.append(dict(pdb=pid, pident=pid_, coverage=cov,
                                   rcsb_len=len(rec), megascale_len=len(mega)))

    # Target sequences: official MegaScale WT for all 298 (this is what
    # ThermoMPNN trained on).  RCSB-selected chains are used as a validation
    # target set for the 181 natural domains.
    targets = {n[:-4]: s for n, s in seqs.items()}
    assert len(targets) == 298

    # ---- 5. Biopython 24 × 298
    pair_metrics = {}
    for g in sorted(queries):
        for name, tseq in targets.items():
            pair_metrics[(g, name)] = alignment_metrics(al, queries[g], tseq)

    literal_pairs = []
    for (g, name), m in pair_metrics.items():
        if literal_flag(m):
            literal_pairs.append(dict(protein=g, domain=name, split=split_of[f"{name}.pdb"],
                                      cluster=cluster_of.get(f"{name}.pdb"),
                                      **m))
    literal_proteins = sorted({p["protein"] for p in literal_pairs})

    # pident >= 25% boundary table: borderline twilight-zone hits that still
    # satisfy the structural filter (target coverage or alignment length).
    boundary25 = []
    for (g, name), m in pair_metrics.items():
        if m["pident"] >= 0.25 and (m["target_cov"] >= 0.50 or m["aln_len"] >= 30):
            boundary25.append(dict(protein=g, domain=name,
                                   split=split_of[f"{name}.pdb"],
                                   cluster=cluster_of.get(f"{name}.pdb"), **m))
    boundary25.sort(key=lambda x: (x["protein"], -x["pident"]))

    # ---- 6. MMseqs2 union
    mm_rows, mm_log = run_mmseqs(queries, targets)
    mm_overlaps, mm_proteins = [], []
    if mm_rows is not None:
        best_mm = {}
        for r in mm_rows:
            key = (r["query"], r["target"])
            if key not in best_mm or float(r["evalue"]) < float(best_mm[key]["evalue"]):
                best_mm[key] = r
        for (g, name), r in best_mm.items():
            if mmseqs_flag(r):
                tcov = (int(r["tend"]) - int(r["tstart"]) + 1) / int(r["tlen"])
                mm_overlaps.append(dict(
                    protein=g, domain=name, split=split_of[f"{name}.pdb"],
                    cluster=cluster_of.get(f"{name}.pdb"),
                    pident=float(r["pident"]) / 100.0,
                    aln_len=int(r["alnlen"]), target_cov=tcov,
                    target_len=int(r["tlen"]), evalue=float(r["evalue"]),
                    bits=float(r["bits"])))
        mm_proteins = sorted({p["protein"] for p in mm_overlaps})
        mm_overlaps.sort(key=lambda x: (x["protein"], x["evalue"]))

    # High-confidence = MMseqs2 E <= 1e-3 AND the literal identity/coverage rule.
    high_conf_proteins = mm_proteins if mm_rows is not None else []
    union_proteins = sorted(set(literal_proteins) | set(high_conf_proteins))

    # ---- 7. null calibration (reversed and shuffled domain targets)
    def null_flag_rate(transformed):
        hits = 0
        per_protein = Counter()
        for g in sorted(queries):
            for name, tseq in transformed.items():
                m = alignment_metrics(al, queries[g], tseq)
                if literal_flag(m):
                    hits += 1
                    per_protein[g] += 1
        return dict(flagged_pairs=hits, total_pairs=len(queries) * len(transformed),
                    rate=hits / (len(queries) * len(transformed)),
                    proteins_with_any=len(per_protein),
                    per_protein=dict(sorted(per_protein.items())))

    reversed_targets = {n: s[::-1] for n, s in targets.items()}
    rng = random.Random(7)
    shuffled_targets = {}
    for n, s in targets.items():
        L = list(s)
        rng.shuffle(L)
        shuffled_targets[n] = "".join(L)
    null = dict(reversed_targets=null_flag_rate(reversed_targets),
                shuffled_targets=null_flag_rate(shuffled_targets),
                note="Null targets preserve length and (for reversal) composition; "
                     "shuffling preserves composition. The literal 30%/30-column rule "
                     "is not specific at these short domain lengths.")

    # ---- 8. positive control: 1IO6 (GRB2 C-terminal SH3) and GRB2's best hit
    control = dict(expected="1IO6", in_298=("1IO6.pdb" in all_domains))
    st, txt = fetch_rcsb("1IO6")
    if st != "FAIL":
        recs = parse_fasta(txt)
        # chain A is GRB2; choose the record most similar to GRB2 overall
        best = None
        for header, rec in recs:
            m = alignment_metrics(al, queries["GRB2"], rec)
            if best is None or m["score"] > best[0]["score"]:
                best = (m, header, rec)
        m, header, rec = best
        control.update(dict(rcsb_available=True, rcsb_header=header,
                            alignment_to_GRB2=m, literal_flag=literal_flag(m)))
    else:
        control.update(dict(rcsb_available=False))
    control["note"] = (
        "1IO6 is a GRB2 C-terminal SH3 fragment and is NOT among ThermoMPNN's "
        "298 domains (the split pickle contains no 1IO6). The positive control "
        "therefore validates the alignment/threshold but cannot appear as a hit; "
        "the biological overlap is nevertheless present via other SH3 domains "
        "(1ZLM etc.) that MMseqs2 identifies as GRB2 homologues.")

    grb2_best = max(((n, pair_metrics[("GRB2", n)]) for n in targets),
                    key=lambda x: x[1]["score"])
    control["grb2_best_hit"] = dict(
        domain=grb2_best[0], split=split_of[f"{grb2_best[0]}.pdb"],
        **grb2_best[1], literal_flag=literal_flag(grb2_best[1]))

    # ---- 9. per-protein best hit + flags
    per_protein = []
    for g in sorted(queries):
        best_name, best_m = max(
            ((n, pair_metrics[(g, n)]) for n in targets),
            key=lambda x: x[1]["score"])
        n_lit = sum(1 for p in literal_pairs if p["protein"] == g)
        n_mm = sum(1 for p in mm_overlaps if p["protein"] == g)
        flagged = [p for p in literal_pairs if p["protein"] == g]
        best_flagged = (max(flagged, key=lambda p: p["score"]) if flagged else None)
        per_protein.append(dict(
            protein=g, query_len=len(queries[g]),
            best_hit=best_name, best_hit_split=split_of[f"{best_name}.pdb"],
            best_hit_cluster=cluster_of.get(f"{best_name}.pdb"),
            **best_m, literal_flag=literal_flag(best_m),
            best_flagged_hit=best_flagged,
            n_literal_flagged_domains=n_lit,
            n_mmseqs_flagged_domains=n_mm,
            mmseqs_high_confidence=(n_mm > 0),
        ))

    # ---- 10. canonical contrast recomputation
    canon = load_canonical_module()
    genes, deltas = gene_deltas(canon)
    full_means = canon.unit_means(deltas, canon.cluster_sets(genes, 14))
    full_estimate = statistics.mean(full_means)
    assert abs(full_estimate - (-0.014880952380952375)) < 1e-12, (
        f"canonical sanity check failed: {full_estimate}")

    recomputed = dict(
        full_24=contrast_for(canon, deltas, genes, set()),
        literal_flags=contrast_for(canon, deltas, genes, set(literal_proteins)),
        mmseqs_high_confidence=contrast_for(canon, deltas, genes, set(high_conf_proteins)),
        canonical_reference=dict(
            source="results/canonical_results.json",
            cluster14_estimate=-0.014880952380952375,
            cluster14_ci=[-0.03341322976476113, 0.0036513250028563805],
            cluster14_p_wild=0.1057,
            n_proteins=24, n_clusters=14),
        note=("full_24 reproduces the canonical -0.01488095 exactly. The literal "
              "30%/coverage rule flags every one of the 24 proteins and therefore "
              "has no non-empty exclusion set. The calibrated MMseqs2 E<=1e-3 rule "
              "flags GRB2 only; excluding it leaves 23 proteins / 13 clusters."),
    )

    out = dict(
        generated="2026-12-03",
        runtime_seconds=None,
        n_domains=len(all_domains),
        n_domains_unique=len(set(all_domains)),
        split_sizes={k: len(v) for k, v in
                     (("train", train), ("val", val), ("test", test))},
        n_natural_pdb_ids=len(natural),
        n_design_ids=len(designs),
        n_sequences_obtained=len(seqs),
        n_sequences_obtained_rcsb=len(rcsb_ok),
        rcsb_coverage=len(rcsb_ok) / len(natural) if natural else None,
        rcsb_coverage_all_298=len(rcsb_ok) / 298,
        failed_ids=[dict(id=n, reason="not a PDB ID (de novo MegaScale design); "
                                      "RCSB has no entry")
                    for n in designs] + [dict(id=p, reason="RCSB FASTA fetch failed")
                                         for p in rcsb_failed],
        rcsb_agreement=dict(
            n=len(rcsb_agreement),
            median_identity=statistics.median(x["pident"] for x in rcsb_agreement)
            if rcsb_agreement else None,
            median_coverage=statistics.median(x["coverage"] for x in rcsb_agreement)
            if rcsb_agreement else None,
            n_ge_90_identity_ge_80_cov=sum(
                1 for x in rcsb_agreement if x["pident"] >= 0.90 and x["coverage"] >= 0.80),
            details=rcsb_agreement,
        ),
        alignment=dict(method="Biopython PairwiseAligner, mode=local, BLOSUM62, "
                              "open_gap_score=-11, extend_gap_score=-1",
                       pident_definition="identities / aligned columns (both residues)",
                       target_coverage_definition="aligned target residues / len(domain target)",
                       flag_rule="pident >= 0.30 and (target_cov >= 0.50 or aln_len >= 30)"),
        per_protein=per_protein,
        literal_overlaps=dict(
            n_pairs=len(literal_pairs),
            n_proteins=len(literal_proteins),
            proteins=literal_proteins,
            pairs=sorted(literal_pairs, key=lambda x: (x["protein"], -x["pident"])),
        ),
        boundary_pident_25=dict(
            rule="pident >= 0.25 and (target_cov >= 0.50 or aln_len >= 30)",
            n_pairs=len(boundary25),
            n_proteins=len({p["protein"] for p in boundary25}),
            proteins=sorted({p["protein"] for p in boundary25}),
            split_counts=dict(Counter(p["split"] for p in boundary25)),
            pairs=boundary25,
        ),
        mmseqs=dict(
            available=mm_rows is not None,
            binary=str(MMSEQS) if MMSEQS.exists() else None,
            command=" ".join([str(MMSEQS)] + MMSEQS_CMD) if MMSEQS.exists() else None,
            n_hits=len(mm_rows) if mm_rows is not None else 0,
            n_overlap_pairs=len(mm_overlaps),
            proteins=mm_proteins,
            overlaps=mm_overlaps,
            log=mm_log,
        ),
        null_calibration=null,
        positive_control=control,
        recomputed_contrast=recomputed,
    )
    out["runtime_seconds"] = round(time.time() - T0, 1)
    RES.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    print(f"→ {OUT}")
    print("domains:", out["n_domains"], "seqs:", out["n_sequences_obtained"],
          "RCSB:", out["n_sequences_obtained_rcsb"], "/", len(natural),
          "design-only:", len(designs))
    print("literal flags: pairs", len(literal_pairs), "proteins", len(literal_proteins))
    print("mmseqs hits:", len(mm_rows) if mm_rows is not None else "NA",
          "overlap pairs", len(mm_overlaps), "proteins", mm_proteins)
    print("null rates: reversed %.3f shuffled %.3f" %
          (null["reversed_targets"]["rate"], null["shuffled_targets"]["rate"]))
    for k in ("full_24", "literal_flags", "mmseqs_high_confidence"):
        r = recomputed[k]
        print(k, {kk: r.get(kk) for kk in
                  ("n_proteins", "n_clusters", "delta_dp_p", "ci_t_95",
                   "p_wild_bootstrap")})
    print("runtime", out["runtime_seconds"], "s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
