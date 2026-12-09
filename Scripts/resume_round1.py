# -*- coding: utf-8 -*-
"""Round 1 resume (after fixing the filter_by_similarity heap-selection logic): skip the most
time-consuming filter/3d/dummy/connect and directly re-run "similarity prefilter ->
bond-length/bond-angle constrained docking -> 0.7/0.3 composite scoring -> top 100 per
library -> merge 300 -> Murcko clustering" on the existing connected.sdf.

Usage:
  python Scripts/resume_round1.py [--jobs 10] [--sim-top 1000] [--top-n 100]
"""
import os
import sys
import time
import argparse
import logging

from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

import ranking
from dock_score import run as dock_run

logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "Scripts"))
os.chdir(ROOT)

PDB = "protein/9nfr.pdb"
ACTIVE_SDF = "lig/active.sdf"
LIBS = [
    "Enamine_Fragment_Collection_259380cmpds_20230413",
    "LC_Low_MW_Fragment_Library",
    "Enamine_Building_Blocks_Stock_285766cmpd_20240610",
]
GLUT = Chem.MolFromSmarts("O=C1CCCC(=O)N1")
ARYL = Chem.MolFromSmarts("c1ccccc1")


def classify(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return "other"
    g = m.HasSubstructMatch(GLUT)
    a = m.HasSubstructMatch(ARYL)
    if g and a:
        return "glutarimide-aryl (glutarimide-phenyl / MRT-6160 direction)"
    if g:
        return "glutarimide-other"
    return "other"


def write_sdf(mols, path):
    w = Chem.SDWriter(path)
    for m in mols:
        w.write(m)
    w.close()


def main():
    ap = argparse.ArgumentParser(description="Round 1 resume (skip connect)")
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--sim-top", type=int, default=3000)
    ap.add_argument("--top-n", type=int, default=100)
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--w-sim", type=float, default=0.5)
    ap.add_argument("--w-dock", type=float, default=0.5)
    ap.add_argument("--libs", nargs="*", default=None)
    ap.add_argument("--keep-heteroaryl", action="store_true")
    args = ap.parse_args()

    require_aryl = not args.keep_heteroaryl
    fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    _, active_fps, _ = ranking.load_active_fps(ACTIVE_SDF, fpgen)
    logger.info("%d active templates", len(active_fps))

    libs = args.libs or LIBS
    t0 = time.time()
    top100 = {}

    for lib in libs:
        out_dir = os.path.join("results", lib, "loop1")
        connected = os.path.join(out_dir, "connected.sdf")
        sim_sdf = os.path.join(out_dir, "connected_simtop.sdf")
        docked = os.path.join(out_dir, "docked.sdf")

        # 1) similarity prefilter
        kept = ranking.filter_by_similarity(connected, sim_sdf, args.sim_top, fpgen, active_fps)
        logger.info("[%s] similarity prefilter: entered docking=%d (top %d of active)", lib, kept, args.sim_top)

        # 2) bond-length/bond-angle constrained docking
        t1 = time.time()
        dock_run(PDB, sim_sdf, docked, jobs=args.jobs,
                 extra_confs=16, extra_conf_top=2000, seed=42,
                 relax=True, relax_iters=150, max_iters=500,
                 biaryl_steps=24, aliphatic_steps=12)
        logger.info("[%s] docking took %.1fs", lib, time.time() - t1)

        # 3) composite scoring, keep top top_n
        ranked = ranking.composite_rank(docked, fpgen, active_fps,
                                        w_sim=args.w_sim, w_dock=args.w_dock,
                                        require_aryl=require_aryl)
        chosen = ranked[:args.top_n]
        mols = []
        for m, sim, dock, comp in chosen:
            m.SetProp("source_lib", lib)
            m.SetProp("docking_score", "%.4f" % dock)
            m.SetProp("mean_sim_active", "%.6f" % sim)
            m.SetProp("composite_score", "%.6f" % comp)
            mols.append(m)
        top100[lib] = mols
        out = os.path.join(out_dir, "top100.sdf")
        write_sdf(mols, out)
        logger.info("[%s] composite scoring: candidates=%d keep top %d -> %s", lib, len(ranked), len(mols), out)

    # 4) aggregate molecule-level top100 merge (keep original products); scaffold ranking instead reads all negatively-scored molecules from each library's loop1
    combined = []
    for lib in libs:
        combined.extend(top100[lib])

    os.makedirs("results/round1", exist_ok=True)
    write_sdf(combined, os.path.join("results", "round1", "top300.sdf"))

    # scaffold ranking: read all negatively-scored molecules from each library's loop1/docked.sdf and use the weighted total-score rule
    all_neg = []
    for lib in libs:
        docked = os.path.join("results", lib, "loop1", "docked.sdf")
        if not os.path.exists(docked):
            continue
        for m in Chem.SDMolSupplier(docked, removeHs=False):
            if m is not None and m.HasProp("docking_score"):
                all_neg.append(m)
    logger.info("Round 1 scaffold ranking: loaded %d docked molecules (negatives filtered internally)", len(all_neg))

    ranked_scaf = ranking.weighted_scaffold_rank(
        all_neg, fpgen, active_fps,
        min_count=10, count_denom=400.0, count_cap=0.5,
        w_dock=2.0, w_sim=0.5, negative_only=True)
    top10 = ranked_scaf[:args.top_k]

    csv_path = os.path.join("results", "round1", "top10_scaffolds.csv")
    with open(csv_path, "w", encoding="utf-8-sig") as f:
        f.write("rank,scaffold,count,count_score,mean_docking_score,dock_norm,mean_sim,total_score\n")
        for r, (smi, st) in enumerate(top10, 1):
            f.write("%d,%s,%d,%.4f,%.3f,%.4f,%.3f,%.4f\n" % (
                r, smi, st["count"], st["count_score"], st["mean_dock"],
                st["dock_norm"], st["mean_sim"], st["total"]))

    # proportion of the glutarimide-phenyl class in top300 (keep the original statistical basis)
    total300 = len(combined)
    cnt300 = {}
    for m in combined:
        smi = ranking.murcko_scaffold_key(m)
        cnt300[smi] = cnt300.get(smi, 0) + 1
    aryl_count = sum(c for smi, c in cnt300.items() if "glutarimide-phenyl" in classify(smi))
    logger.info("=== Round 1 top %d hit scaffolds (count_score + 2.0*dock_norm + 0.5*mean_sim) ===", args.top_k)
    for r, (smi, st) in enumerate(top10, 1):
        logger.info("  #%2d count=%3d count_score=%.3f mean_dock=%7.2f mean_sim=%.3f total=%.3f [%s] %s",
                    r, st["count"], st["count_score"], st["mean_dock"], st["mean_sim"], st["total"],
                    classify(smi)[:24], smi[:64])
    logger.info("glutarimide-phenyl proportion in the combined set: %d/%d = %.1f%%",
                aryl_count, total300, 100.0 * aryl_count / total300 if total300 else 0)
    logger.info("Round 1 resume total time %.1fs", time.time() - t0)
    print("ROUND1 RESUME DONE ->", csv_path)


if __name__ == "__main__":
    main()
