# -*- coding: utf-8 -*-
"""Round 2 resume: skip connect (reuse the recovered connected2_*.sdf meta-position grown
products) and directly re-run "similarity prefilter -> bond-length/bond-angle constrained
docking -> 0.7/0.3 composite scoring -> top 100 per library -> merge -> Murcko clustering
ranking".

Usage:
  python Scripts/resume_round2.py [--jobs 10] [--sim-top 1000] [--top-per-lib 100]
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
ROUND2_DIR = os.path.join("results", "round2")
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


def main():
    ap = argparse.ArgumentParser(description="Round 2 resume (skip connect)")
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--sim-top", type=int, default=3000)
    ap.add_argument("--top-per-lib", type=int, default=100)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--w-sim", type=float, default=0.5)
    ap.add_argument("--w-dock", type=float, default=0.5)
    ap.add_argument("--libs", nargs="*", default=None)
    ap.add_argument("--no-exclude-scaffold", action="store_true", help="disable template-core exclusion")
    args = ap.parse_args()

    fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    _, active_fps, _ = ranking.load_active_fps(ACTIVE_SDF, fpgen)
    logger.info("%d active templates", len(active_fps))

    # extract template differential cores (heteroaromatic ring systems such as indole/pyridine/pyrazole), excluded during round2 similarity computation/ranking
    exclude_scaffolds = None
    if not args.no_exclude_scaffold:
        exclude_scaffolds, scaff_desc = ranking.extract_template_scaffolds(ACTIVE_SDF)
        if exclude_scaffolds:
            logger.info("%d template differential cores (will be excluded): %s",
                        len(exclude_scaffolds), ", ".join(scaff_desc))

    libs = args.libs or LIBS
    t0 = time.time()
    docked_list = []

    for lib in libs:
        connected2 = os.path.join(ROUND2_DIR, "connected2_%s.sdf" % lib)
        if not os.path.exists(connected2):
            logger.warning("[%s] connected2 missing, skip", lib)
            continue
        sim_sdf = os.path.join(ROUND2_DIR, "connected2_filtered_%s.sdf" % lib)
        docked2 = os.path.join(ROUND2_DIR, "docked2_%s.sdf" % lib)

        # 1) similarity prefilter (exclude template cores)
        kept = ranking.filter_by_similarity(connected2, sim_sdf, args.sim_top, fpgen, active_fps,
                                            exclude_scaffolds=exclude_scaffolds)
        logger.info("[%s] similarity prefilter: entered docking=%d (top %d of active, template cores excluded)", lib, kept, args.sim_top)

        # 2) bond-length/bond-angle constrained docking
        t1 = time.time()
        dock_run(PDB, sim_sdf, docked2, jobs=args.jobs,
                 extra_confs=16, extra_conf_top=2000, seed=42,
                 relax=True, relax_iters=150, max_iters=500,
                 biaryl_steps=24, aliphatic_steps=12)
        logger.info("[%s] docking took %.1fs", lib, time.time() - t1)

        # 3) composite scoring, keep top top_per_lib (exclude template cores)
        ranked = ranking.composite_rank(docked2, fpgen, active_fps,
                                        w_sim=args.w_sim, w_dock=args.w_dock,
                                        exclude_scaffolds=exclude_scaffolds)
        chosen = ranked[:args.top_per_lib]
        top_sdf = os.path.join(ROUND2_DIR, "top%d_%s.sdf" % (args.top_per_lib, lib))
        w = Chem.SDWriter(top_sdf)
        for m, sim, dock, comp in chosen:
            m.SetProp("source_lib", lib)
            m.SetProp("docking_score", "%.4f" % dock)
            m.SetProp("mean_sim_active", "%.6f" % sim)
            m.SetProp("composite_score", "%.6f" % comp)
            w.write(m)
        w.close()
        logger.info("[%s] composite scoring: candidates=%d keep top %d -> %s", lib, len(ranked), len(chosen), top_sdf)
        docked_list.append(top_sdf)

    # 4) aggregate molecule-level top100 merge (keep original products); scaffold ranking instead reads all negatively-scored molecules from each library's docked2
    combined = []
    for d in docked_list:
        for m in Chem.SDMolSupplier(d, removeHs=False):
            if m is not None and m.HasProp("docking_score"):
                combined.append(m)
    logger.info("Round 2 aggregated top%d: %d molecules (%d libraries, top %d each)",
                args.top_per_lib, len(combined), len(docked_list), args.top_per_lib)

    combined_sdf = os.path.join(ROUND2_DIR, "docked2_combined.sdf")
    w = Chem.SDWriter(combined_sdf)
    for m in combined:
        w.write(m)
    w.close()

    # scaffold ranking: read all negatively-scored molecules from each library's docked2 and use the weighted total-score rule
    all_neg = []
    for lib in libs:
        docked2 = os.path.join(ROUND2_DIR, "docked2_%s.sdf" % lib)
        if not os.path.exists(docked2):
            continue
        for m in Chem.SDMolSupplier(docked2, removeHs=False):
            if m is not None and m.HasProp("docking_score"):
                all_neg.append(m)
    logger.info("Round 2 scaffold ranking: loaded %d docked2 molecules (negatives filtered internally)", len(all_neg))

    ranked_scaf = ranking.weighted_scaffold_rank(
        all_neg, fpgen, active_fps,
        min_count=10, count_denom=400.0, count_cap=0.5,
        w_dock=2.0, w_sim=0.5, negative_only=True)
    top = ranked_scaf[:args.top_k]

    csv_path = os.path.join("results", "scaffolds", "round2_scaffold_docked.csv")
    os.makedirs("results/scaffolds", exist_ok=True)
    with open(csv_path, "w", encoding="utf-8-sig") as f:
        f.write("rank,scaffold,count,count_score,mean_docking_score,dock_norm,mean_sim,total_score\n")
        for r, (smi, st) in enumerate(top, 1):
            f.write("%d,%s,%d,%.4f,%.3f,%.4f,%.3f,%.4f\n" % (
                r, smi, st["count"], st["count_score"], st["mean_dock"],
                st["dock_norm"], st["mean_sim"], st["total"]))

    logger.info("=== Round 2 top %d hit scaffolds (count_score + 2.0*dock_norm + 0.5*mean_sim) ===", args.top_k)
    for r, (smi, st) in enumerate(top, 1):
        logger.info("  #%2d count=%3d count_score=%.3f mean_dock=%7.2f mean_sim=%.3f total=%.3f [%s] %s",
                    r, st["count"], st["count_score"], st["mean_dock"], st["mean_sim"], st["total"],
                    classify(smi)[:20], smi[:64])
    logger.info("Round 2 resume total time %.1fs", time.time() - t0)
    print("ROUND2 RESUME DONE ->", csv_path)


if __name__ == "__main__":
    main()
