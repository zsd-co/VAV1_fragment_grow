# -*- coding: utf-8 -*-
"""Rank scaffolds for all negatively-scored molecules of round1/round2 using the weighted
total-score rule (count_score + 2.0*dock_norm + 0.5*mean_sim), without re-docking; existing
docked products are read directly.

Consistent with the scaffold-ranking logic embedded in the resume_round1/2.py main flow
(sharing ranking.weighted_scaffold_rank); this script is for quickly re-ranking when the
docking scores are unchanged and only the ranking rule is adjusted.

Output:
  results/round1/top10_scaffolds.csv
  results/scaffolds/round2_scaffold_docked.csv
(automatically falls back to writing _v2.csv when the target file is locked)
"""
import os
import sys
import logging

from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

import ranking

logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "Scripts"))
os.chdir(ROOT)

ACTIVE_SDF = "lig/active.sdf"
GLUT = Chem.MolFromSmarts("O=C1CCCC(=O)N1")
ARYL = Chem.MolFromSmarts("c1ccccc1")
LIBS = [
    "Enamine_Fragment_Collection_259380cmpds_20230413",
    "LC_Low_MW_Fragment_Library",
    "Enamine_Building_Blocks_Stock_285766cmpd_20240610",
]

# weighted-rule parameters (kept consistent with the resume_round1/2.py main flow)
MIN_COUNT = 10
COUNT_DENOM = 400.0
COUNT_CAP = 0.5
W_DOCK = 2.0
W_SIM = 0.5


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


def load_mols(paths):
    mols = []
    for p in paths:
        if not os.path.exists(p):
            continue
        for m in Chem.SDMolSupplier(p, removeHs=False):
            if m is not None and m.HasProp("docking_score"):
                mols.append(m)
    return mols


def write_csv(path, header, rows):
    content = header + "\n" + "\n".join(rows) + "\n"
    candidates = [path]
    if not path.endswith("_v2.csv"):
        candidates.append(path[:-4] + "_v2.csv")
    for p in candidates:
        try:
            with open(p, "w", encoding="utf-8-sig") as f:
                f.write(content)
            return p
        except PermissionError:
            continue
    raise RuntimeError("cannot write CSV: " + path)


def main():
    fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    _, active_fps, _ = ranking.load_active_fps(ACTIVE_SDF, fpgen)
    logger.info("%d active templates", len(active_fps))

    # ---- round1 ----
    r1_paths = [os.path.join("results", d, "loop1", "docked.sdf") for d in LIBS]
    r1_mols = load_mols(r1_paths)
    logger.info("round1 loaded %d docked molecules (negatives filtered internally)", len(r1_mols))
    r1 = ranking.weighted_scaffold_rank(
        r1_mols, fpgen, active_fps,
        min_count=MIN_COUNT, count_denom=COUNT_DENOM, count_cap=COUNT_CAP,
        w_dock=W_DOCK, w_sim=W_SIM, negative_only=True)
    rows1 = ["%d,%s,%d,%.4f,%.3f,%.4f,%.3f,%.4f" % (
        r, smi, st["count"], st["count_score"], st["mean_dock"],
        st["dock_norm"], st["mean_sim"], st["total"])
        for r, (smi, st) in enumerate(r1[:10], 1)]
    csv1 = write_csv(os.path.join("results", "round1", "top10_scaffolds.csv"),
                     "rank,scaffold,count,count_score,mean_docking_score,dock_norm,mean_sim,total_score",
                     rows1)
    logger.info("round1 scaffold ranking (weighted total) -> %s", csv1)
    logger.info("=== Round 1 top 10 scaffolds (count_score + 2.0*dock_norm + 0.5*mean_sim) ===")
    for r, (smi, st) in enumerate(r1[:10], 1):
        logger.info("  #%2d count=%3d count_score=%.3f mean_dock=%7.2f total=%.3f [%s] %s",
                    r, st["count"], st["count_score"], st["mean_dock"], st["total"],
                    classify(smi)[:20], smi[:60])

    # ---- round2 ----
    r2_paths = [os.path.join("results", "round2", "docked2_%s.sdf" % d) for d in LIBS]
    r2_mols = load_mols(r2_paths)
    logger.info("round2 loaded %d docked2 molecules (negatives filtered internally)", len(r2_mols))
    r2 = ranking.weighted_scaffold_rank(
        r2_mols, fpgen, active_fps,
        min_count=MIN_COUNT, count_denom=COUNT_DENOM, count_cap=COUNT_CAP,
        w_dock=W_DOCK, w_sim=W_SIM, negative_only=True)
    os.makedirs("results/scaffolds", exist_ok=True)
    rows2 = ["%d,%s,%d,%.4f,%.3f,%.4f,%.3f,%.4f" % (
        r, smi, st["count"], st["count_score"], st["mean_dock"],
        st["dock_norm"], st["mean_sim"], st["total"])
        for r, (smi, st) in enumerate(r2[:20], 1)]
    csv2 = write_csv(os.path.join("results", "scaffolds", "round2_scaffold_docked.csv"),
                     "rank,scaffold,count,count_score,mean_docking_score,dock_norm,mean_sim,total_score",
                     rows2)
    logger.info("round2 scaffold ranking (weighted total) -> %s", csv2)
    logger.info("=== Round 2 top 20 scaffolds (count_score + 2.0*dock_norm + 0.5*mean_sim) ===")
    for r, (smi, st) in enumerate(r2[:20], 1):
        logger.info("  #%2d count=%3d count_score=%.3f mean_dock=%7.2f total=%.3f [%s] %s",
                    r, st["count"], st["count_score"], st["mean_dock"], st["total"],
                    classify(smi)[:20], smi[:60])

    print("RERANK WEIGHTED DONE")
    print("  round1 ->", csv1)
    print("  round2 ->", csv2)


if __name__ == "__main__":
    main()
