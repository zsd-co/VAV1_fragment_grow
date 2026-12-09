# -*- coding: utf-8 -*-
"""Round 2 续跑：跳过 connect（复用已恢复的 connected2_*.sdf 间位生长产物），
直接重跑「相似性预过滤 → 键长键角约束对接 → 0.7/0.3 综合评分 → 每库前100
→ 合并 → Murcko 聚类排序」。

用法：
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
        return "glutarimide-aryl (谷氨酰亚胺-苯基/MRT-6160向)"
    if g:
        return "glutarimide-其他"
    return "other"


def main():
    ap = argparse.ArgumentParser(description="Round 2 续跑（跳过 connect）")
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--sim-top", type=int, default=3000)
    ap.add_argument("--top-per-lib", type=int, default=100)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--w-sim", type=float, default=0.5)
    ap.add_argument("--w-dock", type=float, default=0.5)
    ap.add_argument("--libs", nargs="*", default=None)
    ap.add_argument("--no-exclude-scaffold", action="store_true", help="关闭模板母核剔除")
    args = ap.parse_args()

    fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    _, active_fps, _ = ranking.load_active_fps(ACTIVE_SDF, fpgen)
    logger.info("活性模板 %d 个", len(active_fps))

    # 提取模板差异母核（吲哚/吡啶/吡唑等杂芳环系），round2 相似性计算/排序时剔除
    exclude_scaffolds = None
    if not args.no_exclude_scaffold:
        exclude_scaffolds, scaff_desc = ranking.extract_template_scaffolds(ACTIVE_SDF)
        if exclude_scaffolds:
            logger.info("模板差异母核 %d 个（将剔除）: %s",
                        len(exclude_scaffolds), ", ".join(scaff_desc))

    libs = args.libs or LIBS
    t0 = time.time()
    docked_list = []

    for lib in libs:
        connected2 = os.path.join(ROUND2_DIR, "connected2_%s.sdf" % lib)
        if not os.path.exists(connected2):
            logger.warning("[%s] connected2 缺失，跳过", lib)
            continue
        sim_sdf = os.path.join(ROUND2_DIR, "connected2_filtered_%s.sdf" % lib)
        docked2 = os.path.join(ROUND2_DIR, "docked2_%s.sdf" % lib)

        # 1) 相似性预过滤（剔除模板母核）
        kept = ranking.filter_by_similarity(connected2, sim_sdf, args.sim_top, fpgen, active_fps,
                                            exclude_scaffolds=exclude_scaffolds)
        logger.info("[%s] 相似性预过滤：进入对接=%d（active 前 %d，剔除模板母核）", lib, kept, args.sim_top)

        # 2) 键长键角约束对接
        t1 = time.time()
        dock_run(PDB, sim_sdf, docked2, jobs=args.jobs,
                 extra_confs=16, extra_conf_top=2000, seed=42,
                 relax=True, relax_iters=150, max_iters=500,
                 biaryl_steps=24, aliphatic_steps=12)
        logger.info("[%s] 对接耗时 %.1fs", lib, time.time() - t1)

        # 3) 综合评分取前 top_per_lib（剔除模板母核）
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
        logger.info("[%s] 综合评分：候选=%d 取前%d → %s", lib, len(ranked), len(chosen), top_sdf)
        docked_list.append(top_sdf)

    # 4) 汇总分子级 top100 合并（保留原产物）；骨架排名改读各库 docked2 所有负分分子
    combined = []
    for d in docked_list:
        for m in Chem.SDMolSupplier(d, removeHs=False):
            if m is not None and m.HasProp("docking_score"):
                combined.append(m)
    logger.info("Round 2 汇总 top%d 分子 %d 个（%d 库各前 %d）",
                args.top_per_lib, len(combined), len(docked_list), args.top_per_lib)

    combined_sdf = os.path.join(ROUND2_DIR, "docked2_combined.sdf")
    w = Chem.SDWriter(combined_sdf)
    for m in combined:
        w.write(m)
    w.close()

    # 骨架排名：读各库 docked2 所有负分分子，用加权总分规则
    all_neg = []
    for lib in libs:
        docked2 = os.path.join(ROUND2_DIR, "docked2_%s.sdf" % lib)
        if not os.path.exists(docked2):
            continue
        for m in Chem.SDMolSupplier(docked2, removeHs=False):
            if m is not None and m.HasProp("docking_score"):
                all_neg.append(m)
    logger.info("Round 2 骨架排名：读入 docked2 分子 %d 个（内部过滤负分）", len(all_neg))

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

    logger.info("=== Round 2 命中前 %d 骨架（count分 + 2.0*dock_norm + 0.5*mean_sim）===", args.top_k)
    for r, (smi, st) in enumerate(top, 1):
        logger.info("  #%2d count=%3d count分=%.3f mean_dock=%7.2f mean_sim=%.3f total=%.3f [%s] %s",
                    r, st["count"], st["count_score"], st["mean_dock"], st["mean_sim"], st["total"],
                    classify(smi)[:20], smi[:64])
    logger.info("Round 2 续跑总耗时 %.1fs", time.time() - t0)
    print("ROUND2 RESUME DONE ->", csv_path)


if __name__ == "__main__":
    main()
