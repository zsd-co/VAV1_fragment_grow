"""Round 1（统一管线）—— 以 9NFR 的 glutarimide 为母核做定向片段生长 + 相似性预过滤 + 综合评分。

统一流程（与 Round 2 完全同构）：
  对三个片段库（FC / LC / BB）各自：
    1) QED/Lipinski 过滤 -> 3D -> 片段 dummy -> core（glutarimide 锚定）
       -> 连接（dummy 融合，生长出产物）；
    2) 相似性预过滤：与 lig/active.sdf 的最大 Tanimoto 取前 1000（每库单独排名）
       进入对接；
    3) 键长键角约束对接：glutarimide 对齐 + 固定药效团 MMFF 约束优化（键长键角约束、
       片段空间位移贴合口袋）+ 碰撞惩罚；
    4) 综合评分：每库内 sim / dock 各自 min-max 归一化，composite = 0.7*sim_norm
       + 0.3*dock_norm，按 composite 取前 100（保留原始 docking_score 与 sim）；
  三库各取前 100 = 300 分子，做 Murcko 骨架聚类，按数量 + 最佳综合分排序。

输出：
  results/<lib>/loop1/top100.sdf                每库前 100（综合分）
  results/round1/top300.sdf                    整合 300
  results/round1/top10_scaffolds.csv           前 10 命中骨架
"""
import os
import sys
import time
import argparse
import logging

from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

import lig_prep
import dummy_H_protein as dhp
from connect_core_frag import run as connect_run
from dock_score import run as dock_run
import ranking

logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "Scripts"))
os.chdir(ROOT)

PDB = "protein/9nfr.pdb"
DATABASE = "database"
ACTIVE_SDF = "lig/active.sdf"
LIBS = [
    "Enamine_Fragment_Collection_259380cmpds_20230413",
    "LC_Low_MW_Fragment_Library",
    "Enamine_Building_Blocks_Stock_285766cmpd_20240610",
]
RAW = {
    "Enamine_Fragment_Collection_259380cmpds_20230413": "Enamine_Fragment_Collection_259380cmpds_20230413.sdf",
    "LC_Low_MW_Fragment_Library": "LC_Low_MW_Fragment_Library.sdf",
    "Enamine_Building_Blocks_Stock_285766cmpd_20240610": "Enamine_Building_Blocks_Stock_285766cmpd_20240610.sdf",
}
GLUT = Chem.MolFromSmarts("O=C1CCCC(=O)N1")
ARYL = Chem.MolFromSmarts("c1ccccc1")

# 统一参数
SIM_TOP = 3000        # 每库相似性前 3000 进入对接
TOP_PER_LIB = 100     # 每库按综合分取前 100
W_SIM = 0.5           # 相似性权重
W_DOCK = 0.5          # 对接分权重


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


def run_lib_pipeline(lib, jobs, rerun, fpgen, active_fps, sim_top=SIM_TOP):
    """单库统一流程：filter->3d->dummy->core->connect->相似性前1000->键长键角约束对接->综合评分。"""
    out_dir = os.path.join("results", lib, "loop1")
    os.makedirs(out_dir, exist_ok=True)
    raw = os.path.join(DATABASE, RAW[lib])

    filtered = os.path.join(out_dir, "filtered.sdf")
    sdf_3d = os.path.join(out_dir, "3d.sdf")
    dummy = os.path.join(out_dir, "dummy.sdf")
    core_sdf = os.path.join(out_dir, "core.sdf")
    connected = os.path.join(out_dir, "connected.sdf")
    sim_sdf = os.path.join(out_dir, "connected_simtop.sdf")
    docked = os.path.join(out_dir, "docked.sdf")

    if not rerun and os.path.exists(docked):
        logger.info("[%s] docked.sdf 已存在，跳过生成", lib)
        return docked

    # 1) QED/Lipinski 过滤
    t0 = time.time()
    lig_prep.filter_library(raw, filtered, top=100000,
                            min_mw=100.0, max_mw=200.0, max_rot=3,
                            max_hdon=3, max_hacc=3, max_clogp_abs=3.0, max_rings=3)
    # 2) 3D 构象
    lig_prep.generate_3d_parallel(filtered, sdf_3d, jobs=jobs, seed=42, max_iters=500)
    # 3) 片段 dummy
    lig_prep.add_frag_dummy_parallel(sdf_3d, dummy, jobs=jobs)
    # 4) core（glutarimide 锚定 + 网格采样选生长锚点）
    dhp.process(pdb_file=PDB, output_sdf=core_sdf)
    # 5) 连接（dummy 融合）
    connect_run(core_sdf, dummy, connected, seed=42, max_iters=500, workers=jobs)
    n_connected = sum(1 for _ in Chem.SDMolSupplier(connected, removeHs=False) if _ is not None)
    logger.info("[%s] 连接产物 %d 个（过滤/3D/dummy/connect 耗时 %.1fs）",
                lib, n_connected, time.time() - t0)

    # 6) 相似性预过滤：每库取与 active 最大 Tanimoto 前 1000
    kept = ranking.filter_by_similarity(connected, sim_sdf, sim_top, fpgen, active_fps)
    logger.info("[%s] 相似性预过滤：connected=%d -> 进入对接=%d（active 前 %d）",
                lib, n_connected, kept, sim_top)

    # 7) 键长键角约束对接（固定谷氨酰亚胺 + MMFF 约束优化 + 碰撞惩罚）
    t0 = time.time()
    dock_run(PDB, sim_sdf, docked, jobs=jobs, extra_confs=16, extra_conf_top=2000,
             seed=42, relax=True, relax_iters=150, max_iters=500,
             biaryl_steps=24, aliphatic_steps=12)
    logger.info("[%s] 对接耗时 %.1fs", lib, time.time() - t0)
    return docked


def select_top(docked_sdf, lib, top_n, fpgen, active_fps, w_sim=W_SIM, w_dock=W_DOCK):
    """综合评分（0.7 sim + 0.3 dock）取前 top_n，保留原始 docking_score 与 sim。"""
    ranked = ranking.composite_rank(docked_sdf, fpgen, active_fps,
                                    w_sim=w_sim, w_dock=w_dock,
                                    require_aryl=True)
    chosen = ranked[:top_n]
    mols = []
    for m, sim, dock, comp in chosen:
        m.SetProp("source_lib", lib)
        m.SetProp("docking_score", "%.4f" % dock)   # 原始对接分
        m.SetProp("mean_sim_active", "%.6f" % sim)
        m.SetProp("composite_score", "%.6f" % comp)
        mols.append(m)
    logger.info("[%s] 综合评分：候选=%d 取 composite 前%d（w_sim=%.1f w_dock=%.1f）",
                lib, len(ranked), top_n, w_sim, w_dock)
    return mols


def write_sdf(mols, path):
    w = Chem.SDWriter(path)
    for m in mols:
        w.write(m)
    w.close()


def murcko_count(mols):
    cnt = {}
    for m in mols:
        smi = Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(Chem.RemoveHs(m)))
        st = cnt.setdefault(smi, {"count": 0, "scores": [], "sims": []})
        st["count"] += 1
        try:
            st["scores"].append(float(m.GetProp("docking_score")))
        except (ValueError, KeyError):
            pass
        try:
            st["sims"].append(float(m.GetProp("mean_sim_active")))
        except (ValueError, KeyError):
            pass
    for smi, st in cnt.items():
        st["mean_score"] = (sum(st["scores"]) / len(st["scores"])) if st["scores"] else float("nan")
        st["best_score"] = min(st["scores"]) if st["scores"] else float("nan")
        st["mean_sim"] = (sum(st["sims"]) / len(st["sims"])) if st["sims"] else float("nan")
        st["class"] = classify(smi)
    return cnt


def main():
    ap = argparse.ArgumentParser(description="Round 1: 统一管线（相似性预过滤+键长键角约束对接+0.7/0.3综合评分）")
    ap.add_argument("--top-n", type=int, default=TOP_PER_LIB, help="每库按综合分取前 N")
    ap.add_argument("--combine-n", type=int, default=300, help="整合分子数（默认 3*top_n）")
    ap.add_argument("--top-k", type=int, default=10, help="Murcko 前 K 命中骨架")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--rerun", action="store_true", help="强制重跑各库（即使 docked.sdf 存在）")
    ap.add_argument("--libs", nargs="*", default=None, help="只跑指定库子集")
    ap.add_argument("--sim-top", type=int, default=SIM_TOP, help="每库相似性前 N 进入对接")
    ap.add_argument("--w-sim", type=float, default=W_SIM, help="综合评分相似性权重")
    ap.add_argument("--w-dock", type=float, default=W_DOCK, help="综合评分对接分权重")
    ap.add_argument("--active-sdf", default=ACTIVE_SDF, help="活性模板 SDF")
    ap.add_argument("--keep-heteroaryl", action="store_true", help="不限定芳环化学型")
    args = ap.parse_args()

    require_aryl = not args.keep_heteroaryl

    fpgen, active_fps, active_smis = ranking.load_active_fps(args.active_sdf)
    logger.info("活性模板 %s：%d 个分子", args.active_sdf, len(active_fps))

    libs = args.libs or LIBS
    t0 = time.time()

    # 1) 各库统一流程 + 综合评分取 top100
    top100 = {}
    for lib in libs:
        docked = run_lib_pipeline(lib, args.jobs, args.rerun, fpgen, active_fps, sim_top=args.sim_top)
        top100[lib] = select_top(docked, lib, args.top_n, fpgen, active_fps,
                                 w_sim=args.w_sim, w_dock=args.w_dock)
        out = os.path.join("results", lib, "loop1", "top100.sdf")
        write_sdf(top100[lib], out)
        logger.info("写出 %s (%d)", out, len(top100[lib]))

    # 2) 整合 300 + Murcko 聚类
    combined = []
    for lib in libs:
        combined.extend(top100[lib])
    cnt = murcko_count(combined)
    # 按富集 count 降序，并列取 best_score 更优
    ranked = sorted(cnt.items(), key=lambda kv: (-kv[1]["count"], kv[1]["best_score"]))
    top10 = ranked[:args.top_k]

    os.makedirs("results/round1", exist_ok=True)
    write_sdf(combined, os.path.join("results", "round1", "top300.sdf"))

    csv_path = os.path.join("results", "round1", "top10_scaffolds.csv")
    with open(csv_path, "w", encoding="utf-8-sig") as f:
        f.write("rank,scaffold,count,mean_docking_score,best_docking_score,mean_sim,class\n")
        for r, (smi, st) in enumerate(top10, 1):
            f.write("%d,%s,%d,%.3f,%.3f,%.3f,%s\n" % (
                r, smi, st["count"], st["mean_score"], st["best_score"], st["mean_sim"], st["class"]))

    svg_dir = os.path.join("results", "round1", "top10_scaffolds_svgs")
    os.makedirs(svg_dir, exist_ok=True)
    from rdkit.Chem.Draw import rdMolDraw2D
    for r, (smi, st) in enumerate(top10, 1):
        d = rdMolDraw2D.MolDraw2DSVG(280, 200)
        opts = d.drawOptions(); opts.bondLineWidth = 2
        rdMolDraw2D.PrepareAndDrawMolecule(d, Chem.MolFromSmiles(smi))
        d.FinishDrawing()
        with open(os.path.join(svg_dir, "scaffold_%02d.svg" % r), "w", encoding="utf-8") as f:
            f.write(d.GetDrawingText())

    total300 = len(combined)
    aryl_count = sum(st["count"] for s, st in cnt.items() if "谷氨酰亚胺-苯基" in st["class"])
    logger.info("=== Round 1 命中前 %d 骨架 ===", args.top_k)
    for r, (smi, st) in enumerate(top10, 1):
        logger.info("  #%2d count=%3d best=%.2f mean_sim=%.2f [%s] %s",
                    r, st["count"], st["best_score"], st["mean_sim"], st["class"][:24], smi[:64])
    logger.info("谷氨酰亚胺–苯基 在整合集占比: %d/%d = %.1f%%",
                aryl_count, total300, 100.0 * aryl_count / total300 if total300 else 0)
    logger.info("Round 1 总耗时 %.1fs", time.time() - t0)
    print("ROUND1 DONE ->", csv_path)


if __name__ == "__main__":
    main()
