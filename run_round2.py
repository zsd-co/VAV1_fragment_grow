"""Round 2 定向片段生长（修正后工作流）：

1. 从 Round 1 排名第一的命中骨架程序化挑选起始骨架（理想代表）固定构象，在
   其芳环上选定**生长位点**：
     - meta_aryl（默认）：苯环间位（相对 glutarimide 连接点的间位 R 基团位置）
     - ortho_aryl：苯环邻位
     - para_aryl：苯环对位
     - aryl：芳环上按口袋导向选 H
     - auto：全分子口袋导向（已排除 glutarimide 药效团全部 H）
2. 对三个片段库（各自已是 Round 1 筛选后的 dummy 片段集）分别：
   连接 core2（生长锚点 dummy）→ 口袋约束对接打分。
3. 汇总三库 docked2 → Murcko 骨架聚类 → 取命中骨架排名。
"""
import os
import sys
import time
import argparse
import logging

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolAlign, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

import dock_score as ds
GLUT = Chem.MolFromSmarts("O=C1CCCC(=O)N1")   # glutarimide 药效团
ARYL = Chem.MolFromSmarts("c1ccccc1")         # 苯环（芳基前体）

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "Scripts"))
os.chdir(ROOT)

import dummy_H_protein as dhp
from connect_core_frag import run as connect_run
from dock_score import run as dock_run
import ranking

logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)

PDB = "protein/9nfr.pdb"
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
ROUND2_DIR = os.path.join("results", "round2")
JOBS = 8


def _ring_topo_dist(aryl_c, aryl_ring):
    """返回苯环上每个原子相对 aryl_c 的环上拓扑距离 (1=邻位/ortho, 2=间位/meta, 3=对位/para)。

    用环的图距离而非 3D 欧氏距离，因后者随构象漂移且不可靠。
    """
    n = len(aryl_ring)
    pos = {a: k for k, a in enumerate(aryl_ring)}
    base = pos[aryl_c]
    return {a: min(abs(pos[a] - base), n - abs(pos[a] - base)) for a in aryl_ring}


def _glut_attach_aryl(mol):
    """定位 glutarimide C3 连接的芳环，返回 (glut_c3, aryl_attach, aryl_ring_list)。"""
    glut_set = set(mol.GetSubstructMatch(GLUT))
    ri = mol.GetRingInfo()
    for gi in glut_set:
        a = mol.GetAtomWithIdx(gi)
        if a.GetAtomicNum() != 6 or not a.IsInRing():
            continue
        for nbr in a.GetNeighbors():
            ni = nbr.GetIdx()
            if ni in glut_set or nbr.GetAtomicNum() != 6 or not nbr.GetIsAromatic():
                continue
            for ring in ri.AtomRings():
                if ni in ring and all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring):
                    return gi, ni, list(ring)
    return None, None, None


def _is_plain_member(mol):
    """分子无额外取代（SMILES 与 Murcko 骨架一致）。"""
    try:
        return Chem.MolToSmiles(Chem.RemoveHs(mol)) == Chem.MolToSmiles(
            MurckoScaffold.GetScaffoldForMol(Chem.RemoveHs(mol)))
    except Exception:
        return False


# ---------- 相似性预过滤 + 综合评分（复用 ranking 模块，与 Round 1 同口径） ----------

def load_round1_top1_scaffold():
    """读取 Round 1 排名第一的骨架 SMILES（results/round1/top10_scaffolds.csv 第 1 名）。

    作为 Round 2 的起始骨架来源，替代原先硬编码的裸 glutarimide–苯基理想代表。
    """
    import csv
    csv_path = os.path.join("results", "round1", "top10_scaffolds.csv")
    if not os.path.exists(csv_path):
        raise RuntimeError("Round 1 排名文件缺失，请先运行 resume_round1.py 生成: " + csv_path)
    with open(csv_path, encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    if len(rows) < 2:
        raise RuntimeError("Round 1 排名文件为空: " + csv_path)
    header = rows[0]
    try:
        idx = header.index("scaffold")
    except ValueError:
        idx = 1
    return rows[1][idx]


def make_ideal_template(scaffold_smi):
    """从 Round 1 排名第一的骨架 SMILES 构造理想代表（含 3D 构象）。

    构象仅用于生长锚点几何，对接阶段仍以 glutarimide 锚定 9NFR。
    """
    m = Chem.MolFromSmiles(scaffold_smi)
    if m is None:
        raise RuntimeError("Round 1 第一名骨架 SMILES 无效: %s" % scaffold_smi)
    m = Chem.AddHs(m)
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    if AllChem.EmbedMolecule(m, params) != 0:
        raise RuntimeError("理想代表 3D 构象生成失败")
    if AllChem.MMFFHasAllMoleculeParams(m):
        AllChem.MMFFOptimizeMolecule(m)
    m = Chem.RemoveHs(m)
    m.SetProp("docking_score", "NA")
    m.SetProp("source_lib", "round1-top1-scaffold (%s)" % scaffold_smi)
    return m


def build_round2_core(template_mol, out_sdf):
    """起始骨架（Round 1 排名第一，理想代表）：glutarimide 锚定 9NFR + 键长键角约束优化(relax)
    得到真实结合构象，再在真实构象上用融合打分(圆柱延伸自由空间 + 腔体邻近点)计算生长锚点 H->dummy。

    关键：生长位点必须在 relax 优化后的真实结合构象上计算（苯环取向贴合口袋），
    否则刚性对齐的苯环取向任意，会判错生长方向。
    """
    pocket_xyz, pocket_els, ref_mol, ref_match, ref_match_xyz, aro_centers, cationic_centers = ds.parse_receptor(PDB)

    tmpl = Chem.Mol(template_mol)
    if any(a.GetAtomicNum() == 1 for a in tmpl.GetAtoms()):
        tmpl = Chem.RemoveHs(tmpl)

    # 用 dock_score.place_and_score（含 relax）得到键长键角约束优化后的真实结合构象
    ds._G['pocket_xyz'] = pocket_xyz
    ds._G['pocket_els'] = pocket_els
    ds._G['ref_mol'] = ref_mol
    ds._G['ref_match'] = list(ref_match)
    ds._G['ref_match_xyz'] = ref_match_xyz
    ds._G['pocket_aro_centers'] = aro_centers
    patt = Chem.MolFromSmarts(ds.GLUTARIMIDE_SMARTS)
    res = ds.place_and_score(tmpl, 0, ref_match, ref_match_xyz, patt,
                             relax=True, relax_iters=400)
    if res is None or res[0] is None:
        raise RuntimeError("母核对接失败（未匹配 glutarimide 药效团）")
    moved = res[3]

    aligned_mol = Chem.Mol(tmpl)
    aligned_mol.RemoveAllConformers()
    c = Chem.Conformer(tmpl.GetNumAtoms())
    for i in range(tmpl.GetNumAtoms()):
        c.SetAtomPosition(i, (float(moved[i][0]), float(moved[i][1]), float(moved[i][2])))
    aligned_mol.AddConformer(c)
    mol = Chem.AddHs(aligned_mol, addCoords=True)

    # 苯环口袋导向：融合打分（圆柱延伸自由空间 + 腔体邻近点）计算生长位点
    glut_c3, aryl_c, aryl_ring = _glut_attach_aryl(mol)
    if aryl_c is None:
        raise RuntimeError("模板未找到 glutarimide–芳环连接点")
    rp = _ring_topo_dist(aryl_c, aryl_ring)
    aryl_hs = [n.GetIdx() for i in aryl_ring if i != aryl_c
               for n in mol.GetAtomWithIdx(i).GetNeighbors() if n.GetAtomicNum() == 1]
    h_idx, _res = dhp.select_growth_h(mol, aryl_hs, pocket_xyz)
    if h_idx is None:
        raise RuntimeError("芳环无可用生长 H（全部碰撞或过度开放）")
    posname = {1: "邻位", 2: "间位", 3: "对位"}
    for i in aryl_ring:
        if i != aryl_c and h_idx in [n.GetIdx() for n in mol.GetAtomWithIdx(i).GetNeighbors()]:
            logger.info("Round 2 生长位点(融合打分, relax 真实构象): C(idx=%d) 环距=%d(%s) H(idx=%d)",
                        i, rp[i], posname.get(rp[i], "?"), h_idx)
            break

    rw = Chem.RWMol(mol)
    rw.GetAtomWithIdx(h_idx).SetAtomicNum(0)
    new_mol = rw.GetMol()
    Chem.SanitizeMol(new_mol)
    w = Chem.SDWriter(out_sdf)
    w.write(new_mol)
    w.close()
    return out_sdf


def ensure_dummy(lib, rerun=False):
    """返回该库筛选后的 dummy 片段 SDF（优先复用 Round 1 loop1/dummy.sdf）。"""
    dummy = os.path.join("results", lib, "loop1", "dummy.sdf")
    if os.path.exists(dummy) and not rerun:
        return dummy
    out_dir = os.path.join("results", lib, "loop1")
    os.makedirs(out_dir, exist_ok=True)
    pr = __import__("pipeline_run")
    logger.info("[%s] 生成筛选后 dummy 片段", lib)
    pr.run_pipeline(input_sdf=os.path.join("database", RAW[lib]),
                   template_sdf=None, pdb_file=PDB, out_dir=out_dir,
                   jobs=JOBS, top=100000, stages="filter,3d,dummy")
    return dummy


def main():
    ap = argparse.ArgumentParser(description="Round 2 定向片段生长（统一管线：相似性预过滤 + 键长键角约束对接 + 0.5/0.5 综合评分）")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--rerun-dummy", action="store_true", help="强制重跑各库筛选生成 dummy")
    ap.add_argument("--top-k", type=int, default=20, help="Round 2 命中骨架展示数")
    # ---- 相似性预过滤（对接前，模板 = active.sdf） ----
    ap.add_argument("--active-sdf", default="lig/active.sdf",
                    help="活性模板 SDF，用于对接前相似性预过滤（默认 lig/active.sdf）")
    ap.add_argument("--sim-top", type=int, default=3000,
                    help="每个库按与 active 最大相似度取前 N 个进入对接（默认 3000）")
    ap.add_argument("--no-sim-filter", action="store_true", help="关闭相似性预过滤（全库对接）")
    ap.add_argument("--exclude-template-scaffold", action="store_true", default=True,
                    help="剔除含模板差异母核（吲哚/吡啶/吡唑等杂芳环系）的分子，寻找差异母核")
    ap.add_argument("--no-exclude-scaffold", action="store_true", help="关闭模板母核剔除")
    # ---- 综合评分（0.5 相似性 + 0.5 对接分） ----
    ap.add_argument("--w-sim", type=float, default=0.5, help="综合评分相似性权重")
    ap.add_argument("--w-dock", type=float, default=0.5, help="综合评分对接分权重")
    ap.add_argument("--top-per-lib", type=int, default=100, help="每库按综合分取前 N（合并 3*N）")
    # ---- 键长键角约束对接 ----
    ap.add_argument("--relax", action='store_true', default=True,
                    help="对接时做键长键角约束优化（固定谷氨酰亚胺、松弛其余片段）")
    ap.add_argument("--no-relax", action="store_true", help="关闭键长键角约束优化")
    ap.add_argument("--relax-iters", type=int, default=150, help="约束优化最大迭代次数")
    args = ap.parse_args()

    os.makedirs(ROUND2_DIR, exist_ok=True)
    fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    active_fps = ranking.load_active_fps(args.active_sdf, fpgen)[1] if not args.no_sim_filter else []
    relax = not args.no_relax

    # 提取模板差异母核（吲哚/吡啶/吡唑等杂芳环系），round2 相似性计算/排序时剔除
    exclude_scaffolds = None
    if not args.no_exclude_scaffold:
        exclude_scaffolds, scaff_desc = ranking.extract_template_scaffolds(args.active_sdf)
        if exclude_scaffolds:
            logger.info("模板差异母核 %d 个（将剔除）: %s",
                        len(exclude_scaffolds), ", ".join(scaff_desc))

    # 1) Round 2 core：从 Round 1 排名第一的命中骨架程序化挑选，构造理想代表，融合打分计算生长位点
    top1_smi = load_round1_top1_scaffold()
    logger.info("Round 2 起始骨架（Round 1 排名第一）: %s", top1_smi)
    core2 = build_round2_core(make_ideal_template(top1_smi),
                              os.path.join(ROUND2_DIR, "core2.sdf"))
    logger.info("Round 2 core: %s",
                Chem.MolToSmiles(Chem.RemoveHs(Chem.SDMolSupplier(core2)[0])))

    # 2) 三库各自 连接 + 相似性预过滤 + 键长键角约束对接 + 综合评分取前 N
    docked_list = []
    for lib in LIBS:
        dummy = ensure_dummy(lib, rerun=args.rerun_dummy)
        connected2 = os.path.join(ROUND2_DIR, "connected2_%s.sdf" % lib)
        t0 = time.time()
        connect_run(core2, dummy, connected2, seed=42, max_iters=500, workers=args.jobs)
        logger.info("[%s] Round 2 连接耗时 %.1fs", lib, time.time() - t0)

        # —— 对接前相似性预过滤（仅活性相似度前 N 进入对接，剔除模板母核） ——
        dock_in = connected2
        if active_fps:
            filtered = os.path.join(ROUND2_DIR, "connected2_filtered_%s.sdf" % lib)
            kept = ranking.filter_by_similarity(connected2, filtered, args.sim_top, fpgen, active_fps,
                                                exclude_scaffolds=exclude_scaffolds)
            logger.info("[%s] 相似性预过滤：进入对接=%d（与 %s 前 %d，剔除模板母核）",
                        lib, kept, args.active_sdf, args.sim_top)
            dock_in = filtered

        docked2 = os.path.join(ROUND2_DIR, "docked2_%s.sdf" % lib)
        t0 = time.time()
        dock_run(PDB, dock_in, docked2, jobs=args.jobs,
                 extra_confs=16, extra_conf_top=2000, seed=42,
                 relax=relax, relax_iters=args.relax_iters, max_iters=500,
                 biaryl_steps=24, aliphatic_steps=12)
        logger.info("[%s] Round 2 对接耗时 %.1fs", lib, time.time() - t0)

        # —— 综合评分（0.5 sim + 0.5 dock），每库取前 top_per_lib，剔除模板母核 ——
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
        logger.info("[%s] 综合评分：候选=%d 取 composite 前%d（w_sim=%.1f w_dock=%.1f）",
                    lib, len(ranked), len(chosen), args.w_sim, args.w_dock)
        docked_list.append(top_sdf)

    # 3) 汇总 + Murcko 聚类
    combined = []
    for d in docked_list:
        for m in Chem.SDMolSupplier(d, removeHs=False):
            if m is not None and m.HasProp("docking_score"):
                combined.append(m)
    logger.info("Round 2 汇总 %d 个分子（%d 库各前 %d）", len(combined), len(docked_list), args.top_per_lib)
    combined_sdf = os.path.join(ROUND2_DIR, "docked2_combined.sdf")
    w = Chem.SDWriter(combined_sdf)
    for m in combined:
        w.write(m)
    w.close()

    cnt = {}
    for m in combined:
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
        st["mean_score"] = sum(st["scores"]) / len(st["scores"]) if st["scores"] else float("nan")
        st["best_score"] = min(st["scores"]) if st["scores"] else float("nan")
        st["mean_sim"] = sum(st["sims"]) / len(st["sims"]) if st["sims"] else float("nan")
        m = Chem.MolFromSmiles(smi)
        st["class"] = ("glutarimide-aryl" if (m is not None and m.HasSubstructMatch(GLUT)
                                              and m.HasSubstructMatch(ARYL)) else "other")
    ranked = sorted(cnt.items(), key=lambda kv: (-kv[1]["count"], kv[1]["best_score"]))
    top = ranked[:args.top_k]

    csv_path = os.path.join("results", "scaffolds", "round2_scaffold_docked.csv")
    os.makedirs("results/scaffolds", exist_ok=True)
    with open(csv_path, "w", encoding="utf-8-sig") as f:
        f.write("rank,scaffold,count,mean_docking_score,best_docking_score,mean_sim,class\n")
        for r, (smi, st) in enumerate(top, 1):
            f.write("%d,%s,%d,%.3f,%.3f,%.3f,%s\n" % (
                r, smi, st["count"], st["mean_score"], st["best_score"], st["mean_sim"], st["class"]))

    from rdkit.Chem.Draw import rdMolDraw2D
    svg_dir = os.path.join("results", "scaffolds", "round2_scaffold_svgs")
    os.makedirs(svg_dir, exist_ok=True)
    for r, (smi, st) in enumerate(top, 1):
        d = rdMolDraw2D.MolDraw2DSVG(280, 200)
        d.drawOptions().bondLineWidth = 2
        rdMolDraw2D.PrepareAndDrawMolecule(d, Chem.MolFromSmiles(smi))
        d.FinishDrawing()
        with open(os.path.join(svg_dir, "scaffold_%02d.svg" % r), "w", encoding="utf-8") as f:
            f.write(d.GetDrawingText())

    logger.info("=== Round 2 命中前 %d 骨架（融合打分计算生长位点） ===", args.top_k)
    for r, (smi, st) in enumerate(top, 1):
        logger.info("  #%2d count=%3d best=%.2f mean_sim=%.2f [%s] %s",
                    r, st["count"], st["best_score"], st["mean_sim"], st["class"], smi[:72])

    print("ROUND2 DONE ->", csv_path)


if __name__ == "__main__":
    main()
