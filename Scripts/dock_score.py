"""Pocket-constrained docking & scoring for fragment-grown VAV1 molecular glue degraders.

思路（对齐论文流程中的 Docking 环节，作为可复现的仓库内实现）：

1. 受器与参考配体：从共晶 PDB（如 9NFR VAV1–CRBN 三元复合物）解析蛋白重原子
   与配体（glutarimide）结合构象；配体按 dummy_H_protein 的同款规则修复 PDB
   丢失的键级（C-O -> C=O、芳香化）。
2. 口袋约束放置：对每个候选分子匹配 glutarimide 药效团
   （SMARTS: O=C1CCCC(=O)N1），把候选的 glutarimide 原子最小二乘对齐到参考
   配体的 glutarimide 原子上（枚举全部对称匹配，覆盖取代基朝向的两种可能），
   得到口袋内 pose —— 这正是 "glutarimide 锚定 + 向口袋生长" 的物理约束。
3. 多构象采样：先用存储构象粗筛全部分子；对粗筛最优的 top-N 分子额外生成
   ETKDG 构象并逐一打分取最优（近似侧链扭转采样）。
4. 经验打分函数（越负越好）：
      score = Σ W_clash(d)*clash  重原子-重原子近距冲突（dmin < 2.7 A），按距离分档加权：
                                     dmin < 1.0 A 权重 5.0 / 1.0–2.0 A 权重 2.5 / 2.0–2.7 A 权重 0.5
            + Σ vdw_i             每个配体重原子的 Lennard-Jones 型势：
                                    (3.8/dmin)^12 - 2*(3.8/dmin)^6（dmin 为该原子
                                    到口袋蛋白重原子的最近距离，dmin>8 A 记 0）
                                    —— 区分"深埋口袋"与"浅表接触"，不饱和
            - 1.2*hbond           配体/蛋白 N,O 间 2.5–3.5 A 氢键（每原子饱和 2）
            - 1.0*anchor          glutarimide 羰基 O 与蛋白 N 供体 3.3 A 内
                                    （模拟 CRBN 位点 imide 锚定氢键）
            + 0.3*exposed         dmin > 6.5 A 的溶剂暴露重原子惩罚
   该打分为轻量经验函数，量级对标对接分数（多数命中物 < 0），用于骨架富集
   排序；预留 --backend vina 接口可替换为 AutoDock Vina 等物理打分。
5. 输出：写回带 docking_score 属性的 SDF 与 CSV，供 scaffold.py 回填
   docking_score_mean，完成 "生长 -> 对接 -> 骨架富集" 数据闭环。
"""

import argparse
import csv
import logging
import os
import sys
from multiprocessing import Pool, cpu_count

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolAlign, rdMolTransforms
from rdkit.Chem import rdmolfiles

from dummy_H_protein import (filter_out_metals_and_waters, get_coords_from_atom_lines,
                             parse_pdb_ligand, try_form_c_o_double_bonds)

logger = logging.getLogger(__name__)

GLUTARIMIDE_SMARTS = "O=C1CCCC(=O)N1"

# 打分参数（见模块 docstring 第 4 点；vdw 用最近邻 LJ 势，不饱和）
# 冲突(clash)按最近蛋白原子距离 dmin 分档加权：越近越重罚
CLASH_CUTOFF = 2.7           # 冲突判定上限 (A)：dmin < 2.7 记为冲突
CLASH_TIER_SEVERE = 1.0      # 严重冲突阈值 (A)：dmin < 1.0
CLASH_TIER_MODERATE = 2.0    # 中等冲突阈值 (A)：1.0 <= dmin < 2.0
W_CLASH_SEVERE = 5.0         # 严重冲突权重（dmin < 1.0 A）
W_CLASH_MODERATE = 2.5       # 中等冲突权重（1.0 <= dmin < 2.0 A）
W_CLASH_MILD = 0.5           # 轻微冲突权重（2.0 <= dmin < 2.7 A）
RMIN_VDW = 3.8          # LJ 势平衡距离 (A)，约 C-C vdW 半径和
VDW_CUTOFF = 8.0        # LJ 势截断距离 (A)
W_HBOND = 1.2
HBOND_RANGE = (2.5, 3.5)
HBOND_SATURATION = 2
W_ANCHOR = 1.0
ANCHOR_CUTOFF = 3.3
W_EXPOSED = 0.1
EXPOSED_CUTOFF = 6.5
# π–π 堆积项：配体芳香环与蛋白芳香残基(PHE/TYR/TRP/HIS)侧链芳香环之间的堆积
W_PISTACK = 1.0            # 每个 π–π 堆积接触的奖励（越负越好；已调大比重）
PISTACK_RANGE = (3.4, 5.5)  # 环质心距离窗口 (A)，覆盖 face-to-face(~3.5) 与 edge-to-face(~5)
# 阳离子-π 相互作用：配体芳香环与蛋白带正电基团(精氨酸胍基/赖氨酸铵基)之间的静电-π 作用
W_CATION_PI = 1.0           # 每个阳离子-π 接触的奖励（越负越好；重点：精氨酸 vs 芳香环）
CATION_PI_RANGE = (3.0, 5.5)  # 正电 N 原子到芳香环质心距离窗口 (A)

# 可旋转键二面角栅格扫描（消除"该转没转"导致的假碰撞）。
# 根因：ETKDG 随机采样 + MMFF 局部 relax 只会滑到最近局部极小，不会跨越二面角能垒
# 去系统旋转 biaryl 键 / 柔性链，导致大量分子初始取向撞蛋白（假 clash）却始终不转开。
BIARYL_STEPS = 24         # 连接两个芳香环的单键(biaryl) 二面角栅格档数（360/24 = 15°）
ALIPHATIC_STEPS = 12      # 脂肪链可旋转键 二面角栅格档数（360/12 = 30°）
MAX_TORSION_COMBOS = 600  # 全组合扫描上限；组合数超过时逐键独立扫描（防组合爆炸）
TORSION_RELAX_TOP = 24    # 栅格扫描第一遍用刚性粗分筛出的 top-K 构象，仅对这些做 relax 精打分

_G = {}


# ---------------------------------------------------------------- 受器/参考配体

# 芳香残基侧链芳香环的 PDB 原子名（用于 π–π 堆积质心识别）
_ARO_RESIDUE_RING_ATOMS = {
    "PHE": ("CG", "CD1", "CD2", "CE1", "CE2", "CZ"),
    "TYR": ("CG", "CD1", "CD2", "CE1", "CE2", "CZ"),
    "TRP": ("CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2"),
    "HIS": ("CG", "ND1", "CD2", "CE1", "NE2"),
}

# 带正电残基侧链的 PDB 原子名（用于阳离子-π 作用的正电 N 原子识别）
_CATIONIC_RESIDUE_ATOMS = {
    "ARG": ("CZ", "NE", "NH1", "NH2"),  # 精氨酸胍基（阳离子-π 主要来源）
    "LYS": ("NZ",),                       # 赖氨酸铵基
}


def extract_protein_aromatic_centers(protein_lines, center, pocket_radius=15.0):
    """提取口袋内芳香残基(PHE/TYR/TRP/HIS)侧链芳香环的质心坐标。

    按 (chain, resSeq) 分组环原子，取坐标均值作为环质心；仅保留质心落入口袋
    （距配体中心 < pocket_radius）的环。返回 (N,3) numpy 数组。
    """
    from collections import defaultdict
    rings = defaultdict(list)
    for line in protein_lines:
        resname = line[17:20].strip().upper()
        if resname not in _ARO_RESIDUE_RING_ATOMS:
            continue
        aname = line[12:16].strip().upper()
        if aname not in _ARO_RESIDUE_RING_ATOMS[resname]:
            continue
        try:
            x = float(line[30:38]); y = float(line[38:46]); z = float(line[46:54])
        except ValueError:
            continue
        chain = line[21].strip()
        resid = line[22:26].strip()
        rings[(chain, resid, resname)].append((x, y, z))

    centers = []
    for (_, _, resname), pts in rings.items():
        if len(pts) < 4:  # 环原子数过少，跳过不完整侧链
            continue
        c = np.mean(np.array(pts, dtype=float), axis=0)
        if np.linalg.norm(c - center) < pocket_radius:
            centers.append(c)
    if centers:
        return np.array(centers, dtype=float)
    return np.zeros((0, 3), dtype=float)


def extract_protein_cationic_centers(protein_lines, center, pocket_radius=15.0):
    """提取口袋内带正电残基(精氨酸 Arg 胍基、赖氨酸 Lys 铵基)的正电 N 原子坐标。

    阳离子-π 相互作用的阳离子来源：Arg 的 CZ/NE/NH1/NH2（胍基）、Lys 的 NZ（铵基）。
    返回 (N,3) numpy 数组（正电 N 原子坐标）。
    """
    cations = []
    for line in protein_lines:
        resname = line[17:20].strip().upper()
        if resname not in _CATIONIC_RESIDUE_ATOMS:
            continue
        aname = line[12:16].strip().upper()
        if aname not in _CATIONIC_RESIDUE_ATOMS[resname]:
            continue
        try:
            x = float(line[30:38]); y = float(line[38:46]); z = float(line[46:54])
        except ValueError:
            continue
        c = np.array([x, y, z], dtype=float)
        if np.linalg.norm(c - center) < pocket_radius:
            cations.append(c)
    if cations:
        return np.array(cations, dtype=float)
    return np.zeros((0, 3), dtype=float)


def parse_receptor(pdb_file, pocket_radius=15.0):
    """解析 PDB：返回 (口袋蛋白重原子坐标, 元素, 参考配体 mol, 配体匹配原子坐标,
    口袋芳香环质心)。"""
    ligand_lines, protein_lines = parse_pdb_ligand(pdb_file)
    ligand_lines = filter_out_metals_and_waters(ligand_lines)
    protein_lines = filter_out_metals_and_waters(protein_lines)

    ligand_mol = build_reference_ligand(ligand_lines)
    lig_conf = ligand_mol.GetConformer()
    center = np.mean(np.array(conf_xyz(lig_conf, ligand_mol)), axis=0)

    prot_xyz = get_coords_from_atom_lines(protein_lines)
    if prot_xyz.size == 0:
        raise RuntimeError('PDB 中未解析到蛋白 ATOM 坐标')
    # 只保留配体中心 pocket_radius 内的蛋白重原子（打分局部化，显著提速）
    dists = np.linalg.norm(prot_xyz - center, axis=1)
    keep = dists < pocket_radius

    # 元素列（PDB 77-78），缺失时按原子名首字母粗判
    elements = []
    for line in protein_lines:
        el = line[76:78].strip().upper()
        if not el:
            name = line[12:16].strip()
            el = ''.join(c for c in name[:2] if c.isalpha())[:1].upper()
        elements.append(el if el else 'C')
    elements = [e for e, k in zip(elements, keep) if k]
    pocket_xyz = prot_xyz[keep]
    # 仅保留重原子
    heavy = [i for i, e in enumerate(elements) if e != 'H']
    pocket_xyz = pocket_xyz[heavy]
    pocket_els = [elements[i] for i in heavy]

    patt = Chem.MolFromSmarts(GLUTARIMIDE_SMARTS)
    ref_match = ligand_mol.GetSubstructMatch(patt)
    if not ref_match:
        raise RuntimeError('参考配体中未匹配到 glutarimide 药效团')
    ref_match_xyz = np.array(conf_xyz(lig_conf, ligand_mol))[list(ref_match)]

    # 口袋内芳香残基侧链芳香环质心（π–π 堆积用）
    aro_centers = extract_protein_aromatic_centers(protein_lines, center, pocket_radius=pocket_radius)
    logger.info('口袋内芳香环质心 %d 个（PHE/TYR/TRP/HIS 侧链）', len(aro_centers))

    # 口袋内带正电残基的正电 N 原子（阳离子-π 用，重点精氨酸胍基）
    cationic_centers = extract_protein_cationic_centers(protein_lines, center, pocket_radius=pocket_radius)
    logger.info('口袋内阳离子(Arg/Lys 正电 N) %d 个', len(cationic_centers))

    return pocket_xyz, pocket_els, ligand_mol, ref_match, ref_match_xyz, aro_centers, cationic_centers


def build_reference_ligand(ligand_lines):
    """PDB 配体 -> RDKit mol（含键级修复与补氢兜底，规则与 dummy_H_protein 一致）。"""
    pdb_str = ''.join(ligand_lines)
    mol = rdmolfiles.MolFromPDBBlock(pdb_str, sanitize=True, removeHs=False)
    if mol is None:
        raise RuntimeError('PDB 配体解析失败')
    if not any(a.GetAtomicNum() == 1 for a in mol.GetAtoms()):
        logger.info('参考配体无显式氢，AddHs(addCoords=True) 补氢')
        mol = Chem.AddHs(mol, addCoords=True)
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
    if len(frags) > 1:
        mol = max(frags, key=lambda m: m.GetNumHeavyAtoms())
        logger.info('参考配体含多个片段，保留最大片段: %s', Chem.MolToSmiles(Chem.RemoveHs(mol))[:60])
    mol = try_form_c_o_double_bonds(mol, enabled=True)
    return mol


def conf_xyz(conf, mol):
    """conformer -> list of [x, y, z]（全部原子，含 H）。"""
    return [list(conf.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())]


# ---------------------------------------------------------------- 打分

def _relax_fixed_anchor(mol, moved_xyz, anchor_idxs, max_iters=150):
    """以谷氨酰亚胺片段为固定核心，约束优化其余片段的空间位置（满足键长键角约束）。

    对齐后仅把分子刚性旋转平移、锚定谷氨酰亚胺是不够的：其余片段（尤其是柔性连接链）
    可能在口袋里处于不合理键长/键角或与口袋碰撞的构象。本函数固定谷氨酰亚胺匹配原子，
    用 MMFF（缺参数时回退 UFF）最小化其余原子，让片段在满足键长键角约束的前提下
    空间位移、贴合口袋。碰撞由 score_pose 的 clash 惩罚体现。

    参数：
      mol        原始分子（原子/键信息）
      moved_xyz  对齐后的全原子坐标 (N,3)
      anchor_idxs 固定原子索引（谷氨酰亚胺匹配原子）
      max_iters  优化最大迭代次数
    返回：
      (relaxed_xyz(N_heavy,3), strain_energy) ；失败返回 (None, None)
    """
    m = Chem.Mol(mol)
    m.RemoveAllConformers()
    conf = Chem.Conformer(m.GetNumAtoms())
    for i in range(m.GetNumAtoms()):
        conf.SetAtomPosition(i, (float(moved_xyz[i][0]),
                                 float(moved_xyz[i][1]),
                                 float(moved_xyz[i][2])))
    m.AddConformer(conf)
    if not any(a.GetAtomicNum() == 1 for a in m.GetAtoms()):
        try:
            m = Chem.AddHs(m, addCoords=True)
        except Exception:
            pass
    ff = None
    try:
        if AllChem.MMFFHasAllMoleculeParams(m):
            mp = AllChem.MMFFGetMoleculeProperties(m)
            ff = AllChem.MMFFGetMoleculeForceField(m, mp)
    except Exception:
        ff = None
    if ff is None:
        try:
            ff = AllChem.UFFGetMoleculeForceField(m)
        except Exception:
            ff = None
    if ff is None:
        return None, None
    for idx in anchor_idxs:
        try:
            ff.AddFixedPoint(int(idx))
        except Exception:
            pass
    try:
        ff.Initialize()
        ff.Minimize(maxIts=max_iters)
        energy = float(ff.CalcEnergy())
    except Exception:
        return None, None
    n_heavy = mol.GetNumAtoms()
    c = m.GetConformer()
    xyz = np.array([[c.GetAtomPosition(i).x, c.GetAtomPosition(i).y, c.GetAtomPosition(i).z]
                    for i in range(n_heavy)], dtype=float)
    return xyz, energy


def score_pose(lig_xyz, lig_els, glut_o_idxs, lig_aro_centers=None):
    """对已放置到口袋中的 pose 打分（越负越好）。lig_xyz 含 H 时不计 H。

    lig_aro_centers：配体芳香环质心 (M,3)，若提供则计算与蛋白芳香环质心的 π–π 堆积。
    """
    heavy = [i for i, e in enumerate(lig_els) if e != 'H']
    lig_h = lig_xyz[heavy]
    lig_el = [lig_els[i] for i in heavy]
    glut_o_set = {heavy.index(i) for i in glut_o_idxs if i in heavy}

    n_l, n_p = len(lig_h), len(_G['pocket_xyz'])
    dist = np.linalg.norm(lig_h[:, None, :] - _G['pocket_xyz'][None, :, :], axis=2)

    dmin = dist.min(axis=1)
    clash_severe = int((dmin < CLASH_TIER_SEVERE).sum())
    clash_moderate = int(((dmin >= CLASH_TIER_SEVERE) & (dmin < CLASH_TIER_MODERATE)).sum())
    clash_mild = int(((dmin >= CLASH_TIER_MODERATE) & (dmin < CLASH_CUTOFF)).sum())
    clashes = clash_severe + clash_moderate + clash_mild
    clash_penalty = (W_CLASH_SEVERE * clash_severe
                     + W_CLASH_MODERATE * clash_moderate
                     + W_CLASH_MILD * clash_mild)

    # 最近邻 LJ 型 vdW 势：区分深埋与浅表，天然饱和于 -1/原子
    vdw = 0.0
    in_range = (dmin >= CLASH_CUTOFF) & (dmin < VDW_CUTOFF)
    d = dmin[in_range]
    lj = (RMIN_VDW / d) ** 12 - 2.0 * (RMIN_VDW / d) ** 6
    vdw = float(lj.sum())

    polar_l = np.array([e in ('N', 'O') for e in lig_el])
    polar_p = np.array([e in ('N', 'O') for e in _G['pocket_els']])
    hbond_mask = (dist >= HBOND_RANGE[0]) & (dist <= HBOND_RANGE[1]) & polar_l[:, None] & polar_p[None, :]
    hbonds = int(np.minimum(hbond_mask.sum(axis=1), HBOND_SATURATION).sum())

    anchor = 0
    for oi in glut_o_set:
        d_o = dist[oi]
        near = (d_o >= 2.2) & (d_o <= ANCHOR_CUTOFF)
        if near.any():
            anchor += int((near & polar_p).sum())

    exposed = int((dmin > EXPOSED_CUTOFF).sum())

    # π–π 堆积：配体芳香环质心 vs 蛋白芳香环质心，距离落入窗口记 1 次
    pistack = 0
    pock_aro = _G.get('pocket_aro_centers')
    if lig_aro_centers is not None and len(lig_aro_centers) and pock_aro is not None and len(pock_aro):
        dd = np.linalg.norm(lig_aro_centers[:, None, :] - pock_aro[None, :, :], axis=2)
        pistack = int(((dd >= PISTACK_RANGE[0]) & (dd <= PISTACK_RANGE[1])).sum())

    # 阳离子-π：配体芳香环质心 vs 蛋白正电 N 原子(Arg/Lys)，距离落入窗口记 1 次
    cation_pi = 0
    pock_cat = _G.get('pocket_cationic_centers')
    if lig_aro_centers is not None and len(lig_aro_centers) and pock_cat is not None and len(pock_cat):
        dc = np.linalg.norm(lig_aro_centers[:, None, :] - pock_cat[None, :, :], axis=2)
        cation_pi = int(((dc >= CATION_PI_RANGE[0]) & (dc <= CATION_PI_RANGE[1])).sum())

    score = (clash_penalty + vdw - W_HBOND * hbonds
             - W_ANCHOR * anchor + W_EXPOSED * exposed
             - W_PISTACK * pistack - W_CATION_PI * cation_pi)
    detail = {'clash': clashes, 'clash_severe': clash_severe,
              'clash_moderate': clash_moderate, 'clash_mild': clash_mild,
              'contact': round(vdw, 2), 'hbond': hbonds,
              'anchor': anchor, 'exposed': exposed, 'pistack': pistack,
              'cation_pi': cation_pi}
    return round(float(score), 3), detail


def _lig_aromatic_ring_centers(mol, xyz):
    """提取配体所有芳香环的质心坐标（跟随给定的全原子坐标 xyz）。返回 (M,3)。"""
    try:
        rings = mol.GetRingInfo().AtomRings()
    except Exception:
        return np.zeros((0, 3), dtype=float)
    centers = []
    for ring in rings:
        if all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring):
            pts = np.array([xyz[i] for i in ring], dtype=float)
            centers.append(pts.mean(axis=0))
    if centers:
        return np.array(centers, dtype=float)
    return np.zeros((0, 3), dtype=float)


def place_and_score(mol, conf_id, ref_match, ref_match_xyz, patt,
                    relax=True, relax_iters=150):
    """枚举 glutarimide 对称匹配，对齐到参考配体后打分。

    流程：
      1) 刚性对齐：把候选 glutarimide 原子最小二乘对齐到参考配体，取最优匹配；
      2) 键长键角约束优化（relax）：固定谷氨酰亚胺片段，MMFF 约束优化其余片段，
         使分子在满足键长键角约束的前提下空间位移、贴合口袋，然后重打分；
      3) 取刚性对齐分与约束优化分中更优者作为最终打分。
    """
    matches = mol.GetSubstructMatches(patt, uniquify=False, maxMatches=24)
    if not matches:
        return None, None, None
    ref_mol = _G.get('ref_mol')
    if ref_mol is None:
        raise RuntimeError("worker 缺少参考配体 ref_mol（_init_worker 未传入）")
    conf = mol.GetConformer(conf_id)
    base_xyz = np.array(conf_xyz(conf, mol))
    els = [a.GetSymbol().upper() for a in mol.GetAtoms()]
    glut_o_idxs = [mol.GetAtomWithIdx(i).GetIdx() for i in matches[0]
                   if mol.GetAtomWithIdx(i).GetSymbol().upper() == 'O']

    best = None
    for match in matches:
        prb = list(match)
        try:
            # 正确口径：把候选分子的 glutarimide 原子对齐到【参考配体 ref_mol】的对应原子。
            # 修复：此前误写 GetAlignmentTransform(mol, mol, ...)，把 ref_mol 的索引
            # 套在 mol 自身身上，得到错乱刚性变换，导致苯环等片段被甩到口袋外数十埃。
            _, transform = rdMolAlign.GetAlignmentTransform(
                mol, ref_mol, atomMap=[(p, r) for p, r in zip(prb, ref_match)])
        except Exception as e:
            logger.debug("对齐变换失败（跳过该匹配）: %s", e)
            continue
        moved = base_xyz.copy()
        # 应用 4x4 变换（RDKit 返回 (ssd, 4x4)，作用 x' = T·x）
        r = transform[:3, :3]
        t = transform[:3, 3]
        moved = moved @ r.T + t
        # 参考配体匹配原子用其实测坐标替代，保证锚定精确
        for k, prb_i in enumerate(prb):
            moved[prb_i] = ref_match_xyz[k]
        aro_c = _lig_aromatic_ring_centers(mol, moved)
        score, detail = score_pose(moved, els, glut_o_idxs, lig_aro_centers=aro_c)
        if best is None or score < best[0]:
            best = (score, detail, prb, moved.copy())

    if best is None:
        return None, None, None, None

    score, detail, prb, moved = best

    # 键长键角约束优化：固定谷氨酰亚胺，松弛其余片段，重打分取更优
    if relax:
        relaxed_xyz, strain = _relax_fixed_anchor(mol, moved, prb, max_iters=relax_iters)
        if relaxed_xyz is not None:
            aro_c = _lig_aromatic_ring_centers(mol, relaxed_xyz)
            r_score, r_detail = score_pose(relaxed_xyz, els, glut_o_idxs, lig_aro_centers=aro_c)
            r_detail['strain'] = round(float(strain), 2)
            if r_score < score:
                return r_score, r_detail, prb, relaxed_xyz
            else:
                detail['strain'] = round(float(strain), 2)
                return score, detail, prb, moved

    return score, detail, prb, moved


# ---------------------------------------------------------------- 可旋转键二面角扫描

def _rotatable_torsions(mol):
    """识别分子的可旋转键，返回 [(a1, a2, a3, a4, is_biaryl), ...]。

    可旋转键 = 非环内的单键，且两端各有至少一个重原子邻居（排除末端/甲基的无效扭转）。
    a2-a3 为可旋转键本身；a1 / a4 为两端用于定义二面角的重原子邻居。
    is_biaryl：两端原子均为芳香原子（连接两个芳香环的单键，二面角采样优先级最高）。
    """
    tors = []
    for b in mol.GetBonds():
        if b.IsInRing():
            continue
        if b.GetBondTypeAsDouble() != 1.0:
            continue
        a2, a3 = b.GetBeginAtom(), b.GetEndAtom()
        if a2.GetAtomicNum() == 1 or a3.GetAtomicNum() == 1:
            continue
        n2 = [n for n in a2.GetNeighbors()
              if n.GetIdx() != a3.GetIdx() and n.GetAtomicNum() != 1]
        n3 = [n for n in a3.GetNeighbors()
              if n.GetIdx() != a2.GetIdx() and n.GetAtomicNum() != 1]
        if not n2 or not n3:
            continue
        is_biaryl = a2.GetIsAromatic() and a3.GetIsAromatic()
        tors.append((n2[0].GetIdx(), a2.GetIdx(), a3.GetIdx(), n3[0].GetIdx(), is_biaryl))
    return tors


def _torsion_scan_mols(mol, tors, biaryl_steps=BIARYL_STEPS, aliphatic_steps=ALIPHATIC_STEPS,
                       max_combos=MAX_TORSION_COMBOS):
    """对可旋转键做二面角栅格扫描，返回设置好各栅格构象的 mol 列表（供 place_and_score 逐个打分）。

    组合策略：
      - 全组合数 <= max_combos：枚举所有角度组合（充分覆盖多键协同旋转）；
      - 否则：逐键独立扫描（每键扫自身档位、其余键保持初始角度），防止组合爆炸。
    每个返回的 mol 都带一个 conformer（坐标复制自 mol，仅目标键的二面角被改写）。
    """
    import itertools
    steps = [biaryl_steps if isb else aliphatic_steps for (_, _, _, _, isb) in tors]
    angles_per = [list(range(0, 360, 360 // s)) for s in steps]

    total = 1
    for s in steps:
        total *= s

    def _clone_with_dihedrals(angle_assign):
        m2 = Chem.Mol(mol)
        m2.RemoveAllConformers()
        m2.AddConformer(Chem.Conformer(mol.GetNumAtoms()))
        c2 = m2.GetConformer()
        for i in range(mol.GetNumAtoms()):
            p = mol.GetConformer().GetAtomPosition(i)
            c2.SetAtomPosition(i, (p.x, p.y, p.z))
        for (a1, a2, a3, a4, _), ang in zip(tors, angle_assign):
            rdMolTransforms.SetDihedralDeg(c2, a1, a2, a3, a4, float(ang))
        return m2

    mols = []
    if total <= max_combos:
        for combo in itertools.product(*angles_per):
            mols.append(_clone_with_dihedrals(combo))
    else:
        for j in range(len(tors)):
            for ang in angles_per[j]:
                assign = [angles_per[k][0] for k in range(len(tors))]
                assign[j] = ang
                mols.append(_clone_with_dihedrals(assign))
    return mols


# ---------------------------------------------------------------- worker

def _init_worker(pocket_xyz, pocket_els, ref_match, ref_match_xyz, extra_confs, seed, max_iters,
                 relax=True, relax_iters=150, pocket_aro_centers=None, ref_mol_block=None,
                 pocket_cationic_centers=None, biaryl_steps=BIARYL_STEPS,
                 aliphatic_steps=ALIPHATIC_STEPS):
    _G['pocket_xyz'] = pocket_xyz
    _G['pocket_els'] = pocket_els
    _G['ref_match'] = list(ref_match)
    _G['ref_match_xyz'] = ref_match_xyz
    _G['extra_confs'] = extra_confs
    _G['seed'] = seed
    _G['max_iters'] = max_iters
    _G['relax'] = relax
    _G['relax_iters'] = relax_iters
    _G['biaryl_steps'] = biaryl_steps
    _G['aliphatic_steps'] = aliphatic_steps
    _G['pocket_aro_centers'] = pocket_aro_centers if pocket_aro_centers is not None else np.zeros((0, 3))
    _G['patt'] = Chem.MolFromSmarts(GLUTARIMIDE_SMARTS)
    _G['ref_mol'] = Chem.MolFromMolBlock(ref_mol_block, removeHs=False) if ref_mol_block else None
    _G['pocket_cationic_centers'] = pocket_cationic_centers if pocket_cationic_centers is not None else np.zeros((0, 3))


def _worker(task):
    """task = (stage, idx, molblock, coarse_score)。返回 (idx, score, detail, molblock, conf_id, n_match)。"""
    stage, idx, block, coarse = task
    mol = Chem.MolFromMolBlock(block, removeHs=False)
    if mol is None:
        return (idx, None, None, None, None, 0)
    patt = _G['patt']
    n_match = len(mol.GetSubstructMatches(patt, uniquify=False, maxMatches=24))
    if n_match == 0:
        return (idx, None, None, None, None, 0)

    best_score, best_detail, best_conf, best_moved = None, None, None, None
    relax = _G.get('relax', True)
    relax_iters = _G.get('relax_iters', 150)

    # 阶段 A：存储构象
    for conf_id in range(mol.GetNumConformers()):
        res = place_and_score(mol, conf_id, _G['ref_match'], _G['ref_match_xyz'], patt,
                              relax=relax, relax_iters=relax_iters)
        if res[0] is None:
            continue
        score, detail, prb, moved = res
        if best_score is None or score < best_score:
            best_score, best_detail, best_conf, best_moved = score, detail, conf_id, moved

    # 阶段 B：额外构象采样（仅重点分子）
    if coarse is not None:
        # B1：可旋转键二面角栅格扫描（消除"该转没转"的假碰撞）
        tors = _rotatable_torsions(mol)
        if tors:
            try:
                scan_mols = _torsion_scan_mols(mol, tors, _G['biaryl_steps'], _G['aliphatic_steps'])
                # 第一遍：刚性对齐 + 粗打分（不 relax），快速筛出无碰撞构象
                rigid = []
                for sm in scan_mols:
                    res = place_and_score(sm, 0, _G['ref_match'], _G['ref_match_xyz'], patt,
                                          relax=False)
                    if res[0] is not None:
                        rigid.append((res[0], sm))
                rigid.sort(key=lambda x: x[0])
                # 第二遍：对粗分最优 top-K 构象做 relax 精打分
                for sc0, sm in rigid[:TORSION_RELAX_TOP]:
                    res = place_and_score(sm, 0, _G['ref_match'], _G['ref_match_xyz'], patt,
                                          relax=relax, relax_iters=relax_iters)
                    if res[0] is None:
                        continue
                    score, detail, prb, moved = res
                    if best_score is None or score < best_score:
                        best_score, best_detail, best_conf, best_moved = score, detail, 0, moved
            except Exception as e:
                logger.warning("idx=%d 二面角栅格扫描失败: %s", idx, e)

        # B2：ETKDG 随机采样（补充环构象等其它柔性自由度）
        if _G['extra_confs'] > 0:
            try:
                params = AllChem.ETKDGv3()
                params.randomSeed = _G['seed'] + idx
                params.numThreads = 1
                ids = list(AllChem.EmbedMultipleConfs(mol, numConfs=_G['extra_confs'], params=params))
                if ids and AllChem.MMFFHasAllMoleculeParams(mol):
                    AllChem.MMFFOptimizeMoleculeConfs(mol, numThreads=1, maxIters=_G['max_iters'])
                for conf_id in ids:
                    res = place_and_score(mol, conf_id, _G['ref_match'], _G['ref_match_xyz'], patt,
                                          relax=relax, relax_iters=relax_iters)
                    if res[0] is None:
                        continue
                    score, detail, prb, moved = res
                    if best_score is None or score < best_score:
                        best_score, best_detail, best_conf, best_moved = score, detail, conf_id, moved
            except Exception as e:
                logger.warning("idx=%d 额外构象采样失败: %s", idx, e)

    out_block = None
    if best_conf is not None and best_moved is not None:
        try:
            out_mol = Chem.Mol(mol)
            out_mol.RemoveAllConformers()
            conf = Chem.Conformer(mol.GetNumAtoms())
            for i in range(mol.GetNumAtoms()):
                conf.SetAtomPosition(i, (float(best_moved[i][0]),
                                         float(best_moved[i][1]),
                                         float(best_moved[i][2])))
            out_mol.AddConformer(conf)
            out_block = Chem.MolToMolBlock(out_mol)
        except Exception as e:
            logger.warning("idx=%d 最优 pose 导出失败: %s", idx, e)

    return (idx, best_score, best_detail, out_block, best_conf, n_match)


# ---------------------------------------------------------------- 主入口

def run(pdb_file, input_sdf, output_sdf, csv_output=None,
        jobs=None, extra_confs=16, extra_conf_top=2000,
        seed=42, max_iters=500, pocket_radius=15.0,
        relax=True, relax_iters=150,
        biaryl_steps=BIARYL_STEPS, aliphatic_steps=ALIPHATIC_STEPS):
    if jobs is None:
        jobs = max(1, cpu_count() - 1)

    pocket_xyz, pocket_els, ref_mol, ref_match, ref_match_xyz, aro_centers, cationic_centers = parse_receptor(
        pdb_file, pocket_radius=pocket_radius)
    logger.info('口袋蛋白重原子 %d 个；参考配体 glutarimide 匹配原子 %d 个；芳香环质心 %d 个；阳离子 %d 个',
                len(pocket_xyz), len(ref_match), len(aro_centers), len(cationic_centers))
    ref_mol_block = Chem.MolToMolBlock(ref_mol)

    blocks, names = [], []
    for mol in Chem.SDMolSupplier(input_sdf, removeHs=False):
        if mol is None:
            continue
        blocks.append(Chem.MolToMolBlock(mol))
        names.append(mol.GetProp('_Name') if mol.HasProp('_Name') else f'mol_{len(names)}')
    if not blocks:
        raise ValueError(f'{input_sdf} 中没有可用分子')
    logger.info('待对接分子 %d 个', len(blocks))

    init_args = (pocket_xyz, pocket_els, ref_match, ref_match_xyz, 0, seed, max_iters,
                 relax, relax_iters, aro_centers, ref_mol_block, cationic_centers,
                 biaryl_steps, aliphatic_steps)

    def _run_stage(tasks, extra_confs_n):
        a = (pocket_xyz, pocket_els, ref_match, ref_match_xyz, extra_confs_n, seed, max_iters,
             relax, relax_iters, aro_centers, ref_mol_block, cationic_centers,
             biaryl_steps, aliphatic_steps)
        results = {}
        with Pool(processes=jobs, initializer=_init_worker, initargs=a) as p:
            for idx, score, detail, out_block, conf_id, n_match in p.imap_unordered(
                    _worker, tasks, chunksize=16):
                results[idx] = (score, detail, out_block, conf_id, n_match)
        return results

    # 阶段 A：全部分子、存储构象粗筛
    tasks_a = [('A', i, b, None) for i, b in enumerate(blocks)]
    logger.info('对接阶段 A（存储构象粗筛）...')
    res_a = _run_stage(tasks_a, extra_confs_n=0)

    scored = {i: r for i, r in res_a.items() if r[0] is not None}
    n_nomatch = len(blocks) - len(scored)
    if n_nomatch:
        logger.warning('%d 个分子未匹配到 glutarimide 药效团，跳过打分', n_nomatch)

    # 阶段 B：粗筛最优 top-N 重新采样构象（可旋转键二面角栅格扫描 + ETKDG 随机采样）
    order = sorted(scored.items(), key=lambda kv: kv[1][0])
    focus = [i for i, _ in order[:extra_conf_top]] if extra_conf_top > 0 else []
    if focus:
        logger.info('对接阶段 B（%d 个重点分子：二面角栅格扫描 %d/%d 档 + %d 个 ETKDG 构象）...',
                    len(focus), biaryl_steps, aliphatic_steps, extra_confs)
        tasks_b = [('B', i, blocks[i], scored[i][0]) for i in focus]
        res_b = _run_stage(tasks_b, extra_confs_n=extra_confs)
        for i, r in res_b.items():
            if r[0] is not None:
                scored[i] = r

    # 输出（按 SMILES 去重：重复产物只保留最优分，避免抬高骨架计数）
    writer = Chem.SDWriter(output_sdf)
    rows = []
    seen_smiles = set()
    dup_dropped = 0
    for i in sorted(scored, key=lambda k: scored[k][0]):
        score, detail, out_block, conf_id, n_match = scored[i]
        mol = Chem.MolFromMolBlock(out_block, removeHs=False) if out_block else None
        if mol is None:
            mol = Chem.MolFromMolBlock(blocks[i], removeHs=False)
        if mol is None:
            continue
        smi = Chem.MolToSmiles(Chem.RemoveHs(mol))
        if smi in seen_smiles:
            dup_dropped += 1
            continue
        seen_smiles.add(smi)
        mol.SetProp('_Name', names[i])
        mol.SetProp('docking_score', f'{score:.3f}')
        mol.SetProp('n_glut_matches', str(n_match))
        if detail:
            mol.SetProp('n_clash', str(detail['clash']))
            mol.SetProp('n_contact', str(detail['contact']))
            mol.SetProp('n_hbond', str(detail['hbond']))
            mol.SetProp('n_anchor', str(detail['anchor']))
            mol.SetProp('n_exposed', str(detail['exposed']))
            mol.SetProp('n_pistack', str(detail.get('pistack', 0)))
            mol.SetProp('n_cation_pi', str(detail.get('cation_pi', 0)))
            if 'strain' in detail:
                mol.SetProp('relax_strain', str(detail['strain']))
        writer.write(mol)
        rows.append({'name': names[i], 'docking_score': score, 'smiles': smi})
    writer.close()
    if dup_dropped:
        logger.info("输出去重：丢弃 %d 个重复分子", dup_dropped)

    if csv_output is None:
        csv_output = os.path.splitext(output_sdf)[0] + '_scores.csv'
    with open(csv_output, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['name', 'docking_score', 'smiles'])
        w.writeheader()
        w.writerows(rows)

    print(f'Docking finished: {len(rows)}/{len(blocks)} molecules scored.')
    if rows:
        best = rows[0]
        print(f'  best: {best["name"]}  score={best["docking_score"]}')
    print(f'  sdf -> {output_sdf}')
    print(f'  csv -> {csv_output}')
    return output_sdf


def _cli():
    logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')
    p = argparse.ArgumentParser(description='Pocket-constrained docking & scoring (glutarimide anchor)')
    p.add_argument('--pdb', required=True, help='共晶 PDB（蛋白 + glutarimide 配体，如 9NFR）')
    p.add_argument('--input', '-i', required=True, help='候选分子 SDF（需含 glutarimide 子结构）')
    p.add_argument('--out', required=True, help='输出 SDF（带 docking_score 属性）')
    p.add_argument('--csv', default=None, help='输出 CSV（默认与 --out 同名 _scores.csv）')
    p.add_argument('--jobs', '-j', type=int, default=max(1, cpu_count() - 1))
    p.add_argument('--extra-confs', type=int, default=8, help='重点分子额外构象数（0=只用存储构象）')
    p.add_argument('--extra-conf-top', type=int, default=2000, help='进入多构象精筛的分子数')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--pocket-radius', type=float, default=15.0, help='打分用口袋半径 (A)')
    p.add_argument('--relax', action='store_true', default=True,
                   help='对接时做键长键角约束优化（固定谷氨酰亚胺、松弛其余片段，默认开启）')
    p.add_argument('--no-relax', action='store_true', help='关闭键长键角约束优化（仅刚性对齐）')
    p.add_argument('--relax-iters', type=int, default=150,
                   help='键长键角约束优化最大迭代次数')
    args = p.parse_args()
    run(args.pdb, args.input, args.out, csv_output=args.csv, jobs=args.jobs,
        extra_confs=args.extra_confs, extra_conf_top=args.extra_conf_top,
        seed=args.seed, pocket_radius=args.pocket_radius,
        relax=not args.no_relax, relax_iters=args.relax_iters)


if __name__ == '__main__':
    _cli()
