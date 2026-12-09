
import argparse
import logging
import math
import os
from typing import Callable, Iterable, List, Optional, Tuple

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdmolfiles
from rdkit.Geometry import Point3D

logger = logging.getLogger(__name__)


def parse_pdb_ligand(pdb_file: str) -> Tuple[List[str], List[str]]:
    """从 PDB 文件读取 HETATM（配体）和 ATOM（蛋白）记录。

    Args:
        pdb_file: PDB 文件路径

    Returns:
        (ligand_atoms_lines, protein_atoms_lines)
    """
    ligand_atoms = []
    protein_atoms = []
    with open(pdb_file, 'r') as f:
        for line in f:
            if line.startswith("HETATM"):
                ligand_atoms.append(line)
            elif line.startswith("ATOM"):
                protein_atoms.append(line)
    return ligand_atoms, protein_atoms


def get_coords_from_atom_lines(atom_lines: Iterable[str]) -> np.ndarray:
    coords = []
    for line in atom_lines:
        try:
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
            coords.append([x, y, z])
        except Exception:
            continue
    return np.array(coords)


def get_ligand_center(ligand_coords: np.ndarray) -> np.ndarray:
    return np.mean(ligand_coords, axis=0)


def extract_pocket_atoms(protein_coords: np.ndarray, center: np.ndarray, radius: float = 18.0) -> np.ndarray:
    """根据中心点选择口袋内的蛋白原子。

    可通过 `process(..., radius=...)` 或命令行参数 `--radius` 修改该半径。
    """
    if protein_coords.size == 0:
        return protein_coords
    dists = np.linalg.norm(protein_coords - center, axis=1)
    pocket_atoms = protein_coords[dists < radius]
    return pocket_atoms


def filter_out_metals_and_waters(atom_lines: Iterable[str]) -> List[str]:
    """从 PDB 行中过滤出金属原子和水分子（如 HOH / WAT）。

    规则：检查残基名（line[17:20]）和元素列（line[76:78]），移除匹配项。
    对无法解析的行保持原样以避免误删。
    """
    metals = {
        'LI', 'NA', 'K', 'RB', 'CS', 'BE', 'MG', 'CA', 'SR', 'BA', 'SC', 'TI', 'V', 'CR', 'MN', 'FE', 'CO', 'NI',
        'CU', 'ZN', 'GA', 'GE', 'AS', 'SE', 'BR', 'RB', 'SR', 'Y', 'ZR', 'NB', 'MO', 'TC', 'RU', 'RH', 'PD', 'AG',
        'CD', 'IN', 'SN', 'SB', 'TE', 'I', 'CS', 'BA', 'LA', 'CE', 'PR', 'ND', 'SM', 'EU', 'GD', 'TB', 'DY', 'HO',
        'ER', 'TM', 'YB', 'LU', 'HF', 'TA', 'W', 'RE', 'OS', 'IR', 'PT', 'AU', 'HG', 'TL', 'PB', 'BI'
    }
    out_lines = []
    for line in atom_lines:
        try:
            resname = line[17:20].strip().upper()
            element = line[76:78].strip().upper()
        except Exception:
            out_lines.append(line)
            continue
        if resname in ('HOH', 'WAT'):
            continue
        if element in metals:
            continue
        out_lines.append(line)
    return out_lines


def generate_grid_points(center: np.ndarray, radius: float, spacing: float = 1.0) -> np.ndarray:
    grid_range = np.arange(-radius, radius + spacing, spacing)
    points = []
    for x in grid_range:
        for y in grid_range:
            for z in grid_range:
                pt = np.array([x, y, z]) + center
                if np.linalg.norm(pt - center) <= radius:
                    points.append(pt)
    return np.array(points)


def exclude_vdw_conflicts(grid_points: np.ndarray, pocket_atoms: np.ndarray, vdw_cutoff: float = 2.0) -> np.ndarray:
    """剔除与蛋白原子距离小于 vdw_cutoff 的网格点（numpy 向量化实现）。"""
    if grid_points.size == 0:
        return grid_points
    if pocket_atoms.size == 0:
        return grid_points
    # 分块广播，避免 (N, M) 距离矩阵过大
    keep_mask = np.ones(len(grid_points), dtype=bool)
    chunk = 4096
    for start in range(0, len(grid_points), chunk):
        pts = grid_points[start:start + chunk]
        dists = np.linalg.norm(pts[:, None, :] - pocket_atoms[None, :, :], axis=2)
        keep_mask[start:start + chunk] = np.all(dists >= vdw_cutoff, axis=1)
    return grid_points[keep_mask]


def detect_solvent_exposed_points(cavity_points: np.ndarray,
                                  pocket_atoms: np.ndarray,
                                  vdw_cutoff: float = 2.0,
                                  max_check_dist: float = 8.0,
                                  step: float = 2.0,
                                  open_fraction_threshold: float = 0.9) -> np.ndarray:
    """检测哪些网格点是完全暴露于溶剂区的。

    方法：对每个网格点沿多个方向（26 个方向：-1/0/1 组合）向外采样，多步检查；
    若在大多数方向上（> open_fraction_threshold）在 max_check_dist 范围内均未遇到蛋白原子阻挡
    则认为该点暴露于溶剂区。

    返回：布尔数组，长度与 `cavity_points` 相同，True 表示对应点暴露。
    """
    if cavity_points.size == 0:
        return np.array([], dtype=bool)
    if pocket_atoms.size == 0:
        # 没有蛋白，所有点都暴露
        return np.ones(len(cavity_points), dtype=bool)

    # 生成 26 个方向向量
    dirs = []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if dx == 0 and dy == 0 and dz == 0:
                    continue
                v = np.array([dx, dy, dz], dtype=float)
                norm = np.linalg.norm(v)
                if norm == 0:
                    continue
                dirs.append(v / norm)
    dirs = np.array(dirs)

    exposed_flags = np.zeros(len(cavity_points), dtype=bool)
    sample_steps = np.arange(step, max_check_dist + 1e-6, step)

    # 预展开采样点：(P, D, S, 3)，P=点数分块, D=26 方向, S=步数
    chunk = 256
    for start in range(0, len(cavity_points), chunk):
        pts = cavity_points[start:start + chunk]              # (p, 3)
        samp = pts[:, None, None, :] + dirs[None, :, None, :] * sample_steps[None, None, :, None]
        p, d, s, _ = samp.shape
        dists = np.linalg.norm(samp.reshape(-1, 3)[:, None, :] - pocket_atoms[None, :, :], axis=2)
        blocked = (dists < vdw_cutoff).any(axis=1).reshape(p, d, s).any(axis=2)  # (p, d)
        open_frac = (~blocked).sum(axis=1) / len(dirs)
        exposed_flags[start:start + chunk] = open_frac >= open_fraction_threshold

    return exposed_flags


def create_rdkit_virtual_molecule(points: np.ndarray) -> Chem.Mol:
    mol = Chem.RWMol()
    conf = Chem.Conformer(len(points))
    for i, pt in enumerate(points):
        atom = Chem.Atom(6)  # Carbon as dummy
        mol.AddAtom(atom)
        conf.SetAtomPosition(i, Point3D(*pt))
    mol.AddConformer(conf)
    return mol


def try_form_c_o_double_bonds(mol: Chem.Mol, enabled: bool = True) -> Chem.Mol:
    """尝试将 PDB 解析中丢失键级的 C-O 单键升级为 C=O 双键。

    说明：PDB 的 HETATM 记录不含键级信息，像 glutarimide 这样的环酰亚胺
    会被解析成 C-OH（如 9NFR 配体解析为 OC1CCCC(O)N1），因此该步骤默认
    开启，是恢复正确化学的关键。每次转换都会被 sanitize 校验（价态非法
    则回退），并记录日志；可通过 enabled=False 显式关闭。
    """
    if not enabled:
        return mol
    rw = Chem.RWMol(mol)
    modified = 0
    # 逐一尝试将单键 C-O 升级为双键
    for bond in list(rw.GetBonds()):
        if bond.GetBondType() != Chem.BondType.SINGLE:
            continue
        a1 = bond.GetBeginAtom()
        a2 = bond.GetEndAtom()
        if not ((a1.GetAtomicNum() == 6 and a2.GetAtomicNum() == 8) or (a1.GetAtomicNum() == 8 and a2.GetAtomicNum() == 6)):
            continue
        b_idx = bond.GetIdx()
        try_rw = Chem.RWMol(rw)
        try_rw.GetBondWithIdx(b_idx).SetBondType(Chem.BondType.DOUBLE)
        try_m = try_rw.GetMol()
        try:
            Chem.SanitizeMol(try_m)
            rw = try_rw
            modified += 1
        except Exception:
            continue
    if modified:
        logger.info("C-O -> C=O 键级修复：共升级 %d 个键（每个转换均通过 sanitize 校验）", modified)
        return rw.GetMol()
    return mol


def detect_aromatic_candidate_rings(mol: Chem.Mol) -> List[List[int]]:
    """检测可能是芳香环的 5/6 元环（不限于全碳苯环，含杂芳/稠环）。"""
    rings = []
    if mol is None:
        return rings
    ri = mol.GetRingInfo()
    for ring in ri.AtomRings():
        if len(ring) not in (5, 6):
            continue
        # 已是芳香环则跳过
        if all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring):
            continue
        atoms = [mol.GetAtomWithIdx(i) for i in ring]
        # 环上原子价态均 <= 3（无饱和 sp3 季碳）才尝试芳香化
        if all(a.GetTotalValence() <= 3 for a in atoms):
            rings.append(list(ring))
    return rings


def fix_benzene_bond_orders(mol: Chem.Mol) -> Chem.Mol:
    """芳香性修复（原版只处理全碳 6 元苯环，漏掉杂芳/稠环）。

    现改为：对所有 5/6 元候选环统一尝试芳香化，sanitize 失败自动回退。
    保留旧函数名以兼容既有调用。
    """
    if mol is None:
        return mol
    cand_rings = detect_aromatic_candidate_rings(mol)
    if not cand_rings:
        return mol
    rw = Chem.RWMol(mol)
    modified = False
    for ring in cand_rings:
        for idx in ring:
            atom = rw.GetAtomWithIdx(idx)
            atom.SetIsAromatic(True)
        for i in range(len(ring)):
            a = ring[i]
            b = ring[(i + 1) % len(ring)]
            bond = rw.GetBondBetweenAtoms(a, b)
            if bond is None:
                continue
            bond.SetBondType(Chem.BondType.AROMATIC)
            bond.SetIsAromatic(True)
            modified = True
    if modified:
        try:
            newm = rw.GetMol()
            Chem.SanitizeMol(newm)
            logger.debug("芳香环修复：芳香化 %d 个 5/6 元环", len(cand_rings))
            return newm
        except Exception as e:
            logger.warning("芳香化尝试失败，保留原始键级 (%s)", e)
            return mol
    return mol


def get_ligand_mol_from_pdb(ligand_atoms: List[str]) -> Optional[Chem.Mol]:
    pdb_str = ''.join(ligand_atoms)
    mol = rdmolfiles.MolFromPDBBlock(pdb_str, sanitize=True, removeHs=False)
    if mol is None:
        return mol
    # 兜底：PDB 配体常不含显式 H（多数晶体结构未解析 H）。
    # 旧版遇到无 H 配体直接 RuntimeError，这里用 AddHs(addCoords=True)
    # 依几何环境补氢后继续，保证流程可用。
    if not get_hydrogen_atoms(mol):
        logger.info("配体无显式氢，使用 AddHs(addCoords=True) 依构象补氢")
        mol = Chem.AddHs(mol, addCoords=True)
    # PDB 中若混有缓冲小分子（EDO/DMS/SO4 等），保留重原子数最多的片段
    try:
        frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
        if len(frags) > 1:
            main = max(frags, key=lambda m: m.GetNumHeavyAtoms())
            logger.info("配体含 %d 个片段，保留最大片段 (%s)", len(frags),
                        Chem.MolToSmiles(Chem.RemoveHs(main))[:60])
            mol = main
    except Exception as e:
        logger.warning("配体片段筛选失败，保留原始分子 (%s)", e)
    return mol


def get_hydrogen_atoms(mol: Chem.Mol) -> List[int]:
    h_indices = []
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 1:
            h_indices.append(atom.GetIdx())
    return h_indices



def score_hydrogens(mol: Chem.Mol,
                    h_indices: List[int],
                    cavity_points: np.ndarray,
                    exposure_flags: Optional[np.ndarray] = None,
                    radius: float = 5.0,
                    exposed_penalty: float = 1.0,
                    pocket_atoms: Optional[np.ndarray] = None,
                    vdw_cutoff: float = 2.0,
                    clash_penalty: float = 999999.0) -> List[int]:
    """对氢原子进行打分；若靠近被标记为完全溶剂暴露的虚拟原子，会按 `exposed_penalty` 进行惩罚。

    若提供 pocket_atoms（蛋白原子坐标），先检查 H 到最近蛋白原子的距离：
    距离 < vdw_cutoff 视为 vdW 冲突，直接淘汰（得分设为 -clash_penalty，避免被 argmax 选中）。

    返回整型分数列表。
    """
    conf = mol.GetConformer()
    scores = []
    if cavity_points.size == 0:
        return [0] * len(h_indices)

    if exposure_flags is None:
        exposure_flags = np.zeros(len(cavity_points), dtype=bool)

    has_pocket = pocket_atoms is not None and len(pocket_atoms) > 0
    for idx in h_indices:
        h_pos = np.array(conf.GetAtomPosition(idx))
        # vdW 冲突：H 与最近蛋白原子距离 < vdw_cutoff 则直接淘汰
        if has_pocket:
            dmin = float(np.linalg.norm(pocket_atoms - h_pos, axis=1).min())
            if dmin < vdw_cutoff:
                scores.append(-int(clash_penalty))
                continue
        dists = np.linalg.norm(cavity_points - h_pos, axis=1)
        nearby_mask = dists < radius
        nearby_count = int(np.sum(nearby_mask))
        exposed_count = int(np.sum(exposure_flags & nearby_mask))
        # 总分为邻近虚拟点数，减去暴露点的惩罚
        score = int(nearby_count - exposed_count * exposed_penalty)
        if score < 0:
            score = 0
        scores.append(score)
    return scores


def growth_free_space(mol: Chem.Mol, c_idx: int, h_idx: int, pocket_atoms: np.ndarray,
                      cyl_radius: float = 1.0, center: Optional[np.ndarray] = None,
                      sphere_radius: float = 18.0, step: float = 0.2) -> float:
    """沿 C→H 延伸方向生长一个半径 cyl_radius(1 Å) 的圆柱，中心轴 = 延伸方向。

    生长范围限制在以 center 为中心、sphere_radius 半径的球体内：圆柱沿延伸方向
    生长到球体边界即停止（超出部分不再生长）。
    判定圆柱是否撞到蛋白原子：蛋白原子到中心轴的垂线距离 < cyl_radius（进入圆柱内）
    且轴向投影 > 0（在 H 前方）即视为碰撞；撞到则停止生长。
    步长 step(0.2 Å) 用于离散化自由空间。

    返回自由空间长度：圆柱从 H 起沿延伸方向能延伸多远（撞蛋白则停于撞点，否则到球体边界）。
    """
    conf = mol.GetConformer()
    cp = np.array(conf.GetAtomPosition(c_idx), dtype=float)
    hp = np.array(conf.GetAtomPosition(h_idx), dtype=float)
    v = hp - cp
    n = np.linalg.norm(v)
    if n < 1e-6:
        return 0.0
    v = v / n
    # 到球体边界的最大延伸距离 t_ball（解 |hp + v*t - center| = sphere_radius 的正根）
    if center is not None:
        w = hp - np.asarray(center, dtype=float)
        b = float(w @ v)
        c = float(w @ w) - sphere_radius ** 2
        disc = b * b - c
        t_ball = (-b + math.sqrt(disc)) if disc > 0 else 0.0
        if t_ball < 0:
            t_ball = 0.0
    else:
        t_ball = sphere_radius
    if pocket_atoms is None or len(pocket_atoms) == 0:
        return t_ball
    w2 = pocket_atoms - hp                                   # 蛋白原子相对 H 的向量 (N,3)
    t = w2 @ v                                               # 轴向投影 (N,)
    perp = np.linalg.norm(w2 - np.outer(t, v), axis=1)       # 到中心轴垂线距离 (N,)
    in_cyl = (t > 0) & (t < t_ball) & (perp < cyl_radius)    # 球体内进入圆柱的蛋白原子
    if in_cyl.any():
        free_len = float(t[in_cyl].min())                    # 第一个撞到蛋白的轴向距离
    else:
        free_len = t_ball
    free_len = (free_len // step) * step                     # 按步长离散
    return free_len


def fused_growth_score(mol: Chem.Mol, h_indices: List[int], cavity_points: np.ndarray,
                       pocket_atoms: np.ndarray, h_radius: float = 5.0,
                       cyl_radius: float = 1.0, center: Optional[np.ndarray] = None,
                       sphere_radius: float = 18.0, step: float = 0.2) -> List[dict]:
    """融合打分：延伸方向自由空间(归一化) + 腔体邻近点(归一化)，等权相加。

    对每个候选 H：
      free_len = growth_free_space(...)（沿 C→H 延伸方向、半径 cyl_radius 圆柱在球体内的延伸长度）
      nearby   = H 周围 h_radius 半径内的腔体网格点数
    淘汰规则：
      - free_len < cyl_radius：圆柱延伸不到自身半径就撞蛋白 → 淘汰（长不出去）
    融合（仅对未淘汰者归一化）：
      score_i = free_len_i / max(free_len)  +  nearby_i / max(nearby)

    返回结果列表，每项 dict：{h, free_len, nearby, score, elim, reason}。
    """
    conf = mol.GetConformer()
    results = []
    for h in h_indices:
        ha = mol.GetAtomWithIdx(h)
        cs = [n.GetIdx() for n in ha.GetNeighbors() if n.GetAtomicNum() != 1]
        if not cs:
            results.append({'h': h, 'free_len': 0.0, 'nearby': 0, 'score': -1e9,
                            'elim': True, 'reason': 'no_heavy_neighbor'})
            continue
        c = cs[0]
        free_len = growth_free_space(mol, c, h, pocket_atoms, cyl_radius, center, sphere_radius, step)
        hpos = np.array(conf.GetAtomPosition(h))
        nearby = int((np.linalg.norm(cavity_points - hpos, axis=1) < h_radius).sum())
        if free_len < cyl_radius:
            elim, reason = True, 'clash'
        else:
            elim, reason = False, ''
        results.append({'h': h, 'free_len': float(free_len), 'nearby': nearby,
                        'score': 0.0, 'elim': elim, 'reason': reason})

    valid = [r for r in results if not r['elim']]
    if valid:
        max_free = max(r['free_len'] for r in valid)
        max_near = max(r['nearby'] for r in valid)
        for r in results:
            if r['elim']:
                r['score'] = -1e9
            else:
                fn = r['free_len'] / max_free if max_free > 1e-9 else 0.0
                nn = r['nearby'] / max_near if max_near > 0 else 0.0
                r['score'] = fn + nn
    else:
        for r in results:
            r['score'] = -1e9
    return results


def select_growth_h(mol: Chem.Mol, h_candidates: List[int], pocket_atoms: np.ndarray,
                    center: Optional[np.ndarray] = None, radius: float = 18.0,
                    spacing: float = 1.0, vdw_cutoff: float = 2.0, h_radius: float = 5.0,
                    cyl_radius: float = 1.0, step: float = 0.2) -> Tuple[Optional[int], List[dict]]:
    """用融合打分(延伸自由空间+腔体邻近点)从候选 H 中选出最优生长锚点。

    mol：含 H、含 3D 构象的分子；h_candidates：候选 H 原子索引列表；
    pocket_atoms：口袋蛋白原子坐标 (N,3)；center：网格中心（默认分子重原子质心）；
    radius：既是网格半径也是延伸生长的球体半径（超出即停止生长）。

    返回 (best_h_idx, results)；无可用位点时 best_h_idx 为 None。
    """
    conf = mol.GetConformer()
    if center is None:
        heavy = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() != 1]
        center = np.mean([list(conf.GetAtomPosition(i)) for i in heavy], axis=0)
    grid = generate_grid_points(center, radius=radius, spacing=spacing)
    cavity = exclude_vdw_conflicts(grid, pocket_atoms, vdw_cutoff=vdw_cutoff)
    results = fused_growth_score(mol, h_candidates, cavity, pocket_atoms,
                                 h_radius=h_radius, cyl_radius=cyl_radius,
                                 center=center, sphere_radius=radius, step=step)
    valid = [r for r in results if not r['elim']]
    if not valid:
        return None, results
    best = max(valid, key=lambda r: r['score'])
    return best['h'], results


def replace_h_with_dummy(mol: Chem.Mol, h_idx: int) -> Chem.Mol:
    rw = Chem.RWMol(mol)
    atom = rw.GetAtomWithIdx(h_idx)
    atom.SetAtomicNum(0)  # Dummy atom (atomic num 0)
    return rw


def write_mol_to_sdf(mol: Chem.Mol, filename: str) -> None:
    writer = Chem.SDWriter(filename)
    writer.write(mol)
    writer.close()


def process(pdb_file: Optional[str] = None,
            output_sdf: str = 'out.sdf',
            radius: float = 18.0,
            spacing: float = 1.0,
            vdw_cutoff: float = 2.0,
            h_score_radius: float = 5.0,
            exposed_penalty: float = 1.0,
            h_clash_penalty: float = 999999.0,
            exposure_max_dist: float = 8.0,
            exposure_step: float = 2.0,
            exposure_open_fraction: float = 0.9,
            form_c_o_double_bonds: bool = True,
            input_reader: Optional[Callable[[str], Tuple[List[str], List[str]]]] = None,
            output_writer: Optional[Callable[[Chem.Mol, str], None]] = None) -> Tuple[Optional[Chem.Mol], Optional[Chem.Mol]]:
    """主处理函数。

    参数说明（可通过传入自定义函数修改输入/输出行为）：
    - `input_reader(pdb_file)` 应返回 `(ligand_atoms_lines, protein_atoms_lines)`。
      默认使用 `parse_pdb_ligand` 从文件读取。
    - `output_writer(mol, filename)` 用于写出结果分子。默认使用 `write_mol_to_sdf`。
    - `radius` 控制 `extract_pocket_atoms` 的口袋半径。

    返回值： (原始 ligand mol, new mol with dummy)；若失败返回 (None, None)
    """
    if input_reader is None:
        if pdb_file is None:
            raise ValueError('pdb_file required when no input_reader provided')
        ligand_atoms, protein_atoms = parse_pdb_ligand(pdb_file)
    else:
        ligand_atoms, protein_atoms = input_reader(pdb_file)

    # 过滤掉金属原子和水分子，避免在口袋网格或后续化学处理时出现干扰
    ligand_atoms = filter_out_metals_and_waters(ligand_atoms)
    protein_atoms = filter_out_metals_and_waters(protein_atoms)

    ligand_coords = get_coords_from_atom_lines(ligand_atoms)
    protein_coords = get_coords_from_atom_lines(protein_atoms)
    if ligand_coords.size == 0:
        raise RuntimeError('No ligand coordinates found')

    center = get_ligand_center(ligand_coords)
    pocket_atoms = extract_pocket_atoms(protein_coords, center, radius=radius)
    grid_points = generate_grid_points(center, radius=radius, spacing=spacing)
    cavity_points = exclude_vdw_conflicts(grid_points, pocket_atoms, vdw_cutoff=vdw_cutoff)
    cavity_mol = create_rdkit_virtual_molecule(cavity_points)

    # 检测哪些虚拟点暴露于溶剂区，用于后续对氢原子打分的惩罚
    exposure_flags = detect_solvent_exposed_points(cavity_points,
                                                  pocket_atoms,
                                                  vdw_cutoff=vdw_cutoff,
                                                  max_check_dist=exposure_max_dist,
                                                  step=exposure_step,
                                                  open_fraction_threshold=exposure_open_fraction)

    ligand_mol = get_ligand_mol_from_pdb(ligand_atoms)
    if ligand_mol is None:
        raise RuntimeError('Failed to parse ligand molecule from PDB block')

    # 修复苯环的键级/芳香性（若存在苯环）
    try:
        ligand_mol = fix_benzene_bond_orders(ligand_mol)
    except Exception as e:
        logger.warning("配体芳香性修复失败（继续后续流程）: %s", e)

    h_indices = get_hydrogen_atoms(ligand_mol)
    if not h_indices:
        raise RuntimeError('No hydrogens found in ligand')

    scores = score_hydrogens(ligand_mol, h_indices, cavity_points, exposure_flags=exposure_flags, radius=h_score_radius, exposed_penalty=exposed_penalty, pocket_atoms=pocket_atoms, vdw_cutoff=vdw_cutoff, clash_penalty=h_clash_penalty)
    best_idx = int(np.argmax(scores))
    best_h_idx = h_indices[best_idx]
    logger.info("口袋网格 %d 点；配体共 %d 个 H，最佳生长锚点 H(idx=%d) 得分 %d",
                len(cavity_points), len(h_indices), best_h_idx, scores[best_idx])
    new_mol = replace_h_with_dummy(ligand_mol, best_h_idx)

    # 在写出之前尝试将可行的 C-O 单键升级为 C=O 双键（默认开启，恢复 PDB 丢失的键级）
    new_mol = try_form_c_o_double_bonds(new_mol, enabled=form_c_o_double_bonds)
    # 修复新分子中的芳香环键级（防止替换 H 后破坏芳香性）
    try:
        new_mol = fix_benzene_bond_orders(new_mol)
    except Exception as e:
        logger.warning("产物芳香性修复失败（继续）: %s", e)

    if output_writer is None:
        write_mol_to_sdf(new_mol, output_sdf)
    else:
        output_writer(new_mol, output_sdf)

    return ligand_mol, new_mol


def _cli():
    parser = argparse.ArgumentParser(description='Replace one H in ligand with dummy placed for pocket fitting')
    parser.add_argument('--pdb', required=True, help='Input PDB file containing HETATM ligand and protein ATOM records')
    parser.add_argument('--out', default='ligand_with_dummy.sdf', help='Output SDF filename')
    parser.add_argument('--radius', type=float, default=18.0, help='Pocket selection radius (Å)')
    parser.add_argument('--spacing', type=float, default=1.0, help='Grid spacing (Å)')
    parser.add_argument('--vdw-cutoff', type=float, default=2.0, help='VdW cutoff to avoid clashes (Å)')
    parser.add_argument('--h-radius', type=float, default=5.0, help='Scoring radius for H placement (Å)')
    parser.add_argument('--exposed-penalty', type=float, default=1.0, help='Penalty per exposed virtual atom when scoring H')
    parser.add_argument('--h-clash-penalty', type=float, default=999999.0,
                        help='Penalty when a H is in vdW clash with protein (distance < vdw-cutoff); large value = eliminate')
    parser.add_argument('--no-form-co', action='store_true',
                        help='禁用 C-O -> C=O 键级修复（默认开启，用于恢复 PDB 丢失的键级）')
    args = parser.parse_args()
    process(pdb_file=args.pdb,
            output_sdf=args.out,
            radius=args.radius,
            spacing=args.spacing,
            vdw_cutoff=args.vdw_cutoff,
            h_score_radius=args.h_radius,
            exposed_penalty=args.exposed_penalty,
            h_clash_penalty=args.h_clash_penalty,
            form_c_o_double_bonds=not args.no_form_co)


if __name__ == '__main__':
    _cli()
