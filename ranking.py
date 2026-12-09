# -*- coding: utf-8 -*-
"""Round 1 / Round 2 共用的相似性预过滤 + 0.7/0.3 综合评分模块。

统一口径（与论文/用户规格一致）：

1) 相似性预过滤（对接前，模板 = lig/active.sdf）：
   对每个库的连接产物，用 Morgan(radius=2, fpSize=2048) 指纹，取与 active.sdf
   中多个活性分子的【平均 Tanimoto 相似度】，按相似度降序取前 top_n（默认 3000）
   个分子进入对接（每库单独排名）。相似度与对接打分相互独立。

2) 综合评分（对接后）：
   每库内部，把相似度与对接分各自做 min-max 归一化到 [0,1]（越高越好），
   再按权重加权：
       composite = w_sim * sim_norm + w_dock * dock_norm
   默认 w_sim=0.7、w_dock=0.3。
   - sim_norm：相似度越高越好，直接 min-max。
   - dock_norm：对接分越低（越负）越好，故先取负号再归一化，使越负 -> norm 越高。
   原始 docking_score 与 mean_sim_active 均保留在分子属性中，不做覆盖。
"""

import os
import sys
import heapq
import logging

from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

logger = logging.getLogger(__name__)

GLUT = Chem.MolFromSmarts("O=C1CCCC(=O)N1")


def _fused_ring_systems(mol):
    """把分子所有环按共享原子合并成环系，返回原子索引 set 的列表。"""
    ri = mol.GetRingInfo()
    rings = [set(r) for r in ri.AtomRings()]
    systems = []
    for r in rings:
        merged = False
        for s in systems:
            if r & s:
                s |= r
                merged = True
                break
        if not merged:
            systems.append(set(r))
    return systems


def extract_template_scaffolds(active_sdf):
    """从 active.sdf 提取「差异母核」SMARTS（排除谷氨酰亚胺直接相连的核心苯基）。

    对每个模板分子：识别所有环系，剔除 (a) 谷氨酰亚胺药效团环、(b) 药效团环上
    碳原子直接相连的芳香环（即核心苯基，round2 产物全体共有）；其余**芳香环系**
    即模板的「差异母核」，转成 SMARTS 返回（去重）。

    目的：round2 相似性计算/排序时剔除这些母核，从而找到与模板整体相似、
    但母核不同的差异化分子。返回 (smarts_list, desc_list)。
    """
    smarts = []
    descs = []
    for m in Chem.SDMolSupplier(active_sdf, removeHs=False):
        if m is None:
            continue
        glut_match = m.GetSubstructMatch(GLUT)
        glut_set = set(glut_match) if glut_match else set()
        # 药效团环上碳原子直接连的芳香原子 → 核心苯基
        core_atoms = set()
        for gi in glut_set:
            a = m.GetAtomWithIdx(gi)
            if a.GetAtomicNum() != 6 or not a.IsInRing():
                continue
            for n in a.GetNeighbors():
                if n.GetIdx() not in glut_set and n.GetIsAromatic():
                    core_atoms.add(n.GetIdx())
        systems = _fused_ring_systems(m)
        for s in systems:
            # 跳过谷氨酰亚胺环与核心苯基
            if s & glut_set or s & core_atoms:
                continue
            if not all(m.GetAtomWithIdx(x).GetIsAromatic() for x in s):
                continue
            # 跳过纯碳芳香环（如联苯的第二个苯环）：纯碳苯环与核心苯基同为
            # 苯环 SMARTS，加入排除会误伤所有 glut-aryl 产物；差异母核应聚焦
            # 含杂原子的特征环系（吲哚/吡啶/吡唑等）。
            if all(m.GetAtomWithIdx(x).GetAtomicNum() == 6 for x in s):
                continue
            atoms = sorted(s)
            sma = Chem.MolFragmentToSmarts(m, atomsToUse=atoms, isomericSmarts=False)
            if sma and sma not in smarts:
                smarts.append(sma)
                descs.append(Chem.MolFragmentToSmiles(m, atomsToUse=atoms))
    return smarts, descs


def matches_any_scaffold(mol, scaffold_smarts):
    """判断分子是否含任一差异母核（SMARTS 匹配）。"""
    if not scaffold_smarts:
        return False
    for s in scaffold_smarts:
        q = Chem.MolFromSmarts(s)
        if q is not None and mol.HasSubstructMatch(q):
            return True
    return False


def murcko_scaffold_key(mol):
    """提取去手性的 Murcko 骨架 SMILES（对映异构体归并为同一母核，不展示手性）。"""
    scaf = MurckoScaffold.GetScaffoldForMol(Chem.RemoveHs(mol))
    Chem.RemoveStereochemistry(scaf)
    return Chem.MolToSmiles(scaf, isomericSmiles=False)


_MARKER_ID_CACHE = {}


def reset_marker_cache():
    """清空环系统 marker -> id 缓存（每次新的聚类运行前调用，保证跨分子 id 一致）。"""
    _MARKER_ID_CACHE.clear()


def _marker_id(marker):
    """为 marker 字符串分配全局稳定的整数 id（同一进程内跨分子一致）。"""
    if marker not in _MARKER_ID_CACHE:
        _MARKER_ID_CACHE[marker] = len(_MARKER_ID_CACHE) + 1
    return _MARKER_ID_CACHE[marker]


def _ring_system_reduced_key(mol):
    """把（去手性 Murcko）骨架折叠成「连接位点无关」的环系统图，返回 canonical SMILES。

    每个环系统（共享原子的环合并，含稠合/螺环）折叠为一个带同位素标记的节点，
    marker 编码环系统的大小/芳香性/元素组成；非环 linker 原子保留为普通原子节点。
    环系统间 / 环系统-linker 间连接保留，但环内连接位点（邻/间/对位）信息被抹掉。
    isotope 用全局累积 id（见 _marker_id），保证相同 marker 跨分子得到相同编号，
    从而不同环系统即使拓扑相同也能被区分。
    """
    ri = mol.GetRingInfo()
    rings = ri.AtomRings()
    n = mol.GetNumAtoms()

    parent = list(range(n))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra
    for ring in rings:
        r0 = ring[0]
        for a in ring[1:]:
            union(r0, a)

    from collections import defaultdict
    sys_atoms = defaultdict(set)
    for atom in mol.GetAtoms():
        if atom.IsInRing():
            sys_atoms[find(atom.GetIdx())].add(atom.GetIdx())

    node_markers = {}
    for root, atoms in sys_atoms.items():
        sys_rings = [r for r in rings if find(r[0]) == root]
        descs = []
        for r in sys_rings:
            aro = all(mol.GetAtomWithIdx(a).GetIsAromatic() for a in r)
            descs.append("%d%s" % (len(r), "a" if aro else "n"))
        elements = "".join(sorted(mol.GetAtomWithIdx(a).GetSymbol() for a in atoms))
        node_markers[("ring", root)] = "R{%s}{%s}" % (",".join(sorted(descs)), elements)
    for atom in mol.GetAtoms():
        if not atom.IsInRing():
            node_markers[("atom", atom.GetIdx())] = "A{%s}" % atom.GetSymbol()

    mid = {m: _marker_id(m) for m in set(node_markers.values())}

    rw = Chem.RWMol()
    node_idx = {}
    for key, marker in node_markers.items():
        atm = Chem.Atom(6)
        atm.SetIsotope(mid[marker])
        node_idx[key] = rw.AddAtom(atm)

    def node_of(ai):
        if mol.GetAtomWithIdx(ai).IsInRing():
            return ("ring", find(ai))
        return ("atom", ai)

    edges = set()
    for bond in mol.GetBonds():
        if bond.IsInRing():
            continue
        na, nb = node_of(bond.GetBeginAtomIdx()), node_of(bond.GetEndAtomIdx())
        if na != nb:
            edges.add(tuple(sorted((na, nb))))
    for na, nb in edges:
        rw.AddBond(node_idx[na], node_idx[nb], Chem.BondType.SINGLE)

    return Chem.MolToSmiles(rw.GetMol())


def ring_system_scaffold_key(mol):
    """提取「连接位点无关」的骨架 key（去手性 Murcko + 环系统折叠）。

    与 murcko_scaffold_key 的区别：环系统被折叠为抽象节点，环与环之间只保留
    「是否相连」，抹掉邻/间/对位等连接位点信息——片段相同、仅连接位点不同的
    结构归为同一骨架。杂原子/芳香性差异仍保留（苯 vs 吡啶 vs 咪唑等可区分）。
    """
    scaf = MurckoScaffold.GetScaffoldForMol(Chem.RemoveHs(mol))
    Chem.RemoveStereochemistry(scaf)
    return _ring_system_reduced_key(scaf)


def load_active_fps(active_sdf, fpgen=None):
    """读取 active.sdf 的活性分子指纹。返回 (fpgen, [fingerprints], [smiles])。"""
    if fpgen is None:
        fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    sup = Chem.SDMolSupplier(active_sdf, removeHs=False)
    fps, smis = [], []
    for m in sup:
        if m is None:
            continue
        smis.append(Chem.MolToSmiles(m))
        fps.append(fpgen.GetFingerprint(m))
    return fpgen, fps, smis


def mean_sim_to_active(mol, fpgen, active_fps):
    """分子与 active.sdf 多个活性分子的平均 Tanimoto 相似度。"""
    if not active_fps:
        return 0.0
    q = fpgen.GetFingerprint(mol)
    sims = DataStructs.BulkTanimotoSimilarity(q, active_fps)
    return float(sum(sims) / len(sims))


def filter_by_similarity(connected_sdf, out_sdf, top_n, fpgen, active_fps,
                         exclude_scaffolds=None):
    """对接前：按与 active 的最大相似度取前 top_n 个产物（最小堆保留 sim 最大者）。

    用最小堆存 (sim, idx, m, sim)，堆顶恒为「当前 top_n 里 sim 最小」者；
    新分子 sim 更大时替换堆顶，最终保留 sim 最大的 top_n 个。
    若提供 exclude_scaffolds（SMARTS 列表），先剔除含任一差异母核的分子。
    返回保留分子数。每个分子写入 mean_sim_active 属性（供后续综合评分复用）。
    """
    heap = []
    sup = Chem.SDMolSupplier(connected_sdf, removeHs=False)
    n_excluded = 0
    for idx, m in enumerate(sup):
        if m is None:
            continue
        if exclude_scaffolds and matches_any_scaffold(m, exclude_scaffolds):
            n_excluded += 1
            continue
        sim = mean_sim_to_active(m, fpgen, active_fps)
        if len(heap) < top_n:
            heapq.heappush(heap, (sim, idx, m, sim))
        elif sim > heap[0][0]:
            heapq.heapreplace(heap, (sim, idx, m, sim))
    w = Chem.SDWriter(out_sdf)
    kept = 0
    # 按 sim 降序写出
    for _, _, m, sim in sorted(heap, key=lambda x: -x[0]):
        m.SetProp("mean_sim_active", "%.6f" % sim)
        w.write(m)
        kept += 1
    w.close()
    if exclude_scaffolds:
        logger.info("相似性预过滤：剔除含模板母核分子 %d 个", n_excluded)
    return kept


def _minmax(vals, higher_better=True):
    """min-max 归一化到 [0,1]。higher_better=True 表示数值越大越好（越大->1）。"""
    if not vals:
        return [0.0] * len(vals)
    lo, hi = min(vals), max(vals)
    if hi - lo < 1e-9:
        return [0.5] * len(vals)
    if higher_better:
        return [(v - lo) / (hi - lo) for v in vals]
    return [(hi - v) / (hi - lo) for v in vals]


def composite_rank(docked_sdf, fpgen, active_fps, w_sim=0.5, w_dock=0.5,
                   require_aryl=False, aryl_patt=None, exclude_scaffolds=None):
    """对单个库的 docked.sdf 做综合评分，返回按 composite 降序的分子列表。

    每库内部：sim 与 dock 各自 min-max 归一化后加权：
        composite = w_sim * sim_norm + w_dock * dock_norm
    docking_score（越低越好）取负号归一化，使越负 -> norm 越高。
    若提供 exclude_scaffolds（SMARTS 列表），剔除含任一差异母核的分子。

    保留属性：
      mean_sim_active  —— 与 active 的平均相似度（若已有则复用，否则重算）
      docking_score    —— 原始对接分（不覆盖）
      composite_score  —— 综合分（0~1，越高越好）
    返回 [(mol, sim, dock, composite), ...] 按 composite 降序。
    """
    if aryl_patt is None:
        aryl_patt = Chem.MolFromSmarts("c1ccccc1")

    mols = []
    sup = Chem.SDMolSupplier(docked_sdf, removeHs=False)
    for m in sup:
        if m is None or not m.HasProp("docking_score"):
            continue
        try:
            dock = float(m.GetProp("docking_score"))
        except ValueError:
            continue
        if require_aryl and not m.HasSubstructMatch(aryl_patt):
            continue
        if exclude_scaffolds and matches_any_scaffold(m, exclude_scaffolds):
            continue
        if m.HasProp("mean_sim_active"):
            try:
                sim = float(m.GetProp("mean_sim_active"))
            except ValueError:
                sim = mean_sim_to_active(m, fpgen, active_fps)
        else:
            sim = mean_sim_to_active(m, fpgen, active_fps)
        mols.append((m, sim, dock))

    if not mols:
        return []

    sims = [s for _, s, _ in mols]
    docks = [d for _, _, d in mols]
    sim_norm = _minmax(sims, higher_better=True)
    dock_norm = _minmax(docks, higher_better=False)  # 越低越好 -> 归一化后越高越好

    out = []
    for (m, sim, dock), sn, dn in zip(mols, sim_norm, dock_norm):
        comp = w_sim * sn + w_dock * dn
        m.SetProp("mean_sim_active", "%.6f" % sim)
        m.SetProp("composite_score", "%.6f" % comp)
        out.append((m, sim, dock, comp))

    out.sort(key=lambda x: -x[3])
    return out


def weighted_scaffold_rank(mols, fpgen=None, active_fps=None,
                           min_count=10, count_denom=400.0, count_cap=0.5,
                           w_dock=2.0, w_sim=0.5, negative_only=True):
    """对所有（负分）分子做去手性 Murcko 聚类，按加权总分排名骨架。

    总分 = count分 + w_dock * 全集归一化(平均对接分) + w_sim * 平均相似度(实际值)
      - count分 = min(count / count_denom, count_cap)
      - count >= min_count 才参与排名（count < min_count 的骨架剔除）
      - 对接分归一化基于「所有参与聚类的骨架」（含将被剔除的 count<min_count 骨架）
      - 相似度不归一化，直接用实际 mean_sim（0~1 Tanimoto），缺失时用 Morgan 重算
      - 骨架 = 去手性 Murcko（按连接位点区分，间/邻/对位视为不同骨架）

    参数：
      mols            —— 分子对象列表（需含 docking_score 属性）
      fpgen/active_fps —— 相似度重算用（分子缺 mean_sim_active 属性时）
      negative_only    —— 仅保留 docking_score < 0 的分子（默认 True）

    返回 [(smi, st), ...] 按总分降序；st 含 count/mean_dock/best_dock/mean_sim/
    dock_norm/count_score/total 字段。
    """
    entries = []
    for m in mols:
        if m is None or not m.HasProp("docking_score"):
            continue
        try:
            dock = float(m.GetProp("docking_score"))
        except ValueError:
            continue
        if negative_only and dock >= 0:
            continue
        if m.HasProp("mean_sim_active"):
            try:
                sim = float(m.GetProp("mean_sim_active"))
            except ValueError:
                sim = mean_sim_to_active(m, fpgen, active_fps)
        else:
            sim = mean_sim_to_active(m, fpgen, active_fps)
        entries.append((m, dock, sim))

    if not entries:
        return []

    # 去手性 Murcko 聚类（按连接位点区分）
    cnt = {}
    for m, dock, sim in entries:
        smi = murcko_scaffold_key(m)
        st = cnt.setdefault(smi, {"count": 0, "docks": [], "sims": []})
        st["count"] += 1
        st["docks"].append(dock)
        st["sims"].append(sim)
    for smi, st in cnt.items():
        st["mean_dock"] = sum(st["docks"]) / len(st["docks"])
        st["best_dock"] = min(st["docks"])
        st["mean_sim"] = sum(st["sims"]) / len(st["sims"])

    # 对接分归一化基于所有参与聚类的骨架（含将被剔除的 count<min_count 骨架）
    all_items = list(cnt.items())
    all_mean_docks = [st["mean_dock"] for _, st in all_items]
    dock_norm_all = _minmax(all_mean_docks, higher_better=False)  # 越负越好 -> 归一化越高
    for (smi, st), dn in zip(all_items, dock_norm_all):
        st["dock_norm"] = dn

    # count分 + 总分
    for smi, st in all_items:
        st["count_score"] = min(st["count"] / count_denom, count_cap)
        st["total"] = st["count_score"] + w_dock * st["dock_norm"] + w_sim * st["mean_sim"]

    ranked = [(smi, st) for smi, st in all_items if st["count"] >= min_count]
    ranked.sort(key=lambda kv: (-kv[1]["total"], -kv[1]["count"]))
    return ranked
