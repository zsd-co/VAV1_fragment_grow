"""Round 2 结果验收（间位生长）。

判定（不改动项目思路，仅客观核验）：
- 产物是否为 glutarimide–苯基–R 且 R 位于**间位**（meta，相对 glutarimide 连接点）：
  扫描 docked2_combined.sdf，对每个含谷氨酰亚胺+苯基的分子，找出苯环上"第二取代基 R"
  相对 glutarimide 连接点的环上距离（1=邻位/ortho，2=间位，3=对位/para）。
"""
import os
import sys
import logging

from rdkit import Chem

logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)

GLUT = Chem.MolFromSmarts("O=C1CCCC(=O)N1")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)

COMBINED = os.path.join("results", "round2", "docked2_combined.sdf")


def _ring_topo_dist(aryl_c, aryl_ring):
    """环上拓扑距离 (1 邻/2 间/3 对)，用图距离而非 3D 欧氏距离。"""
    n = len(aryl_ring)
    pos = {a: k for k, a in enumerate(aryl_ring)}
    base = pos[aryl_c]
    return {a: min(abs(pos[a] - base), n - abs(pos[a] - base)) for a in aryl_ring}


def substituent_position(mol):
    """返回苯基上第二取代基 R 相对 glutarimide 连接点的环距 (1 邻/2 间/3 对/-1 无/None)。

    仅对含 glutarimide + 单个苯基（带一个额外取代基 R）的分子有意义。
    """
    if mol is None or not mol.HasSubstructMatch(GLUT):
        return None
    # 找 glutarimide 环上连接芳环碳的 C3
    glut_set = set(mol.GetSubstructMatch(GLUT))
    ring_atom = None
    for gi in glut_set:
        a = mol.GetAtomWithIdx(gi)
        if a.GetAtomicNum() != 6 or not a.IsInRing():
            continue
        for nbr in a.GetNeighbors():
            if nbr.GetAtomicNum() == 6 and nbr.GetIsAromatic():
                ring_atom = gi
                aryl_c = nbr.GetIdx()
                break
        if ring_atom is not None:
            break
    if ring_atom is None:
        return None
    # 苯环
    ri = mol.GetRingInfo()
    aryl_ring = None
    for ring in ri.AtomRings():
        if aryl_c in ring and all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring):
            aryl_ring = list(ring)
            break
    if aryl_ring is None:
        return None
    # 第二取代基 R：苯环上除 aryl_c 外，有环外取代的碳（用环上拓扑距离判定位置）
    rp = _ring_topo_dist(aryl_c, aryl_ring)
    for i in aryl_ring:
        if i == aryl_c:
            continue
        atom = mol.GetAtomWithIdx(i)
        nring = sum(1 for n in atom.GetNeighbors() if n.GetIdx() in aryl_ring)
        if atom.GetDegree() > nring:  # 有环外取代 = R
            d = rp[i]
            if d in (1, 2, 3):
                return d
    return -1  # 无第二取代（即 glut-phenyl 本身）


def main():
    if not os.path.exists(COMBINED):
        raise SystemExit("未找到 %s（请先运行 run_round2.py）" % COMBINED)

    pos_count = {1: 0, 2: 0, 3: 0, -1: 0}
    tot = 0
    for m in Chem.SDMolSupplier(COMBINED, removeHs=False):
        if m is None:
            continue
        tot += 1
        d = substituent_position(m)
        if d is None:
            continue
        pos_count[d] = pos_count.get(d, 0) + 1

    print("===== Round 2 验收（基于 docked2_combined.sdf）=====")
    print("总分子数: %d" % tot)
    print("含谷氨酰亚胺–苯基–R 的产物 (R 相对连接点环距):")
    for k in (1, 2, 3, -1):
        label = {1: "邻位 ortho", 2: "间位 meta", 3: "对位 para", -1: "无第二取代(R=H)"}[k]
        print("  %s: %d" % (label, pos_count.get(k, 0)))
    print("\n===== 验收结论 =====")
    cand = {k: pos_count.get(k, 0) for k in (1, 2, 3)}
    dom = max(cand, key=cand.get) if max(cand.values()) > 0 else None
    names = {1: "邻位 ortho", 2: "间位 meta", 3: "对位 para"}
    if dom is None:
        print("生长方向分布见上表（无可判定产物）。")
    else:
        expect = 2  # 本次要求生长方向为间位 (meta)
        match = "与要求(间位)一致" if dom == expect else "与要求(间位)不符，需检查 growth_site"
        print("生长方向：%s 占主导 (%d 个) —— %s。" % (names[dom], cand[dom], match))


if __name__ == "__main__":
    main()
