# -*- coding: utf-8 -*-
"""导出 round2-FC 榜首分子（docking_score 最低）与 9NFR 的复合物 PDB。

输出：
  results/round2/round2_FC_top1_docked.sdf    —— 榜首对接构象（含打分属性）
  results/round2/round2_FC_top1_complex.pdb   —— 榜首配体 + 蛋白复合物 PDB（可视化）
"""
import os
import sys

from rdkit import Chem

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)

SDF_IN = "results/round2/docked2_Enamine_Fragment_Collection_259380cmpds_20230413.sdf"
PDB = "protein/9nfr.pdb"
OUT_SDF = "results/round2/round2_FC_top1_docked.sdf"
OUT_PDB = "results/round2/round2_FC_top1_complex.pdb"


def write_complex_pdb(protein_pdb, lig_mol, out_pdb, lig_resname="LIG", lig_chain="B", lig_resnum=503):
    """蛋白 ATOM + 保留 ZN 离子 + 配体 HETATM(含 H) 合成复合物 PDB。"""
    lines = []
    with open(protein_pdb, "r") as f:
        for ln in f:
            s = ln.rstrip("\n")
            if s.startswith("ATOM") or s.startswith("TER"):
                lines.append(s)
            elif s.startswith("HETATM") and " ZN " in s:
                # 保留 CRBN 锌指结构锌离子
                lines.append(s)
    conf = lig_mol.GetConformer()
    serial = 9001
    for a in lig_mol.GetAtoms():
        p = conf.GetAtomPosition(a.GetIdx())
        el = a.GetSymbol()
        name = "%s%d" % (el, serial - 9000)
        line = ("HETATM%5d %-4s %-3s %s%4d    %8.3f%8.3f%8.3f  1.00  0.00          %-2s"
                % (serial, name, lig_resname, lig_chain, lig_resnum, p.x, p.y, p.z, el))
        lines.append(line)
        serial += 1
    lines.append("END")
    with open(out_pdb, "w") as f:
        f.write("\n".join(lines) + "\n")


def main():
    supp = Chem.SDMolSupplier(SDF_IN, removeHs=False)
    best = None
    for m in supp:
        if m is None:
            continue
        s = float(m.GetProp("docking_score"))
        if best is None or s < best[1]:
            best = (m, s)
    m, s = best
    print("榜首 docking_score =", s)
    print("SMILES =", Chem.MolToSmiles(Chem.RemoveHs(m)))

    # 单独导出榜首 SDF
    w = Chem.SDWriter(OUT_SDF)
    w.write(m)
    w.close()

    # 加氢 + 写复合物 PDB
    lig_h = Chem.AddHs(m, addCoords=True)
    print("配体原子数(含H) =", lig_h.GetNumAtoms())
    write_complex_pdb(PDB, lig_h, OUT_PDB)

    print("输出文件：")
    print("  ", OUT_SDF)
    print("  ", OUT_PDB)


if __name__ == "__main__":
    main()
