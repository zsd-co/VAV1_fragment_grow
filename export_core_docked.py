# -*- coding: utf-8 -*-
"""导出 Round 2 母核（Round 1 排名第一骨架）与 9NFR 的对接文件。

输出：
  results/round2/core_scaffold1_docked.sdf   —— 母核对接后 SDF（含对接后坐标 + 打分属性）
  results/round2/core_scaffold1_complex.pdb  —— 母核 + 蛋白复合物 PDB（可视化结合构象）
"""
import os
import sys

import numpy as np
from rdkit import Chem

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "Scripts"))
os.chdir(ROOT)

import dock_score as ds
import run_round2 as r2

PDB = "protein/9nfr.pdb"
OUT_SDF = "results/round2/core_scaffold1_docked.sdf"
OUT_PDB = "results/round2/core_scaffold1_complex.pdb"


def write_complex_pdb(protein_pdb, lig_mol, out_pdb):
    """蛋白 ATOM 行 + 配体 HETATM 行 合成复合物 PDB。lig_mol 含 3D 构象。"""
    lines = []
    # 蛋白 ATOM
    with open(protein_pdb, "r") as f:
        for ln in f:
            if ln.startswith("ATOM") or ln.startswith("TER"):
                lines.append(ln.rstrip("\n"))
    # 配体 HETATM
    conf = lig_mol.GetConformer()
    serial = 1
    for a in lig_mol.GetAtoms():
        p = conf.GetAtomPosition(a.GetIdx())
        el = a.GetSymbol()
        name = "%s%d" % (el, serial)
        line = ("HETATM%5d %-4s LIG A   1    %8.3f%8.3f%8.3f  1.00  0.00          %-2s"
                % (serial, name, p.x, p.y, p.z, el))
        lines.append(line)
        serial += 1
    lines.append("END")
    with open(out_pdb, "w") as f:
        f.write("\n".join(lines) + "\n")


def main():
    # 1) 母核：Round 1 排名第一骨架（理想代表）
    top1_smi = r2.load_round1_top1_scaffold()
    core = r2.make_ideal_template(top1_smi)
    core_in = "results/round2/_core_in.sdf"
    w = Chem.SDWriter(core_in)
    w.write(core)
    w.close()
    print("母核 SMILES:", Chem.MolToSmiles(Chem.RemoveHs(core)))

    # 2) 键长键角约束对接
    ds.run(PDB, core_in, OUT_SDF, jobs=1, extra_confs=0, extra_conf_top=0,
           seed=42, relax=True, relax_iters=200)

    # 3) 读对接后母核，打印打分
    docked = next(m for m in Chem.SDMolSupplier(OUT_SDF, removeHs=False) if m is not None)
    print("=== 母核对接打分 ===")
    print("docking_score =", docked.GetProp("docking_score"))
    for k in ["n_clash", "n_contact", "n_hbond", "n_anchor", "n_pistack", "relax_strain"]:
        if docked.HasProp(k):
            print("  %-12s = %s" % (k, docked.GetProp(k)))

    # 4) 加氢，写复合物 PDB
    lig_h = Chem.AddHs(docked, addCoords=True)
    write_complex_pdb(PDB, lig_h, OUT_PDB)

    os.remove(core_in)
    print("\n输出文件：")
    print("  ", OUT_SDF)
    print("  ", OUT_PDB)


if __name__ == "__main__":
    main()
