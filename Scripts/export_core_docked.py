# -*- coding: utf-8 -*-
"""Export the docking files of the Round 2 core (Round 1 top-ranked scaffold) with 9NFR.

Outputs:
  results/round2/core_scaffold1_docked.sdf   -- core post-docking SDF (with docked coordinates + scoring properties)
  results/round2/core_scaffold1_complex.pdb  -- core + protein complex PDB (for visualizing the bound conformation)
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
    """Combine protein ATOM lines + ligand HETATM lines into a complex PDB. lig_mol carries a 3D conformation."""
    lines = []
    # protein ATOM
    with open(protein_pdb, "r") as f:
        for ln in f:
            if ln.startswith("ATOM") or ln.startswith("TER"):
                lines.append(ln.rstrip("\n"))
    # ligand HETATM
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
    # 1) core: Round 1 top-ranked scaffold (ideal representative)
    top1_smi = r2.load_round1_top1_scaffold()
    core = r2.make_ideal_template(top1_smi)
    core_in = "results/round2/_core_in.sdf"
    w = Chem.SDWriter(core_in)
    w.write(core)
    w.close()
    print("core SMILES:", Chem.MolToSmiles(Chem.RemoveHs(core)))

    # 2) bond length/angle constrained docking
    ds.run(PDB, core_in, OUT_SDF, jobs=1, extra_confs=0, extra_conf_top=0,
           seed=42, relax=True, relax_iters=200)

    # 3) read the docked core and print its scores
    docked = next(m for m in Chem.SDMolSupplier(OUT_SDF, removeHs=False) if m is not None)
    print("=== core docking scores ===")
    print("docking_score =", docked.GetProp("docking_score"))
    for k in ["n_clash", "n_contact", "n_hbond", "n_anchor", "n_pistack", "relax_strain"]:
        if docked.HasProp(k):
            print("  %-12s = %s" % (k, docked.GetProp(k)))

    # 4) add hydrogens and write the complex PDB
    lig_h = Chem.AddHs(docked, addCoords=True)
    write_complex_pdb(PDB, lig_h, OUT_PDB)

    os.remove(core_in)
    print("\noutput files:")
    print("  ", OUT_SDF)
    print("  ", OUT_PDB)


if __name__ == "__main__":
    main()
