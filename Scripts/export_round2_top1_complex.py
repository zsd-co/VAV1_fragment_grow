# -*- coding: utf-8 -*-
"""Export the complex PDB of the top-ranked round2-FC molecule (lowest docking_score) with 9NFR.

Outputs:
  results/round2/round2_FC_top1_docked.sdf    -- top-ranked docked conformation (with scoring properties)
  results/round2/round2_FC_top1_complex.pdb   -- top-ranked ligand + protein complex PDB (for visualization)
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
    """Combine protein ATOM + retained ZN ion + ligand HETATM (with H) into a complex PDB."""
    lines = []
    with open(protein_pdb, "r") as f:
        for ln in f:
            s = ln.rstrip("\n")
            if s.startswith("ATOM") or s.startswith("TER"):
                lines.append(s)
            elif s.startswith("HETATM") and " ZN " in s:
                # retain the zinc ion of the CRBN zinc-finger structure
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
    print("top-ranked docking_score =", s)
    print("SMILES =", Chem.MolToSmiles(Chem.RemoveHs(m)))

    # export the top-ranked SDF separately
    w = Chem.SDWriter(OUT_SDF)
    w.write(m)
    w.close()

    # add hydrogens + write the complex PDB
    lig_h = Chem.AddHs(m, addCoords=True)
    print("ligand atom count (with H) =", lig_h.GetNumAtoms())
    write_complex_pdb(PDB, lig_h, OUT_PDB)

    print("output files:")
    print("  ", OUT_SDF)
    print("  ", OUT_PDB)


if __name__ == "__main__":
    main()
