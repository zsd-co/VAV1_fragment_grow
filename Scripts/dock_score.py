"""Pocket-constrained docking & scoring for fragment-grown VAV1 molecular glue degraders.

Approach (aligned with the Docking step in the paper's pipeline, as a reproducible in-repo implementation):

1. Receptor & reference ligand: parse protein heavy atoms and the ligand
   (glutarimide) bound conformation from the co-crystal PDB (e.g. the 9NFR
   VAV1-CRBN ternary complex); repair PDB-missing bond orders (C-O -> C=O, aromatization).
2. Pocket-constrained placement: match the glutarimide pharmacophore for each
   candidate (SMARTS: O=C1CCCC(=O)N1) and least-squares align its glutarimide
   atoms onto the reference ligand's (enumerating all symmetric matches, covering
   both substituent orientations), giving an in-pocket pose -- the "glutarimide anchor + grow into pocket" physical constraint.
3. Multi-conformer sampling: coarse-screen all molecules with stored conformers;
   for the top-N best, generate extra ETKDG conformers and score each (approx. side-chain torsion sampling).
4. Empirical scoring function (more negative is better):
      score = Sum W_clash(d)*clash  heavy-atom close contacts (dmin < 2.7 A), weighted by distance tier:
                                     dmin < 1.0 A weight 5.0 / 1.0-2.0 A weight 2.5 / 2.0-2.7 A weight 0.5
            + Sum vdw_i            Lennard-Jones-type potential per ligand heavy atom:
                                    (3.8/dmin)^12 - 2*(3.8/dmin)^6 (dmin is the atom's
                                    nearest distance to pocket protein heavy atoms, 0 if dmin > 8 A)
                                    -- distinguishes "buried pocket" vs "shallow contact", unsaturated
            - 1.2*hbond          ligand/protein N,O hydrogen bonds within 2.5-3.5 A (saturated 2 per atom)
            - 1.0*anchor         glutarimide carbonyl O within 3.3 A of a protein N donor
                                   (mimicking the imide anchoring hydrogen bond at the CRBN site)
            + 0.3*exposed        penalty for solvent-exposed heavy atoms with dmin > 6.5 A
   This score is a lightweight empirical function benchmarked against docking scores
   (most hits < 0) for scaffold enrichment ranking; a reserved --backend vina interface can swap in AutoDock Vina.
5. Output: write back SDF and CSV carrying the docking_score property for scaffold.py
   to fill in docking_score_mean, closing the "growth -> docking -> scaffold enrichment" data loop.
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

# Scoring parameters (see point 4 of the module docstring; vdw uses a nearest-neighbor LJ potential, unsaturated)
# Clash is weighted by the nearest protein-atom distance dmin into tiers: the closer, the heavier the penalty
CLASH_CUTOFF = 2.7           # clash cutoff (A): dmin < 2.7 counts as a clash
CLASH_TIER_SEVERE = 1.0      # severe clash threshold (A): dmin < 1.0
CLASH_TIER_MODERATE = 2.0    # moderate clash threshold (A): 1.0 <= dmin < 2.0
W_CLASH_SEVERE = 5.0         # severe clash weight (dmin < 1.0 A)
W_CLASH_MODERATE = 2.5       # moderate clash weight (1.0 <= dmin < 2.0 A)
W_CLASH_MILD = 0.5           # mild clash weight (2.0 <= dmin < 2.7 A)
RMIN_VDW = 3.8          # LJ potential equilibrium distance (A), roughly the C-C vdW radius sum
VDW_CUTOFF = 8.0        # LJ potential cutoff distance (A)
W_HBOND = 1.2
HBOND_RANGE = (2.5, 3.5)
HBOND_SATURATION = 2
W_ANCHOR = 1.0
ANCHOR_CUTOFF = 3.3
W_EXPOSED = 0.1
EXPOSED_CUTOFF = 6.5
# pi-pi stacking term: stacking between ligand aromatic rings and the aromatic side-chain rings of protein aromatic residues (PHE/TYR/TRP/HIS)
W_PISTACK = 1.0            # reward per pi-pi stacking contact (more negative is better; weight already increased)
PISTACK_RANGE = (3.4, 5.5)  # ring-centroid distance window (A), covering face-to-face (~3.5) and edge-to-face (~5)
# cation-pi interaction: electrostatic-pi interaction between ligand aromatic rings and protein cationic groups (arginine guanidinium / lysine ammonium)
W_CATION_PI = 1.0           # reward per cation-pi contact (more negative is better; emphasis: arginine vs aromatic ring)
CATION_PI_RANGE = (3.0, 5.5)  # distance window (A) from cationic N atom to aromatic-ring centroid

# Rotatable-bond dihedral grid scan (eliminates false clashes caused by unrotated bonds).
# Root cause: ETKDG random sampling + MMFF local relax only slides to the nearest local minimum, never crossing dihedral energy barriers
# to systematically rotate biaryl bonds / flexible chains, so many molecules start oriented into the protein (false clash) and never rotate away.
BIARYL_STEPS = 24         # dihedral grid steps for single bonds linking two aromatic rings (biaryl) (360/24 = 15 deg)
ALIPHATIC_STEPS = 12      # dihedral grid steps for aliphatic-chain rotatable bonds (360/12 = 30 deg)
MAX_TORSION_COMBOS = 600  # upper limit for full-combination scan; above it, scan each bond independently (avoid combinatorial explosion)
TORSION_RELAX_TOP = 24    # top-K conformers from the first rigid coarse pass of the grid scan; only these get relax fine scoring

_G = {}


# ---------------------------------------------------------------- receptor / reference ligand

# PDB atom names of the aromatic side-chain rings of aromatic residues (used for pi-pi stacking centroid identification)
_ARO_RESIDUE_RING_ATOMS = {
    "PHE": ("CG", "CD1", "CD2", "CE1", "CE2", "CZ"),
    "TYR": ("CG", "CD1", "CD2", "CE1", "CE2", "CZ"),
    "TRP": ("CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2"),
    "HIS": ("CG", "ND1", "CD2", "CE1", "NE2"),
}

# PDB atom names of cationic residue side chains (used to identify cationic N atoms for cation-pi interactions)
_CATIONIC_RESIDUE_ATOMS = {
    "ARG": ("CZ", "NE", "NH1", "NH2"),  # arginine guanidinium (main source of cation-pi)
    "LYS": ("NZ",),                       # lysine ammonium
}


def extract_protein_aromatic_centers(protein_lines, center, pocket_radius=15.0):
    """Extract centroid coordinates of the aromatic side-chain rings of aromatic residues (PHE/TYR/TRP/HIS) within the pocket.

    Group ring atoms by (chain, resSeq) and take the coordinate mean as the ring centroid; keep only rings whose centroid falls in the pocket
    (within pocket_radius of the ligand center). Returns an (N,3) numpy array.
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
        if len(pts) < 4:  # too few ring atoms, skip incomplete side chains
            continue
        c = np.mean(np.array(pts, dtype=float), axis=0)
        if np.linalg.norm(c - center) < pocket_radius:
            centers.append(c)
    if centers:
        return np.array(centers, dtype=float)
    return np.zeros((0, 3), dtype=float)


def extract_protein_cationic_centers(protein_lines, center, pocket_radius=15.0):
    """Extract cationic N atom coordinates of the cationic residues in the pocket (arginine Arg guanidinium, lysine Lys ammonium).

    Cation sources for cation-pi interactions: Arg CZ/NE/NH1/NH2 (guanidinium), Lys NZ (ammonium).
    Returns an (N,3) numpy array (cationic N atom coordinates).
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
    """Parse the PDB: return (pocket protein heavy-atom coordinates, elements, reference ligand mol, ligand matched-atom coordinates,
    pocket aromatic-ring centroids)."""
    ligand_lines, protein_lines = parse_pdb_ligand(pdb_file)
    ligand_lines = filter_out_metals_and_waters(ligand_lines)
    protein_lines = filter_out_metals_and_waters(protein_lines)

    ligand_mol = build_reference_ligand(ligand_lines)
    lig_conf = ligand_mol.GetConformer()
    center = np.mean(np.array(conf_xyz(lig_conf, ligand_mol)), axis=0)

    prot_xyz = get_coords_from_atom_lines(protein_lines)
    if prot_xyz.size == 0:
        raise RuntimeError('no protein ATOM coordinates parsed from PDB')
    # keep only protein heavy atoms within pocket_radius of the ligand center (localized scoring, significant speedup)
    dists = np.linalg.norm(prot_xyz - center, axis=1)
    keep = dists < pocket_radius

    # element column (PDB 77-78); when missing, rough-guess from the first letter of the atom name
    elements = []
    for line in protein_lines:
        el = line[76:78].strip().upper()
        if not el:
            name = line[12:16].strip()
            el = ''.join(c for c in name[:2] if c.isalpha())[:1].upper()
        elements.append(el if el else 'C')
    elements = [e for e, k in zip(elements, keep) if k]
    pocket_xyz = prot_xyz[keep]
    # keep only heavy atoms
    heavy = [i for i, e in enumerate(elements) if e != 'H']
    pocket_xyz = pocket_xyz[heavy]
    pocket_els = [elements[i] for i in heavy]

    patt = Chem.MolFromSmarts(GLUTARIMIDE_SMARTS)
    ref_match = ligand_mol.GetSubstructMatch(patt)
    if not ref_match:
        raise RuntimeError('no glutarimide pharmacophore matched in the reference ligand')
    ref_match_xyz = np.array(conf_xyz(lig_conf, ligand_mol))[list(ref_match)]

    # aromatic side-chain ring centroids in the pocket (for pi-pi stacking)
    aro_centers = extract_protein_aromatic_centers(protein_lines, center, pocket_radius=pocket_radius)
    logger.info('in-pocket aromatic-ring centroids: %d (PHE/TYR/TRP/HIS side chains)', len(aro_centers))

    # cationic N atoms of cationic residues in the pocket (for cation-pi, emphasis on arginine guanidinium)
    cationic_centers = extract_protein_cationic_centers(protein_lines, center, pocket_radius=pocket_radius)
    logger.info('in-pocket cations (Arg/Lys cationic N): %d', len(cationic_centers))

    return pocket_xyz, pocket_els, ligand_mol, ref_match, ref_match_xyz, aro_centers, cationic_centers


def build_reference_ligand(ligand_lines):
    """PDB ligand -> RDKit mol (with bond-order repair and hydrogen-addition fallback, same rules as dummy_H_protein)."""
    pdb_str = ''.join(ligand_lines)
    mol = rdmolfiles.MolFromPDBBlock(pdb_str, sanitize=True, removeHs=False)
    if mol is None:
        raise RuntimeError('failed to parse PDB ligand')
    if not any(a.GetAtomicNum() == 1 for a in mol.GetAtoms()):
        logger.info('reference ligand has no explicit hydrogens; adding via AddHs(addCoords=True)')
        mol = Chem.AddHs(mol, addCoords=True)
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
    if len(frags) > 1:
        mol = max(frags, key=lambda m: m.GetNumHeavyAtoms())
        logger.info('reference ligand has multiple fragments; keeping the largest: %s', Chem.MolToSmiles(Chem.RemoveHs(mol))[:60])
    mol = try_form_c_o_double_bonds(mol, enabled=True)
    return mol


def conf_xyz(conf, mol):
    """conformer -> list of [x, y, z] (all atoms, including H)."""
    return [list(conf.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())]


# ---------------------------------------------------------------- scoring

def _relax_fixed_anchor(mol, moved_xyz, anchor_idxs, max_iters=150):
    """Fix the glutarimide fragment as a rigid core and constrained-optimize the remaining fragments' positions (satisfying bond length/angle constraints).

    Merely rigidly rotating/translating the molecule after alignment and anchoring the glutarimide is not enough: the remaining fragments (especially flexible linkers)
    may end up in conformations with unreasonable bond lengths/angles or clashing with the pocket. This function fixes the glutarimide matched atoms and
    minimizes the remaining atoms with MMFF (falling back to UFF when parameters are missing), letting fragments displace spatially to fit the pocket while satisfying bond length/angle constraints. Clashes are captured by score_pose's clash penalty.

    Args:
      mol         original molecule (atom/bond info)
      moved_xyz   aligned all-atom coordinates (N,3)
      anchor_idxs fixed atom indices (glutarimide matched atoms)
      max_iters   maximum optimization iterations
    Returns:
      (relaxed_xyz(N_heavy,3), strain_energy); (None, None) on failure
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
    """Score a pose already placed in the pocket (more negative is better). H atoms are ignored when lig_xyz includes them.

    lig_aro_centers: ligand aromatic-ring centroids (M,3); if provided, compute pi-pi stacking against protein aromatic-ring centroids.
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

    # nearest-neighbor LJ-type vdW potential: distinguishes buried vs surface, naturally saturated at -1/atom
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

    # pi-pi stacking: ligand aromatic-ring centroid vs protein aromatic-ring centroid, counted once when the distance falls in the window
    pistack = 0
    pock_aro = _G.get('pocket_aro_centers')
    if lig_aro_centers is not None and len(lig_aro_centers) and pock_aro is not None and len(pock_aro):
        dd = np.linalg.norm(lig_aro_centers[:, None, :] - pock_aro[None, :, :], axis=2)
        pistack = int(((dd >= PISTACK_RANGE[0]) & (dd <= PISTACK_RANGE[1])).sum())

    # cation-pi: ligand aromatic-ring centroid vs protein cationic N atom (Arg/Lys), counted once when the distance falls in the window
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
    """Extract centroid coordinates of all aromatic rings in the ligand (following the given all-atom coordinates xyz). Returns (M,3)."""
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
    """Enumerate glutarimide symmetric matches, align to the reference ligand, then score.

    Pipeline:
      1) Rigid alignment: least-squares align the candidate glutarimide atoms onto the reference ligand, take the best match;
      2) Bond length/angle constrained optimization (relax): fix the glutarimide fragment, MMFF-constrained optimize the remaining fragments,
         letting the molecule displace spatially to fit the pocket while satisfying bond length/angle constraints, then re-score;
      3) Take the better of the rigid-alignment score and the constrained-optimization score as the final score.
    """
    matches = mol.GetSubstructMatches(patt, uniquify=False, maxMatches=24)
    if not matches:
        return None, None, None
    ref_mol = _G.get('ref_mol')
    if ref_mol is None:
        raise RuntimeError("worker missing reference ligand ref_mol (not passed by _init_worker)")
    conf = mol.GetConformer(conf_id)
    base_xyz = np.array(conf_xyz(conf, mol))
    els = [a.GetSymbol().upper() for a in mol.GetAtoms()]
    glut_o_idxs = [mol.GetAtomWithIdx(i).GetIdx() for i in matches[0]
                   if mol.GetAtomWithIdx(i).GetSymbol().upper() == 'O']

    best = None
    for match in matches:
        prb = list(match)
        try:
            # Correct approach: align the candidate molecule's glutarimide atoms onto the corresponding atoms of the [reference ligand ref_mol].
            # Fix: previously GetAlignmentTransform(mol, mol, ...) was wrongly written, applying ref_mol's indices
            # onto mol itself, producing a scrambled rigid transform that flung fragments like benzene rings tens of angstroms out of the pocket.
            _, transform = rdMolAlign.GetAlignmentTransform(
                mol, ref_mol, atomMap=[(p, r) for p, r in zip(prb, ref_match)])
        except Exception as e:
            logger.debug("alignment transform failed (skipping this match): %s", e)
            continue
        moved = base_xyz.copy()
        # apply the 4x4 transform (RDKit returns (ssd, 4x4), acting as x' = T·x)
        r = transform[:3, :3]
        t = transform[:3, 3]
        moved = moved @ r.T + t
        # replace reference-ligand matched atoms with their measured coordinates to keep the anchor exact
        for k, prb_i in enumerate(prb):
            moved[prb_i] = ref_match_xyz[k]
        aro_c = _lig_aromatic_ring_centers(mol, moved)
        score, detail = score_pose(moved, els, glut_o_idxs, lig_aro_centers=aro_c)
        if best is None or score < best[0]:
            best = (score, detail, prb, moved.copy())

    if best is None:
        return None, None, None, None

    score, detail, prb, moved = best

    # bond length/angle constrained optimization: fix glutarimide, relax the remaining fragments, re-score and take the better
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


# ---------------------------------------------------------------- rotatable-bond dihedral scan

def _rotatable_torsions(mol):
    """Identify the molecule's rotatable bonds, returning [(a1, a2, a3, a4, is_biaryl), ...].

    A rotatable bond is a single bond not in a ring whose two ends each have at least one heavy-atom neighbor (excluding invalid terminal/methyl torsions).
    a2-a3 is the rotatable bond itself; a1 / a4 are the heavy-atom neighbors on each end used to define the dihedral.
    is_biaryl: both end atoms are aromatic (a single bond linking two aromatic rings, highest dihedral sampling priority).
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
    """Grid-scan dihedrals over rotatable bonds, returning a list of mols each set with a grid conformer (for place_and_score to score one by one).

    Combination strategy:
      - total combinations <= max_combos: enumerate all angle combinations (fully covers multi-bond coordinated rotation);
      - otherwise: scan each bond independently (each bond scans its own steps, other bonds keep initial angles), preventing combinatorial explosion.
    Each returned mol carries one conformer (coordinates copied from mol, only the target bond dihedrals rewritten).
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
    """task = (stage, idx, molblock, coarse_score). Returns (idx, score, detail, molblock, conf_id, n_match)."""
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

    # stage A: stored conformers
    for conf_id in range(mol.GetNumConformers()):
        res = place_and_score(mol, conf_id, _G['ref_match'], _G['ref_match_xyz'], patt,
                              relax=relax, relax_iters=relax_iters)
        if res[0] is None:
            continue
        score, detail, prb, moved = res
        if best_score is None or score < best_score:
            best_score, best_detail, best_conf, best_moved = score, detail, conf_id, moved

    # stage B: extra conformer sampling (focus molecules only)
    if coarse is not None:
        # B1: rotatable-bond dihedral grid scan (eliminates false clashes from unrotated bonds)
        tors = _rotatable_torsions(mol)
        if tors:
            try:
                scan_mols = _torsion_scan_mols(mol, tors, _G['biaryl_steps'], _G['aliphatic_steps'])
                # first pass: rigid alignment + coarse scoring (no relax), quickly screen for clash-free conformers
                rigid = []
                for sm in scan_mols:
                    res = place_and_score(sm, 0, _G['ref_match'], _G['ref_match_xyz'], patt,
                                          relax=False)
                    if res[0] is not None:
                        rigid.append((res[0], sm))
                rigid.sort(key=lambda x: x[0])
                # second pass: relax fine-scoring for the top-K coarse-scored conformers
                for sc0, sm in rigid[:TORSION_RELAX_TOP]:
                    res = place_and_score(sm, 0, _G['ref_match'], _G['ref_match_xyz'], patt,
                                          relax=relax, relax_iters=relax_iters)
                    if res[0] is None:
                        continue
                    score, detail, prb, moved = res
                    if best_score is None or score < best_score:
                        best_score, best_detail, best_conf, best_moved = score, detail, 0, moved
            except Exception as e:
                logger.warning("idx=%d dihedral grid scan failed: %s", idx, e)

        # B2: ETKDG random sampling (supplement other flexible degrees of freedom such as ring conformations)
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
                logger.warning("idx=%d extra conformer sampling failed: %s", idx, e)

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
            logger.warning("idx=%d best pose export failed: %s", idx, e)

    return (idx, best_score, best_detail, out_block, best_conf, n_match)


# ---------------------------------------------------------------- main entry

def run(pdb_file, input_sdf, output_sdf, csv_output=None,
        jobs=None, extra_confs=16, extra_conf_top=2000,
        seed=42, max_iters=500, pocket_radius=15.0,
        relax=True, relax_iters=150,
        biaryl_steps=BIARYL_STEPS, aliphatic_steps=ALIPHATIC_STEPS):
    if jobs is None:
        jobs = max(1, cpu_count() - 1)

    pocket_xyz, pocket_els, ref_mol, ref_match, ref_match_xyz, aro_centers, cationic_centers = parse_receptor(
        pdb_file, pocket_radius=pocket_radius)
    logger.info('pocket protein heavy atoms: %d; reference-ligand glutarimide matched atoms: %d; aromatic-ring centroids: %d; cations: %d',
                len(pocket_xyz), len(ref_match), len(aro_centers), len(cationic_centers))
    ref_mol_block = Chem.MolToMolBlock(ref_mol)

    blocks, names = [], []
    for mol in Chem.SDMolSupplier(input_sdf, removeHs=False):
        if mol is None:
            continue
        blocks.append(Chem.MolToMolBlock(mol))
        names.append(mol.GetProp('_Name') if mol.HasProp('_Name') else f'mol_{len(names)}')
    if not blocks:
        raise ValueError(f'no usable molecules in {input_sdf}')
    logger.info('molecules to dock: %d', len(blocks))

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

    # stage A: all molecules, coarse screen with stored conformers
    tasks_a = [('A', i, b, None) for i, b in enumerate(blocks)]
    logger.info('docking stage A (stored-conformer coarse screen)...')
    res_a = _run_stage(tasks_a, extra_confs_n=0)

    scored = {i: r for i, r in res_a.items() if r[0] is not None}
    n_nomatch = len(blocks) - len(scored)
    if n_nomatch:
        logger.warning('%d molecules did not match the glutarimide pharmacophore; skipping scoring', n_nomatch)

    # stage B: re-sample conformers for the top-N from the coarse screen (rotatable-bond dihedral grid scan + ETKDG random sampling)
    order = sorted(scored.items(), key=lambda kv: kv[1][0])
    focus = [i for i, _ in order[:extra_conf_top]] if extra_conf_top > 0 else []
    if focus:
        logger.info('docking stage B (%d focus molecules: dihedral grid scan %d/%d steps + %d ETKDG conformers)...',
                    len(focus), biaryl_steps, aliphatic_steps, extra_confs)
        tasks_b = [('B', i, blocks[i], scored[i][0]) for i in focus]
        res_b = _run_stage(tasks_b, extra_confs_n=extra_confs)
        for i, r in res_b.items():
            if r[0] is not None:
                scored[i] = r

    # output (deduplicate by SMILES: keep only the best score per duplicate product to avoid inflating scaffold counts)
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
        logger.info("output deduplication: dropped %d duplicate molecules", dup_dropped)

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
    p.add_argument('--pdb', required=True, help='co-crystal PDB (protein + glutarimide ligand, e.g. 9NFR)')
    p.add_argument('--input', '-i', required=True, help='candidate molecule SDF (must contain the glutarimide substructure)')
    p.add_argument('--out', required=True, help='output SDF (with docking_score property)')
    p.add_argument('--csv', default=None, help='output CSV (defaults to _scores.csv alongside --out)')
    p.add_argument('--jobs', '-j', type=int, default=max(1, cpu_count() - 1))
    p.add_argument('--extra-confs', type=int, default=8, help='extra conformers for focus molecules (0 = stored conformers only)')
    p.add_argument('--extra-conf-top', type=int, default=2000, help='number of molecules entering multi-conformer fine screening')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--pocket-radius', type=float, default=15.0, help='pocket radius for scoring (A)')
    p.add_argument('--relax', action='store_true', default=True,
                   help='do bond length/angle constrained optimization during docking (fix glutarimide, relax remaining fragments, on by default)')
    p.add_argument('--no-relax', action='store_true', help='disable bond length/angle constrained optimization (rigid alignment only)')
    p.add_argument('--relax-iters', type=int, default=150,
                   help='maximum iterations for bond length/angle constrained optimization')
    args = p.parse_args()
    run(args.pdb, args.input, args.out, csv_output=args.csv, jobs=args.jobs,
        extra_confs=args.extra_confs, extra_conf_top=args.extra_conf_top,
        seed=args.seed, pocket_radius=args.pocket_radius,
        relax=not args.no_relax, relax_iters=args.relax_iters)


if __name__ == '__main__':
    _cli()
