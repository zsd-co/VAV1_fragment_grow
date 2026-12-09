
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
    """Read HETATM (ligand) and ATOM (protein) records from a PDB file.

    Args:
        pdb_file: path to the PDB file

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
    """Select protein atoms within the pocket around a center point.

    The radius can be changed via `process(..., radius=...)` or the `--radius`
    command-line argument.
    """
    if protein_coords.size == 0:
        return protein_coords
    dists = np.linalg.norm(protein_coords - center, axis=1)
    pocket_atoms = protein_coords[dists < radius]
    return pocket_atoms


def filter_out_metals_and_waters(atom_lines: Iterable[str]) -> List[str]:
    """Filter out metal atoms and water molecules (e.g. HOH / WAT) from PDB lines.

    Rule: check the residue name (line[17:20]) and the element column (line[76:78])
    and remove matching entries. Lines that cannot be parsed are kept as-is to
    avoid accidental deletion.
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
    """Remove grid points closer than vdw_cutoff to any protein atom (numpy-vectorized)."""
    if grid_points.size == 0:
        return grid_points
    if pocket_atoms.size == 0:
        return grid_points
    # Broadcast in chunks to avoid an overly large (N, M) distance matrix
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
    """Detect which grid points are fully solvent-exposed.

    Method: for each grid point, sample outward along multiple directions
    (26 directions: all -1/0/1 combinations) in multiple steps; if in most
    directions (> open_fraction_threshold) no protein atom blocks within
    max_check_dist, the point is considered solvent-exposed.

    Returns: a boolean array with the same length as `cavity_points`, where
    True means the corresponding point is exposed.
    """
    if cavity_points.size == 0:
        return np.array([], dtype=bool)
    if pocket_atoms.size == 0:
        # No protein present, so all points are exposed
        return np.ones(len(cavity_points), dtype=bool)

    # Generate 26 direction vectors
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

    # Pre-expand sample points: (P, D, S, 3), P=point chunk, D=26 directions, S=steps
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
    """Attempt to upgrade C-O single bonds whose bond order was lost during PDB
    parsing to C=O double bonds.

    Note: PDB HETATM records carry no bond-order information, so cyclic imides
    such as glutarimide get parsed as C-OH (e.g. the 9NFR ligand is parsed as
    OC1CCCC(O)N1). This step is therefore enabled by default and is key to
    recovering the correct chemistry. Every conversion is validated by sanitize
    (rolled back on invalid valence) and logged; it can be explicitly disabled
    with enabled=False.
    """
    if not enabled:
        return mol
    rw = Chem.RWMol(mol)
    modified = 0
    # Try upgrading each single C-O bond to a double bond one by one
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
        logger.info("C-O -> C=O bond-order repair: upgraded %d bond(s) in total (each conversion passed sanitize validation)", modified)
        return rw.GetMol()
    return mol


def detect_aromatic_candidate_rings(mol: Chem.Mol) -> List[List[int]]:
    """Detect 5/6-membered rings that may be aromatic (not limited to all-carbon
    benzene rings; includes heteroaromatic / fused rings)."""
    rings = []
    if mol is None:
        return rings
    ri = mol.GetRingInfo()
    for ring in ri.AtomRings():
        if len(ring) not in (5, 6):
            continue
        # Skip rings that are already aromatic
        if all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring):
            continue
        atoms = [mol.GetAtomWithIdx(i) for i in ring]
        # Only attempt aromatization if all ring-atom valences are <= 3 (no saturated sp3 quaternary carbon)
        if all(a.GetTotalValence() <= 3 for a in atoms):
            rings.append(list(ring))
    return rings


def fix_benzene_bond_orders(mol: Chem.Mol) -> Chem.Mol:
    """Aromaticity repair (the original version only handled all-carbon 6-membered
    benzene rings, missing heteroaromatic / fused rings).

    Now changed to: attempt aromatization uniformly on all 5/6-membered candidate
    rings, with automatic rollback if sanitize fails. The old function name is
    kept for backward compatibility with existing callers.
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
            logger.debug("Aromatic ring repair: aromatized %d 5/6-membered ring(s)", len(cand_rings))
            return newm
        except Exception as e:
            logger.warning("Aromatization attempt failed, keeping original bond orders (%s)", e)
            return mol
    return mol


def get_ligand_mol_from_pdb(ligand_atoms: List[str]) -> Optional[Chem.Mol]:
    pdb_str = ''.join(ligand_atoms)
    mol = rdmolfiles.MolFromPDBBlock(pdb_str, sanitize=True, removeHs=False)
    if mol is None:
        return mol
    # Fallback: PDB ligands often lack explicit H (most crystal structures do
    # not resolve H). The old version raised RuntimeError on H-free ligands;
    # here we add hydrogens via AddHs(addCoords=True) based on geometry and
    # continue, keeping the workflow usable.
    if not get_hydrogen_atoms(mol):
        logger.info("Ligand has no explicit hydrogens; adding hydrogens via AddHs(addCoords=True) based on the conformer")
        mol = Chem.AddHs(mol, addCoords=True)
    # If the PDB also contains buffer small molecules (EDO/DMS/SO4 etc.), keep the fragment with the most heavy atoms
    try:
        frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
        if len(frags) > 1:
            main = max(frags, key=lambda m: m.GetNumHeavyAtoms())
            logger.info("Ligand contains %d fragment(s); keeping the largest fragment (%s)", len(frags),
                        Chem.MolToSmiles(Chem.RemoveHs(main))[:60])
            mol = main
    except Exception as e:
        logger.warning("Ligand fragment selection failed, keeping the original molecule (%s)", e)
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
    """Score hydrogens; those near virtual atoms flagged as fully solvent-exposed
    are penalized by `exposed_penalty`.

    If pocket_atoms (protein atom coordinates) is provided, first check the
    distance from H to the nearest protein atom: if distance < vdw_cutoff it is
    treated as a vdW clash and eliminated directly (score set to -clash_penalty
    so it is not picked by argmax).

    Returns a list of integer scores.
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
        # vdW clash: if H is closer than vdw_cutoff to the nearest protein atom, eliminate it directly
        if has_pocket:
            dmin = float(np.linalg.norm(pocket_atoms - h_pos, axis=1).min())
            if dmin < vdw_cutoff:
                scores.append(-int(clash_penalty))
                continue
        dists = np.linalg.norm(cavity_points - h_pos, axis=1)
        nearby_mask = dists < radius
        nearby_count = int(np.sum(nearby_mask))
        exposed_count = int(np.sum(exposure_flags & nearby_mask))
        # Total score = number of nearby virtual atoms, minus the penalty for exposed points
        score = int(nearby_count - exposed_count * exposed_penalty)
        if score < 0:
            score = 0
        scores.append(score)
    return scores


def growth_free_space(mol: Chem.Mol, c_idx: int, h_idx: int, pocket_atoms: np.ndarray,
                      cyl_radius: float = 1.0, center: Optional[np.ndarray] = None,
                      sphere_radius: float = 18.0, step: float = 0.2) -> float:
    """Grow a cylinder of radius cyl_radius (1 Å) along the C→H extension
    direction, with its central axis = the extension direction.

    Growth is confined to a sphere centered at center with radius sphere_radius:
    the cylinder grows along the extension direction until it reaches the sphere
    boundary and then stops (no growth beyond it).
    Collision detection against protein atoms: a protein atom is considered a
    collision if its perpendicular distance to the central axis < cyl_radius
    (inside the cylinder) and its axial projection > 0 (in front of H); growth
    stops at the collision point. The step size step (0.2 Å) discretizes the
    free space.

    Returns the free-space length: how far the cylinder can extend from H along
    the extension direction (stopping at the collision point on contact, or at
    the sphere boundary otherwise).
    """
    conf = mol.GetConformer()
    cp = np.array(conf.GetAtomPosition(c_idx), dtype=float)
    hp = np.array(conf.GetAtomPosition(h_idx), dtype=float)
    v = hp - cp
    n = np.linalg.norm(v)
    if n < 1e-6:
        return 0.0
    v = v / n
    # Maximum extension distance to the sphere boundary t_ball (positive root of |hp + v*t - center| = sphere_radius)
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
    w2 = pocket_atoms - hp                                   # protein-atom vectors relative to H (N,3)
    t = w2 @ v                                               # axial projections (N,)
    perp = np.linalg.norm(w2 - np.outer(t, v), axis=1)       # perpendicular distances to central axis (N,)
    in_cyl = (t > 0) & (t < t_ball) & (perp < cyl_radius)    # protein atoms inside the cylinder within the sphere
    if in_cyl.any():
        free_len = float(t[in_cyl].min())                    # axial distance of the first protein collision
    else:
        free_len = t_ball
    free_len = (free_len // step) * step                     # discretize by step size
    return free_len


def fused_growth_score(mol: Chem.Mol, h_indices: List[int], cavity_points: np.ndarray,
                       pocket_atoms: np.ndarray, h_radius: float = 5.0,
                       cyl_radius: float = 1.0, center: Optional[np.ndarray] = None,
                       sphere_radius: float = 18.0, step: float = 0.2) -> List[dict]:
    """Fused scoring: extension-direction free space (normalized) + cavity
    neighboring points (normalized), summed with equal weight.

    For each candidate H:
      free_len = growth_free_space(...) (extension length, within the sphere,
                 of a cylinder of radius cyl_radius along the C→H extension direction)
      nearby   = number of cavity grid points within h_radius around H
    Elimination rule:
      - free_len < cyl_radius: the cylinder hits protein before reaching its own
        radius → eliminated (cannot grow out)
    Fusion (normalized over non-eliminated entries only):
      score_i = free_len_i / max(free_len)  +  nearby_i / max(nearby)

    Returns a list of results, each a dict: {h, free_len, nearby, score, elim, reason}.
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
    """Select the best growth anchor from candidate H atoms using fused scoring
    (extension free space + cavity neighboring points).

    mol: molecule with hydrogens and a 3D conformer; h_candidates: list of
    candidate H atom indices; pocket_atoms: pocket protein atom coordinates
    (N,3); center: grid center (default: heavy-atom centroid of the molecule);
    radius: both the grid radius and the sphere radius for extension growth
    (growth stops beyond it).

    Returns (best_h_idx, results); best_h_idx is None when no site is available.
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
    """Main processing function.

    Parameter notes (input/output behavior can be customized by passing custom
    functions):
    - `input_reader(pdb_file)` should return `(ligand_atoms_lines, protein_atoms_lines)`.
      Defaults to reading from a file via `parse_pdb_ligand`.
    - `output_writer(mol, filename)` is used to write the result molecule.
      Defaults to `write_mol_to_sdf`.
    - `radius` controls the pocket radius for `extract_pocket_atoms`.

    Returns: (original ligand mol, new mol with dummy); returns (None, None) on failure.
    """
    if input_reader is None:
        if pdb_file is None:
            raise ValueError('pdb_file required when no input_reader provided')
        ligand_atoms, protein_atoms = parse_pdb_ligand(pdb_file)
    else:
        ligand_atoms, protein_atoms = input_reader(pdb_file)

    # Filter out metal atoms and water molecules to avoid interference in the pocket grid or downstream chemistry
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

    # Detect which virtual points are solvent-exposed, used later to penalize hydrogen scoring
    exposure_flags = detect_solvent_exposed_points(cavity_points,
                                                  pocket_atoms,
                                                  vdw_cutoff=vdw_cutoff,
                                                  max_check_dist=exposure_max_dist,
                                                  step=exposure_step,
                                                  open_fraction_threshold=exposure_open_fraction)

    ligand_mol = get_ligand_mol_from_pdb(ligand_atoms)
    if ligand_mol is None:
        raise RuntimeError('Failed to parse ligand molecule from PDB block')

    # Repair benzene-ring bond orders / aromaticity (if benzene rings exist)
    try:
        ligand_mol = fix_benzene_bond_orders(ligand_mol)
    except Exception as e:
        logger.warning("Ligand aromaticity repair failed (continuing the workflow): %s", e)

    h_indices = get_hydrogen_atoms(ligand_mol)
    if not h_indices:
        raise RuntimeError('No hydrogens found in ligand')

    scores = score_hydrogens(ligand_mol, h_indices, cavity_points, exposure_flags=exposure_flags, radius=h_score_radius, exposed_penalty=exposed_penalty, pocket_atoms=pocket_atoms, vdw_cutoff=vdw_cutoff, clash_penalty=h_clash_penalty)
    best_idx = int(np.argmax(scores))
    best_h_idx = h_indices[best_idx]
    logger.info("Pocket grid has %d point(s); ligand has %d H in total, best growth anchor H(idx=%d) with score %d",
                len(cavity_points), len(h_indices), best_h_idx, scores[best_idx])
    new_mol = replace_h_with_dummy(ligand_mol, best_h_idx)

    # Before writing out, attempt to upgrade feasible C-O single bonds to C=O double bonds (enabled by default, recovering bond orders lost from PDB)
    new_mol = try_form_c_o_double_bonds(new_mol, enabled=form_c_o_double_bonds)
    # Repair aromatic-ring bond orders in the new molecule (to prevent broken aromaticity after H replacement)
    try:
        new_mol = fix_benzene_bond_orders(new_mol)
    except Exception as e:
        logger.warning("Product aromaticity repair failed (continuing): %s", e)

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
                        help='Disable C-O -> C=O bond-order repair (enabled by default, used to recover bond orders lost from PDB)')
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
