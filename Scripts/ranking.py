# -*- coding: utf-8 -*-
"""Similarity prefilter + 0.7/0.3 composite scoring module shared by Round 1 / Round 2.

Unified convention (consistent with the paper / user spec):

1) Similarity prefilter (before docking, template = lig/active.sdf):
   For each library's connected products, use Morgan (radius=2, fpSize=2048)
   fingerprints and take the mean Tanimoto similarity against the multiple active
   molecules in active.sdf, then keep the top top_n (default 3000) molecules ranked
   by descending similarity for docking (each library ranked separately). Similarity
   and docking score are independent of each other.

2) Composite scoring (after docking):
   Within each library, apply min-max normalization to similarity and docking score
   independently into [0,1] (higher is better), then combine with weights:
       composite = w_sim * sim_norm + w_dock * dock_norm
   Default w_sim=0.7, w_dock=0.3.
   - sim_norm: higher similarity is better, direct min-max.
   - dock_norm: lower (more negative) docking score is better, so negate first and
     then normalize, so that more negative -> higher norm.
   The original docking_score and mean_sim_active are preserved in molecule
   properties without being overwritten.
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
    """Merge all rings of a molecule into ring systems by shared atoms, returning a list of atom-index sets."""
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
    """Extract "differential core" SMARTS from active.sdf (excluding the core phenyl directly attached to glutarimide).

    For each template molecule: identify all ring systems, discard (a) the glutarimide
    pharmacophore ring and (b) aromatic rings directly attached to carbon atoms on the
    pharmacophore ring (i.e. the core phenyl shared by all round2 products); the remaining
    **aromatic ring systems** are the template's "differential core", returned as SMARTS
    (deduplicated).

    Purpose: exclude these cores during round2 similarity computation/ranking to find
    molecules that are similar to the template overall but differ in the core. Returns
    (smarts_list, desc_list).
    """
    smarts = []
    descs = []
    for m in Chem.SDMolSupplier(active_sdf, removeHs=False):
        if m is None:
            continue
        glut_match = m.GetSubstructMatch(GLUT)
        glut_set = set(glut_match) if glut_match else set()
        # aromatic atoms directly attached to carbon on the pharmacophore ring -> core phenyl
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
            # skip the glutarimide ring and the core phenyl
            if s & glut_set or s & core_atoms:
                continue
            if not all(m.GetAtomWithIdx(x).GetIsAromatic() for x in s):
                continue
            # skip all-carbon aromatic rings (e.g. the second benzene ring of biphenyl):
            # an all-carbon benzene ring shares the same benzene-ring SMARTS as the core
            # phenyl, so excluding it would wrongly drop all glut-aryl products; the
            # differential core should focus on heteroatom-containing characteristic
            # ring systems (indole/pyridine/pyrazole, etc.).
            if all(m.GetAtomWithIdx(x).GetAtomicNum() == 6 for x in s):
                continue
            atoms = sorted(s)
            sma = Chem.MolFragmentToSmarts(m, atomsToUse=atoms, isomericSmarts=False)
            if sma and sma not in smarts:
                smarts.append(sma)
                descs.append(Chem.MolFragmentToSmiles(m, atomsToUse=atoms))
    return smarts, descs


def matches_any_scaffold(mol, scaffold_smarts):
    """Return whether a molecule contains any differential core (SMARTS match)."""
    if not scaffold_smarts:
        return False
    for s in scaffold_smarts:
        q = Chem.MolFromSmarts(s)
        if q is not None and mol.HasSubstructMatch(q):
            return True
    return False


def murcko_scaffold_key(mol):
    """Extract the stereochemistry-free Murcko scaffold SMILES (enantiomers merge into the same core, chirality not shown)."""
    scaf = MurckoScaffold.GetScaffoldForMol(Chem.RemoveHs(mol))
    Chem.RemoveStereochemistry(scaf)
    return Chem.MolToSmiles(scaf, isomericSmiles=False)


_MARKER_ID_CACHE = {}


def reset_marker_cache():
    """Clear the ring-system marker -> id cache (call before each new clustering run to keep ids consistent across molecules)."""
    _MARKER_ID_CACHE.clear()


def _marker_id(marker):
    """Assign a globally stable integer id to a marker string (consistent across molecules within the same process)."""
    if marker not in _MARKER_ID_CACHE:
        _MARKER_ID_CACHE[marker] = len(_MARKER_ID_CACHE) + 1
    return _MARKER_ID_CACHE[marker]


def _ring_system_reduced_key(mol):
    """Fold a (stereochemistry-free Murcko) scaffold into a "linkage-position-independent" ring-system graph and return the canonical SMILES.

    Each ring system (rings merged by shared atoms, including fused/spiro rings) is folded
    into a single isotope-tagged node; the marker encodes the ring system's size /
    aromaticity / element composition; non-ring linker atoms remain ordinary atom nodes.
    Connections between ring systems / ring-system-linker are kept, but the in-ring linkage
    position (meta/ortho/para) information is erased. Isotopes use a global cumulative id
    (see _marker_id) so the same marker gets the same number across molecules, allowing
    different ring systems to be distinguished even when topologically identical.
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
    """Extract a "linkage-position-independent" scaffold key (stereochemistry-free Murcko + ring-system folding).

    Difference from murcko_scaffold_key: ring systems are folded into abstract nodes, only
    "whether rings are connected" is kept, and linkage-position information such as
    meta/ortho/para is erased -- structures with the same fragments but different linkage
    positions collapse into the same scaffold. Heteroatom / aromaticity differences are
    still kept (benzene vs pyridine vs imidazole, etc. remain distinguishable).
    """
    scaf = MurckoScaffold.GetScaffoldForMol(Chem.RemoveHs(mol))
    Chem.RemoveStereochemistry(scaf)
    return _ring_system_reduced_key(scaf)


def load_active_fps(active_sdf, fpgen=None):
    """Read the active-molecule fingerprints from active.sdf. Returns (fpgen, [fingerprints], [smiles])."""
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
    """Mean Tanimoto similarity between a molecule and the multiple active molecules in active.sdf."""
    if not active_fps:
        return 0.0
    q = fpgen.GetFingerprint(mol)
    sims = DataStructs.BulkTanimotoSimilarity(q, active_fps)
    return float(sum(sims) / len(sims))


def filter_by_similarity(connected_sdf, out_sdf, top_n, fpgen, active_fps,
                         exclude_scaffolds=None):
    """Before docking: keep the top top_n products by maximum similarity to active (a min-heap retains those with the largest sim).

    A min-heap stores (sim, idx, m, sim); the heap top is always the entry with the
    smallest sim among the current top_n; when a new molecule has a larger sim, the heap
    top is replaced, finally keeping the top_n molecules with the largest sim.
    If exclude_scaffolds (a SMARTS list) is provided, molecules containing any
    differential core are removed first. Returns the number of kept molecules. Each
    molecule is written with a mean_sim_active property (reused by later composite scoring).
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
    # write out in descending sim order
    for _, _, m, sim in sorted(heap, key=lambda x: -x[0]):
        m.SetProp("mean_sim_active", "%.6f" % sim)
        w.write(m)
        kept += 1
    w.close()
    if exclude_scaffolds:
        logger.info("Similarity prefilter: %d molecules containing template cores excluded", n_excluded)
    return kept


def _minmax(vals, higher_better=True):
    """Min-max normalize to [0,1]. higher_better=True means larger values are better (larger -> 1)."""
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
    """Composite-score a single library's docked.sdf and return the molecule list sorted by descending composite.

    Within each library: sim and dock are each min-max normalized and then weighted:
        composite = w_sim * sim_norm + w_dock * dock_norm
    docking_score (lower is better) is negated before normalization, so more negative -> higher norm.
    If exclude_scaffolds (a SMARTS list) is provided, molecules containing any differential core are removed.

    Preserved properties:
      mean_sim_active  -- mean similarity to active (reused if already present, otherwise recomputed)
      docking_score    -- the original docking score (not overwritten)
      composite_score  -- the composite score (0~1, higher is better)
    Returns [(mol, sim, dock, composite), ...] sorted by descending composite.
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
    dock_norm = _minmax(docks, higher_better=False)  # lower is better -> higher after normalization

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
    """Cluster all (negatively-scored) molecules by stereochemistry-free Murcko scaffold and rank scaffolds by weighted total score.

    total = count_score + w_dock * full-set normalization(mean docking score) + w_sim * mean similarity (actual value)
      - count_score = min(count / count_denom, count_cap)
      - only count >= min_count participates in ranking (scaffolds with count < min_count are dropped)
      - docking-score normalization is based on "all scaffolds participating in clustering" (including count<min_count scaffolds that will be dropped)
      - similarity is not normalized; the actual mean_sim (0~1 Tanimoto) is used directly, recomputed with Morgan when missing
      - scaffold = stereochemistry-free Murcko (distinguished by linkage position; meta/ortho/para count as different scaffolds)

    Parameters:
      mols            -- list of molecule objects (must carry a docking_score property)
      fpgen/active_fps -- used to recompute similarity (when a molecule lacks mean_sim_active)
      negative_only    -- keep only molecules with docking_score < 0 (default True)

    Returns [(smi, st), ...] sorted by descending total; st contains count/mean_dock/best_dock/mean_sim/
    dock_norm/count_score/total fields.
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

    # stereochemistry-free Murcko clustering (distinguished by linkage position)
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

    # docking-score normalization is based on all scaffolds participating in clustering (including count<min_count scaffolds that will be dropped)
    all_items = list(cnt.items())
    all_mean_docks = [st["mean_dock"] for _, st in all_items]
    dock_norm_all = _minmax(all_mean_docks, higher_better=False)  # more negative is better -> higher after normalization
    for (smi, st), dn in zip(all_items, dock_norm_all):
        st["dock_norm"] = dn

    # count_score + total
    for smi, st in all_items:
        st["count_score"] = min(st["count"] / count_denom, count_cap)
        st["total"] = st["count_score"] + w_dock * st["dock_norm"] + w_sim * st["mean_sim"]

    ranked = [(smi, st) for smi, st in all_items if st["count"] >= min_count]
    ranked.sort(key=lambda kv: (-kv[1]["total"], -kv[1]["count"]))
    return ranked
