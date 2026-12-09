"""Round 2 result verification (meta growth).

Criterion (does not change the project rationale, only objective checking):
- Whether the product is glutarimide-phenyl-R with R at the **meta** position (meta,
  relative to the glutarimide attachment point):
  scan docked2_combined.sdf, and for each molecule containing glutarimide+phenyl, find the
  on-ring distance of the "second substituent R" relative to the glutarimide attachment
  point (1=ortho, 2=meta, 3=para).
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
    """On-ring topological distance (1 ortho/2 meta/3 para), using graph distance rather than 3D Euclidean distance."""
    n = len(aryl_ring)
    pos = {a: k for k, a in enumerate(aryl_ring)}
    base = pos[aryl_c]
    return {a: min(abs(pos[a] - base), n - abs(pos[a] - base)) for a in aryl_ring}


def substituent_position(mol):
    """Return the ring distance of the second substituent R on the phenyl relative to the glutarimide attachment point (1 ortho/2 meta/3 para/-1 none/None).

    Only meaningful for molecules containing glutarimide + a single phenyl (with one extra substituent R).
    """
    if mol is None or not mol.HasSubstructMatch(GLUT):
        return None
    # find C3 on the glutarimide ring that connects to the aromatic ring carbon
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
    # phenyl ring
    ri = mol.GetRingInfo()
    aryl_ring = None
    for ring in ri.AtomRings():
        if aryl_c in ring and all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring):
            aryl_ring = list(ring)
            break
    if aryl_ring is None:
        return None
    # second substituent R: a ring carbon other than aryl_c with an exocyclic substituent (position judged by on-ring topological distance)
    rp = _ring_topo_dist(aryl_c, aryl_ring)
    for i in aryl_ring:
        if i == aryl_c:
            continue
        atom = mol.GetAtomWithIdx(i)
        nring = sum(1 for n in atom.GetNeighbors() if n.GetIdx() in aryl_ring)
        if atom.GetDegree() > nring:  # has exocyclic substituent = R
            d = rp[i]
            if d in (1, 2, 3):
                return d
    return -1  # no second substituent (i.e. glut-phenyl itself)


def main():
    if not os.path.exists(COMBINED):
        raise SystemExit("not found %s (please run run_round2.py first)" % COMBINED)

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

    print("===== Round 2 verification (based on docked2_combined.sdf) =====")
    print("total molecules: %d" % tot)
    print("products containing glutarimide-phenyl-R (R ring distance relative to attachment point):")
    for k in (1, 2, 3, -1):
        label = {1: "ortho", 2: "meta", 3: "para", -1: "no second substituent (R=H)"}[k]
        print("  %s: %d" % (label, pos_count.get(k, 0)))
    print("\n===== verification conclusion =====")
    cand = {k: pos_count.get(k, 0) for k in (1, 2, 3)}
    dom = max(cand, key=cand.get) if max(cand.values()) > 0 else None
    names = {1: "ortho", 2: "meta", 3: "para"}
    if dom is None:
        print("growth direction distribution shown above (no determinable products).")
    else:
        expect = 2  # this run requires growth direction at meta
        match = "consistent with the requirement (meta)" if dom == expect else "inconsistent with the requirement (meta), check growth_site"
        print("growth direction: %s dominates (%d) -- %s." % (names[dom], cand[dom], match))


if __name__ == "__main__":
    main()
