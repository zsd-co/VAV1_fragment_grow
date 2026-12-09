"""Round 2 directed fragment growth (corrected workflow):

1. Programmatically pick the starting scaffold (ideal representative) from the top-ranked
   hit scaffold of Round 1, fix its conformation, and select a **growth site** on its
   aromatic ring:
     - meta_aryl (default): meta position on the phenyl ring (meta R-group position
       relative to the glutarimide attachment point)
     - ortho_aryl: ortho position on the phenyl ring
     - para_aryl: para position on the phenyl ring
     - aryl: pick an H on the aromatic ring guided by the pocket
     - auto: whole-molecule pocket-guided (all glutarimide pharmacophore H already excluded)
2. For each of the three fragment libraries (each already the dummy fragment set filtered
   by Round 1): connect core2 (growth-anchor dummy) -> pocket-constrained docking scoring.
3. Pool the three libraries' docked2 -> Murcko scaffold clustering -> take hit scaffold ranking.
"""
import os
import sys
import time
import argparse
import logging

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolAlign, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

import dock_score as ds
GLUT = Chem.MolFromSmarts("O=C1CCCC(=O)N1")   # glutarimide pharmacophore
ARYL = Chem.MolFromSmarts("c1ccccc1")         # phenyl ring (aryl precursor)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "Scripts"))
os.chdir(ROOT)

import dummy_H_protein as dhp
from connect_core_frag import run as connect_run
from dock_score import run as dock_run
import ranking

logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)

PDB = "protein/9nfr.pdb"
LIBS = [
    "Enamine_Fragment_Collection_259380cmpds_20230413",
    "LC_Low_MW_Fragment_Library",
    "Enamine_Building_Blocks_Stock_285766cmpd_20240610",
]
RAW = {
    "Enamine_Fragment_Collection_259380cmpds_20230413": "Enamine_Fragment_Collection_259380cmpds_20230413.sdf",
    "LC_Low_MW_Fragment_Library": "LC_Low_MW_Fragment_Library.sdf",
    "Enamine_Building_Blocks_Stock_285766cmpd_20240610": "Enamine_Building_Blocks_Stock_285766cmpd_20240610.sdf",
}
ROUND2_DIR = os.path.join("results", "round2")
JOBS = 8


def _ring_topo_dist(aryl_c, aryl_ring):
    """Return the on-ring topological distance of each phenyl atom relative to aryl_c (1=ortho, 2=meta, 3=para).

    Uses graph distance along the ring rather than 3D Euclidean distance, since the latter drifts with conformation and is unreliable.
    """
    n = len(aryl_ring)
    pos = {a: k for k, a in enumerate(aryl_ring)}
    base = pos[aryl_c]
    return {a: min(abs(pos[a] - base), n - abs(pos[a] - base)) for a in aryl_ring}


def _glut_attach_aryl(mol):
    """Locate the aromatic ring attached to glutarimide C3; return (glut_c3, aryl_attach, aryl_ring_list)."""
    glut_set = set(mol.GetSubstructMatch(GLUT))
    ri = mol.GetRingInfo()
    for gi in glut_set:
        a = mol.GetAtomWithIdx(gi)
        if a.GetAtomicNum() != 6 or not a.IsInRing():
            continue
        for nbr in a.GetNeighbors():
            ni = nbr.GetIdx()
            if ni in glut_set or nbr.GetAtomicNum() != 6 or not nbr.GetIsAromatic():
                continue
            for ring in ri.AtomRings():
                if ni in ring and all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring):
                    return gi, ni, list(ring)
    return None, None, None


def _is_plain_member(mol):
    """The molecule has no extra substituents (SMILES equals its Murcko scaffold)."""
    try:
        return Chem.MolToSmiles(Chem.RemoveHs(mol)) == Chem.MolToSmiles(
            MurckoScaffold.GetScaffoldForMol(Chem.RemoveHs(mol)))
    except Exception:
        return False


# ---------- similarity pre-filter + composite scoring (reuse ranking module, same metric as Round 1) ----------

def load_round1_top1_scaffold():
    """Read the top-ranked scaffold SMILES of Round 1 (rank 1 in results/round1/top10_scaffolds.csv).

    Serves as the starting scaffold source for Round 2, replacing the previously hard-coded
    bare glutarimide-phenyl ideal representative.
    """
    import csv
    csv_path = os.path.join("results", "round1", "top10_scaffolds.csv")
    if not os.path.exists(csv_path):
        raise RuntimeError("Round 1 ranking file missing, please run resume_round1.py to generate it first: " + csv_path)
    with open(csv_path, encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    if len(rows) < 2:
        raise RuntimeError("Round 1 ranking file is empty: " + csv_path)
    header = rows[0]
    try:
        idx = header.index("scaffold")
    except ValueError:
        idx = 1
    return rows[1][idx]


def make_ideal_template(scaffold_smi):
    """Build the ideal representative (with 3D conformation) from the top-ranked scaffold SMILES of Round 1.

    The conformation is used only for growth-anchor geometry; the docking stage still anchors glutarimide to 9NFR.
    """
    m = Chem.MolFromSmiles(scaffold_smi)
    if m is None:
        raise RuntimeError("invalid Round 1 top-ranked scaffold SMILES: %s" % scaffold_smi)
    m = Chem.AddHs(m)
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    if AllChem.EmbedMolecule(m, params) != 0:
        raise RuntimeError("failed to generate 3D conformation of the ideal representative")
    if AllChem.MMFFHasAllMoleculeParams(m):
        AllChem.MMFFOptimizeMolecule(m)
    m = Chem.RemoveHs(m)
    m.SetProp("docking_score", "NA")
    m.SetProp("source_lib", "round1-top1-scaffold (%s)" % scaffold_smi)
    return m


def build_round2_core(template_mol, out_sdf):
    """Starting scaffold (Round 1 top-ranked, ideal representative): glutarimide anchored to 9NFR +
    bond/angle-constrained optimization (relax) yields the real bound conformation, then fusion scoring
    (cylindrical extended free space + cavity neighbor points) on the real conformation computes the
    growth-anchor H->dummy.

    Key: the growth site must be computed on the relax-optimized real bound conformation (phenyl ring
    orientation fits the pocket); otherwise the rigidly aligned phenyl ring has arbitrary orientation
    and the growth direction would be misjudged.
    """
    pocket_xyz, pocket_els, ref_mol, ref_match, ref_match_xyz, aro_centers, cationic_centers = ds.parse_receptor(PDB)

    tmpl = Chem.Mol(template_mol)
    if any(a.GetAtomicNum() == 1 for a in tmpl.GetAtoms()):
        tmpl = Chem.RemoveHs(tmpl)

    # use dock_score.place_and_score (with relax) to obtain the bond/angle-constrained real bound conformation
    ds._G['pocket_xyz'] = pocket_xyz
    ds._G['pocket_els'] = pocket_els
    ds._G['ref_mol'] = ref_mol
    ds._G['ref_match'] = list(ref_match)
    ds._G['ref_match_xyz'] = ref_match_xyz
    ds._G['pocket_aro_centers'] = aro_centers
    patt = Chem.MolFromSmarts(ds.GLUTARIMIDE_SMARTS)
    res = ds.place_and_score(tmpl, 0, ref_match, ref_match_xyz, patt,
                             relax=True, relax_iters=400)
    if res is None or res[0] is None:
        raise RuntimeError("core docking failed (no glutarimide pharmacophore match)")
    moved = res[3]

    aligned_mol = Chem.Mol(tmpl)
    aligned_mol.RemoveAllConformers()
    c = Chem.Conformer(tmpl.GetNumAtoms())
    for i in range(tmpl.GetNumAtoms()):
        c.SetAtomPosition(i, (float(moved[i][0]), float(moved[i][1]), float(moved[i][2])))
    aligned_mol.AddConformer(c)
    mol = Chem.AddHs(aligned_mol, addCoords=True)

    # phenyl pocket-guided: fusion scoring (cylindrical extended free space + cavity neighbor points) computes the growth site
    glut_c3, aryl_c, aryl_ring = _glut_attach_aryl(mol)
    if aryl_c is None:
        raise RuntimeError("no glutarimide-aromatic ring attachment point found in the template")
    rp = _ring_topo_dist(aryl_c, aryl_ring)
    aryl_hs = [n.GetIdx() for i in aryl_ring if i != aryl_c
               for n in mol.GetAtomWithIdx(i).GetNeighbors() if n.GetAtomicNum() == 1]
    h_idx, _res = dhp.select_growth_h(mol, aryl_hs, pocket_xyz)
    if h_idx is None:
        raise RuntimeError("no usable growth H on the aromatic ring (all colliding or over-exposed)")
    posname = {1: "ortho", 2: "meta", 3: "para"}
    for i in aryl_ring:
        if i != aryl_c and h_idx in [n.GetIdx() for n in mol.GetAtomWithIdx(i).GetNeighbors()]:
            logger.info("Round 2 growth site (fusion scoring, relax real conformation): C(idx=%d) ring_dist=%d(%s) H(idx=%d)",
                        i, rp[i], posname.get(rp[i], "?"), h_idx)
            break

    rw = Chem.RWMol(mol)
    rw.GetAtomWithIdx(h_idx).SetAtomicNum(0)
    new_mol = rw.GetMol()
    Chem.SanitizeMol(new_mol)
    w = Chem.SDWriter(out_sdf)
    w.write(new_mol)
    w.close()
    return out_sdf


def ensure_dummy(lib, rerun=False):
    """Return the filtered dummy fragment SDF for this library (prefer reusing Round 1 loop1/dummy.sdf)."""
    dummy = os.path.join("results", lib, "loop1", "dummy.sdf")
    if os.path.exists(dummy) and not rerun:
        return dummy
    out_dir = os.path.join("results", lib, "loop1")
    os.makedirs(out_dir, exist_ok=True)
    pr = __import__("pipeline_run")
    logger.info("[%s] generating filtered dummy fragments", lib)
    pr.run_pipeline(input_sdf=os.path.join("database", RAW[lib]),
                   template_sdf=None, pdb_file=PDB, out_dir=out_dir,
                   jobs=JOBS, top=100000, stages="filter,3d,dummy")
    return dummy


def main():
    ap = argparse.ArgumentParser(description="Round 2 directed fragment growth (unified pipeline: similarity pre-filter + bond/angle-constrained docking + 0.5/0.5 composite scoring)")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--rerun-dummy", action="store_true", help="force re-running library filtering to generate dummy")
    ap.add_argument("--top-k", type=int, default=20, help="number of Round 2 hit scaffolds to display")
    # ---- similarity pre-filter (before docking, template = active.sdf) ----
    ap.add_argument("--active-sdf", default="lig/active.sdf",
                    help="active template SDF for similarity pre-filter before docking (default lig/active.sdf)")
    ap.add_argument("--sim-top", type=int, default=3000,
                    help="top N per library by max similarity against active enter docking (default 3000)")
    ap.add_argument("--no-sim-filter", action="store_true", help="disable similarity pre-filter (dock the whole library)")
    ap.add_argument("--exclude-template-scaffold", action="store_true", default=True,
                    help="exclude molecules containing template-differentiated cores (heteroaromatic ring systems such as indole/pyridine/pyrazole) to search for differentiated cores")
    ap.add_argument("--no-exclude-scaffold", action="store_true", help="disable template core exclusion")
    # ---- composite scoring (0.5 similarity + 0.5 docking score) ----
    ap.add_argument("--w-sim", type=float, default=0.5, help="similarity weight in composite scoring")
    ap.add_argument("--w-dock", type=float, default=0.5, help="docking score weight in composite scoring")
    ap.add_argument("--top-per-lib", type=int, default=100, help="top N per library by composite score (combined 3*N)")
    # ---- bond/angle-constrained docking ----
    ap.add_argument("--relax", action='store_true', default=True,
                    help="apply bond/angle-constrained optimization during docking (fix glutarimide, relax the remaining fragments)")
    ap.add_argument("--no-relax", action="store_true", help="disable bond/angle-constrained optimization")
    ap.add_argument("--relax-iters", type=int, default=150, help="max iterations of constrained optimization")
    args = ap.parse_args()

    os.makedirs(ROUND2_DIR, exist_ok=True)
    fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    active_fps = ranking.load_active_fps(args.active_sdf, fpgen)[1] if not args.no_sim_filter else []
    relax = not args.no_relax

    # extract template-differentiated cores (heteroaromatic ring systems such as indole/pyridine/pyrazole), excluded during round2 similarity computation/ranking
    exclude_scaffolds = None
    if not args.no_exclude_scaffold:
        exclude_scaffolds, scaff_desc = ranking.extract_template_scaffolds(args.active_sdf)
        if exclude_scaffolds:
            logger.info("%d template-differentiated cores (to be excluded): %s",
                        len(exclude_scaffolds), ", ".join(scaff_desc))

    # 1) Round 2 core: programmatically pick from the top-ranked hit scaffold of Round 1, build the ideal representative, fusion scoring computes the growth site
    top1_smi = load_round1_top1_scaffold()
    logger.info("Round 2 starting scaffold (Round 1 top-ranked): %s", top1_smi)
    core2 = build_round2_core(make_ideal_template(top1_smi),
                              os.path.join(ROUND2_DIR, "core2.sdf"))
    logger.info("Round 2 core: %s",
                Chem.MolToSmiles(Chem.RemoveHs(Chem.SDMolSupplier(core2)[0])))

    # 2) per library: connect + similarity pre-filter + bond/angle-constrained docking + composite scoring top N
    docked_list = []
    for lib in LIBS:
        dummy = ensure_dummy(lib, rerun=args.rerun_dummy)
        connected2 = os.path.join(ROUND2_DIR, "connected2_%s.sdf" % lib)
        t0 = time.time()
        connect_run(core2, dummy, connected2, seed=42, max_iters=500, workers=args.jobs)
        logger.info("[%s] Round 2 connect took %.1fs", lib, time.time() - t0)

        # —— similarity pre-filter before docking (only top N by active similarity enter docking, template cores excluded) ——
        dock_in = connected2
        if active_fps:
            filtered = os.path.join(ROUND2_DIR, "connected2_filtered_%s.sdf" % lib)
            kept = ranking.filter_by_similarity(connected2, filtered, args.sim_top, fpgen, active_fps,
                                                exclude_scaffolds=exclude_scaffolds)
            logger.info("[%s] similarity pre-filter: into docking=%d (with %s top %d, template cores excluded)",
                        lib, kept, args.active_sdf, args.sim_top)
            dock_in = filtered

        docked2 = os.path.join(ROUND2_DIR, "docked2_%s.sdf" % lib)
        t0 = time.time()
        dock_run(PDB, dock_in, docked2, jobs=args.jobs,
                 extra_confs=16, extra_conf_top=2000, seed=42,
                 relax=relax, relax_iters=args.relax_iters, max_iters=500,
                 biaryl_steps=24, aliphatic_steps=12)
        logger.info("[%s] Round 2 docking took %.1fs", lib, time.time() - t0)

        # —— composite scoring (0.5 sim + 0.5 dock), top top_per_lib per library, template cores excluded ——
        ranked = ranking.composite_rank(docked2, fpgen, active_fps,
                                        w_sim=args.w_sim, w_dock=args.w_dock,
                                        exclude_scaffolds=exclude_scaffolds)
        chosen = ranked[:args.top_per_lib]
        top_sdf = os.path.join(ROUND2_DIR, "top%d_%s.sdf" % (args.top_per_lib, lib))
        w = Chem.SDWriter(top_sdf)
        for m, sim, dock, comp in chosen:
            m.SetProp("source_lib", lib)
            m.SetProp("docking_score", "%.4f" % dock)
            m.SetProp("mean_sim_active", "%.6f" % sim)
            m.SetProp("composite_score", "%.6f" % comp)
            w.write(m)
        w.close()
        logger.info("[%s] composite scoring: candidates=%d, take top %d by composite (w_sim=%.1f w_dock=%.1f)",
                    lib, len(ranked), len(chosen), args.w_sim, args.w_dock)
        docked_list.append(top_sdf)

    # 3) pool + Murcko clustering
    combined = []
    for d in docked_list:
        for m in Chem.SDMolSupplier(d, removeHs=False):
            if m is not None and m.HasProp("docking_score"):
                combined.append(m)
    logger.info("Round 2 pooled %d molecules (%d libraries, top %d each)", len(combined), len(docked_list), args.top_per_lib)
    combined_sdf = os.path.join(ROUND2_DIR, "docked2_combined.sdf")
    w = Chem.SDWriter(combined_sdf)
    for m in combined:
        w.write(m)
    w.close()

    cnt = {}
    for m in combined:
        smi = Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(Chem.RemoveHs(m)))
        st = cnt.setdefault(smi, {"count": 0, "scores": [], "sims": []})
        st["count"] += 1
        try:
            st["scores"].append(float(m.GetProp("docking_score")))
        except (ValueError, KeyError):
            pass
        try:
            st["sims"].append(float(m.GetProp("mean_sim_active")))
        except (ValueError, KeyError):
            pass
    for smi, st in cnt.items():
        st["mean_score"] = sum(st["scores"]) / len(st["scores"]) if st["scores"] else float("nan")
        st["best_score"] = min(st["scores"]) if st["scores"] else float("nan")
        st["mean_sim"] = sum(st["sims"]) / len(st["sims"]) if st["sims"] else float("nan")
        m = Chem.MolFromSmiles(smi)
        st["class"] = ("glutarimide-aryl" if (m is not None and m.HasSubstructMatch(GLUT)
                                              and m.HasSubstructMatch(ARYL)) else "other")
    ranked = sorted(cnt.items(), key=lambda kv: (-kv[1]["count"], kv[1]["best_score"]))
    top = ranked[:args.top_k]

    csv_path = os.path.join("results", "scaffolds", "round2_scaffold_docked.csv")
    os.makedirs("results/scaffolds", exist_ok=True)
    with open(csv_path, "w", encoding="utf-8-sig") as f:
        f.write("rank,scaffold,count,mean_docking_score,best_docking_score,mean_sim,class\n")
        for r, (smi, st) in enumerate(top, 1):
            f.write("%d,%s,%d,%.3f,%.3f,%.3f,%s\n" % (
                r, smi, st["count"], st["mean_score"], st["best_score"], st["mean_sim"], st["class"]))

    from rdkit.Chem.Draw import rdMolDraw2D
    svg_dir = os.path.join("results", "scaffolds", "round2_scaffold_svgs")
    os.makedirs(svg_dir, exist_ok=True)
    for r, (smi, st) in enumerate(top, 1):
        d = rdMolDraw2D.MolDraw2DSVG(280, 200)
        d.drawOptions().bondLineWidth = 2
        rdMolDraw2D.PrepareAndDrawMolecule(d, Chem.MolFromSmiles(smi))
        d.FinishDrawing()
        with open(os.path.join(svg_dir, "scaffold_%02d.svg" % r), "w", encoding="utf-8") as f:
            f.write(d.GetDrawingText())

    logger.info("=== Round 2 top %d hit scaffolds (fusion scoring computes growth site) ===", args.top_k)
    for r, (smi, st) in enumerate(top, 1):
        logger.info("  #%2d count=%3d best=%.2f mean_sim=%.2f [%s] %s",
                    r, st["count"], st["best_score"], st["mean_sim"], st["class"], smi[:72])

    print("ROUND2 DONE ->", csv_path)


if __name__ == "__main__":
    main()
