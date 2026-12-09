"""Round 1 (unified pipeline) -- directed fragment growth on the 9NFR glutarimide core + similarity pre-filter + composite scoring.

Unified workflow (fully isomorphic to Round 2):
  For each of the three fragment libraries (FC / LC / BB):
    1) QED/Lipinski filter -> 3D -> fragment dummy -> core (glutarimide anchored)
       -> connect (dummy fusion, grow out the product);
    2) similarity pre-filter: take the top 1000 by max Tanimoto against lig/active.sdf
       (ranked per library) into docking;
    3) bond-length/angle-constrained docking: glutarimide alignment + fixed-pharmacophore
       MMFF constrained optimization (bond/angle constraints, fragment spatial displacement
       fitting the pocket) + collision penalty;
    4) composite scoring: within each library, sim / dock are min-max normalized,
       composite = 0.7*sim_norm + 0.3*dock_norm, top 100 by composite (original
       docking_score and sim retained);
  Top 100 from each of the three libraries = 300 molecules, Murcko scaffold clustering,
  ranked by count + best composite score.

Output:
  results/<lib>/loop1/top100.sdf                top 100 per library (composite score)
  results/round1/top300.sdf                    combined 300
  results/round1/top10_scaffolds.csv           top 10 hit scaffolds
"""
import os
import sys
import time
import argparse
import logging

from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

import lig_prep
import dummy_H_protein as dhp
from connect_core_frag import run as connect_run
from dock_score import run as dock_run
import ranking

logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "Scripts"))
os.chdir(ROOT)

PDB = "protein/9nfr.pdb"
DATABASE = "database"
ACTIVE_SDF = "lig/active.sdf"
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
GLUT = Chem.MolFromSmarts("O=C1CCCC(=O)N1")
ARYL = Chem.MolFromSmarts("c1ccccc1")

# Unified parameters
SIM_TOP = 3000        # top 3000 per library by similarity enter docking
TOP_PER_LIB = 100     # top 100 per library by composite score
W_SIM = 0.5           # similarity weight
W_DOCK = 0.5          # docking score weight


def classify(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return "other"
    g = m.HasSubstructMatch(GLUT)
    a = m.HasSubstructMatch(ARYL)
    if g and a:
        return "glutarimide-aryl (glutarimide-phenyl/MRT-6160-like)"
    if g:
        return "glutarimide-other"
    return "other"


def run_lib_pipeline(lib, jobs, rerun, fpgen, active_fps, sim_top=SIM_TOP):
    """Single-library unified workflow: filter->3d->dummy->core->connect->similarity top 1000->bond/angle-constrained docking->composite scoring."""
    out_dir = os.path.join("results", lib, "loop1")
    os.makedirs(out_dir, exist_ok=True)
    raw = os.path.join(DATABASE, RAW[lib])

    filtered = os.path.join(out_dir, "filtered.sdf")
    sdf_3d = os.path.join(out_dir, "3d.sdf")
    dummy = os.path.join(out_dir, "dummy.sdf")
    core_sdf = os.path.join(out_dir, "core.sdf")
    connected = os.path.join(out_dir, "connected.sdf")
    sim_sdf = os.path.join(out_dir, "connected_simtop.sdf")
    docked = os.path.join(out_dir, "docked.sdf")

    if not rerun and os.path.exists(docked):
        logger.info("[%s] docked.sdf already exists, skipping generation", lib)
        return docked

    # 1) QED/Lipinski filter
    t0 = time.time()
    lig_prep.filter_library(raw, filtered, top=100000,
                            min_mw=100.0, max_mw=200.0, max_rot=3,
                            max_hdon=3, max_hacc=3, max_clogp_abs=3.0, max_rings=3)
    # 2) 3D conformers
    lig_prep.generate_3d_parallel(filtered, sdf_3d, jobs=jobs, seed=42, max_iters=500)
    # 3) fragment dummy
    lig_prep.add_frag_dummy_parallel(sdf_3d, dummy, jobs=jobs)
    # 4) core (glutarimide anchoring + grid sampling to pick growth anchor)
    dhp.process(pdb_file=PDB, output_sdf=core_sdf)
    # 5) connect (dummy fusion)
    connect_run(core_sdf, dummy, connected, seed=42, max_iters=500, workers=jobs)
    n_connected = sum(1 for _ in Chem.SDMolSupplier(connected, removeHs=False) if _ is not None)
    logger.info("[%s] %d connected products (filter/3D/dummy/connect took %.1fs)",
                lib, n_connected, time.time() - t0)

    # 6) similarity pre-filter: take top 1000 per library by max Tanimoto against active
    kept = ranking.filter_by_similarity(connected, sim_sdf, sim_top, fpgen, active_fps)
    logger.info("[%s] similarity pre-filter: connected=%d -> into docking=%d (top %d against active)",
                lib, n_connected, kept, sim_top)

    # 7) bond/angle-constrained docking (fixed glutarimide + MMFF constrained optimization + collision penalty)
    t0 = time.time()
    dock_run(PDB, sim_sdf, docked, jobs=jobs, extra_confs=16, extra_conf_top=2000,
             seed=42, relax=True, relax_iters=150, max_iters=500,
             biaryl_steps=24, aliphatic_steps=12)
    logger.info("[%s] docking took %.1fs", lib, time.time() - t0)
    return docked


def select_top(docked_sdf, lib, top_n, fpgen, active_fps, w_sim=W_SIM, w_dock=W_DOCK):
    """Composite scoring (0.7 sim + 0.3 dock) selects top top_n, retaining the original docking_score and sim."""
    ranked = ranking.composite_rank(docked_sdf, fpgen, active_fps,
                                    w_sim=w_sim, w_dock=w_dock,
                                    require_aryl=True)
    chosen = ranked[:top_n]
    mols = []
    for m, sim, dock, comp in chosen:
        m.SetProp("source_lib", lib)
        m.SetProp("docking_score", "%.4f" % dock)   # original docking score
        m.SetProp("mean_sim_active", "%.6f" % sim)
        m.SetProp("composite_score", "%.6f" % comp)
        mols.append(m)
    logger.info("[%s] composite scoring: candidates=%d, take top %d by composite (w_sim=%.1f w_dock=%.1f)",
                lib, len(ranked), top_n, w_sim, w_dock)
    return mols


def write_sdf(mols, path):
    w = Chem.SDWriter(path)
    for m in mols:
        w.write(m)
    w.close()


def murcko_count(mols):
    cnt = {}
    for m in mols:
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
        st["mean_score"] = (sum(st["scores"]) / len(st["scores"])) if st["scores"] else float("nan")
        st["best_score"] = min(st["scores"]) if st["scores"] else float("nan")
        st["mean_sim"] = (sum(st["sims"]) / len(st["sims"])) if st["sims"] else float("nan")
        st["class"] = classify(smi)
    return cnt


def main():
    ap = argparse.ArgumentParser(description="Round 1: unified pipeline (similarity pre-filter + bond/angle-constrained docking + 0.7/0.3 composite scoring)")
    ap.add_argument("--top-n", type=int, default=TOP_PER_LIB, help="top N per library by composite score")
    ap.add_argument("--combine-n", type=int, default=300, help="number of combined molecules (default 3*top_n)")
    ap.add_argument("--top-k", type=int, default=10, help="top K hit Murcko scaffolds")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--rerun", action="store_true", help="force re-running each library (even if docked.sdf exists)")
    ap.add_argument("--libs", nargs="*", default=None, help="run only the specified library subset")
    ap.add_argument("--sim-top", type=int, default=SIM_TOP, help="top N per library by similarity enter docking")
    ap.add_argument("--w-sim", type=float, default=W_SIM, help="similarity weight in composite scoring")
    ap.add_argument("--w-dock", type=float, default=W_DOCK, help="docking score weight in composite scoring")
    ap.add_argument("--active-sdf", default=ACTIVE_SDF, help="active template SDF")
    ap.add_argument("--keep-heteroaryl", action="store_true", help="do not restrict aromatic ring chemotype")
    args = ap.parse_args()

    require_aryl = not args.keep_heteroaryl

    fpgen, active_fps, active_smis = ranking.load_active_fps(args.active_sdf)
    logger.info("active template %s: %d molecules", args.active_sdf, len(active_fps))

    libs = args.libs or LIBS
    t0 = time.time()

    # 1) unified pipeline per library + composite scoring to take top100
    top100 = {}
    for lib in libs:
        docked = run_lib_pipeline(lib, args.jobs, args.rerun, fpgen, active_fps, sim_top=args.sim_top)
        top100[lib] = select_top(docked, lib, args.top_n, fpgen, active_fps,
                                 w_sim=args.w_sim, w_dock=args.w_dock)
        out = os.path.join("results", lib, "loop1", "top100.sdf")
        write_sdf(top100[lib], out)
        logger.info("wrote %s (%d)", out, len(top100[lib]))

    # 2) combine 300 + Murcko clustering
    combined = []
    for lib in libs:
        combined.extend(top100[lib])
    cnt = murcko_count(combined)
    # sort by enrichment count descending, ties broken by better best_score
    ranked = sorted(cnt.items(), key=lambda kv: (-kv[1]["count"], kv[1]["best_score"]))
    top10 = ranked[:args.top_k]

    os.makedirs("results/round1", exist_ok=True)
    write_sdf(combined, os.path.join("results", "round1", "top300.sdf"))

    csv_path = os.path.join("results", "round1", "top10_scaffolds.csv")
    with open(csv_path, "w", encoding="utf-8-sig") as f:
        f.write("rank,scaffold,count,mean_docking_score,best_docking_score,mean_sim,class\n")
        for r, (smi, st) in enumerate(top10, 1):
            f.write("%d,%s,%d,%.3f,%.3f,%.3f,%s\n" % (
                r, smi, st["count"], st["mean_score"], st["best_score"], st["mean_sim"], st["class"]))

    svg_dir = os.path.join("results", "round1", "top10_scaffolds_svgs")
    os.makedirs(svg_dir, exist_ok=True)
    from rdkit.Chem.Draw import rdMolDraw2D
    for r, (smi, st) in enumerate(top10, 1):
        d = rdMolDraw2D.MolDraw2DSVG(280, 200)
        opts = d.drawOptions(); opts.bondLineWidth = 2
        rdMolDraw2D.PrepareAndDrawMolecule(d, Chem.MolFromSmiles(smi))
        d.FinishDrawing()
        with open(os.path.join(svg_dir, "scaffold_%02d.svg" % r), "w", encoding="utf-8") as f:
            f.write(d.GetDrawingText())

    total300 = len(combined)
    aryl_count = sum(st["count"] for s, st in cnt.items() if "glutarimide-phenyl" in st["class"])
    logger.info("=== Round 1 top %d hit scaffolds ===", args.top_k)
    for r, (smi, st) in enumerate(top10, 1):
        logger.info("  #%2d count=%3d best=%.2f mean_sim=%.2f [%s] %s",
                    r, st["count"], st["best_score"], st["mean_sim"], st["class"][:24], smi[:64])
    logger.info("glutarimide-phenyl share in the combined set: %d/%d = %.1f%%",
                aryl_count, total300, 100.0 * aryl_count / total300 if total300 else 0)
    logger.info("Round 1 total time %.1fs", time.time() - t0)
    print("ROUND1 DONE ->", csv_path)


if __name__ == "__main__":
    main()
