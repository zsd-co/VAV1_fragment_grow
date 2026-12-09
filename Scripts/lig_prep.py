from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski, Crippen, QED, AllChem
import argparse
import copy
import logging
from multiprocessing import Pool, cpu_count
import os
from rdkit.Chem import rdmolops

logger = logging.getLogger(__name__)


def mol_to_block(mol):
    return Chem.MolToMolBlock(mol)


def block_to_mol(block):
    if block is None:
        return None
    try:
        return Chem.MolFromMolBlock(block, removeHs=False)
    except Exception:
        return None


def strip_salts_from_mol(mol, min_heavy_atoms: int = 3):
    """Remove salts / counterions from a molecule: keep the fragment with the
    most heavy atoms.

    - Decompose the molecule into fragments and select the one with the most
      heavy atoms (atomic num > 1) as the main fragment.
    - If the main fragment has fewer heavy atoms than `min_heavy_atoms`, return
      None (treated as having no valid organic fragment).
    Returns the processed `mol` (sanitized), or None.
    """
    if mol is None:
        return None
    try:
        frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
    except Exception as e:
        logger.warning("strip_salts: fragment decomposition failed, keeping the original molecule (%s)", e)
        return mol
    if not frags:
        return None

    def heavy_count(m):
        return sum(1 for a in m.GetAtoms() if a.GetAtomicNum() > 1)

    main = max(frags, key=heavy_count)
    if heavy_count(main) < min_heavy_atoms:
        return None

    # Try to sanitize the main fragment
    try:
        Chem.SanitizeMol(main)
    except Exception:
        try:
            Chem.SanitizeMol(main, Chem.SANITIZE_ALL ^ Chem.SANITIZE_KEKULIZE)
            logger.warning("strip_salts: sanitize partially failed (skipping kekulize), the main fragment has been kept")
        except Exception as e:
            logger.warning("strip_salts: main fragment sanitize failed, discarding this molecule (%s)", e)
            return None
    return main


def filter_library(input_path, output_path, top=1000,
                   min_mw=100.0, max_mw=200.0,
                   max_rot=3, max_hdon=3, max_hacc=3, max_h=6,
                   max_clogp_abs=3.0, max_rings=3):
    """Pre-filter the fragment library by QED/Lipinski thresholds (aligned with
    the paper: MW 100–200, rotB≤3, HBD≤3, HBA≤3, rings≤3, |cLogP|≤3.0), and
    take the top by descending QED."""
    supplier = Chem.SDMolSupplier(input_path, removeHs=False)
    filtered = []
    for mol in supplier:
        if mol is None:
            continue
        # Remove salts / counterions, keeping the main organic fragment
        mol = strip_salts_from_mol(mol)
        if mol is None:
            continue
        mw = Descriptors.MolWt(mol)
        if mw < min_mw or mw > max_mw:
            continue
        if Lipinski.NumRotatableBonds(mol) > max_rot:
            continue
        if Lipinski.NumHDonors(mol) > max_hdon:
            continue
        if Lipinski.NumHAcceptors(mol) > max_hacc:
            continue
        if Lipinski.NumHDonors(mol) + Lipinski.NumHAcceptors(mol) > max_h:
            continue
        clogp = Crippen.MolLogP(mol)
        if abs(clogp) > max_clogp_abs:
            continue
        if max_rings is not None and Lipinski.RingCount(mol) > max_rings:
            continue
        score = QED.default(mol)
        mol.SetProp('QED', "{:.4f}".format(score))
        filtered.append((mol, score))

    filtered.sort(key=lambda x: x[1], reverse=True)
    top_mols = [m for m, s in filtered[:top]]

    writer = Chem.SDWriter(output_path)
    for m in top_mols:
        writer.write(m)
    writer.close()
    return output_path


def _generate_3d_worker(args):
    block, seed, max_iters = args
    mol = block_to_mol(block)
    if mol is None:
        return None
    # Generate 3D only after removing salts
    mol = strip_salts_from_mol(mol)
    if mol is None:
        return None
    try:
        m3d = Chem.AddHs(mol)
        m3d.RemoveAllConformers()
        params = AllChem.ETKDGv3()
        params.randomSeed = seed
        ret = AllChem.EmbedMolecule(m3d, params)
        if ret != 0:
            return None
        try:
            if AllChem.MMFFHasAllMoleculeParams(m3d):
                AllChem.MMFFOptimizeMolecule(m3d, maxIters=max_iters)
            else:
                logger.debug("MMFF parameters missing, using UFF optimization instead")
                AllChem.UFFOptimizeMolecule(m3d, maxIters=max_iters)
        except Exception as e:
            logger.warning("Conformer optimization failed (keeping the unoptimized conformer): %s", e)
        m3d_no_h = Chem.RemoveHs(m3d)
        return mol_to_block(m3d_no_h)
    except Exception as e:
        logger.warning("3D conformer generation failed, skipping this molecule: %s", e)
        return None


def generate_3d_parallel(input_sdf, output_sdf, jobs=4, seed=42, max_iters=500):
    supplier = Chem.SDMolSupplier(input_sdf, removeHs=False)
    blocks = []
    for mol in supplier:
        if mol is None:
            continue
        blocks.append(mol_to_block(mol))

    writer = Chem.SDWriter(output_sdf)
    args_iter = ((b, seed, max_iters) for b in blocks)
    with Pool(processes=jobs) as p:
        for res in p.imap_unordered(_generate_3d_worker, args_iter, chunksize=8):
            if res:
                m = block_to_mol(res)
                if m is not None:
                    writer.write(m)
    writer.close()
    return output_sdf


def _replace_h_worker(block):
    mol = block_to_mol(block)
    if mol is None:
        return []
    results = []
    try:
        # Remove salts before hydrogen replacement to generate dummy atoms
        mol = strip_salts_from_mol(mol)
        if mol is None:
            return []
        mol_with_h = Chem.AddHs(mol, addCoords=True)
        for atom in mol_with_h.GetAtoms():
            if atom.GetAtomicNum() == 1:
                new_mol = copy.deepcopy(mol_with_h)
                new_mol.GetAtomWithIdx(atom.GetIdx()).SetAtomicNum(0)
                new_mol.GetAtomWithIdx(atom.GetIdx()).SetProp("dummyLabel", "*")
                results.append(mol_to_block(Chem.RemoveHs(new_mol)))
    except Exception as e:
        logger.warning("dummy replacement failed, skipping this molecule: %s", e)
        return []
    return results


def add_frag_dummy_parallel(input_sdf, output_sdf, jobs=4):
    supplier = Chem.SDMolSupplier(input_sdf, removeHs=False)
    blocks = []
    for mol in supplier:
        if mol is None:
            continue
        blocks.append(mol_to_block(mol))

    writer = Chem.SDWriter(output_sdf)
    with Pool(processes=jobs) as p:
        for res_list in p.imap_unordered(_replace_h_worker, blocks, chunksize=8):
            for res in res_list:
                m = block_to_mol(res)
                if m is not None:
                    writer.write(m)
    writer.close()
    return output_sdf


def ensure_dir(path):
    d = os.path.dirname(path)
    if d and not os.path.exists(d):
        os.makedirs(d, exist_ok=True)


def main():
    p = argparse.ArgumentParser(description='Pipeline: filter -> 3D generate -> add dummy H')
    p.add_argument('--input', '-i', required=True, help='Input SDF path')
    p.add_argument('--out-dir', '-d', default='pipeline_out', help='Output directory')
    p.add_argument('--jobs', '-j', type=int, default=max(1, cpu_count()-1), help='Parallel jobs')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--max-iters', type=int, default=500)
    p.add_argument('--top', type=int, default=1000)
    # Default thresholds align with the paper's QED/Lipinski pre-filter: MW 100–200, rotB≤3, HBD≤3, HBA≤3,
    # rings≤3, |cLogP|≤3.0 (max-h is an additional loose upper bound on HBD+HBA, default 6 means inactive)
    p.add_argument('--min-mw', type=float, default=100.0)
    p.add_argument('--max-mw', type=float, default=200.0)
    p.add_argument('--max-rot', type=int, default=3)
    p.add_argument('--max-hdon', type=int, default=3)
    p.add_argument('--max-hacc', type=int, default=3)
    p.add_argument('--max-h', type=int, default=6,
                   help='HBD+HBA upper bound (additional loose filter, default 6 is equivalent to no limit)')
    p.add_argument('--max-rings', type=int, default=3)
    p.add_argument('--max-clogp-abs', type=float, default=3.0)
    p.add_argument('--stages', type=str, default='all',
                   help="Stages to run: comma separated from ['filter','3d','dummy'] or 'all'")
    args = p.parse_args()

    stages = args.stages.split(',') if args.stages != 'all' else ['filter', '3d', 'dummy']
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)

    filtered_sdf = os.path.join(out_dir, 'filtered.sdf')
    sdf_3d = os.path.join(out_dir, '3d.sdf')
    sdf_dummy = os.path.join(out_dir, 'dummy.sdf')

    if 'filter' in stages:
        print('Running filter stage...')
        filter_library(args.input, filtered_sdf, args.top,
                       args.min_mw, args.max_mw,
                       args.max_rot, args.max_hdon, args.max_hacc, args.max_h,
                       args.max_clogp_abs, args.max_rings)
        print('Filter finished ->', filtered_sdf)

    if '3d' in stages:
        src = filtered_sdf if os.path.exists(filtered_sdf) else args.input
        print('Running 3D generation on', src)
        generate_3d_parallel(src, sdf_3d, jobs=args.jobs, seed=args.seed, max_iters=args.max_iters)
        print('3D generation finished ->', sdf_3d)

    if 'dummy' in stages:
        src = sdf_3d if os.path.exists(sdf_3d) else (filtered_sdf if os.path.exists(filtered_sdf) else args.input)
        print('Running add-frag-dummy on', src)
        add_frag_dummy_parallel(src, sdf_dummy, jobs=args.jobs)
        print('Dummy replacement finished ->', sdf_dummy)


if __name__ == '__main__':
    main()
