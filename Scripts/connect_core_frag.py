from rdkit import Chem
from rdkit.Chem import AllChem
import argparse
import concurrent.futures
import multiprocessing
import traceback
import os


def get_single_dummy_info(mol):
    dummy_idxs = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 0]
    if len(dummy_idxs) != 1:
        raise ValueError(f"Number of dummy atoms in molecule is not 1, but {len(dummy_idxs)}")
    d_idx = dummy_idxs[0]
    nbrs = [n.GetIdx() for n in mol.GetAtomWithIdx(d_idx).GetNeighbors()]
    if len(nbrs) != 1:
        raise ValueError("dummy atom must be connected to exactly one neighboring atom")
    n_idx = nbrs[0]
    btype = mol.GetBondBetweenAtoms(d_idx, n_idx).GetBondType()
    return d_idx, n_idx, btype


def remap_index(old_idx, removed_idxs_sorted):
    shift = sum(1 for r in removed_idxs_sorted if r < old_idx)
    return old_idx - shift


def connect_core_and_frag(core, frag):
    c_d, c_n, c_bt = get_single_dummy_info(core)
    f_d, f_n, f_bt = get_single_dummy_info(frag)
    combo = Chem.CombineMols(core, frag)
    rw = Chem.RWMol(combo)
    core_n_atoms = core.GetNumAtoms()
    c_d_g = c_d
    c_n_g = c_n
    f_d_g = f_d + core_n_atoms
    f_n_g = f_n + core_n_atoms
    for idx in sorted([c_d_g, f_d_g], reverse=True):
        rw.RemoveAtom(idx)
    removed_sorted = sorted([c_d_g, f_d_g])
    c_n_new = remap_index(c_n_g, removed_sorted)
    f_n_new = remap_index(f_n_g, removed_sorted)
    bond_type = f_bt if f_bt is not None else (c_bt if c_bt is not None else Chem.BondType.SINGLE)
    rw.AddBond(c_n_new, f_n_new, bond_type)
    new_mol = rw.GetMol()
    Chem.SanitizeMol(new_mol)
    return new_mol


def _worker_process(core_block, frag_block, index, seed, max_iters, core_name):
    """Run in a subprocess: rebuild molecules from MolBlocks, connect them, build
    3D coordinates, optimize, and return the MolBlock and name.

    Returns (True, out_molblock, mol_name) or (False, error_str, index).
    """
    try:
        core = Chem.MolFromMolBlock(core_block, sanitize=False)
        frag = Chem.MolFromMolBlock(frag_block, sanitize=False)
        if core is None or frag is None:
            raise ValueError("Cannot construct a molecule from the provided MolBlock")
        merged = connect_core_and_frag(core, frag)
        mol3d = Chem.AddHs(merged)
        params = AllChem.ETKDGv3()
        params.randomSeed = seed
        status = AllChem.EmbedMolecule(mol3d, params)
        if status != 0:
            params.useRandomCoords = True
            status = AllChem.EmbedMolecule(mol3d, params)
            if status != 0:
                raise RuntimeError("3D conformer generation failed")
        if AllChem.MMFFHasAllMoleculeParams(mol3d):
            AllChem.MMFFOptimizeMolecule(mol3d, maxIters=max_iters)
        else:
            AllChem.UFFOptimizeMolecule(mol3d, maxIters=max_iters)
        mol_out = Chem.RemoveHs(mol3d)
        out_block = Chem.MolToMolBlock(mol_out)
        frag_name = frag.GetProp("_Name") if frag.HasProp("_Name") else f"frag_{index}"
        mol_name = f"{core_name}_{frag_name}"
        return (True, out_block, mol_name)
    except Exception as e:
        tb = traceback.format_exc()
        return (False, f"{e}\n{tb}", index)


def run(core_path, frag_path, out_path, seed=2024, max_iters=500, workers=None):
    core_supplier = Chem.SDMolSupplier(core_path, removeHs=False)
    core_mol = next((m for m in core_supplier if m is not None), None)
    if core_mol is None:
        raise ValueError("No valid molecule read from core.sdf")
    frag_supplier = Chem.SDMolSupplier(frag_path, removeHs=False)
    frag_mols = [m for m in frag_supplier if m is not None]
    if not frag_mols:
        raise ValueError("No valid molecule read from frag.sdf")

    writer = Chem.SDWriter(out_path)
    ok_count = 0
    skip_count = 0
    dup_count = 0
    seen_smiles = set()
    core_name = core_mol.GetProp("_Name") if core_mol.HasProp("_Name") else "core"

    # Decide the number of concurrent workers: function argument first, then environment variable, finally CPU count
    if workers is None:
        workers_env = os.environ.get('CONNECT_CORE_FRAG_WORKERS')
        if workers_env:
            try:
                workers = int(workers_env)
            except Exception:
                workers = max(1, multiprocessing.cpu_count())
        else:
            workers = max(1, multiprocessing.cpu_count())

    # If the user specifies a single worker, use the original serial logic (avoiding process overhead and serialization issues)
    if workers == 1:
        for i, frag in enumerate(frag_mols, start=1):
            try:
                merged = connect_core_and_frag(core_mol, frag)
                # Deduplicate by SMILES: duplicate fragments in dummy.sdf would produce duplicate products
                smi = Chem.MolToSmiles(Chem.RemoveHs(merged))
                if smi in seen_smiles:
                    dup_count += 1
                    continue
                seen_smiles.add(smi)
                mol3d = Chem.AddHs(merged)
                params = AllChem.ETKDGv3()
                params.randomSeed = seed
                status = AllChem.EmbedMolecule(mol3d, params)
                if status != 0:
                    params.useRandomCoords = True
                    status = AllChem.EmbedMolecule(mol3d, params)
                    if status != 0:
                        raise RuntimeError("3D conformer generation failed")
                if AllChem.MMFFHasAllMoleculeParams(mol3d):
                    AllChem.MMFFOptimizeMolecule(mol3d, maxIters=max_iters)
                else:
                    AllChem.UFFOptimizeMolecule(mol3d, maxIters=max_iters)
                mol_out = Chem.RemoveHs(mol3d)
                frag_name = frag.GetProp("_Name") if frag.HasProp("_Name") else f"frag_{i}"
                mol_out.SetProp("_Name", f"{core_name}_{frag_name}")
                writer.write(mol_out)
                ok_count += 1
            except Exception as e:
                skip_count += 1
                print(f"[Skipped] frag #{i} processing failed: {e}")
    else:
        # Parallel path: serialize to MolBlock for cross-process transfer
        # Do SMILES deduplication first to reduce wasted 3D conformer generation overhead
        unique_items = []
        for i, frag in enumerate(frag_mols, start=1):
            try:
                smi = Chem.MolToSmiles(Chem.RemoveHs(connect_core_and_frag(core_mol, frag)))
            except Exception as e:
                skip_count += 1
                print(f"[Skipped] frag #{i} connection failed: {e}")
                continue
            if smi in seen_smiles:
                dup_count += 1
                continue
            seen_smiles.add(smi)
            unique_items.append((i, frag))
        frag_mols = [f for _, f in unique_items]

        core_block = Chem.MolToMolBlock(core_mol)
        frag_blocks = [(i, Chem.MolToMolBlock(f)) for i, f in enumerate(frag_mols, start=1)]

        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as exe:
            futures = [exe.submit(_worker_process, core_block, fb, idx, seed, max_iters, core_name)
                       for idx, fb in frag_blocks]
            for fut in concurrent.futures.as_completed(futures):
                res = fut.result()
                if not res:
                    skip_count += 1
                    print("[Skipped] subprocess returned an empty result")
                    continue
                success = res[0]
                if success:
                    out_block, mol_name = res[1], res[2]
                    try:
                        mol = Chem.MolFromMolBlock(out_block)
                        if mol is None:
                            raise ValueError("Cannot rebuild a molecule from the MolBlock returned by the subprocess")
                        mol.SetProp("_Name", mol_name)
                        writer.write(mol)
                        ok_count += 1
                    except Exception as e:
                        skip_count += 1
                        print(f"[Skipped] failed to write molecule: {e}")
                else:
                    err_msg = res[1]
                    idx = res[2] if len(res) > 2 else '?'
                    skip_count += 1
                    print(f"[Skipped] frag #{idx} processing failed: {err_msg}")

    writer.close()
    print(f"Done: wrote {ok_count} molecule(s), skipped {skip_count} molecule(s), deduplicated {dup_count} duplicate product(s).")
    print(f"Output file: {out_path}")


if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Connect core and fragment (dummy atom strategy)')
    p.add_argument('--core', required=True)
    p.add_argument('--frag', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--seed', type=int, default=42, help='Random seed (unified to 42 with lig_prep/pipeline)')
    p.add_argument('--max_iters', type=int, default=500)
    p.add_argument('--workers', type=int, default=None,
                   help='Number of parallel subprocesses; set to 1 to force serial execution; defaults to the CPU core count')
    args = p.parse_args()
    run(args.core, args.frag, args.out, args.seed, args.max_iters, args.workers)
