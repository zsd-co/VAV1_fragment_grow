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
        raise ValueError(f"分子中dummy atom数量不是1，而是{len(dummy_idxs)}")
    d_idx = dummy_idxs[0]
    nbrs = [n.GetIdx() for n in mol.GetAtomWithIdx(d_idx).GetNeighbors()]
    if len(nbrs) != 1:
        raise ValueError("dummy atom必须且只能连接一个邻接原子")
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
    """在子进程中执行：从 MolBlock 重建分子、连接、构建 3D、优化并返回 MolBlock 与名称。

    返回 (True, out_molblock, mol_name) 或 (False, error_str, index)
    """
    try:
        core = Chem.MolFromMolBlock(core_block, sanitize=False)
        frag = Chem.MolFromMolBlock(frag_block, sanitize=False)
        if core is None or frag is None:
            raise ValueError("无法从传入的 MolBlock 构造分子")
        merged = connect_core_and_frag(core, frag)
        mol3d = Chem.AddHs(merged)
        params = AllChem.ETKDGv3()
        params.randomSeed = seed
        status = AllChem.EmbedMolecule(mol3d, params)
        if status != 0:
            params.useRandomCoords = True
            status = AllChem.EmbedMolecule(mol3d, params)
            if status != 0:
                raise RuntimeError("3D构象生成失败")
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
        raise ValueError("core.sdf中未读取到有效分子")
    frag_supplier = Chem.SDMolSupplier(frag_path, removeHs=False)
    frag_mols = [m for m in frag_supplier if m is not None]
    if not frag_mols:
        raise ValueError("frag.sdf中未读取到有效分子")

    writer = Chem.SDWriter(out_path)
    ok_count = 0
    skip_count = 0
    dup_count = 0
    seen_smiles = set()
    core_name = core_mol.GetProp("_Name") if core_mol.HasProp("_Name") else "core"

    # 决定并发 worker 数量：函数参数优先，其次环境变量，最后 CPU 数
    if workers is None:
        workers_env = os.environ.get('CONNECT_CORE_FRAG_WORKERS')
        if workers_env:
            try:
                workers = int(workers_env)
            except Exception:
                workers = max(1, multiprocessing.cpu_count())
        else:
            workers = max(1, multiprocessing.cpu_count())

    # 如果用户指定单 worker，使用原来的串行逻辑（避免进程开销与串行问题）
    if workers == 1:
        for i, frag in enumerate(frag_mols, start=1):
            try:
                merged = connect_core_and_frag(core_mol, frag)
                # 按 SMILES 去重：dummy.sdf 中的重复片段会生成重复产物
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
                        raise RuntimeError("3D构象生成失败")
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
                print(f"[跳过] 第{i}个frag处理失败: {e}")
    else:
        # 并行路径：序列化为 MolBlock 以便跨进程传递
        # 先做 SMILES 去重，减少无效的 3D 构象生成开销
        unique_items = []
        for i, frag in enumerate(frag_mols, start=1):
            try:
                smi = Chem.MolToSmiles(Chem.RemoveHs(connect_core_and_frag(core_mol, frag)))
            except Exception as e:
                skip_count += 1
                print(f"[跳过] 第{i}个frag连接失败: {e}")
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
                    print("[跳过] 子进程返回空结果")
                    continue
                success = res[0]
                if success:
                    out_block, mol_name = res[1], res[2]
                    try:
                        mol = Chem.MolFromMolBlock(out_block)
                        if mol is None:
                            raise ValueError("无法从子进程返回的 MolBlock 重建分子")
                        mol.SetProp("_Name", mol_name)
                        writer.write(mol)
                        ok_count += 1
                    except Exception as e:
                        skip_count += 1
                        print(f"[跳过] 写入分子失败: {e}")
                else:
                    err_msg = res[1]
                    idx = res[2] if len(res) > 2 else '?'
                    skip_count += 1
                    print(f"[跳过] 第{idx}个frag处理失败: {err_msg}")

    writer.close()
    print(f"完成：成功写出 {ok_count} 个分子，跳过 {skip_count} 个分子，去重 {dup_count} 个重复产物。")
    print(f"输出文件: {out_path}")


if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Connect core and fragment (dummy atom strategy)')
    p.add_argument('--core', required=True)
    p.add_argument('--frag', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--seed', type=int, default=42, help='随机种子（与 lig_prep/pipeline 统一为 42）')
    p.add_argument('--max_iters', type=int, default=500)
    p.add_argument('--workers', type=int, default=None,
                   help='并行子进程数量；设置为1可强制串行执行；默认使用 CPU 核心数')
    args = p.parse_args()
    run(args.core, args.frag, args.out, args.seed, args.max_iters, args.workers)
