# -*- coding: utf-8 -*-
"""加权骨架排名公式的权重敏感性分析。

对 round1 / round2 的所有负分分子，把加权总分公式
    total = count_score + w_dock * dock_norm + w_sim * mean_sim
    count_score = min(count / count_denom, count_cap)，门槛 min_count
中的各参数分别做 ±20% 扰动，评估 top5 / top10 排名的稳定性。

指标：
  top5_jaccard / top10_jaccard —— baseline topK 与扰动 topK 的重叠率（交集/K）
  top1_same                    —— 榜首是否保持不变
  baseline_top1_new_rank       —— baseline 榜首在扰动后的新名次
  avg_rank_shift_top10         —— baseline top10 在扰动后的平均名次偏移

输出 results/sensitivity/sensitivity_round1.csv / sensitivity_round2.csv
"""
import os
import sys
import csv
import logging

from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "Scripts"))
os.chdir(ROOT)

import ranking

ACTIVE_SDF = "lig/active.sdf"
LIBS = [
    "Enamine_Fragment_Collection_259380cmpds_20230413",
    "LC_Low_MW_Fragment_Library",
    "Enamine_Building_Blocks_Stock_285766cmpd_20240610",
]
OUT_DIR = os.path.join(ROOT, "results", "sensitivity")

# 当前固化参数（baseline）
BASE = dict(min_count=10, count_denom=400.0, count_cap=0.5, w_dock=2.0, w_sim=0.5)


def perturbations():
    """返回 [(label, 参数字典), ...]，含 baseline、单参数 ±20%、全参数 ±20% 组合。"""
    return [
        ("baseline", dict(BASE)),
        ("w_dock 1.6 (-20%)", dict(BASE, w_dock=1.6)),
        ("w_dock 2.4 (+20%)", dict(BASE, w_dock=2.4)),
        ("w_sim 0.4 (-20%)", dict(BASE, w_sim=0.4)),
        ("w_sim 0.6 (+20%)", dict(BASE, w_sim=0.6)),
        ("denom 320 (-20%)", dict(BASE, count_denom=320.0)),
        ("denom 480 (+20%)", dict(BASE, count_denom=480.0)),
        ("cap 0.4 (-20%)", dict(BASE, count_cap=0.4)),
        ("cap 0.6 (+20%)", dict(BASE, count_cap=0.6)),
        ("min_count 8 (-20%)", dict(BASE, min_count=8)),
        ("min_count 12 (+20%)", dict(BASE, min_count=12)),
        ("all -20%", dict(min_count=8, count_denom=320.0, count_cap=0.4,
                          w_dock=1.6, w_sim=0.4)),
        ("all +20%", dict(min_count=12, count_denom=480.0, count_cap=0.6,
                          w_dock=2.4, w_sim=0.6)),
    ]


def load_mols(paths):
    mols = []
    for p in paths:
        if not os.path.exists(p):
            continue
        for m in Chem.SDMolSupplier(p, removeHs=False):
            if m is not None and m.HasProp("docking_score"):
                mols.append(m)
    return mols


def preprocess(mols, fpgen, active_fps):
    """对负分分子一次性算 (去手性 Murcko 骨架, 对接分, 平均相似度)。"""
    entries = []
    for m in mols:
        if m is None or not m.HasProp("docking_score"):
            continue
        try:
            dock = float(m.GetProp("docking_score"))
        except ValueError:
            continue
        if dock >= 0:  # negative_only
            continue
        if m.HasProp("mean_sim_active"):
            try:
                sim = float(m.GetProp("mean_sim_active"))
            except ValueError:
                sim = ranking.mean_sim_to_active(m, fpgen, active_fps)
        else:
            sim = ranking.mean_sim_to_active(m, fpgen, active_fps)
        entries.append((ranking.murcko_scaffold_key(m), dock, sim))
    return entries


def rank(entries, p):
    """复现 weighted_scaffold_rank 的排序逻辑（entries 已预处理，纯计算）。"""
    cnt = {}
    for smi, dock, sim in entries:
        st = cnt.setdefault(smi, {"count": 0, "docks": [], "sims": []})
        st["count"] += 1
        st["docks"].append(dock)
        st["sims"].append(sim)
    for smi, st in cnt.items():
        st["mean_dock"] = sum(st["docks"]) / len(st["docks"])
        st["mean_sim"] = sum(st["sims"]) / len(st["sims"])

    items = list(cnt.items())
    dock_norms = ranking._minmax([st["mean_dock"] for _, st in items], higher_better=False)
    for (smi, st), dn in zip(items, dock_norms):
        st["dock_norm"] = dn
        st["count_score"] = min(st["count"] / p["count_denom"], p["count_cap"])
        st["total"] = st["count_score"] + p["w_dock"] * st["dock_norm"] + p["w_sim"] * st["mean_sim"]

    ranked = [(smi, st) for smi, st in items if st["count"] >= p["min_count"]]
    ranked.sort(key=lambda kv: (-kv[1]["total"], -kv[1]["count"]))
    return ranked


def analyze(name, entries):
    base_rank = rank(entries, BASE)
    base_top5 = [smi for smi, _ in base_rank[:5]]
    base_top10 = [smi for smi, _ in base_rank[:10]]
    base_top1 = base_top5[0]
    base_order = {smi: i for i, (smi, _) in enumerate(base_rank)}

    print("=" * 72)
    print("ROUND %s | baseline 参与排名骨架数 = %d | 聚类骨架总数 = %d"
          % (name, len(base_rank), len(base_order)))
    print("-" * 72)
    print("baseline top5:")
    for i, (smi, st) in enumerate(base_rank[:5], 1):
        print("  #%d count=%4d mean_dock=%7.2f total=%.3f  %s"
              % (i, st["count"], st["mean_dock"], st["total"], smi[:68]))

    rows = []
    print("-" * 72)
    print("%-22s %8s %9s %8s %10s %10s"
          % ("perturbation", "top5", "top10", "top1同", "原榜首新名", "avg偏移"))
    for label, p in perturbations():
        r = rank(entries, p)
        top5 = [smi for smi, _ in r[:5]]
        top10 = [smi for smi, _ in r[:10]]
        jac5 = len(set(base_top5) & set(top5)) / 5.0
        jac10 = len(set(base_top10) & set(top10)) / 10.0
        top1_same = (top5[0] == base_top1)
        new_rank_of_top1 = next((i for i, (smi, _) in enumerate(r, 1) if smi == base_top1), None)
        perturb_order = {smi: i for i, (smi, _) in enumerate(r, 1)}
        offsets = [abs(perturb_order[smi] - (base_order[smi] + 1))
                   for smi in base_top10 if smi in perturb_order]
        avg_offset = sum(offsets) / len(offsets) if offsets else float("nan")
        rows.append([label, "%.2f" % jac5, "%.2f" % jac10,
                     int(top1_same), new_rank_of_top1, "%.2f" % avg_offset])
        print("%-22s %8.2f %9.2f %8s %10s %10.2f"
              % (label, jac5, jac10, "是" if top1_same else "否",
                 new_rank_of_top1, avg_offset))

    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, "sensitivity_%s.csv" % name)
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["perturbation", "top5_jaccard", "top10_jaccard", "top1_same",
                    "baseline_top1_new_rank", "avg_rank_shift_top10"])
        w.writerows(rows)
    print("结果已写入 %s" % out)
    print()


def main():
    fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    _, active_fps, _ = ranking.load_active_fps(ACTIVE_SDF, fpgen)
    logger.info("活性模板 %d 个", len(active_fps))

    logger.info("预处理 round1 负分分子...")
    r1_mols = load_mols([os.path.join("results", d, "loop1", "docked.sdf") for d in LIBS])
    r1_entries = preprocess(r1_mols, fpgen, active_fps)
    logger.info("round1 负分分子 %d 个", len(r1_entries))

    logger.info("预处理 round2 负分分子...")
    r2_mols = load_mols([os.path.join("results", "round2", "docked2_%s.sdf" % d) for d in LIBS])
    r2_entries = preprocess(r2_mols, fpgen, active_fps)
    logger.info("round2 负分分子 %d 个", len(r2_entries))

    analyze("round1", r1_entries)
    analyze("round2", r2_entries)
    print("SENSITIVITY ANALYSIS DONE")


if __name__ == "__main__":
    main()
