# -*- coding: utf-8 -*-
"""Round 1 / Round 2 骨架三维散点图。

以加权骨架排名公式的三个核心性质作为三个坐标轴，展示所有参与排名骨架
（count >= min_count）的分布，颜色编码加权总分（total_score），点大小编码
成员数 count：

    X = count          （富集度 / 骨架成员数，对数刻度）
    Y = mean_dock      （平均对接分，越负亲和力越强）
    Z = mean_sim       （与活性模板的平均 Tanimoto 相似度）
    color = total_score（加权总分 total = count_score + 2.0*dock_norm + 0.5*mean_sim）
    size  = count      （成员数）

输出 results/figures/scatter3d_round1.png / scatter3d_round2.png（300 dpi 出版级）。
"""
import os
import sys
import math
import logging

from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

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
OUT_DIR = os.path.join(ROOT, "results", "figures")

MIN_COUNT = 10
COUNT_DENOM = 400.0
COUNT_CAP = 0.5
W_DOCK = 2.0
W_SIM = 0.5


def load_mols(paths):
    mols = []
    for p in paths:
        if not os.path.exists(p):
            continue
        for m in Chem.SDMolSupplier(p, removeHs=False):
            if m is not None and m.HasProp("docking_score"):
                mols.append(m)
    return mols


def plot_scatter3d(name, ranked, out_path):
    """ranked: [(smi, st), ...] 已按 total 降序，st 含 count/mean_dock/mean_sim/total。"""
    counts = np.array([st["count"] for _, st in ranked], dtype=float)
    docks = np.array([st["mean_dock"] for _, st in ranked], dtype=float)
    sims = np.array([st["mean_sim"] for _, st in ranked], dtype=float)
    totals = np.array([st["total"] for _, st in ranked], dtype=float)

    n = len(ranked)
    logger.info("%s: 参与排名骨架 %d 个 (count 范围 %d~%d, total 范围 %.3f~%.3f)",
                name, n, int(counts.min()), int(counts.max()), totals.min(), totals.max())

    # X 轴：预计算 log10(count)，用线性轴避免 3D log 轴 bug。
    # 刻度必须放在真实对数位置 log10(值)，标签才与点位置严格对应；
    # 此前 "30"/"300" 被标在 1.5/2.5 处（10^1.5=32、10^2.5=316），属错位。
    lx = np.log10(counts)
    x_vals = [10, 20, 50, 100, 200, 500, 1000]
    x_ticks = [math.log10(v) for v in x_vals]
    x_labels = [str(v) for v in x_vals]

    # 点大小映射 count（归一化到 [28, 320]）
    cmin, cmax = counts.min(), counts.max()
    sizes = 28 + 292 * ((counts - cmin) / (cmax - cmin) if cmax > cmin else 0.0)

    # Y/Z 轴范围按真实数据 + padding，避免点被裁掉
    ylo, yhi = docks.min() - 1.0, docks.max() + 0.5
    zlo, zhi = sims.min() - 0.005, sims.max() + 0.005

    fig = plt.figure(figsize=(12, 11))
    ax = fig.add_subplot(111, projection="3d")

    sc = ax.scatter(
        lx, docks, sims,
        c=totals, cmap="viridis", s=sizes,
        alpha=0.82, edgecolors="k", linewidths=0.3,
        depthshade=True,
    )

    ax.set_xlim(0.9, 3.25)
    ax.set_ylim(ylo, yhi)
    ax.set_zlim(zlo, zhi)

    ax.set_xlabel("Member count", fontsize=16, labelpad=20, fontweight="bold")
    ax.set_ylabel("Mean docking score", fontsize=16, labelpad=20, fontweight="bold")
    ax.set_zlabel("Tanimoto similarity", fontsize=16, labelpad=16, fontweight="bold")

    ax.set_xticks(x_ticks)
    ax.set_xticklabels(x_labels)

    # Y/Z 轴用固定稀疏刻度：既避免密集刻度数字重叠，又便于与排序数据对照
    ax.set_yticks([-11, -9, -7, -5, -3])
    ax.set_zticks([0.34, 0.36, 0.38, 0.40, 0.42])

    ax.tick_params(labelsize=12)
    for lbl in ax.get_xticklabels() + ax.get_yticklabels() + ax.get_zticklabels():
        lbl.set_fontweight("bold")

    title = "Round 1" if name == "round1" else "Round 2"
    ax.set_title("%s scaffold landscape (n = %d)" % (title, n), fontsize=21, pad=22, fontweight="bold")

    cbar = fig.colorbar(sc, ax=ax, shrink=0.55, pad=0.14)
    cbar.set_label("Weighted total score", fontsize=15, fontweight="bold")
    cbar.ax.tick_params(labelsize=12)
    for lbl in cbar.ax.get_yticklabels():
        lbl.set_fontweight("bold")

    ax.view_init(elev=22, azim=-62)
    ax.dist = 12.0

    fig.subplots_adjust(left=0.0, right=0.95, top=0.88, bottom=0.0)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info("已保存 %s", out_path)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    _, active_fps, _ = ranking.load_active_fps(ACTIVE_SDF, fpgen)
    logger.info("活性模板 %d 个", len(active_fps))

    # round1
    r1_mols = load_mols([os.path.join("results", d, "loop1", "docked.sdf") for d in LIBS])
    r1 = ranking.weighted_scaffold_rank(
        r1_mols, fpgen, active_fps,
        min_count=MIN_COUNT, count_denom=COUNT_DENOM, count_cap=COUNT_CAP,
        w_dock=W_DOCK, w_sim=W_SIM, negative_only=True)
    plot_scatter3d("round1", r1, os.path.join(OUT_DIR, "scatter3d_round1.png"))

    # round2
    r2_mols = load_mols([os.path.join("results", "round2", "docked2_%s.sdf" % d) for d in LIBS])
    r2 = ranking.weighted_scaffold_rank(
        r2_mols, fpgen, active_fps,
        min_count=MIN_COUNT, count_denom=COUNT_DENOM, count_cap=COUNT_CAP,
        w_dock=W_DOCK, w_sim=W_SIM, negative_only=True)
    plot_scatter3d("round2", r2, os.path.join(OUT_DIR, "scatter3d_round2.png"))

    print("SCATTER3D DONE")


if __name__ == "__main__":
    main()
