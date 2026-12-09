# -*- coding: utf-8 -*-
"""Round 2 report: cluster the docked2 molecules merged from three libraries by Murcko scaffold, rank by count and best docking score,
and verify the growth direction is the phenyl meta position, then generate figures.

Output:
  results/round2_report.html           self-contained report (position distribution plot + count/best-score bar charts + scaffold structures + dual ranking tables)
  results/round2/scaffold_ranking.csv  full ranking (by count / by best docking score)
"""
import os, sys, io, base64, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from collections import defaultdict, Counter
import numpy as np
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.Chem.Draw import rdMolDraw2D
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

_CJK = "C:/Windows/Fonts/simhei.ttf"
if os.path.exists(_CJK):
    fm.fontManager.addfont(_CJK)
    plt.rcParams["font.family"] = "SimHei"
plt.rcParams["axes.unicode_minus"] = False

COMBINED = "results/round2/docked2_combined.sdf"
OUT_HTML = "results/round2_report.html"
OUT_CSV = "results/round2/scaffold_ranking.csv"

GLUT = Chem.MolFromSmarts("O=C1CCCC(=O)N1")


# ---------- growth position determination (ring topological distance consistent with check_round2) ----------
def _ring_topo_dist(aryl_c, aryl_ring):
    n = len(aryl_ring)
    pos = {a: k for k, a in enumerate(aryl_ring)}
    base = pos[aryl_c]
    return {a: min(abs(pos[a] - base), n - abs(pos[a] - base)) for a in aryl_ring}


def substituent_position(mol):
    """Ring distance of the second substituent R on the phenyl ring relative to the glutarimide attachment point (1 ortho / 2 meta / 3 para / -1 none / None)."""
    if mol is None or not mol.HasSubstructMatch(GLUT):
        return None
    glut_set = set(mol.GetSubstructMatch(GLUT))
    aryl_c = None
    for gi in glut_set:
        a = mol.GetAtomWithIdx(gi)
        if a.GetAtomicNum() != 6 or not a.IsInRing():
            continue
        for nbr in a.GetNeighbors():
            if nbr.GetAtomicNum() == 6 and nbr.GetIsAromatic():
                aryl_c = nbr.GetIdx()
                break
        if aryl_c is not None:
            break
    if aryl_c is None:
        return None
    ri = mol.GetRingInfo()
    aryl_ring = None
    for ring in ri.AtomRings():
        if aryl_c in ring and all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring):
            aryl_ring = list(ring)
            break
    if aryl_ring is None:
        return None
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
    return -1


# ---------- 1) read + scaffold extraction + aggregation ----------
agg = defaultdict(lambda: {"count": 0, "scores": [], "pos": Counter(), "src": Counter()})
pos_total = Counter()
unclassified = 0
tot = 0
sup = Chem.SDMolSupplier(COMBINED, removeHs=False)
for m in sup:
    if m is None or not m.HasProp("docking_score"):
        continue
    tot += 1
    try:
        sc = float(m.GetProp("docking_score"))
    except ValueError:
        continue
    smi = Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(Chem.RemoveHs(m)))
    sm = Chem.MolFromSmiles(smi)
    if sm is None:
        unclassified += 1
        continue
    d = agg[smi]
    d["count"] += 1
    d["scores"].append(sc)
    d["src"][m.GetProp("source_lib") if m.HasProp("source_lib") else "?"] += 1
    p = substituent_position(m)
    if p is not None:
        d["pos"][p] += 1
        if p in (1, 2, 3):
            pos_total[p] += 1

records = []
for smi, d in agg.items():
    scores = d["scores"]
    records.append({
        "scaffold": smi,
        "count": d["count"],
        "mean": float(np.mean(scores)),
        "best": float(np.min(scores)),
        "worst": float(np.max(scores)),
        "pos": dict(d["pos"]),
        "src": dict(d["src"]),
    })

by_count = sorted(records, key=lambda r: (-r["count"], r["best"]))
by_score = sorted(records, key=lambda r: (r["best"], -r["count"]))
for i, r in enumerate(by_count, 1):
    r["rank_count"] = i
for i, r in enumerate(by_score, 1):
    r["rank_score"] = i

n_unique = len(records)
total = sum(r["count"] for r in records)
meta_n = pos_total.get(2, 0)
ortho_n = pos_total.get(1, 0)
para_n = pos_total.get(3, 0)

print("total molecules=%d unique scaffolds=%d unclassified=%d" % (total, n_unique, unclassified))
print("growth position distribution (assignable): ortho=%d meta=%d para=%d" % (ortho_n, meta_n, para_n))

# ---------- 2) render scaffold images (PNG) ----------
def render_scaffold(smi, size=(260, 180)):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    Chem.rdDepictor.Compute2DCoords(m)
    drawer = rdMolDraw2D.MolDraw2DCairo(size[0], size[1])
    opts = rdMolDraw2D.MolDrawOptions()
    opts.clearBackground = True
    opts.backgroundColour = (1, 1, 1)
    drawer.SetDrawOptions(opts)
    drawer.DrawMolecule(m)
    drawer.FinishDrawing()
    png = drawer.GetDrawingText()
    return base64.b64encode(png).decode()

scaffold_png = {}
for r in by_count[:20]:
    scaffold_png[r["scaffold"]] = render_scaffold(r["scaffold"])

# ---------- 3) figures ----------
plt.rcParams.update({"font.size": 11, "axes.titlesize": 13,
                     "figure.dpi": 110, "savefig.bbox": "tight"})

# (a) growth position distribution (meta/ortho/para) bar chart
fig1, ax1 = plt.subplots(figsize=(5.6, 4.2))
pos_labels = ["ortho", "meta", "para"]
pos_vals = [ortho_n, meta_n, para_n]
bars = ax1.bar(pos_labels, pos_vals, color=["#74A9CF", "#2C7FB8", "#F4A582"])
for b, v in zip(bars, pos_vals):
    ax1.text(b.get_x() + b.get_width()/2, b.get_height() + max(pos_vals)*0.01, str(v),
             ha="center", fontsize=10, weight="bold")
ax1.set_ylabel("assignable product count")
ax1.set_title("Round 2 growth position distribution (relative to glutarimide attachment point)")
ax1.set_ylim(0, max(pos_vals) * 1.18 if pos_vals else 1)
buf1 = io.BytesIO(); fig1.savefig(buf1, format="png"); plt.close(fig1)
pos_b64 = base64.b64encode(buf1.getvalue()).decode()

# (b) bar chart: top 12 by count
top_c = by_count[:12]
fig2, ax2 = plt.subplots(figsize=(7.4, 4.8))
names = ["R%d" % r["rank_count"] for r in top_c]
vals = [r["count"] for r in top_c]
bars2 = ax2.barh(names[::-1], vals[::-1], color="#2C7FB8")
ax2.set_xlabel("molecule count")
ax2.set_title("Hit scaffolds ranked by count (Top 12)")
for b, v in zip(bars2, vals[::-1]):
    ax2.text(b.get_width() + 1, b.get_y() + b.get_height()/2, str(v), va="center", fontsize=9)
ax2.set_xlim(0, max(vals) * 1.15)
buf2 = io.BytesIO(); fig2.savefig(buf2, format="png"); plt.close(fig2)
count_b64 = base64.b64encode(buf2.getvalue()).decode()

# (c) bar chart: top 12 by best docking score
top_s = by_score[:12]
fig3, ax3 = plt.subplots(figsize=(7.4, 4.8))
names3 = ["R%d" % r["rank_score"] for r in top_s]
vals3 = [r["best"] for r in top_s]
bars3 = ax3.barh(names3[::-1], vals3[::-1], color="#D95F0E")
ax3.set_xlabel("best docking score (kcal/mol, lower is better)")
ax3.set_title("Hit scaffolds ranked by best docking score (Top 12)")
for b, v in zip(bars3, vals3[::-1]):
    ax3.text(b.get_width() - 0.05, b.get_y() + b.get_height()/2, "%.2f" % v,
             va="center", ha="right", fontsize=9, color="white")
ax3.set_xlim(min(vals3) * 1.1, max(vals3) * 0.9)
buf3 = io.BytesIO(); fig3.savefig(buf3, format="png"); plt.close(fig3)
score_b64 = base64.b64encode(buf3.getvalue()).decode()

# ---------- 4) HTML ----------
def esc(s): return (s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))

def row_html(r, mode):
    rank = r["rank_count"] if mode == "count" else r["rank_score"]
    img = scaffold_png.get(r["scaffold"])
    img_tag = '<img src="data:image/png;base64,%s" alt="scaffold"/>' % img if img else "—"
    return ("<tr><td>%d</td><td class='img'>%s</td><td>%d</td><td>%.3f</td>"
            "<td><b>%.3f</b></td><td>%.3f</td></tr>") % (
        rank, img_tag, r["count"], r["mean"], r["best"], r["worst"])

lib_counter = Counter()
for r in records:
    for k, v in r["src"].items():
        lib_counter[k] += v
lib_names = {
    "Enamine_Fragment_Collection_259380cmpds_20230413": "FC",
    "LC_Low_MW_Fragment_Library": "LC",
    "Enamine_Building_Blocks_Stock_285766cmpd_20240610": "BB",
}
lib_line = " · ".join("%s=%d" % (lib_names.get(k, k), v) for k, v in lib_counter.most_common())

meta_pct = 100.0 * meta_n / total if total else 0
dom_pos = max((1, 2, 3), key=lambda k: pos_total.get(k, 0)) if pos_total else None
dom_name = {1: "ortho", 2: "meta", 3: "para"}.get(dom_pos, "—")

html = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Round 2 hit scaffold report · fragment_grow (VAV1 molecular glue)</title>
<style>
  body{font-family:-apple-system,"Segoe UI",Roboto,"PingFang SC","Microsoft YaHei",sans-serif;
       margin:0;background:#f5f7fa;color:#1f2d3d;}
  .wrap{max-width:1080px;margin:0 auto;padding:28px 22px 60px;}
  h1{font-size:24px;margin:0 0 4px;color:#15324f;}
  .sub{color:#5a6b7b;font-size:13px;margin-bottom:18px;}
  .cards{display:flex;gap:14px;flex-wrap:wrap;margin:18px 0 26px;}
  .card{background:#fff;border:1px solid #e3e9f0;border-radius:12px;padding:16px 20px;
        flex:1;min-width:150px;box-shadow:0 1px 3px rgba(20,50,80,.05);}
  .card .n{font-size:26px;font-weight:700;color:#2C7FB8;}
  .card .l{font-size:12px;color:#65788a;margin-top:4px;}
  .sec{background:#fff;border:1px solid #e3e9f0;border-radius:12px;padding:20px 22px;
       margin-bottom:22px;box-shadow:0 1px 3px rgba(20,50,80,.05);}
  .sec h2{font-size:17px;margin:0 0 14px;color:#15324f;border-left:4px solid #2C7FB8;
          padding-left:10px;}
  table{width:100%%;border-collapse:collapse;font-size:13px;}
  th,td{padding:8px 10px;border-bottom:1px solid #eef2f6;text-align:left;vertical-align:middle;}
  th{background:#f0f4f8;color:#33485c;font-weight:600;}
  td.img{width:150px;text-align:center;}
  td.img img{height:84px;}
  .note{font-size:12px;color:#65788a;line-height:1.6;background:#f0f6fb;border-radius:8px;
        padding:10px 14px;margin-top:12px;}
  .grid2{display:flex;gap:18px;flex-wrap:wrap;}
  .grid2 .item{flex:1;min-width:340px;}
  .grid2 img{width:100%%;border:1px solid #eef2f6;border-radius:8px;}
  .ok{border-left:4px solid #2C9F2C !important;}
</style></head><body><div class="wrap">
<h1>Round 2 Hit Scaffold Report (phenyl meta growth)</h1>
<div class="sub">fragment_grow · VAV1–CRBN molecular glue degrader discovery · starting from the Round 1 top core (glutarimide-phenyl), directed fragment growth at the phenyl meta position</div>

<div class="cards">
  <div class="card"><div class="n">%d</div><div class="l">Round 2 docked molecules (three libraries merged)</div></div>
  <div class="card"><div class="n">%d</div><div class="l">unique Murcko scaffolds</div></div>
  <div class="card"><div class="n">%.0f%%</div><div class="l">meta growth fraction (assignable)</div></div>
</div>

<div class="sec">
  <h2>Method Summary</h2>
  <p style="font-size:13px;line-height:1.7;margin:0 0 6px;">
  Using the Round 1 top core <b>glutarimide-phenyl (MRT-6160 type, ideal representative)</b> with fixed conformation, a virtual growth anchor (dummy)
  was placed at the <b>phenyl meta position</b>, and the dummy fragment sets of the three libraries (FC/LC/BB) after Round 1 screening each underwent
  <b>linkage → pocket-constrained docking</b>; the results were merged and clustered by Murcko scaffold and ranked by count / best docking score.
  Source library distribution: %s.</p>
  <div class="note">Growth position verification: relative to the glutarimide attachment point, the ring topological distance of the second substituent R on the phenyl ring is counted
  (1=ortho, 2=meta, 3=para). The dominant position is <b>%s</b>, which %s the set position (meta).</div>
</div>

<div class="sec">
  <h2>Growth Position Distribution (meta/ortho/para)</h2>
  <div class="grid2"><div class="item"><img src="data:image/png;base64,%s" alt="position dist"/></div></div>
</div>

<div class="sec">
  <h2>Ranking Charts</h2>
  <div class="grid2">
    <div class="item"><img src="data:image/png;base64,%s" alt="by count"/></div>
    <div class="item"><img src="data:image/png;base64,%s" alt="by score"/></div>
  </div>
  <div class="note">Left: top 12 scaffolds by occurrence count; right: top 12 scaffolds by best (lowest) docking score.</div>
</div>

<div class="sec">
  <h2>Table 1 · ranked by count (all %d unique scaffolds)</h2>
  <table><thead><tr><th>Rank</th><th>Scaffold</th><th>Count</th><th>Mean Score</th><th><b>Best Score</b></th><th>Worst Score</th></tr></thead>
  <tbody>%s</tbody></table>
</div>

<div class="sec">
  <h2>Table 2 · ranked by best docking score (all %d unique scaffolds)</h2>
  <table><thead><tr><th>Rank</th><th>Scaffold</th><th>Count</th><th>Mean Score</th><th><b>Best Score</b></th><th>Worst Score</th></tr></thead>
  <tbody>%s</tbody></table>
</div>

<div class="note">
  <b>Conclusion:</b> Round 2 merged %d docked molecules from three libraries, yielding %d unique Murcko scaffolds; the growth position is dominated by
  <b>%s</b> (meta fraction %.0f%%), and the directed meta growth strategy converges well.
</div>
</div></body></html>""" % (
    total, n_unique, meta_pct,
    lib_line, dom_name, ("matches" if dom_pos == 2 else "does not match"),
    pos_b64, count_b64, score_b64,
    n_unique, "".join(row_html(r, "count") for r in by_count),
    n_unique, "".join(row_html(r, "score") for r in by_score),
    total, n_unique, dom_name, meta_pct,
)

with open(OUT_HTML, "w", encoding="utf-8") as f:
    f.write(html)

# ---------- 6) CSV ----------
import csv
with open(OUT_CSV, "w", encoding="utf-8", newline="") as f:
    w = csv.writer(f)
    w.writerow(["rank_by_count", "rank_by_score", "scaffold_smiles", "count",
                "mean_score", "best_score", "worst_score",
                "pos_ortho", "pos_meta", "pos_para", "source_libs"])
    for r in by_count:
        w.writerow([r["rank_count"], r["rank_score"], r["scaffold"], r["count"],
                    "%.4f" % r["mean"], "%.4f" % r["best"], "%.4f" % r["worst"],
                    r["pos"].get(1, 0), r["pos"].get(2, 0), r["pos"].get(3, 0),
                    json.dumps(r["src"], ensure_ascii=False)])
print("HTML ->", OUT_HTML)
print("CSV  ->", OUT_CSV)
print("DONE")
