# Fragment-Growth Discovery of VAV1 Molecular Glue Degraders

Structure-guided, two-round directed fragment growth for the *de novo* design of
VAV1 molecular glue degraders, starting from the CRBN-binding glutarimide
pharmacophore.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## Overview

Molecular glue degraders induce proximity between a target protein and an E3
ligase, driving target ubiquitination and proteasomal degradation. This
repository implements an automated fragment-growth pipeline that grows a
CRBN-binding glutarimide fragment into VAV1-targeting degraders, guided by the
VAV1–CRBN ternary co-crystal structure (PDB **9NFR**).

The workflow performs **two rounds of directed fragment growth**, using the
"Dummy Atom Scoring & Automatic Selection" scheme: a dummy hydrogen atom is
placed on the growing vector, three-dimensional grid points are sampled to
select the optimal growth direction, and the glutarimide pharmacophore is kept
anchored to the co-crystallized ligand pose throughout.

## Background

- **Target:** VAV1 (a Rho-family guanine-nucleotide exchange factor implicated
  in T/B-cell receptor signalling; an emerging oncology target).
- **E3 ligase:** Cereblon (CRBN).
- **Pharmacophore:** glutarimide, the canonical CRBN-binding warhead
  (SMARTS `O=C1CCCC(=O)N1`), shared with known molecular glue degraders such as
  MRT-6160.
- **Structural template:** PDB 9NFR, the VAV1–CRBN ternary complex.

## Method

### Two-round fragment growth

1. **Library pre-filtering.** Three commercially available fragment/building-block
   libraries (see [Data sources](#data-sources)) are filtered by QED/Lipinski-like
   thresholds: molecular weight 100–200 Da, rotatable bonds ≤ 3, H-bond donors ≤ 3,
   H-bond acceptors ≤ 3, rings ≤ 3, |cLogP| ≤ 3.0.
2. **Round 1 (grow from glutarimide).** The glutarimide core (from 9NFR) is
   anchored; each library fragment is fused through a dummy-atom growth site,
   and the resulting compounds are scored by pocket-constrained docking.
3. **Scaffold clustering.** Docked compounds are reduced to
   stereochemistry-free Murcko scaffolds and clustered. Enriched scaffold classes
   are identified and their representative conformation is fixed.
4. **Round 2 (grow from the top-ranked scaffold).** The top-ranked Round-1
   scaffold is programmatically retrieved from the Round-1 ranking
   (`load_round1_top1_scaffold`), its representative conformation is fixed, and a
   growth site is selected on the aryl ring (meta relative to the glutarimide
   linkage); a second fragment is then fused and re-scored.

### Pocket-constrained docking and scoring

- **Protocol.** Semi-flexible docking: rigid receptor + flexible ligand
  (ETKDGv3 conformer generation with MMFF local relaxation), with the
  glutarimide pharmacophore aligned to the co-crystallized pose.
- **Torsion grid search.** Rotatable biaryl bonds are scanned over 24 steps and
  aliphatic bonds over 12 steps (extra conformers = 16, extra-conformer top = 2000,
  relaxation iterations = 150, max iterations = 500).
- **Empirical score.**
  `score = clash_penalty + vdW(LJ) − W_HBOND·hbond − W_ANCHOR·anchor + W_EXPOSED·exposed − W_PISTACK·π-stack − W_CATION_PI·cation-π`
- **Tiered clash penalty.** `W_CLASH = 5` for `d_min < 1.0 Å`,
  `2.5` for `1.0–2.0 Å`, and `0.5` for `2.0–2.7 Å`.

### Scoring and ranking

The pipeline applies **two scoring levels**, both implemented in
`Scripts/ranking.py`.

**Level 1 — per-library composite scoring (`composite_rank`).** Within each
fragment library, docked compounds are ranked by a weighted combination of
similarity and docking score, each min–max normalized to [0, 1]:

```
composite = w_sim · sim_norm + w_dock · dock_norm
```

- `sim_norm` — mean Tanimoto similarity to the active templates, min–max
  normalized (higher is better).
- `dock_norm` — docking score negated then min–max normalized, so that more
  negative (better) scores normalize higher.
- Default `w_sim = w_dock = 0.5` (configurable via `--w-sim` / `--w-dock`).

**Level 2 — cross-library weighted scaffold ranking (`weighted_scaffold_rank`).**
Docked compounds with a negative score are clustered into stereochemistry-free
Murcko scaffolds (linkage position is retained, i.e. meta/ortho/para are treated
as distinct scaffolds), and each scaffold is ranked by a weighted total score:

```
total = count_score + 2.0 · dock_norm + 0.5 · mean_sim
```

- `count_score = min(count / 400, 0.5)` — membership score (capped at 0.5).
- `dock_norm` — mean docking score, min–max normalized over **all** clustered
  scaffolds (more negative → higher); higher is better.
- `mean_sim` — mean Tanimoto similarity to the active template set (raw value,
  not normalized).
- Only scaffolds with `count ≥ 10` are ranked.

**How to run each level:**

| Scoring level | Trigger |
|---------------|---------|
| `composite_rank` (per-library) | `python Scripts/run_round1.py` / `run_round2.py` (full), or `resume_round1.py` / `resume_round2.py` (resume, skips connect/dock) |
| `weighted_scaffold_rank` (scaffold) | `python Scripts/rerank_scaffolds_weighted.py` (standalone re-rank without re-docking), or embedded in `resume_round1.py` / `resume_round2.py` |

## Pipeline stages

The two-round workflow is orchestrated by `run_round1.py` / `run_round2.py`
(resumable via `resume_round1.py` / `resume_round2.py`). Each round chains the
following stages, built from the modules in `Scripts/`:

| Stage | Module | Description |
|-------|--------|-------------|
| `filter` | `lig_prep` | QED/Lipinski pre-filtering |
| `3d` | `lig_prep` | parallel 3D conformer generation |
| `dummy` | `lig_prep` | replace growth H with dummy atom |
| `core` | `dummy_H_protein` | extract glutarimide core from PDB |
| `connect` | `connect_core_frag` | fuse core + fragment via dummy site |
| `pre-filter` | `ranking.filter_by_similarity` | similarity pre-filter vs active templates |
| `dock` | `dock_score` | pocket-constrained docking & scoring |
| `cluster` | `ranking.weighted_scaffold_rank` | weighted scaffold clustering & ranking |

The weighted ranking rule is implemented in `ranking.weighted_scaffold_rank`.

## Repository structure

```
.
├── Scripts/                  # all source code (workflow + analysis)
│   ├── lig_prep.py           # filtering / 3D / dummy
│   ├── dummy_H_protein.py    # glutarimide core extraction + growth-site selection
│   ├── connect_core_frag.py  # core–fragment fusion
│   ├── dock_score.py         # docking + empirical scoring
│   ├── ranking.py            # similarity pre-filter + weighted scaffold ranking
│   ├── run_round1.py         # Round 1 workflow
│   ├── run_round2.py         # Round 2 workflow
│   ├── resume_round1.py      # Round 1 resume (skip connect)
│   ├── resume_round2.py      # Round 2 resume (skip connect)
│   ├── rerank_scaffolds_weighted.py  # run the rank.py script to generate output files
│   ├── make_round1_report.py # Round-1 scaffold report
│   ├── make_round2_report.py # Round-2 scaffold report
│   ├── export_core_docked.py # export core complex
│   └── export_round2_top1_complex.py # export top-1 complex
├── protein/9nfr.pdb          # VAV1–CRBN ternary co-crystal structure
├── lig/active.sdf            # active template set (for similarity scoring)
├── database/                 # raw fragment libraries (download separately)
├── results/
│   ├── round1/               # Round-1 top molecules & scaffold ranking
│   ├── round2/               # Round-2 docking scores, top hits, representative complex
│   ├── scaffolds/            # final weighted scaffold ranking
│   ├── sensitivity/          # ranking-weight sensitivity analysis
│   └── figures/              # 3D scaffold-landscape scatter plots
├── environment.yml           # conda environment
├── requirements.txt          # pip dependencies
└── LICENSE                   # MIT
```

## Installation

### Conda

```bash
conda env create -f environment.yml
conda activate fragment_grow
```

### pip

```bash
pip install -r requirements.txt
```

Core dependencies: RDKit (≥ 2024.3.5), NumPy, SciPy, pandas, Matplotlib.
Tested with RDKit 2024.3.5 and 2025.9.6 on Python 3.8+.

## Reproducing the results

1. **Download the fragment libraries** (see [Data sources](#data-sources)) into
   `database/`:
   - `Enamine_Fragment_Collection_259380cmpds_20230413.sdf`
   - `LC_Low_MW_Fragment_Library.sdf`
   - `Enamine_Building_Blocks_Stock_285766cmpd_20240610.sdf`

2. **Run Round 1** (filter → grow → dock → cluster):

   ```bash
   python Scripts/run_round1.py --jobs 10
   ```

3. **Run Round 2** (grow from the top-ranked Round-1 scaffold):

   ```bash
   python Scripts/run_round2.py --jobs 10
   ```

   To resume from existing `connected*` intermediates without re-running the
   expensive fusion step, use `resume_round1.py` / `resume_round2.py`.

4. **(Optional) Re-rank** run the rank.py script to generate output files

   ```bash
   python Scripts/rerank_scaffolds_weighted.py
   ```

## Data sources

The fragment libraries are third-party collections and are **not** redistributed
here; download them from the vendor:

| Library | File | Source |
|---------|------|--------|
| Enamine Fragment Collection (259,380 cpds) | `Enamine_Fragment_Collection_259380cmpds_20230413.sdf` | Enamine |
| LF8100 low-MW fragments | `LC_Low_MW_Fragment_Library.sdf` | Life Chemicals |
| Enamine Building Blocks Stock (285,766 cpds) | `Enamine_Building_Blocks_Stock_285766cmpd_20240610.sdf` | Enamine |

The co-crystal structure `protein/9nfr.pdb` is PDB entry 9NFR.

## Citation

If you use this code or the results, please cite the corresponding publication
(DOI to be added upon submission).

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE).
