# Fragment libraries

The raw fragment/building-block libraries are **not** included in this
repository (they are large, third-party files). Download them from the vendor
and place them in this directory before running the pipeline:

| Library | File | Source |
|---------|------|--------|
| Enamine Fragment Collection (259,380 cpds) | `Enamine_Fragment_Collection_259380cmpds_20230413.sdf` | Enamine |
| LF8100 low-MW fragments | `LC_Low_MW_Fragment_Library.sdf` | Life Chemicals |
| Enamine Building Blocks Stock (285,766 cpds) | `Enamine_Building_Blocks_Stock_285766cmpd_20240610.sdf` | Enamine |

These files are referenced by `Scripts/run_round1.py` and `Scripts/run_round2.py`
via the `RAW` mapping and must match the filenames above exactly.
