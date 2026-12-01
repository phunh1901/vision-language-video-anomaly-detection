# V28 — run_g91o14_m

ZIP gốc: `V28_run_g91o14_m_xd_full.zip` (giữ local).
SHA-256: `768f350a8efc7adbf0c9980dbc6dceec4df1ebb7e02e145b030ae5c014c40692`.

## Metric đọc từ `benchmark_summary.json` (XD-Violence 800 test)

| Variant | Nhánh | ROC-AUC (%) | AP (%) | ΔAP vs V0 (pp) | Mean ms/video |
|---|---|---:|---:|---:|---:|
| hybrid_official3954 | branch_2 | 95.83212 | 87.14019 | +2.63570 | 0.006 |
| res_trimodal_official3954 | branch_2 | 94.96997 | 85.09155 | +0.58706 | 5.002 |
| res_trimodal_concept_disjoint | branch_2 | 94.91544 | 84.95129 | +0.44680 | 4.965 |
| res_trimodal_disjoint | branch_2 | 94.85995 | 84.79556 | +0.29107 | 4.953 |
| v7 | branch_2 | 94.74418 | 84.61980 | +0.11531 | 22.790 |
| v0 | branch_2 | 94.68127 | 84.50449 | +0.00000 | 20.093 |
| hybrid_gated_official3954 | branch_2 | 95.33195 | 83.72607 | -0.77842 | 0.006 |
| e2e_trimodal_official3954 | branch_2 | 93.97453 | 77.93370 | -6.57079 | 5.443 |
| e2e_refined_official3954 | branch_2 | 94.31924 | 77.85370 | -6.65079 | 5.341 |

## Output trên GitHub

[metrics.json](metrics.json) giữ metric gốc đọc từ `benchmark_summary.json` trong archive. ZIP, checkpoint và raw prediction giữ local.
