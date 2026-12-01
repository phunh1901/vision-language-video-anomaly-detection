# V32 — run_v_pu2wmg

ZIP gốc: `V32_run_v_pu2wmg_ucf_xd_full.zip` (giữ local).
SHA-256: `e51256b3ccbb5620993b10a8235cb4d0f599d71f75c0cf7be57c99beb55776d2`.

## Metric & Latency đọc từ `benchmark_summary.json` (UCF 290 + XD 800, Tesla T4)

| Dataset | Mode | Nhánh | ROC-AUC (%) | AP (%) | Mean ms/video | P95 ms/video |
|---|---|---|---:|---:|---:|---:|
| ucf | v0 | classification | 88.01993 | 33.55726 | 35.919 | 38.563 |
| ucf | v0_cache_text | classification | 88.01992 | 33.55255 | 4.382 | 6.717 |
| ucf | v0_cache_text_disadj | classification | 88.01992 | 33.55255 | 4.075 | 6.722 |
| ucf | v0_uncached | classification | 88.01992 | 33.55255 | 37.265 | 40.492 |
| xd | v0 | branch_2 | 94.68127 | 84.50449 | 19.738 | 22.203 |
| xd | v0_cache_text | branch_2 | 94.68126 | 84.50449 | 3.220 | 4.567 |
| xd | v0_cache_text_disadj | branch_2 | 94.68126 | 84.50449 | 2.726 | 4.437 |
| xd | v0_uncached | branch_2 | 94.68126 | 84.50449 | 20.323 | 22.240 |

## Output trên GitHub

[metrics.json](metrics.json) giữ metric và latency gốc đọc từ `benchmark_summary.json` trong archive. ZIP và raw prediction giữ local.
