# Chạy trên Kaggle

| Notebook | Cấu hình trong lượt full | Feature train |
|---|---|---|
| [V00.ipynb](V00.ipynb) | VadCLIP V0 | — |
| [V07.ipynb](V07.ipynb) | V0 và V7 | — |
| [V20.ipynb](V20.ipynb) | V0, V7, V7 + temporal và V20 | UCF Train1610 V5, XD Train3954 V5 |
| [V28.ipynb](V28.ipynb) | V0, V7, Residual Tri-Modal, E2E Tri-Modal và Hybrid (`hybrid_official3954`) | XD Train 10-crop/V5 + I3D RGB + VGGish Audio |
| [V32.ipynb](V32.ipynb) | `v0_uncached`, `v0_cache_text`, `v0_cache_text_disadj` | — |

Mỗi notebook nhúng runtime và được import trực tiếp lên Kaggle. Bật GPU và Internet, đọc cell config, chạy `RUN_MODE = "smoke"` trước khi chấm `RUN_MODE = "full"`.

[Metric và nguồn của các lượt full](../results/README.md).
