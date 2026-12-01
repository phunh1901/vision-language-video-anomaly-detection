# CLIP-based Video Anomaly Detection

Nghiên cứu phát hiện bất thường trong video với nhãn yếu ở cấp video (WSVAD).
Pipeline dùng feature CLIP ViT-B/16 đã trích xuất và VadCLIP làm baseline, sau đó
ánh xạ điểm bất thường từ snippet về frame để đánh giá.

## Notebook Kaggle

| Bản | Phương pháp | UCF-Crime · C frame ROC-AUC | XD-Violence · A frame AP | Ghi chú latency (T4) |
|---|---|---:|---:|---|
| [V0](versions/V00.ipynb) | Checkpoint VadCLIP công bố | 88.01993% | 84.50449% | — |
| [V7](versions/V07.ipynb) | Suy luận với cửa sổ chồng lấn | 88.02336% | 84.61980% | — |
| [V20](versions/V20.ipynb) | Head thời gian với hiệu chỉnh logit cân bằng theo video | 88.04726% | 84.81664% | — |
| [V28](versions/V28.ipynb) | Tri-Modal (CLIP + I3D + Audio) & Hybrid (`hybrid_official3954`) | — | 87.14019% | — |
| [V32](versions/V32.ipynb) | Cache bảo toàn trên `V0` (`v0_cache_text_disadj`) | 88.01992% | 84.50449% | UCF 4.08 ms/vid (-89.1%), XD 2.73 ms/vid (-86.6%) |

Các điểm `V0`/`V7`/`V20` lấy từ lượt full `run_259y0a3x` trên 290 video UCF và 800 video XD; `V28` từ lượt full `run_g91o14_m` trên XD; `V32` từ lượt full `run_v_pu2wmg` trên Tesla T4 (boundary GPU feature-to-logit). Official test đã được xem nhiều lần trong quá trình phát triển, nên các mức tăng là kết quả thăm dò. Xem [bảng kết quả và nguồn](results/README.md).

## Cách chạy

1. Import notebook trong `versions/` lên Kaggle, chọn GPU và bật Internet.
2. Gắn feature test UCF/XD và checkpoint tương ứng (`V20`/`V28` cần thêm feature train theo [hướng dẫn đầu vào](versions/README.md)).
3. Chạy `RUN_MODE = "smoke"` để kiểm tra đầu vào, rồi đổi thành `"full"` để chấm đủ tập test.

Latency đo từ feature và mask trên GPU đến logits, ngoài phạm vi giải mã video và trích xuất feature CLIP.

## Kiểm tra local

Dùng Python 3.12 và `uv`.

```powershell
uv sync --frozen
uv run --frozen ruff check versions/_dev tests
uv run --frozen python -m pytest
```
