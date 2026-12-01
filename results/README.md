# Kết quả benchmark

| Bản | Lượt chạy | Bảng metric |
|---|---|---|
| V0 | [run_gs1ntqbt](V00/run_gs1ntqbt/notes.md) | [JSON](V00/run_gs1ntqbt/metrics.json) |
| V7 | [run_tutkhmvv](V07/run_tutkhmvv/notes.md) | [JSON](V07/run_tutkhmvv/metrics.json) |
| V20 | [run_259y0a3x](V20/run_259y0a3x/notes.md) | [JSON](V20/run_259y0a3x/metrics.json) |
| V28 | [run_g91o14_m](V28/run_g91o14_m/notes.md) | [JSON](V28/run_g91o14_m/metrics.json) |
| V32 | [run_v_pu2wmg](V32/run_v_pu2wmg/notes.md) | [JSON](V32/run_v_pu2wmg/metrics.json) |

- **V7 / V20** (`run_259y0a3x`): V7 tăng AP XD +0.11531 pp; V20 tăng +0.31216 pp so với V0.
- **V28** (`run_g91o14_m`): `hybrid_official3954` đạt **87.14019%** AP XD (+2.63570 pp so với V0) và **95.83212%** ROC-AUC.
- **V32** (`run_v_pu2wmg`, Tesla T4): `v0_cache_text_disadj` giữ nguyên chất lượng V0 (UCF 88.01992% ROC-AUC, XD 84.50449% AP) với mean latency giảm từ `37.265 ms` xuống `4.075 ms` trên UCF (-89.06%) và `20.323 ms` xuống `2.726 ms` trên XD (-86.58%).

Official test đã được xem nhiều lần; các mức tăng là kết quả thăm dò. Tệp JSON ghi nguồn member và SHA-256 của ZIP gốc (ZIP giữ local).
