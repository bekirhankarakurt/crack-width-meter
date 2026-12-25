# Benchmark results

Command: `crackmeter bench --n 40 --seed 3 --size 192`

Synthetic samples with exact ground truth and a printed marker for scale. Pixel tolerance 2 px.

| Metric | Value |
|---|---|
| Pixel precision | 0.844 |
| Pixel recall | 0.925 |
| Pixel F1 | 0.869 |
| Baseline (black-hat) F1 | 0.683 |
| Length error, mean (%) | 24.003 |
| Scale error, mean (%) | 0.744 |
| Width MAE, sub-pixel (mm) | 0.084 |
| Width RMSE, sub-pixel (mm) | 0.215 |
| Width MAE, distance transform (mm) | 0.572 |
| Width RMSE, distance transform (mm) | 0.675 |
| Matched centreline pixels | 8885 |

| Width bin (true width) | Pixels | MAE sub-pixel (mm) | MAE distance transform (mm) |
|---|---|---|---|
| lt_0.3mm | 1236 | 0.160 | 0.320 |
| 0.3_to_1mm | 4011 | 0.084 | 0.607 |
| gt_1mm | 3638 | 0.057 | 0.619 |
