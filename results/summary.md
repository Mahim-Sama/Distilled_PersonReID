| run | method | split | mAP | canon_mAP | Rank-1 | canon_Rank-1 | Rank-5 | canon_Rank-5 | Rank-10 | canon_Rank-10 | cam_probe_acc | canon_cam_probe_acc | cam_probe_chance | train_minutes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline_s0 | baseline | test (official Market-1501 query/gallery) | 51.24 | - | 73.99 | - | 88.03 | - | 91.89 | - | 80.21 | - | 24.42 | 12.56 |
| baseline_s1 | baseline | test (official Market-1501 query/gallery) | 51.09 | - | 73.04 | - | 87.68 | - | 91.81 | - | 80.21 | - | 24.42 | 13.78 |
| baseline_s2 | baseline | test (official Market-1501 query/gallery) | 51.44 | - | 73.49 | - | 87.80 | - | 92.01 | - | 80.08 | - | 24.42 | 14.61 |
| baseline_u12 | baseline | test (official Market-1501 query/gallery) | 89.49 | - | 95.37 | - | 98.87 | - | 99.26 | - | 73.19 | - | 24.42 | 39.85 |
| invariant_s0 | invariant | test (official Market-1501 query/gallery) | 46.44 | 46.07 | 70.31 | 69.30 | 86.28 | 86.37 | 90.41 | 90.68 | 69.76 | 38.26 | 24.42 | 14.56 |
| jepa_s0 | jepa | test (official Market-1501 query/gallery) | 51.05 | 53.89 | 73.49 | 75.62 | 87.65 | 89.22 | 91.81 | 92.99 | 80.05 | 36.38 | 24.42 | 14.55 |
| jepa_s1 | jepa | test (official Market-1501 query/gallery) | 51.25 | 54.37 | 73.31 | 75.30 | 88.00 | 89.37 | 91.95 | 92.76 | 80.47 | 35.77 | 24.42 | 57.69 |
| jepa_s2 | jepa | test (official Market-1501 query/gallery) | 51.08 | 53.66 | 73.43 | 75.56 | 87.53 | 89.13 | 91.92 | 92.64 | 80.27 | 36.84 | 24.42 | 15.85 |
| jepa_u12 | jepa | test (official Market-1501 query/gallery) | 90.21 | 86.74 | 95.84 | 93.74 | 98.90 | 97.92 | 99.44 | 98.72 | 68.40 | 39.39 | 24.42 | 52.60 |
| kaggle_smoke_u12 | tangent | test (official Market-1501 query/gallery) | 35.77 | 35.75 | 58.91 | 59.14 | 77.08 | 76.93 | 82.87 | 82.90 | 81.34 | 81.31 | 24.42 | 0.29 |
| random_s0 | random | test (official Market-1501 query/gallery) | 51.31 | 51.13 | 73.90 | 73.99 | 87.86 | 88.33 | 91.89 | 92.61 | 79.82 | 42.88 | 24.42 | 14.72 |
| tangent_s0 | tangent | test (official Market-1501 query/gallery) | 49.31 | 48.91 | 71.79 | 72.62 | 87.02 | 87.38 | 91.24 | 91.69 | 80.27 | 46.47 | 24.42 | 14.57 |
| val_inv_l0.01 | invariant | val (held-out train identities) | 72.75 | 76.31 | 86.20 | 88.21 | 93.98 | 94.92 | 96.05 | 96.68 | 63.26 | 24.87 | 24.87 | 14.52 |
| val_inv_l0.1 | invariant | val (held-out train identities) | 73.16 | 74.34 | 85.95 | 86.51 | 94.23 | 94.48 | 96.17 | 96.17 | 57.83 | 24.87 | 24.87 | 14.55 |
| val_inv_l1 | invariant | val (held-out train identities) | 61.50 | 62.43 | 79.49 | 80.68 | 92.10 | 91.91 | 94.92 | 94.17 | 60.61 | 25.38 | 24.87 | 14.54 |
| val_jepa | jepa | val (held-out train identities) | 72.27 | 76.14 | 85.45 | 88.08 | 93.98 | 94.67 | 96.05 | 96.55 | 67.80 | 24.87 | 24.87 | 17.96 |
| val_tangent_l0.01 | tangent | val (held-out train identities) | 72.30 | 76.14 | 85.45 | 88.08 | 93.98 | 94.48 | 96.05 | 96.55 | 67.93 | 24.87 | 24.87 | 14.50 |
| val_tangent_l0.1 | tangent | val (held-out train identities) | 72.21 | 73.52 | 85.45 | 86.45 | 93.91 | 94.10 | 96.05 | 95.98 | 67.80 | 24.87 | 24.87 | 14.50 |
| val_tangent_l1 | tangent | val (held-out train identities) | 70.77 | 70.16 | 84.32 | 84.76 | 93.54 | 93.98 | 95.80 | 95.42 | 67.42 | 37.63 | 24.87 | 14.51 |
