
### ep_return_per_agent, airspace = fixed (final checkpoint, mean ± sd over 3 seeds)
| eval n | ATT-QMIX (proposed) | ATT-VDN | VDN-k8 | IQL-k8 | QMIX-k8 | GCN+GAT mixer (Nov27 arm B) | GCN+VDN (Nov27) |
|---|---|---|---|---|---|---|---|
| 3 | -0.57 ± 0.08 | -0.68 ± 0.26 | -1.05 ± 0.24 | -1.10 ± 0.06 | -1.03 ± 0.13 | -0.91 ± 0.07 | -1.11 ± 0.24 |
| 6 | -1.00 ± 0.21 | -1.04 ± 0.10 | -1.95 ± 0.31 | -1.96 ± 0.12 | -2.42 ± 0.10 | -1.97 ± 0.16 | -2.24 ± 0.54 |
| 9 | -1.24 ± 0.09 | -1.49 ± 0.18 | -2.85 ± 0.38 | -2.62 ± 0.06 | -3.20 ± 0.42 | -2.89 ± 0.47 | -3.03 ± 0.49 |
| 10 | -1.37 ± 0.16 | -1.51 ± 0.01 | -3.35 ± 0.15 | -3.23 ± 0.19 | -3.85 ± 0.43 | -3.17 ± 0.52 | -3.69 ± 0.15 |
| 20 | -3.21 ± 0.05 | -3.88 ± 0.17 | -15.99 ± 2.74 | -15.63 ± 1.54 | -20.06 ± 0.80 | -7.59 ± 0.98 | -9.08 ± 0.76 |
| 50 | -14.53 ± 0.49 | -16.73 ± 0.73 | -84.20 ± 12.08 | -91.51 ± 7.03 | -98.83 ± 1.50 | -31.81 ± 4.30 | -42.58 ± 3.58 |

### conflict_free, airspace = fixed (final checkpoint, mean ± sd over 3 seeds)
| eval n | ATT-QMIX (proposed) | ATT-VDN | VDN-k8 | IQL-k8 | QMIX-k8 | GCN+GAT mixer (Nov27 arm B) | GCN+VDN (Nov27) |
|---|---|---|---|---|---|---|---|
| 3 | 1.00 ± 0.01 | 1.00 ± 0.01 | 1.00 ± 0.01 | 0.99 ± 0.01 | 0.98 ± 0.01 | 0.99 ± 0.01 | 0.99 ± 0.02 |
| 6 | 0.93 ± 0.01 | 0.92 ± 0.01 | 0.92 ± 0.05 | 0.87 ± 0.04 | 0.75 ± 0.02 | 0.89 ± 0.06 | 0.86 ± 0.07 |
| 9 | 0.86 ± 0.01 | 0.81 ± 0.02 | 0.75 ± 0.06 | 0.71 ± 0.04 | 0.63 ± 0.05 | 0.76 ± 0.09 | 0.75 ± 0.08 |
| 10 | 0.75 ± 0.06 | 0.73 ± 0.03 | 0.63 ± 0.08 | 0.58 ± 0.02 | 0.49 ± 0.05 | 0.67 ± 0.10 | 0.60 ± 0.05 |
| 20 | 0.14 ± 0.04 | 0.08 ± 0.00 | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.07 ± 0.03 | 0.05 ± 0.01 |
| 50 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

### los_rate, airspace = fixed (final checkpoint, mean ± sd over 3 seeds)
| eval n | ATT-QMIX (proposed) | ATT-VDN | VDN-k8 | IQL-k8 | QMIX-k8 | GCN+GAT mixer (Nov27 arm B) | GCN+VDN (Nov27) |
|---|---|---|---|---|---|---|---|
| 3 | 0.0002 ± 0.0003 | 0.0004 ± 0.0007 | 0.0000 ± 0.0000 | 0.0001 ± 0.0001 | 0.0012 ± 0.0009 | 0.0001 ± 0.0001 | 0.0003 ± 0.0004 |
| 6 | 0.0003 ± 0.0001 | 0.0004 ± 0.0001 | 0.0003 ± 0.0002 | 0.0004 ± 0.0001 | 0.0014 ± 0.0002 | 0.0007 ± 0.0002 | 0.0007 ± 0.0003 |
| 9 | 0.0002 ± 0.0001 | 0.0004 ± 0.0001 | 0.0005 ± 0.0002 | 0.0005 ± 0.0000 | 0.0010 ± 0.0004 | 0.0006 ± 0.0003 | 0.0006 ± 0.0002 |
| 10 | 0.0003 ± 0.0000 | 0.0003 ± 0.0000 | 0.0007 ± 0.0003 | 0.0008 ± 0.0002 | 0.0013 ± 0.0005 | 0.0006 ± 0.0003 | 0.0008 ± 0.0001 |
| 20 | 0.0006 ± 0.0000 | 0.0007 ± 0.0001 | 0.0036 ± 0.0006 | 0.0039 ± 0.0004 | 0.0051 ± 0.0002 | 0.0011 ± 0.0003 | 0.0014 ± 0.0002 |
| 50 | 0.0015 ± 0.0001 | 0.0017 ± 0.0001 | 0.0097 ± 0.0012 | 0.0108 ± 0.0007 | 0.0117 ± 0.0003 | 0.0029 ± 0.0004 | 0.0040 ± 0.0002 |

### ep_return_per_agent, airspace = density (final checkpoint, mean ± sd over 3 seeds)
| eval n | ATT-QMIX (proposed) | ATT-VDN | VDN-k8 | IQL-k8 | QMIX-k8 | GCN+GAT mixer (Nov27 arm B) | GCN+VDN (Nov27) |
|---|---|---|---|---|---|---|---|
| 3 | -0.46 ± 0.06 | -0.47 ± 0.08 | -1.22 ± 0.34 | -1.19 ± 0.19 | -1.32 ± 0.27 | -0.93 ± 0.11 | -1.22 ± 0.35 |
| 6 | -1.03 ± 0.10 | -1.17 ± 0.06 | -2.48 ± 0.35 | -2.45 ± 0.25 | -3.21 ± 0.14 | -2.18 ± 0.24 | -2.47 ± 0.39 |
| 9 | -1.24 ± 0.09 | -1.49 ± 0.18 | -2.85 ± 0.38 | -2.62 ± 0.06 | -3.20 ± 0.42 | -2.89 ± 0.47 | -3.03 ± 0.49 |
| 10 | -1.29 ± 0.11 | -1.61 ± 0.15 | -3.08 ± 0.24 | -2.69 ± 0.07 | -3.46 ± 0.44 | -2.93 ± 0.43 | -3.55 ± 0.36 |
| 20 | -2.00 ± 0.11 | -2.36 ± 0.10 | -4.48 ± 0.64 | -4.12 ± 0.16 | -6.51 ± 1.58 | -4.17 ± 0.72 | -4.52 ± 0.38 |
| 50 | -2.45 ± 0.11 | -2.96 ± 0.15 | -6.92 ± 0.67 | -5.99 ± 0.48 | -10.34 ± 0.92 | -5.32 ± 0.71 | -5.90 ± 0.65 |

### conflict_free, airspace = density (final checkpoint, mean ± sd over 3 seeds)
| eval n | ATT-QMIX (proposed) | ATT-VDN | VDN-k8 | IQL-k8 | QMIX-k8 | GCN+GAT mixer (Nov27 arm B) | GCN+VDN (Nov27) |
|---|---|---|---|---|---|---|---|
| 3 | 0.98 ± 0.01 | 0.97 ± 0.01 | 0.95 ± 0.02 | 0.94 ± 0.01 | 0.91 ± 0.02 | 0.96 ± 0.01 | 0.96 ± 0.03 |
| 6 | 0.86 ± 0.01 | 0.85 ± 0.06 | 0.81 ± 0.05 | 0.76 ± 0.02 | 0.64 ± 0.03 | 0.82 ± 0.05 | 0.80 ± 0.04 |
| 9 | 0.86 ± 0.01 | 0.81 ± 0.02 | 0.75 ± 0.06 | 0.71 ± 0.04 | 0.63 ± 0.05 | 0.76 ± 0.09 | 0.75 ± 0.08 |
| 10 | 0.80 ± 0.12 | 0.77 ± 0.05 | 0.71 ± 0.08 | 0.68 ± 0.06 | 0.52 ± 0.06 | 0.70 ± 0.09 | 0.62 ± 0.06 |
| 20 | 0.46 ± 0.12 | 0.39 ± 0.01 | 0.35 ± 0.06 | 0.21 ± 0.04 | 0.11 ± 0.03 | 0.37 ± 0.16 | 0.29 ± 0.06 |
| 50 | 0.10 ± 0.05 | 0.04 ± 0.01 | 0.03 ± 0.03 | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.06 ± 0.07 | 0.04 ± 0.03 |

### los_rate, airspace = density (final checkpoint, mean ± sd over 3 seeds)
| eval n | ATT-QMIX (proposed) | ATT-VDN | VDN-k8 | IQL-k8 | QMIX-k8 | GCN+GAT mixer (Nov27 arm B) | GCN+VDN (Nov27) |
|---|---|---|---|---|---|---|---|
| 3 | 0.0006 ± 0.0004 | 0.0007 ± 0.0003 | 0.0013 ± 0.0003 | 0.0010 ± 0.0003 | 0.0052 ± 0.0027 | 0.0020 ± 0.0014 | 0.0014 ± 0.0009 |
| 6 | 0.0007 ± 0.0001 | 0.0008 ± 0.0001 | 0.0011 ± 0.0002 | 0.0010 ± 0.0002 | 0.0036 ± 0.0002 | 0.0010 ± 0.0004 | 0.0012 ± 0.0001 |
| 9 | 0.0002 ± 0.0001 | 0.0004 ± 0.0001 | 0.0005 ± 0.0002 | 0.0005 ± 0.0000 | 0.0010 ± 0.0004 | 0.0006 ± 0.0003 | 0.0006 ± 0.0002 |
| 10 | 0.0002 ± 0.0001 | 0.0003 ± 0.0001 | 0.0005 ± 0.0002 | 0.0005 ± 0.0001 | 0.0010 ± 0.0003 | 0.0005 ± 0.0002 | 0.0008 ± 0.0001 |
| 20 | 0.0002 ± 0.0000 | 0.0002 ± 0.0000 | 0.0005 ± 0.0000 | 0.0005 ± 0.0000 | 0.0011 ± 0.0004 | 0.0004 ± 0.0002 | 0.0004 ± 0.0001 |
| 50 | 0.0001 ± 0.0000 | 0.0001 ± 0.0000 | 0.0004 ± 0.0000 | 0.0004 ± 0.0001 | 0.0008 ± 0.0001 | 0.0002 ± 0.0001 | 0.0002 ± 0.0000 |

### mean_abs_drift_deg and ep_length, fixed airspace
n=3: ATT-QMIX drift 3.1 ± 0.5 len 96 ± 1; ATT-VDN drift 3.1 ± 0.1 len 99 ± 2; VDN-k8 drift 5.2 ± 0.7 len 111 ± 14; IQL-k8 drift 4.4 ± 0.2 len 141 ± 4; QMIX-k8 drift 4.8 ± 0.9 len 100 ± 7
n=9: ATT-QMIX drift 4.9 ± 0.7 len 117 ± 1; ATT-VDN drift 5.5 ± 0.4 len 119 ± 3; VDN-k8 drift 9.1 ± 1.8 len 144 ± 9; IQL-k8 drift 7.9 ± 0.3 len 150 ± 0; QMIX-k8 drift 9.6 ± 1.2 len 131 ± 10
n=20: ATT-QMIX drift 7.1 ± 0.3 len 137 ± 3; ATT-VDN drift 8.5 ± 0.2 len 136 ± 3; VDN-k8 drift 21.7 ± 5.2 len 150 ± 0; IQL-k8 drift 17.7 ± 1.6 len 150 ± 0; QMIX-k8 drift 21.6 ± 2.3 len 149 ± 2
n=50: ATT-QMIX drift 13.1 ± 0.2 len 149 ± 0; ATT-VDN drift 16.4 ± 0.7 len 149 ± 1; VDN-k8 drift 48.3 ± 11.2 len 150 ± 0; IQL-k8 drift 47.4 ± 13.3 len 150 ± 0; QMIX-k8 drift 48.3 ± 9.4 len 150 ± 0

### QMIX appendix: each model at every size, fixed airspace, return | conflict_free | los_rate
model n=3 eval n=3: -1.03 ± 0.13 | 0.98 ± 0.01 | 0.0012 ± 0.0009
model n=3 eval n=6: -7.00 ± 0.40 | 0.62 ± 0.09 | 0.0056 ± 0.0007
model n=3 eval n=9: -17.14 ± 5.60 | 0.24 ± 0.09 | 0.0087 ± 0.0039
model n=3 eval n=10: -21.22 ± 4.21 | 0.13 ± 0.08 | 0.0094 ± 0.0028
model n=3 eval n=20: -61.25 ± 5.96 | 0.00 ± 0.00 | 0.0157 ± 0.0018
model n=3 eval n=50: -122.29 ± 13.65 | 0.00 ± 0.00 | 0.0143 ± 0.0014
model n=6 eval n=3: -1.13 ± 0.09 | 0.97 ± 0.01 | 0.0009 ± 0.0005
model n=6 eval n=6: -2.42 ± 0.10 | 0.75 ± 0.02 | 0.0014 ± 0.0002
model n=6 eval n=9: -4.59 ± 0.83 | 0.47 ± 0.05 | 0.0023 ± 0.0006
model n=6 eval n=10: -5.37 ± 0.62 | 0.29 ± 0.02 | 0.0025 ± 0.0004
model n=6 eval n=20: -29.00 ± 6.59 | 0.00 ± 0.00 | 0.0080 ± 0.0021
model n=6 eval n=50: -96.39 ± 15.08 | 0.00 ± 0.00 | 0.0116 ± 0.0017
model n=9 eval n=3: -1.05 ± 0.19 | 0.98 ± 0.02 | 0.0006 ± 0.0007
model n=9 eval n=6: -2.27 ± 0.22 | 0.77 ± 0.03 | 0.0012 ± 0.0005
model n=9 eval n=9: -3.20 ± 0.42 | 0.63 ± 0.05 | 0.0010 ± 0.0004
model n=9 eval n=10: -3.85 ± 0.43 | 0.49 ± 0.05 | 0.0013 ± 0.0005
model n=9 eval n=20: -20.06 ± 0.80 | 0.00 ± 0.00 | 0.0051 ± 0.0002
model n=9 eval n=50: -98.83 ± 1.50 | 0.00 ± 0.00 | 0.0117 ± 0.0003

### QMIX final vs rule-chosen checkpoint at its own size, fixed airspace (return | conflict_free)
n=3: final -1.03 | 0.98   rule-chosen -1.09 | 0.96
n=6: final -2.42 | 0.75   rule-chosen -2.59 | 0.74
n=9: final -3.20 | 0.63   rule-chosen -3.90 | 0.57

### Drift check (H7): per run, mean loss per 250k window (min, last), n=largest training size return (best window, last window), mixer gain last, q_tot last
ATT-QMIX (proposed)  s1 n3-6-9  loss min 0.0008072 last 0.001079 (x1.3) | n9 return best -1.10 last -1.10 | train-size return last -0.74 | gain 0.62 | q_tot -0.39 | loss ok return ok | final step 2000000
ATT-QMIX (proposed)  s2 n3-6-9  loss min 0.0007855 last 0.0009584 (x1.2) | n9 return best -0.92 last -0.92 | train-size return last -0.75 | gain 0.32 | q_tot -0.34 | loss ok return ok | final step 2000000
ATT-QMIX (proposed)  s3 n3-6-9  loss min 0.0009578 last 0.001069 (x1.1) | n9 return best -1.13 last -1.13 | train-size return last -1.14 | gain 0.30 | q_tot -0.44 | loss ok return ok | final step 2000000
ATT-VDN              s1 n3-6-9  loss min 0.001186 last 0.002309 (x1.9) | n9 return best -1.15 last -1.15 | train-size return last -0.85 | gain nan | q_tot -0.52 | loss ok return ok | final step 2000000
ATT-VDN              s2 n3-6-9  loss min 0.001515 last 0.001873 (x1.2) | n9 return best -1.27 last -1.33 | train-size return last -1.09 | gain nan | q_tot -0.44 | loss ok return ok | final step 2000000
ATT-VDN              s3 n3-6-9  loss min 0.001547 last 0.001956 (x1.3) | n9 return best -1.13 last -1.13 | train-size return last -1.19 | gain nan | q_tot -0.56 | loss ok return ok | final step 2000000
VDN-k8               s1 n3-6-9  loss min 0.004474 last 0.004474 (x1.0) | n9 return best -2.70 last -2.70 | train-size return last -1.92 | gain nan | q_tot -0.76 | loss ok return ok | final step 2000000
VDN-k8               s2 n3-6-9  loss min 0.003263 last 0.003263 (x1.0) | n9 return best -2.32 last -2.40 | train-size return last -1.82 | gain nan | q_tot -0.85 | loss ok return ok | final step 2000000
VDN-k8               s3 n3-6-9  loss min 0.00415 last 0.00415 (x1.0) | n9 return best -3.18 last -3.18 | train-size return last -2.45 | gain nan | q_tot -0.86 | loss ok return ok | final step 2000000
IQL-k8               s1 n3-6-9  loss min 0.002358 last 0.002358 (x1.0) | n9 return best -2.34 last -2.34 | train-size return last -1.69 | gain nan | q_tot -1.22 | loss ok return ok | final step 2000000
IQL-k8               s2 n3-6-9  loss min 0.002581 last 0.002581 (x1.0) | n9 return best -2.49 last -2.49 | train-size return last -2.09 | gain nan | q_tot -1.26 | loss ok return ok | final step 2000000
IQL-k8               s3 n3-6-9  loss min 0.002986 last 0.002986 (x1.0) | n9 return best -2.72 last -2.72 | train-size return last -1.99 | gain nan | q_tot -1.24 | loss ok return ok | final step 2000000
QMIX-k8              s1 n3      loss min 0.004689 last 0.004689 (x1.0) | n3 return best -0.95 last -0.95 | train-size return last -0.95 | gain 9.28 | q_tot -0.02 | loss ok return ok | final step 2000000
QMIX-k8              s2 n3      loss min 0.003579 last 0.005536 (x1.5) | n3 return best -1.50 last -1.75 | train-size return last -1.75 | gain 11.03 | q_tot 0.92 | loss ok return ok | final step 2000000
QMIX-k8              s3 n3      loss min 0.004551 last 0.007205 (x1.6) | n3 return best -2.00 last -2.47 | train-size return last -2.47 | gain 12.84 | q_tot 1.01 | loss ok return ok | final step 2000000
QMIX-k8              s1 n6      loss min 0.007366 last 0.00748 (x1.0) | n6 return best -1.73 last -1.73 | train-size return last -1.73 | gain 8.61 | q_tot 3.49 | loss ok return ok | final step 2000000
QMIX-k8              s2 n6      loss min 0.007773 last 0.009894 (x1.3) | n6 return best -2.37 last -3.45 | train-size return last -3.45 | gain 9.91 | q_tot 3.16 | loss ok return DROP | final step 2000000
QMIX-k8              s3 n6      loss min 0.009733 last 0.01144 (x1.2) | n6 return best -2.23 last -2.28 | train-size return last -2.28 | gain 11.36 | q_tot 1.34 | loss ok return ok | final step 2000000
QMIX-k8              s1 n9      loss min 0.008302 last 0.009697 (x1.2) | n9 return best -2.32 last -2.32 | train-size return last -2.32 | gain 10.17 | q_tot 3.11 | loss ok return ok | final step 2000000
QMIX-k8              s2 n9      loss min 0.007674 last 0.007686 (x1.0) | n9 return best -2.93 last -2.93 | train-size return last -2.93 | gain 8.83 | q_tot -0.97 | loss ok return ok | final step 2000000
QMIX-k8              s3 n9      loss min 0.01456 last 0.01664 (x1.1) | n9 return best -3.72 last -3.72 | train-size return last -3.72 | gain 12.03 | q_tot 5.53 | loss ok return ok | final step 2000000
