# Nov28 experiments: status

Generated 2026-11-30 09:29 CST by `/work/flemingc/akhan1/gnn_marl_experiments/make_status.py` (rerun it to refresh).

Run directories: `/work/flemingc/akhan1/gnn_marl_experiments/Nov28_<METHOD>/<run dir>`. Logs: `/work/flemingc/akhan1/gnn_marl_experiments/Nov28_<METHOD>/logs/task_<id>.log`.

Columns: `step` is per fleet size (budget 2,000,000). `log steps/s` is the last value printed by the training
script (all fleet sizes together, between evaluations). `per-size steps/s` is step / wall time since job start,
evaluations included; the projected end of training uses it. Add up to about 1.5 h for the final zero-shot
evaluation (estimate from the smoke run, not measured at full size). `tracebacks` counts tracebacks in the log;
see the notes below the table.

| task | method | seed | job id | state, node | step | log steps/s | per-size steps/s | training ends (projected) | eval step=0 lines | config.json | metrics.csv rows | latest.pt | final.pt | tracebacks | run directory |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | GAP33_VDN | 1 | (not in queue) | ENDED  | 2,000,000 | 85 |  | finished | 3 | yes | 37724 | yes | yes | 15 | `G03.1_vdn-k8_sector_cr_n3-6-9_s1_20261128-2024_nova` |
| 2 | GAP33_VDN | 2 | (not in queue) | ENDED  | 2,000,000 | 95 |  | finished | 3 | yes | 37724 | yes | yes | 5 | `G03.1_vdn-k8_sector_cr_n3-6-9_s2_20261128-2024_nova` |
| 3 | GAP33_VDN | 3 | (not in queue) | ENDED  | 2,000,000 | 92 |  | finished | 3 | yes | 37724 | yes | yes | 84 | `G03.1_vdn-k8_sector_cr_n3-6-9_s3_20261128-2024_nova` |
| 4 | GAP33_IQL | 1 | (not in queue) | ENDED  | 2,000,000 | 81 |  | finished | 3 | yes | 37724 | yes | yes | 14 | `G03.1_iql-k8_sector_cr_n3-6-9_s1_20261128-2024_nova` |
| 5 | GAP33_IQL | 2 | (not in queue) | ENDED  | 2,000,000 | 82 |  | finished | 3 | yes | 37724 | yes | yes | 26 | `G03.1_iql-k8_sector_cr_n3-6-9_s2_20261128-2024_nova` |
| 6 | GAP33_IQL | 3 | (not in queue) | ENDED  | 2,000,000 | 109 |  | finished | 3 | yes | 37724 | yes | yes | 138 | `G03.1_iql-k8_sector_cr_n3-6-9_s3_20261128-2024_nova` |
| 7 | GAP33_QMIX | 1 | (not in queue) | ENDED  | 2,000,000 | 121 |  | finished | 1 | yes | 19906 | yes | yes | 12 | `G03.1_qmix-k8_sector_cr_n3_s1_20261128-2024_nova` |
| 8 | GAP33_QMIX | 2 | (not in queue) | ENDED  | 2,000,000 | 118 |  | finished | 1 | yes | 19906 | yes | yes | 4 | `G03.1_qmix-k8_sector_cr_n3_s2_20261128-2024_nova` |
| 9 | GAP33_QMIX | 3 | (not in queue) | ENDED  | 2,000,000 | 101 |  | finished | 1 | yes | 19906 | yes | yes | 5 | `G03.1_qmix-k8_sector_cr_n3_s3_20261128-2024_nova` |
| 10 | GAP33_QMIX | 1 | (not in queue) | ENDED  | 2,000,000 | 85 |  | finished | 1 | yes | 19906 | yes | yes | 3 | `G03.1_qmix-k8_sector_cr_n6_s1_20261128-2024_nova` |
| 11 | GAP33_QMIX | 2 | (not in queue) | ENDED  | 2,000,000 | 86 |  | finished | 1 | yes | 19906 | yes | yes | 2 | `G03.1_qmix-k8_sector_cr_n6_s2_20261128-2024_nova` |
| 12 | GAP33_QMIX | 3 | (not in queue) | ENDED  | 2,000,000 | 83 |  | finished | 1 | yes | 19906 | yes | yes | 8 | `G03.1_qmix-k8_sector_cr_n6_s3_20261128-2024_nova` |
| 13 | GAP33_QMIX | 1 | (not in queue) | ENDED  | 2,000,000 | 62 |  | finished | 1 | yes | 19906 | yes | yes | 14 | `G03.1_qmix-k8_sector_cr_n9_s1_20261128-2024_nova` |
| 14 | GAP33_QMIX | 2 | (not in queue) | ENDED  | 2,000,000 | 62 |  | finished | 1 | yes | 19906 | yes | yes | 82 | `G03.1_qmix-k8_sector_cr_n9_s2_20261128-2024_nova` |
| 15 | GAP33_QMIX | 3 | (not in queue) | ENDED  | 2,000,000 | 64 |  | finished | 1 | yes | 19906 | yes | yes | 5 | `G03.1_qmix-k8_sector_cr_n9_s3_20261128-2024_nova` |
| 16 | GAP33_ATT-VDN | 1 | (not in queue) | ENDED  | 2,000,000 | 55 |  | finished | 3 | yes | 37724 | yes | yes | 12 | `G03.1_vdn-attn_sector_cr_n3-6-9_s1_20261128-2024_nova` |
| 17 | GAP33_ATT-VDN | 2 | (not in queue) | ENDED  | 2,000,000 | 53 |  | finished | 3 | yes | 37724 | yes | yes | 7 | `G03.1_vdn-attn_sector_cr_n3-6-9_s2_20261128-2024_nova` |
| 18 | GAP33_ATT-VDN | 3 | (not in queue) | ENDED  | 2,000,000 | 67 |  | finished | 3 | yes | 37724 | yes | yes | 77 | `G03.1_vdn-attn_sector_cr_n3-6-9_s3_20261128-2024_nova` |
| 19 | GAP33_ATT-QMIX | 1 | (not in queue) | ENDED  | 2,000,000 | 63 |  | finished | 3 | yes | 39724 | yes | yes | 11 | `G05.3_gnn_qmix-attn_sector_cr_n3-6-9_s1_20261128-2024_nova` |
| 20 | GAP33_ATT-QMIX | 2 | (not in queue) | ENDED  | 2,000,000 | 54 |  | finished | 3 | yes | 39724 | yes | yes | 3 | `G05.3_gnn_qmix-attn_sector_cr_n3-6-9_s2_20261128-2024_nova` |
| 21 | GAP33_ATT-QMIX | 3 | (not in queue) | ENDED  | 2,000,000 | 62 |  | finished | 3 | yes | 39724 | yes | yes | 23 | `G05.3_gnn_qmix-attn_sector_cr_n3-6-9_s3_20261128-2024_nova` |

## Notes

- Nov28 set = the GAP-33 round (plan `docs/plans/GAP-33_shared_sensor_attention_agent.md`): 21 tasks of
  `tools/hpc/matrix_gap33.txt`, launched 2026-11-28 20:23 CST from the dedicated clone
  `/work/flemingc/akhan1/gnn_marl_gap33` at commit `113f985` (clean tree). Do not edit that clone until every
  task has finished.
- Folders `Nov28_GAP33_<suffix>`: VDN (tasks 1-3, job 17888074), IQL (4-6, 17888076), QMIX (7-15, 17888077),
  ATT-VDN (16-18, 17888078), ATT-QMIX (19-21, 17888079, the proposed method). Watchdog job 17888080.
- Resources: joint tasks 4 CPUs, 8 GB, 40 h limit; QMIX 2 CPUs, 4 GB, 24 h limit.
- Interruptions: tasks save a resume state every 40,000 steps and can be run again safely. The watchdog checks
  every 10 minutes and resubmits a task whose job ended without `task_<id>.done` (at most 3 times); see
  `Nov28_GAP33_WATCH.log`. `NEEDS ATTENTION task <id>` there means it gave up. State files: `Nov28_GAP33_watch/`.
  Resumes of a run are listed in its `resume_log.json`. When all 21 are done the watchdog writes
  `Nov28_GAP33_FINAL_REPORT.md`.
- Joint folders write only `eval_zero_shot.csv` (final checkpoint); QMIX also `eval_zero_shot_best.csv`.
- Refresh this file: `TAG=Nov28 python3 make_status.py`. Watch: `TAG=Nov28 ./watch.sh && tmux attach -t gnn_marl`.
