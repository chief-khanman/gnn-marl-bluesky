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
