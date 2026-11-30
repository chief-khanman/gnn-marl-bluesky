# GAP-33 round on ISU Nova, 2026-11-28 to 2026-11-30: the results the paper is written from

Goals served: G05.3, G05.4, G03.1, G06.3, G06.4, G06.7. Plan: `docs/plans/GAP-33_shared_sensor_attention_agent.md`.
Decisions: D-033, D-034, D-035. Gaps: GAP-33, GAP-34, GAP-35, GAP-26.

All 21 training runs ended `COMPLETED` at 2,000,000 environment steps per training fleet size, from a clean
tree at commit `113f985` (`repo_dirty: false`). No run was restarted or resumed. Seeds are 1, 2, 3 for every
method. Nothing here has been entered in the paper yet (S-14): every reported number needs its run IDs, which
are in `runs_index.csv` and in `results/<method>/runs_used.csv`.

## 1. Methods and folders

Every method uses the same sensor: an agent sees only aircraft inside 20 NM.

| folder under `run_data/` | method name in files | what it is | runs |
|---|---|---|---|
| `ATT-QMIX` | `gnn_qmix-attn` | **proposed method**: attention agent over all aircraft in range + monotonic GAT mixer | 3 (joint n = 3, 6, 9) |
| `ATT-VDN` | `vdn-attn` | the same attention agent with a plain VDN sum (no mixer) | 3 (joint) |
| `VDN` | `vdn-k8` | VDN baseline, MLP agent on 8 fixed slots holding the nearest aircraft in range | 3 (joint) |
| `IQL` | `iql-k8` | IQL baseline, same observation | 3 (joint) |
| `QMIX` | `qmix-k8` | QMIX baseline, same observation; one model per training size n = 3, 6, 9 | 9 |

`reference_nov27_gcn/` holds the six runs of 2026-11-27 (commit `a01c148`) that used the earlier mean-aggregation
GCN agent with the same sensor, stabilizers and seeds: `GNNQMIX-B` (GCN + GAT mixer) and `ABL-VDN-GCN`
(GCN + VDN sum). They are the "mean aggregation" comparison only.

A "joint" run trains one network at n = 3, 6 and 9 together. Every model is evaluated zero-shot at
n = 3, 6, 9, 10, 20, 50 in two airspaces: `fixed` (original sector, density rises with n) and `density`
(sector area scaled by n / 9; identical to `fixed` at n = 9).

## 2. Layout

```
experiments/nova_2026-11-28_gap33/
  README.md            this file
  runs_index.csv       one row per run directory (27): folder, paper method, task id, run id, relative path,
                       settings that differ between methods, commit, row counts
  run_data/<folder>/
    <run_id>/          one per training run, section 3
    logs/task_<id>.log full stdout+stderr of the Slurm task (task ids: 1-3 VDN, 4-6 IQL, 7-15 QMIX,
                       16-18 ATT-VDN, 19-21 ATT-QMIX)
    task_<id>.run_dir, task_<id>.done    markers of the re-runnable task script
  reference_nov27_gcn/<folder>/          same layout, 2026-11-27 runs
  results/             compiled results, section 4
  launch_record/       Slurm final report, watchdog log, job ids, status table and notes
```

Not in git: checkpoints (`*.pt`, ignored by the repository, S-21; they stay on Nova under
`/work/flemingc/akhan1/gnn_marl_experiments/Nov28_GAP33_*`) and TensorBoard files (same numbers as `metrics.csv`).

## 3. Files of one run directory

| file | content |
|---|---|
| `config.json` | `run_id`, `method`, `config_sha`, `repo_commit`, `repo_dirty`, `machine`, `created`, and `args` (every setting) |
| `metrics.csv` | **training data**, long format, header `step,split,n_agents,metric,value,n_episodes` |
| `eval_zero_shot.csv` | **final evaluation** of the final checkpoint, one row per episode |
| `eval_zero_shot_best.csv`, `best_checkpoint.json` | QMIX only: the same evaluation for the checkpoint chosen by `tools/select_checkpoint.py` (Q-17) |

### `metrics.csv` (about 40,000 rows for a joint run)
- `step`: environment steps **per fleet size**, 0 to 2,000,000.
- `split=eval`, `n_agents` in 3/6/9: every 20,000 steps (101 points per size), greedy policy, 10 episodes;
  metrics as in the zero-shot file. These are the learning curves.
- `split=train`, `n_agents` in 3/6/9: every 2,000 steps, the same metrics over the exploration episodes that
  finished in that interval.
- `split=train`, `n_agents=0`: every 2,000 steps, run-wide values: `loss`, `epsilon`, `steps_per_s`, `lr`,
  `grad_norm`, `q_taken_mean`, `q_tot_mean`, `td_target_mean`, and for methods with a learned mixer
  `mixer_gain_mean`, `mixer_gain_max`.

### `eval_zero_shot.csv`
Header: `run_id,algo,agent_net,env,train_n,seed,airspace,eval_n,status,episode,ep_return_per_agent,ep_length,los_pair_steps,los_rate,los_events,los_events_per_agent,conflict_free,min_sep_nm,mean_abs_drift_deg`

1,200 rows per run: 2 airspaces x 6 fleet sizes x 100 episodes (scenario seed 20,000, the same scenarios for
every run). `status` is `ok` in every row of this round, QMIX included. Loss of separation (LoS) = a pair
closer than 5 NM.

| metric | definition |
|---|---|
| `ep_return_per_agent` | sum over steps of the mean per-agent reward (all rewards are negative) |
| `ep_length` | control steps in the episode, at most 150 (one step = 5 s simulated) |
| `los_pair_steps` | sum over steps of the number of pairs in LoS |
| `los_rate` | `los_pair_steps / (ep_length * n(n-1)/2)` |
| `los_events`, `los_events_per_agent` | times a pair goes from separated to LoS; divided by n |
| `conflict_free` | 1.0 if the episode had no LoS, else 0.0 |
| `min_sep_nm` | smallest pair separation in the episode, NM |
| `mean_abs_drift_deg` | mean absolute track deviation from the goal bearing, degrees |

## 4. Compiled results (`results/`)

| file | content |
|---|---|
| `combined_zero_shot.csv` | every method, both airspaces, six sizes, seven metrics: `mean`, `std` over the 3 seeds and the per-seed values. QMIX rows follow D-035: label `QMIX-k8` = each model at its own training size, and the n = 9 model at n = 10, 20, 50; labels ending in `[model n=…, appendix]` are the other combinations |
| `tables.md` | the same numbers as Markdown tables (return, conflict-free, LoS rate per airspace; drift and episode length; QMIX appendix; QMIX final vs rule-chosen checkpoint; per-run stability check) |
| `drift_windows.csv` | per run: mean loss in the lowest and the last 250,000-step window, return at the largest training size in the best and last window, mixer gain, predicted team value |
| `compile_tables.py` | writes the three files above from `run_data/` and `reference_nov27_gcn/` (stdlib only) |
| `<method>/` and `ref_Nov27_<folder>/` | output of the project tool `tools/plot_results.py` for that folder: `summary_training.csv` (learning curves, mean and std over seeds), `summary_zero_shot.csv`, `runs_used.csv`, and PNG figures |

## 5. Reporting rules fixed before the results were seen (D-035, plan §5.3)

- Headline metrics with equal weight: safety (`los_rate`, `conflict_free`) and `ep_return_per_agent`. A method
  is called better only if it is better on both. An episode ends when all aircraft have left the sector, so a
  policy that exits early collects fewer penalties; report `ep_length` and `mean_abs_drift_deg` next to them.
- Both airspaces. At n = 50 in the fixed airspace `conflict_free` is 0 for every method.
- Final checkpoint for every method; mean ± standard deviation over seeds 1, 2, 3, with the seed count stated.
- QMIX is one model per training size; the other methods are one model for all sizes.
- The fixed-width baselines are padded at small fleets and truncated to the 8 nearest in range at large ones.
- The 2026-11-27 3-nearest VDN is a different sensor and is not placed in these tables.

## 6. Parameter counts (printed at the start of each run)

VDN and IQL 8,975; QMIX 17,488 (n = 3), 33,808 (n = 6), 58,192 (n = 9); attention + VDN 26,511;
attention + GAT mixer 54,064 (agent and mixer together).
