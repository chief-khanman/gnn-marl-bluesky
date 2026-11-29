# PLAN-GAP-33: One sensor and one observation for every method, attention agent for the proposed method, rerun

| field | value |
|---|---|
| goals | G05.1, G05.2 (observation graph, encoder), G05.3, G05.4 (GNN-QMIX), G03.1, G06.4 (baselines), G06.7 (ablations), G06.3 |
| paper basis | §05.1 Eq. (2)–(3) (agent encoder: GCN mean aggregation is replaced by attention in the proposed method), §03 baselines, §06 protocol. Every change to the paper text is the authors' (S-04) |
| status | `approved` (Aadit-Farhan Khan, 2026-11-28, in the planning session: "plan approved. commit and push"). Scope decided by the author the same day (D-033, D-034, D-035) |
| author(s) / agent | Aadit-Farhan Khan with Claude (Claude Fable 5.2, Claude app), from the code at `32c2aea` and the 2026-11-27 rerun summary |
| gaps addressed | GAP-33 (methods did not share one observation; closes GAP-29), GAP-34 (mean aggregation in the agent). GAP-26 (resume after an interrupted job, §3.5). Records GAP-35 (QMIX becomes zero-shot evaluable) without resolving it |
| decisions needed | Q-20 (how the fixed-width baselines see "all aircraft inside the radius"; this plan implements option 1 of §3.4 unless the author picks another before approval). Q-19 (what the paper claims if the proposed method does not beat VDN); the runs do not wait for Q-19 |

**For the implementing agent.** Execute top to bottom in one session on Nova: §3 code → §5.1 tests →
one commit confirmation from the user (S-21) → §5.2 smoke → §4.3 launch. The paper deadline is
2026-11-30 and this is the last training round; its results are the ones the paper is written from: do not redesign, and where plan and code disagree, stop and ask.
**The GAP-31 stabilizers must keep working exactly as they do at `a01c148`** (§5.1 items 1–2).
The three tasks still running in `/work/flemingc/akhan1/gnn_marl_gap31` must not be disturbed: do not edit that clone.

## 0. Why

Measured, 2026-11-27 rerun, final checkpoints, fixed airspace, return per agent (HPC summary of
2026-11-28, ad-hoc aggregation, arm B with 2 of 3 seeds; not in the paper, S-14):

| evaluated at | VDN (3-nearest MLP) | GNN-QMIX arm B | GCN + VDN ablation |
|---|---|---|---|
| n = 3 | -1.10 ± 0.11 | -0.89 ± 0.09 | -1.11 ± 0.24 |
| n = 9 | -1.97 ± 0.14 | -2.64 ± 0.25 | -3.03 ± 0.49 |
| n = 20 | -5.07 ± 0.13 | -7.10 ± 0.67 | -9.08 ± 0.76 |
| n = 50 | -28.3 ± 2.4 | -33.2 ± 5.0 | -42.6 ± 3.6 |

- The mixer now helps (arm B beats the ablation, same agent). The agent is the bottleneck: with the
  same sum mixer the GCN agent loses to the MLP from n = 6 up, and the gap grows with density.
- **The methods never had the same observation** (GAP-33): the GCN agent sees every aircraft inside
  20 NM; VDN and IQL see the 3 nearest at any distance; QMIX sees all aircraft at any distance. The
  comparison so far mixes "what is observed" with "how it is processed". This was logged on 2026-11-25
  as GAP-29 with low severity and not acted on.
- The GCN agent averages its neighbors with degree-normalized weights (GAP-34), so the nearest
  aircraft is diluted as density rises, and node degree at n = 20 and 50 is outside the training range.
  This is read from the code and consistent with the table; it has not been isolated by a run.

Author decisions of 2026-11-28 (D-033, amended by D-034): every method gets the same sensor
(`r_detect_nm` = 20, a physical limit) and observes **all aircraft inside that radius** (a fixed "3
nearest" is a designer choice and is dropped); the baselines are retrained under it; QMIX is included;
the proposed method's agent uses attention instead of mean aggregation, embedding width 64; **seeds are
1, 2, 3 for every method, nothing else** (§4.4).

## 1. Upstream inputs (what this plan consumes)
- Code at `32c2aea`: `algorithms/gnn_qmix/{common,networks,train,evaluate}.py`, `tools/hpc/{run_task.sh,train_array.sbatch,submit_gap31.sh}`, `tools/select_checkpoint.py`, `configs/gap31/*.json`.
- Observation `[own (3) | other_1 (7) | …]`, others sorted nearest first, distance = entry `DIST_INDEX` of a block, in units of `pos_scale_m` (`marl/interfaces/observation.py`). The environment adapter is **not** changed: the sensor limit is applied inside the agent networks, as the airspeed scaling is.
- `k_nearest_observation`, `PAD_DISTANCE`, `scale_obs_airspeed`, `observation_graph` in `networks.py`.

## 2. Downstream outputs (what this plan guarantees)
- `networks.sensor_blocks(obs, k, r_detect_norm) -> (own (B, 3), others (B, K, 7), in_range (B, K) bool)`: the single definition of "what an agent may see" (§3.1). Every sensor-limited agent reads its input through it.
- `AttentionAgent` with the same `forward(obs, avail_action=None) -> (q (B, n_actions), h (B, embed_dim))` contract as `GCNAgent`, so the mixers, `td_loss`, `td_diagnostics`, `evaluate.py` and the checkpoint format need no change.
- New `Args` field `obs_radius` and `agent_net = "attn"`; both default to current behavior.
- `configs/gap33/` (5 files), `tools/hpc/matrix_gap33.txt` (21 tasks), `tools/hpc/submit_gap33.sh`.
- Resume: `Args.resume_every`, `train.py --resume-dir`, `checkpoints/resume.pt` + `resume_buffer_n<k>.npz`, `resume_log.json`; an idempotent `tools/hpc/run_task.sh`; watchdog `tools/hpc/watch_gap33.sh` (§3.5). An interrupted task continues from its last save, it does not start over.
- Run-directory layout and result file formats otherwise unchanged. Method names in run IDs: `vdn-k8`, `iql-k8`, `qmix-k8`, `vdn-attn`, `gnn_qmix-attn`.

## 3. Design

Four changes (S-18, S-19): A, B and D in `algorithms/`, C and the shell side of D in `configs/` + `tools/`.

### 3.1 Change A — GAP-33: the shared sensor observation (`algorithms/gnn_qmix/`)

`sensor_blocks(obs, k, r_detect_norm)`:
1. `own = obs[..., :N_OWN]`; `others = obs[..., N_OWN:]` reshaped to blocks of 7.
2. `k > 0`: keep the first `k` blocks (nearest first); with fewer than `k` others, append blocks of zeros with distance `PAD_DISTANCE` (exactly what `k_nearest_observation` does). `k = 0`: keep all.
3. `in_range = others[..., DIST_INDEX] <= r_detect_norm`. Every block that is not in range is replaced by the missing-neighbor block (zeros, distance `PAD_DISTANCE`). Because blocks are sorted by distance, the in-range blocks are a prefix.

New `Args` field (section "Environment", after `r_detect_nm`):

| field | default | behavior |
|---|---|---|
| `obs_radius: bool` | `False` | MLP agents: the input is `cat([own, others.flatten()])` from `sensor_blocks(obs, baseline_k_nearest, r_detect_norm())`. `validate()` requires `baseline_k_nearest > 0` with it. `False`: the code path of today, untouched |

- `MLPAgent.__init__(..., obs_radius: bool = False, r_detect_norm: float = 0.74)`; in `forward`, after `scale_obs_airspeed`: if `obs_radius`, use `sensor_blocks`; else the existing `k_nearest_observation` branch, unchanged.
- `GCNAgent` is **not changed** (it already sees all aircraft inside the radius).
- `build_networks` passes the new values. `agent_runs_at_any_n()` is unchanged in meaning: any graph agent, or an MLP with `baseline_k_nearest > 0`.
- `algo = "qmix"` with `baseline_k_nearest = 8` already validates (one `train_n`), keeps `QMixer` on the full entity state, and gets the method name `qmix-k8`. The global state stays unrestricted for **both** learned mixers (QMIX and GAT): it is used only in centralized training, never at execution (D-018).

### 3.2 Change B — GAP-34: attention agent (`algorithms/gnn_qmix/networks.py`)

`AttentionAgent(n_actions, embed_dim=64, heads=4, r_detect_norm=0.74, obs_airspeed_div=1.0)`,
selected by `agent_net = "attn"` (heads = `gat_heads`). Ego-centred, one attention layer; `d = embed_dim`, `H` heads of width `d / H`:

```
own, others, in_range = sensor_blocks(scale_obs_airspeed(obs, div), 0, r_detect_norm)   # k = 0: all in range
x_s = ReLU(Linear_self(own))                  (B, d)        own features -> d
x_j = ReLU(Linear_nb(others_j))               (B, K, d)     7 relative features -> d, shared over neighbors
e_j^h = a^h · LeakyReLU_0.2( W_q^h x_s + W_k^h x_j )        GATv2 form: the score depends on self AND neighbor
alpha_j^h = softmax over the in-range j of e_j^h            masked entries get -1e9 BEFORE the softmax, and
                                                            alpha is multiplied by in_range AFTER it
c = concat_h  sum_j alpha_j^h · W_v^h x_j     (B, d)        all zeros when no aircraft is in range
h = ReLU(Linear_out([x_s ‖ c]))               (B, d)        own features are never averaged with neighbors
Q = Linear(ReLU(Linear(h)))                   (B, n_actions)   same head shape as GCNAgent.q_head
```

**The graph is not a fixed-size input.** For each aircraft at each step the node set is the aircraft
itself plus **every** aircraft currently inside `r_detect_nm`, from none to all n − 1 of them; nothing
is truncated at any fleet size. Mechanically the adapter supplies one block per other aircraft, the
network masks those beyond the radius, and masked aircraft get exactly zero attention weight. The
tensor is padded to the fleet size only for batching (a batch holds one fleet size); the padding
carries no information.

| | proposed (attention agent) | VDN, IQL, QMIX (§3.4 option 1) |
|---|---|---|
| sensor | 20 NM | 20 NM |
| input size | variable: every aircraft in range | fixed: 8 slots |
| fewer than 8 in range | exactly those present | empty slots padded |
| more than 8 in range (n = 20, 50) | all of them | the 8 nearest, the rest dropped |
| neighbor order | irrelevant | slot position matters |

At the training sizes (n ≤ 9) both see the same aircraft; they differ only at larger fleets.

**Graph shape (differs from `GCNAgent`).** A star: each in-range aircraft is joined to the observing
aircraft, one attention layer. `GCNAgent` also joins two neighbors that are within the radius of each
other and runs two layers; the attention agent has **no neighbor-to-neighbor edges**. The paper's
encoder description (§05.1) must say this (authors, S-04).

Requirements: no layer has an n-sized dimension; Q is invariant to neighbor order; an aircraft outside
the radius cannot change Q; every aircraft inside it can, however many there are; no NaN and finite gradients when no aircraft
is in range (common at n = 3); `avail_action` handling as in `GCNAgent`. `Args.agent_kind()` /
`validate()` accept `"attn"`; `build_networks` builds it with `args.embed_dim`, `args.gat_heads`. With `embed_dim = 64` the GAT mixer is also 64 wide (it shares `embed_dim`); `mix_dim` stays 32.
`GCNAgent`, `GATLayer`, `GATMixer`, `QMixer`, `VDNMixer` keep their parameter names and behavior.

### 3.3 Change C — configs, matrix, launcher (`configs/`, `tools/`)
- `configs/gap33/` (§4.1), `tools/hpc/matrix_gap33.txt` (§4.2), `tools/hpc/submit_gap33.sh` (§4.3), rows in `configs/README.md`, a short runbook section. Existing configs and matrices are not edited.
- `tools/hpc/run_task.sh`: skip the second (rule-chosen checkpoint) evaluation when `EVAL_BEST=0` is in the environment. Default stays "run it". It can be run later for any run directory.
- `tools/plot_results.py`: add `STYLE` entries for `vdn-attn` and `gnn_qmix-attn` if a missing key fails (check on the smoke output; no other change).

### 3.4 How a fixed-width network sees "all aircraft inside the radius" (Q-20)

An MLP needs a fixed input width, so "all in range" has to be mapped to a fixed size. Options:

| # | idea | what the baseline sees | cost / objection |
|---|---|---|---|
| **1 (implemented here)** | k-nearest slots with **k = 8 = largest training fleet − 1**, radius-masked | every aircraft inside 20 NM at every training size (n ≤ 9 has at most 8 others), so nothing is cut in training; at n = 20, 50 the 8 nearest in range when more are present | k is fixed by the training set, not chosen. Truncation appears only at unseen larger fleets, which is the fixed-width limitation the paper is about. Unused slots are padded |
| 2 | permutation-invariant pooling (embed each in-range aircraft, mean or max, then MLP) | all in range at any n | this is a graph encoder: it is the GCN + VDN ablation already run on 2026-11-27, no longer a "fixed observation" baseline |
| 3 | hand-made fixed summary (e.g. nearest aircraft per bearing sector, counts per ring) | a lossy picture of all in range | more designer choices than "3 nearest" had; new code and no time to validate |
| 4 | QMIX only: full radius-masked observation at its own training size (k = n − 1) | all in range, exactly | agents are tied to n again, so QMIX stays `not_evaluable` at other n (removes GAP-35) but its observation rule then differs from VDN and IQL |

Option 1 is used for VDN, IQL and QMIX alike (one rule for every fixed-width method). Option 2 is
covered by existing runs and is reported as the mean-aggregation ablation.

### 3.5 Change D — GAP-26: resume, idempotent tasks and a watchdog

**Why it was missing.** `train.py` never had it: a checkpoint holds only the agent and mixer weights.
Continuing also needs the target networks, the optimizer, the replay buffers, the step counters and the
random-number state. Nothing in Slurm or BlueSky prevents it. One limit remains: the simulator
processes cannot be saved, so a resumed run starts fresh episodes. It is statistically the same
training, not bit-identical to an uninterrupted run; `resume_log.json` records every resume.

**D1. Saving (`algorithms/gnn_qmix/`).** New `Args.resume_every: int = 0` (section "Evaluation and
logging", added to `NON_SEMANTIC`; `validate()` requires 0 or a multiple of `eval_every`). When > 0, right
after an evaluation at a step that is a multiple of it, `save_resume_state(run_dir, …)` writes:
- `checkpoints/resume.pt`: `agent`, `mixer`, `target_agent`, `target_mixer`, `optimizer` state dicts; `step`, `next_eval`, `next_log`, `next_train`; the Python, NumPy and torch RNG states; `config_sha`.
- `checkpoints/resume_buffer_n<k>.npz` per fleet size: all buffer arrays (uncompressed), `size`, `pos`.
Every file is written to `<name>.tmp` and moved into place with `os.replace`, buffers first and
`resume.pt` last, so a job killed in the middle of a save leaves the previous complete save usable
(`resume.pt` stores the step, and each buffer file stores the same step; a mismatch = fall back to "no save").
Expected size: about 0.7 GB per joint run, less for QMIX; `run_task.sh` removes the resume files after `final.pt` and both evaluations exist.

**D2. Resuming.** `python -m algorithms.gnn_qmix.train --resume-dir <run_dir>`: reads `config.json` of
that directory (no new run directory, no other flag may change a semantic field: compare `config_sha`
and refuse on mismatch), `load_resume_state`, then continues the same loop:
- networks, targets, optimizer, buffers, counters and learner RNG are restored; `epsilon` and the learning rate are functions of `step`, so they continue correctly;
- training environments are reset with `seed + 10_000 * i + step` (not the step-0 seed, which would replay the first scenarios); in-training evaluation seeds are unchanged;
- `metrics.csv`: rows with `step` greater than the resume step are dropped, then the file is appended to (no duplicate `(step, split, n_agents, metric)` rows); TensorBoard gets a new event file in the same `tb/`;
- step checkpoints already on disk are kept; one line is appended to `resume_log.json` (`step`, time, repo commit, `SLURM_JOB_ID`).
With `resume_every = 0` and no `--resume-dir` the code path is the one of `a01c148` (§5.1 item 2 still holds).

**D3. `evaluate.py`.** Write to `<out>.tmp` and rename at the end, so an existing `eval_zero_shot*.csv` always means a finished evaluation.

**D4. `tools/hpc/run_task.sh` becomes safe to run again for the same task and folder.**
1. Marker `$RUNS_DIR/task_<id>.run_dir` holds the task's run directory (written as soon as `run_dir:` is printed).
2. On start: marker present and `final.pt` exists → skip training. Marker present and a complete resume save exists → `train --resume-dir`. Marker present but no save yet → move that directory to `$RUNS_DIR/_abandoned/` (so the aggregator, which reads `*/config.json`, never sees two runs of one seed) and start fresh. No marker → start fresh.
3. Each evaluation is skipped if its output file exists.
4. Last line: write `$RUNS_DIR/task_<id>.done`.
Without `RUNS_DIR` markers (local use, old matrices) the behavior is as today.

**D5. Watchdog `tools/hpc/watch_gap33.sh`**, started by `submit_gap33.sh` as its own small Slurm job
(1 CPU, 1 GB, 72 h, `--requeue`; a tmux session would end with the VS Code tunnel job). Every 10 minutes, for each of the 21 tasks without a `.done` marker:
- no job for it in `squeue`, or `sacct` shows FAILED, TIMEOUT, NODE_FAIL, OUT_OF_MEMORY, PREEMPTED or CANCELLED → resubmit that one task into the same folder (the `SUFFIX=… TASKS=…` path of the launcher); D4 makes it resume;
- RUNNING but its log file unchanged for 120 minutes → `scancel`, then resubmit (a hung simulator process);
- at most 3 resubmissions per task (counter file); after that, write `NEEDS ATTENTION task <id>` and stop touching it, so a real bug does not loop;
- every action goes to `$EXP/${TAG}_GAP33_WATCH.log` with time, task, old state, new job ID. An OUT_OF_MEMORY resubmission doubles `--mem`.
When all 21 `.done` markers exist it writes `${TAG}_GAP33_FINAL_REPORT.md` (as the 2026-11-27 report job did) and exits.
It replaces `gap31_retry_failed.sh`, which was only dry-run tested. `#SBATCH --requeue` stays, so Slurm itself restarts preempted tasks.

**The implementing agent handles interruptions itself:** it checks the watch log when it looks at the
jobs, fixes and resubmits a `NEEDS ATTENTION` task without waiting for the author unless a code change
is needed, and reports every restart (task, step lost, cause) in the work log. It never starts a task
from scratch while a usable resume save exists, and never edits the dedicated clone to do so.

## 4. Configuration

### 4.1 Config files (`configs/gap33/`)

Each file is its base file from `configs/gap31/` (which carries the stabilizers: `double_q`, `polyak`
0.001, `lr_final_frac` 0.1, `obs_airspeed_div` 10, `checkpoint_every` 20000, `log_diagnostics`) plus
`"resume_every": 40000` (a save about every 20 to 40 minutes of a joint run) and only the keys listed, and a `_goals` line naming GAP-33 (and GAP-34 for the attention files).

| file | base (`configs/gap31/`) | sets | observation of the agent |
|---|---|---|---|
| `vdn_k8r.json` | `vdn_stab` | `"baseline_k_nearest": 8, "obs_radius": true` | all inside 20 NM, at most the 8 nearest |
| `iql_k8r.json` | `iql_stab` | `"baseline_k_nearest": 8, "obs_radius": true` | same |
| `qmix_k8r.json` | `qmix_stab` | `"baseline_k_nearest": 8, "obs_radius": true` | same |
| `attn_vdn.json` | `ablation_vdn_gcn_stab` | `"agent_net": "attn", "embed_dim": 64` | all inside 20 NM |
| `attn_qmix.json` | `gnn_qmix_stab_detach` | `"agent_net": "attn", "embed_dim": 64` | all inside 20 NM |

`attn_qmix` is the proposed method (D-033, D-034). Mean-aggregation references need no new runs: the
2026-11-27 folders `Nov27_GAP31_ABL-VDN-GCN` (GCN + sum) and `Nov27_GAP31_GNNQMIX-B` (GCN + GAT mixer)
used the same sensor, the same stabilizers and the same seeds; cite them with their own commit (`a01c148`).

### 4.2 Run matrix (`tools/hpc/matrix_gap33.txt`, format of `matrix.txt`)

| tasks | config | train-n | seeds | folder suffix | answers |
|---|---|---|---|---|---|
| 1–3 | `vdn_k8r` | 3,6,9 | 1, 2, 3 | `VDN` | baseline |
| 4–6 | `iql_k8r` | 3,6,9 | 1, 2, 3 | `IQL` | baseline |
| 7–15 | `qmix_k8r` | 3 (7–9), 6 (10–12), 9 (13–15) | 1, 2, 3 each | `QMIX` | baseline |
| 16–18 | `attn_vdn` | 3,6,9 | 1, 2, 3 | `ATT-VDN` | attention agent without the mixer |
| 19–21 | `attn_qmix` | 3,6,9 | 1, 2, 3 | `ATT-QMIX` | **proposed method** |

21 runs, 2 000 000 steps per training fleet size (D-030). Comparisons: VDN vs ATT-VDN (MLP vs attention
agent, same mixer), ATT-VDN vs ATT-QMIX (sum vs GAT mixer), QMIX vs ATT-QMIX (fixed-n mixer vs GAT
mixer), and against the 2026-11-27 GCN folders (mean vs attention). Run `tools/plot_results.py` on one folder at a time.

### 4.3 Launch on Nova (`tools/hpc/submit_gap33.sh`)

Copy `tools/hpc/submit_gap31.sh` and change only: clone `/work/flemingc/akhan1/gnn_marl_gap33` (a new
dedicated clone at the launch commit with its own `.venv`; do not edit it until every task has
finished), `MATRIX=tools/hpc/matrix_gap33.txt`, folders `$EXP/${TAG}_GAP33_<suffix>`, job names
`g33-<suffix>`, `EVAL_BEST` in `--export` (0 for joint folders, 1 for `QMIX`), and the task lists:

```bash
JOINT="--cpus-per-task=4 --mem=8G --time=40:00:00"
QMIX="--cpus-per-task=2 --mem=4G --time=24:00:00"
sub VDN 1-3 $JOINT;   sub IQL 4-6 $JOINT;   sub QMIX 7-15 $QMIX
sub ATT-VDN 16-18 $JOINT;   sub ATT-QMIX 19-21 $JOINT
```

`submit_gap33.sh` also submits the watchdog of §3.5 D5 and prints its job ID.
Record job IDs, launch time and the projected end of each folder from the first 15 minutes of steps/s.

**Timing (no cut-off rule, author decision D-035).** Measured on 2026-11-27: joint runs 18 to 34
steps/s per fleet size, i.e. 16 to 31 h of training, plus about 2 h for the zero-shot evaluation; the
author expects all runs within 30 to 32 h and the paper uses the results of the completed runs. Every
run is reported at its final checkpoint after the full 2 000 000 steps per size. The kept `step_*.pt`
files make a same-step evaluation of all methods possible if the author ever asks for one; the agent
does not do it on its own. `EVAL_BEST=0` for the joint folders (the rule-chosen checkpoint can be
evaluated afterwards); **`EVAL_BEST=1` for the `QMIX` folder**, whose runs finish early and whose
n = 3 runs still drifted on 2026-11-27, so both numbers exist for Q-17.

### 4.4 Seeds (fixed; D-034)

| what | value | where it is set | enforced by |
|---|---|---|---|
| training seeds | **1, 2, 3** for every config and training size, no others | third column of `matrix_gap33.txt` | test §5.1 item 9; after launch, `args.seed` in all 21 `config.json` |
| in-training evaluation scenarios | `100 000 + training seed`, 10 episodes per size every 20 000 steps | `train.py::run_eval` (unchanged) | not editable from a config |
| final zero-shot scenarios | scenario seed **20 000**, 100 episodes, n ∈ {3, 6, 9, 10, 20, 50}, both airspaces: the same scenarios for every run, as in the 2026-11-25/26/27 rounds | `EvalArgs` defaults and `run_task.sh` (unchanged) | test §5.1 item 9; `run_task.sh` and `submit_gap33.sh` pass no `--seed` and no `--episodes` override (the smoke run is the only user of `EVAL_EPISODES`) |

No run with another seed is launched, and no result from another seed is aggregated.

## 5. Acceptance tests and evidence

### 5.1 Tests (Tier 0, 1, 2 before and after each change, S-20)
1. **Stabilizers intact:** all 63 tests that pass at `32c2aea` pass unchanged (no existing test is edited, except adding `"attn"` where a test enumerates agent kinds).
2. **Bit-identity:** for the 8 files of `configs/gap31/` at n = 3, 6, 9, with fixed seeds, `td_loss` and every parameter gradient are identical between `a01c148` and the new code (the check the 2026-11-27 session ran against `d1d66b1`). Report the result in the work log.
3. `sensor_blocks`: fixed width for `k > 0` at any n; a block beyond the radius equals the missing-neighbor block; `k = 0` keeps all in-range blocks; in-range blocks keep their order.
4. **Same sensor for every method:** for random observations at n = 3, 9, 50, changing an aircraft outside 20 NM changes the Q of none of `MLPAgent(k=8, obs_radius)`, `GCNAgent`, `AttentionAgent`; changing an in-range aircraft among the 8 nearest changes the Q of all three; at n ≤ 9 the MLP's input contains every in-range aircraft (nothing truncated).
5. `AttentionAgent`: invariant to neighbor order; one parameter set runs at n = 3, 9, 50; parameter shapes do not depend on n; no NaN and finite gradients with zero aircraft in range; reacts to a 9th in-range aircraft (the k = 8 MLP does not).
6. `td_loss` backpropagates and `td_diagnostics` reports for `vdn`/`gnn_qmix` with `agent_net="attn"`, and for `qmix` with `baseline_k_nearest=8, obs_radius=True`; `mixer_detach_h` stops the mixer loss from reaching the attention agent.
7. `validate()`: `obs_radius` needs `baseline_k_nearest > 0`; `qmix-k8` takes exactly one `train_n`.
8. Every file in `configs/gap33/` loads and validates, and differs from its `configs/gap31/` base only by the keys in §4.1 and `resume_every` (so every stabilizer key is still present with the same value).
9. **Seeds:** every (config, train-n) pair in `matrix_gap33.txt` appears with seeds exactly {1, 2, 3}; `EvalArgs()` defaults are `seed = 20_000`, `episodes = 100`, `eval_n = (3, 6, 9, 10, 20, 50)`, both airspaces.
10. **Resume state round trip** (no simulator needed): after `save_resume_state` / `load_resume_state` into freshly built objects, all network, target and optimizer tensors, buffer arrays, counters and the next random draws are identical, and `td_loss` on the same batch is identical. A save interrupted before `resume.pt` is replaced leaves the previous save loadable.
11. `--resume-dir` refuses a directory whose `config_sha` differs; the `metrics.csv` truncation keeps rows up to the resume step and drops later ones; `resume_every = 0` writes no resume file.
12. `run_task.sh` decision table (D4.2) with fake directories and a stub `PY`: skip-training, resume, abandon-and-restart and fresh cases each take the right branch; an existing evaluation file is not recomputed.

Then show the diff summary and results and ask the user **once** for the commits (S-21): branch
`feat/GAP-33-shared-sensor-attention`, commits `fix(algorithms): …GAP-33`, `feat(algorithms): …GAP-34`,
`feat(algorithms): …GAP-26`, `exp(configs): …`, `chore(tools): …`; merge to `main`, push, then make the dedicated clone.
Runs must have `repo_dirty = false` (S-10).

### 5.2 Smoke (Slurm, one folder per task, as on 2026-11-27)
Tasks 1, 4, 7, 16, 19 with the short settings of the GAP-31 smoke
(`--steps-per-size 1500 --learning-starts 300 --batch-size 64 --buffer-size 5000 --eval-every 750 --checkpoint-every 750 --num-eval-ep 2 --exploration-steps 1000 --log-every 500`, `EVAL_EPISODES=2 EVAL_ENVS=2`, `SELECT_ARGS="--min-step 0 --window 1"`, `EVAL_BEST=1` for the smoke only).
Pass = both `wrote …` lines; step checkpoints; diagnostic rows (`lr`, `grad_norm`, `q_tot_mean`, `td_target_mean`, and `mixer_gain_mean` for tasks 7, 19);
`eval_zero_shot.csv` has `status = ok` rows at n = 10, 20, 50 for **every** task, including QMIX (task 7); `plot_results.py` runs on each folder.

**Kill test (mandatory before launch).** One joint task (19) and one QMIX task (7) with the short
settings but `--steps-per-size 4000 --resume-every 750`: `scancel` each job once after its log shows
step ≥ 1500 and before 3000, let the watchdog (interval set to 1 minute for the test) resubmit it. Pass =
the task finishes with its `.done` marker; exactly one run directory; `resume_log.json` has one entry
with a step of 1500 or more; `metrics.csv` has no duplicated `(step, split, n_agents, metric)` row and
evaluation steps run 0 … 4000 without a gap; `WATCH.log` shows the resubmission. Also `scancel` one task
during its zero-shot evaluation and check that training is not repeated.
If the kill test fails and cannot be fixed within about an hour, stop and ask the author whether to
launch with `resume_every = 0` (restart-from-zero, watchdog still active) or to keep fixing.

### 5.3 Reporting rules fixed before the results are seen (D-035)
- **Headline metrics, equal weight:** safety (`los_rate` and `conflict_free`) and `ep_return_per_agent`. A method is called better than another only if it is better on both; otherwise the table says which metric favors which. Reason for not using return alone: an episode ends when all aircraft have left the sector, so a policy that exits early collects fewer penalties without being safer. `mean_abs_drift_deg` and `ep_length` are reported next to them.
- **Airspace:** both, as before (D-029). At n = 50 in the fixed airspace `conflict_free` was 0 for every method on 2026-11-27; say so and read safety at that size from `los_rate` and the density airspace.
- **QMIX rows:** each QMIX model at its own training size; the n = 9 model for the unseen sizes 10, 20, 50. The other QMIX numbers go to an appendix table. State that QMIX is one model per size and the other methods one model for all sizes.
- **Baselines:** VDN, IQL and QMIX with the 8-slot radius observation only. No 3-nearest VDN is trained in this round, and the 2026-11-27 3-nearest results are not placed in the same table (different sensor). The paper states in words that the fixed-width input is padded at small fleets and truncated at large ones.
- **Checkpoint:** final checkpoint for every method (Q-17 stays open only for whether a rule-chosen column is added).
- Mean ± standard deviation over seeds 1, 2, 3, with the seed count stated (S-10).

### 5.4 Evidence from the full runs (report; nothing enters the paper without run IDs, S-14)
Per folder: `plot_results.py`; the 250 000-step windows of loss, mixer gain and training-size return
(drift check H1 of the GAP-31 plan); parameter counts of agent and mixer per method (printed at start).
Hypotheses, written before the runs:
- H4: ATT-VDN is at least as good as VDN on return at n = 9, 20, 50 (attention agent ≥ fixed-width MLP on the same sensor).
- H5: ATT-VDN is better than the 2026-11-27 GCN + VDN ablation at n ≥ 9 (attention > mean).
- H6: ATT-QMIX is at least as good as ATT-VDN (the mixer still helps with the new agent), and better than VDN.
- H7: the stabilized runs do not drift (H1 of the GAP-31 plan) for the new agent and the wider MLP input.
At the training sizes the MLP and the attention agent see the same aircraft, so H4 may end as "no
difference" there and differ only at n = 20, 50; either way it is a result and goes to the authors with Q-19. Do not add fixes under this plan.

## 6. Risks and other gaps found in the audit of 2026-11-28
- **Time.** No cut-off rule (D-035). An interrupted task resumes from its last save (at most 40 000 steps lost, §3.5); the watchdog resubmits it. A deterministic crash stops after 3 resubmissions and needs the agent.
- **Resume is new code too.** Its default-off path is untouched, the kill test is mandatory, and a resumed run is not bit-identical to an uninterrupted one (fresh episodes after the restart); `resume_log.json` and the work log say which runs were resumed, and the paper's reproducibility note should too.
- **Padded baseline input.** The 8-slot MLP may train worse than the 3-nearest MLP did (mostly padding at n = 3). The author declined a 3-nearest reference run (D-035); a reader may still ask for it.
- **New agent code with one shot.** If the attention agent fails to train, the GCN results of the 2026-11-27 rerun remain; say so plainly.
- **More neighbors at test time than in training.** At n = 20, 50 the attention agent attends over more aircraft than the 8 it ever saw; attention weights sum to 1, so the summary keeps its scale, but this is untested. The k = 8 MLP is truncated there and its 59-wide input is mostly padding at n = 3.
- **The earlier 3-nearest VDN is not rerun.** The 2026-11-27 VDN (3 nearest, no radius) was the best method; under D-034 it is no longer a valid comparison (different sensor) and must not be mixed into the new tables.
- **GAP-35: QMIX becomes zero-shot evaluable.** With the fixed-width radius observation its agents run at any n; only its mixer training is tied to one n. "QMIX cannot be evaluated at another n" (current Table 1 row and `not_evaluable` status) no longer holds for this baseline, and the paper's motivation must be stated as a training-time limitation. Authors, S-04.
- **VDN needs neither a GNN nor a mixer to be n-agnostic.** If the proposed method only matches it, the contribution must be framed differently (Q-19).
- **Tuning asymmetry.** The proposed method has had three mixer arms and now a new agent; the baselines have had none. Arms are chosen on training-size evaluations only; state the number of variants tried in the paper.
- **Capacity.** Hidden width is 64 for MLP and attention agents (the MLP input grows from 24 to 59), but parameter counts differ (and the GAT mixer grows with `embed_dim` 64). Report the counts next to the results.
- **Noise.** With 3 seeds (D-034), gaps like -2.64 vs -3.03 are within one standard deviation; claim nothing that the seeds do not separate.
- **Metric saturation and return.** See §5.3.
- **IQL trains every agent on the team-mean reward** (standard for cooperative IQL, but say it). QMIX is trained once per fleet size, the other methods jointly (D-030 equalizes steps per size, not total steps).
- **Unchanged and equal for all methods:** evaluation scenarios (same seeds), exploration schedule, step budget, stabilizers, action set, spawn rule, reward.

## 7. Out of scope
Evaluating the 2026-11-27 baseline checkpoints under the radius without retraining (dropped: the
baselines are retrained, D-033). A wider or different sensor radius (Q-10). Changing the adapter's
observation. Mixer changes beyond arm B. Saving simulator state for exact resume. Paper text and tables (authors).
