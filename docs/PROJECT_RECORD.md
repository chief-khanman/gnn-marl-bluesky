# Project Record: status, standards, decisions, gaps

> **Single source of truth** for everyone working on this project, human or agent.
> **Read it before you start. Update it before you finish.** (S-01, S-02)
>
> Last updated: 2026-11-25 · Current phase: **Stage 1: Framework** (see §2)

Contents: [1 How to use](#1-how-to-use-this-record) · [2 Workflow & phase](#2-workflow-stages-and-current-phase) ·
[3 Status board](#3-status-board) · [4 Standards](#4-standards-binding) · [5 Decisions](#5-decision-log) ·
[6 Gap register](#6-gap-register) · [7 Open questions](#7-open-questions-for-the-authors) · [8 Work log](#8-work-log)

---

## 1. How to use this record

| You are about to… | Read | Then update |
|---|---|---|
| start any session | §2 phase, §3 status, §7 open questions | — |
| work on a goal | its file in `docs/goals/`, relevant D-/GAP- entries | goal status (§3 and goal file) |
| make a choice others must follow | §5 to check it isn't already decided | add a **D-** entry |
| find an inconsistency or weakness | §6 to check it isn't already logged | add a **GAP-** entry |
| need an author decision | §7 | add a **Q-** entry; don't decide it yourself |
| make a code or doc change | §4 "Change discipline" (S-18…S-21) | commit only after tests pass and confirmation |
| switch machines (laptop / lab / HPC) | [HANDOFF.md](HANDOFF.md) | push branch, publish artifacts, write `State:`/`Next:` |
| launch experiments (laptop or HPC) | [RUNBOOK.md](RUNBOOK.md) | registry entry, work log with job IDs |
| share or reuse trained weights | [ARTIFACTS.md](ARTIFACTS.md), `artifacts/registry.toml` | registry entry in the same PR |
| finish a session / open a PR | — | add a §8 work-log entry (who, which agent, what, IDs, `State:`, `Next:`) |

Related files: [README.md](../README.md) (overview) · [docs/goals/](goals/README.md) (paper → goals) ·
[HANDOFF.md](HANDOFF.md) (multi-machine) · [ARTIFACTS.md](ARTIFACTS.md) (weights) ·
[docs/plans/](plans/) (detailed plans) · [PLAN.md](../PLAN.md) (original bootstrap plan) ·
[CLAUDE.md](../CLAUDE.md) / [AGENTS.md](../AGENTS.md) (agent rules).

---

## 2. Workflow stages and current phase

The project moves through four gated stages. A stage is entered only when the previous
stage's exit criterion is met, and entering a stage is recorded as a D- entry.

| stage | activity | exit criterion |
|---|---|---|
| **1. Framework** ← *current* | repo scaffold, paper → goals, standards, seed gap register | goals cover every paper promise. Record and goals reviewed by the authors |
| **2. Gap analysis** | analyze each GAP-xx; resolve or escalate to Q-xx; authors answer Q-xx | every GAP is `resolved`, `accepted-risk`, or `deferred` with reason |
| **3. Planning** | one plan per goal or goal group in `docs/plans/` using the template; plans chained by interfaces | every plan `approved`; the interfaces between consecutive plans match (checked in a joint review) |
| **4. Implementation & evidence** | build in dependency order; produce evidence; update paper with measured results | G02.4 claim gate passes |

Exception: infrastructure items `INF-*` that PLAN.md already specifies in detail
(phases 1–5) may proceed during Stage 1–2. They exist so the gap analysis can be grounded in
a running simulator.

---

## 3. Status board

### Infrastructure (from PLAN.md phases 1–5)
| ID | item | status | notes |
|---|---|---|---|
| INF-1 | repo init, submodules pinned, `.gitignore`, `pyproject.toml`, `CLAUDE.md` | **done** 2026-11-07 | both submodule hashes verified |
| INF-2 | paper build (`new-aiaa.cls` + `paper/render.sh`) | **done** 2026-11-25 (aadit-mbp) | `paper/render.sh` + VS Code task (no `latexmk` needed). Paper compiles with no undefined references. Other machines: install the TeX packages listed in README. `new-aiaa.cls` / `.bst` are committed in `paper/` (author's decision 2026-11-25: publicly available template files) |
| INF-3 | `simulator/tests/test_api.py` (`parallel_api_test` in a subprocess) | todo | |
| INF-4 | random-rollout sweeps n∈{3,5,10,20}; SubprocVectorEnv check | todo | |
| INF-5 | QMIX smoke run, simple_spread sanity run | **in-progress** | QMIX smoke run passes in `.venv` (2026-11-09). simple_spread sanity run not done (needs `pettingzoo[mpe]`) |
| INF-6 | Python 3.12 venv per PLAN.md §1.3 | **done** 2026-11-09 (aadit-mbp) | `uv venv -p 3.12 .venv` + PLAN.md §1.3 installs + `-e .`. Versions match the tested set (bluesky-simulator 1.1.1, numpy 2.3.4, torch 2.9.0). Other machines: repeat the steps until INF-7 adds a lock file |
| INF-7 | Lock file (`uv pip compile` → `requirements.lock`, platform note for CUDA torch) | todo | needed so every machine gets the same env (HANDOFF.md) |
| INF-8 | `tools/artifacts.py` (publish / pull / verify / find) + add `huggingface_hub` to deps | todo | after Q-07 |
| INF-9 | Git remote (GitHub) + branch protection on `main` | **in-progress** | remote `origin` exists (seen 2026-11-25). Branch protection not checked |
| INF-10 | `tools/check_docs.py`: ID and link consistency check (S-20 Tier 0) | **done** 2026-11-07 | |

### Paper goals (see `docs/goals/`)
All `G*`, `T*` and `D*` goals are **defined** (Stage 1), except: G01.1 **done** (naming
contract), G00.3 **in-progress** (logging convention active), G06.10 **blocked** (Q-04),
G03.2 **deferred** (MAPPO is not a baseline for now, D-024; the smoke-tested script stays),
G03.3 **deferred** (D-024), G06.8 **retired** (D-025).
As of 2026-11-25 (plan `docs/plans/G05.3_gnn_qmix.md`, approved): G05.1, G05.2, G05.3, G05.4,
G04.5, G03.1, G06.2, G06.3 are **in-progress**: code written and smoke-tested, 3-seed HPC results
outstanding ([RUNBOOK.md](RUNBOOK.md)). G06.10 **unblocked** (D-023). G04.1 **in-progress** (configurable `sector_cr`: spawn separation,
area scaling). Work order (D-022):
(1) GNN-QMIX, (2) PID + GNN-QMIX (G05.5–G05.9, needs its own plan), then the deferred items.

---

## 4. Standards (binding)

Standards are numbered so reviews can cite them ("violates S-07"). Changing a standard needs
a D- entry. **Enforcement:** agents are pointed here by `CLAUDE.md` / `AGENTS.md`. Every PR
uses the checklist in `.github/pull_request_template.md`. Reviewers reject PRs that violate a
standard without a recorded exception. Automated checks are planned (INF, later).

### Process
- **S-01 Read first.** Read §2, §3, §7 and the relevant goal file before starting work.
- **S-02 Record after.** Every session or PR adds a §8 entry and updates goal/INF status. New
  decisions → §5. New weaknesses → §6. Questions for authors → §7. A PR without a record update is incomplete.
- **S-03 Paper is the spec.** Every module, config, experiment and plan names the goal ID(s)
  it serves (module docstring, config header, plan header). Work that maps to no goal needs a
  new goal (with paper basis) or an INF item first.
- **S-04 Paper claims belong to the authors.** Code-side contributors may add `% TODO(authors)`
  notes, the factual `06a_simulation_environment.tex`, and bibliography entries for software
  used. Anything that changes a claim, number, or framing goes to §7 as a question.
- **S-05 Stage gate.** Don't write implementation code for a goal unless its plan in
  `docs/plans/` has status `approved` (INF items excepted, see §2). Every plan uses
  `docs/plans/_TEMPLATE.md` and declares its **upstream inputs** and **downstream outputs**
  so consecutive plans connect.

### Code
- **S-06 Third-party is read-only.** Never edit `*/third_party/`. To change behavior, copy
  the file out (like `algorithms/qmix_bluesky.py`) or subclass (like `custom_envs.py`). The copy's
  header states the origin path, the pinned commit, and a list of changes.
- **S-07 Simulator rules.** One BlueSky env per process. Parallel/eval envs use
  `marlbench.vec_envs.SubprocVectorEnv`. Seed with `np.random.seed` (envs ignore `reset(seed)`).
  Always wrap `sector_cr` in `TimeLimit`. Reset after `env.agents == []`.
- **S-08 Naming follows the paper.** Use the symbol ↔ code names in
  [goals/01_nomenclature.md](goals/01_nomenclature.md). Physical quantities carry units in
  the name when ambiguous (`latency_s`, `r_detect_nm`). New symbols get added to that table first.
- **S-09 Style.** Python ≥ 3.12. Type hints on public functions. Module docstring states purpose,
  goal IDs, and paper equation numbers implemented. Run configs are `@dataclass` + `tyro` (as
  CleanMARL does). Values that an experiment may vary live in config (`SimConfig`, `configs/`),
  never as constants in code. Prefer small single-purpose modules over editing large copied scripts.
- **S-10 Experiments are reproducible.** Every run has a config file in `configs/`. The run dir
  is `$GNN_MARL_RUNS_DIR/<goal-id>_<algo>_<env>_n<train-n>_s<seed>_<YYYYMMDD-HHMM>_<machine>/`
  (D-014) and contains the resolved config, its `config_sha`, the repo commit hash and both
  submodule hashes. Minimum **3 seeds** for any reported result; the seed count is always stated
  alongside the result.
- **S-11 Metrics have one definition.** Paper metrics are implemented once (G06.2) and
  referenced by canonical name. Tensorboard tags keep CleanMARL's prefixes (`rollout/`,
  `eval/`, `train/`) followed by the canonical metric name.
- **S-12 Tests.** BlueSky tests run one per process (subprocess or `pytest --forked`). Which
  tests to run before a commit is set by S-20. Equivariance and variable-n property tests are
  mandatory for G05.2/G05.3. Tests must not require a display. Every new test directory is
  added to `testpaths` in `pyproject.toml`.

### Git
- **S-13 Commits and branches.** Conventional commits `<type>(<scope>): <summary>` with type
  ∈ {feat, fix, docs, chore, refactor, test, exp} and scope = top-level dir or `paper`. Reference
  goal IDs in the body. Branches: `<type>/<goal-id>-<slug>` (e.g. `feat/G05.2-encoder`). One
  goal per PR where possible. Never commit `runs/` or large artifacts.

### Change discipline (D-012)
- **S-18 One issue at a time.** A change addresses exactly **one** item: a goal (G…), an
  infrastructure item (INF-…), or a gap (GAP-…). Don't bundle unrelated fixes. If you notice
  another problem along the way, record it (GAP- entry or a work-log note) and leave it for its
  own change. Don't fix it in passing.
- **S-19 Stay local.** Touch only the area that the issue belongs to:

  | area | paths | typical goals |
  |---|---|---|
  | simulator | `simulator/` (not `third_party/`) | G04.1, INF-3 |
  | marl | `marl/` (interfaces, graph, metrics, scripts, tests) | G04.3–G04.5, G05.1, G06.2 |
  | algorithms | `algorithms/` (not `third_party/`) | G03.x, G05.2–G05.11 |
  | experiments | `configs/`, `artifacts/registry.toml` | G06.x |
  | paper | `paper/` | G06.11, bibliography |
  | docs / process | `docs/`, `README.md`, `CLAUDE.md`, `AGENTS.md`, `.github/`, `tools/` | — |

  A change that must cross areas goes through an interface declared in an approved plan.
  Where possible, split it into one commit per area. No drive-by reformatting, renames or
  dependency bumps. Every change updates the record (S-02), and that update doesn't count as
  leaving the area.
- **S-20 Prove nothing broke.** Before starting, run the relevant tiers on the clean tree so
  failures that were already there are known. After the change, run them again. A change
  must not turn any passing check red. The tiers:

  | tier | when | command |
  |---|---|---|
  | 0 | always (incl. docs-only changes) | `python tools/check_docs.py` |
  | 1 | code in an area changed | `pytest <area>/tests` (that area's tests) |
  | 2 | any code change | `python -m marl.scripts.random_rollout --env sector_cr` and `--env merge`, then `pytest` (all) |

  The commit body states which tiers ran and their result (e.g. `Tests: T0 pass, T2 pass`).
  A tier that couldn't run is stated as such, with the reason. Never claim a test passed if it didn't run.
- **S-21 Add, commit, push: after confirmation.**
  1. Stage **explicit paths** (`git add <paths>`, never `git add -A` / `git add .`), then
     review `git diff --staged` for anything out of scope or secret.
  2. One logical change per commit, conventional message (S-13). The body lists goal IDs and tests (S-20).
  3. **Agents never commit or push without explicit confirmation from their human in the
     current session.** Show the diff summary and test results, then wait. An approval covers
     only that change; it is not standing permission.
  4. Humans push only after S-20 passes. Never force-push `main` or a branch someone else uses.
     `wip:` commits only on your own branch, squashed or cleaned before merge.
  5. Never commit `.env`, tokens, `runs/`, checkpoints (`*.pt`) or other artifacts (they go to the store, S-23).

### Multi-machine and shared artifacts (D-013, D-015)
- **S-22 Leave no state on one machine.** Follow [HANDOFF.md](HANDOFF.md): at session end, push
  your branch, publish needed artifacts, and end the work-log entry with `State:` and `Next:`.
  Agent memory is machine-local and does not count as shared state. Anything an agent must
  know goes into repo docs.
- **S-23 Artifacts are registered and immutable.** Follow [ARTIFACTS.md](ARTIFACTS.md):
  weights-only checkpoints, manifest with checksums and `config_sha`, an entry in
  `artifacts/registry.toml`, never overwritten. Check the registry for a matching
  `config_sha` before launching a run so nobody repeats one.

### Research integrity
- **S-14 Hypothesized ≠ measured.** No number enters the paper without a run ID that produced
  it. Table 1 stays labeled "hypotheses" until G06.9 is done. Negative results are recorded in §8, not dropped.
- **S-15 No invented references.** Bibliography entries marked TODO-VERIFY stay so until an
  author checks the publisher page. Agents never fill in authors, venues or years from memory.
- **S-16 AI-use disclosure.** Each §8 entry names who did the work and which AI agent/tool
  (if any) assisted, so §08 Acknowledgments can be written accurately (G00.3).
- **S-17 Record hygiene.** §5 and §8 are append-only. Change a decision with a new entry that
  says `supersedes D-xxx`. Use absolute ISO dates. IDs are never reused.

---

## 5. Decision log

Format: **D-xxx** · date · status (`adopted` / `proposed` / `superseded by D-yyy`) · decision · reason · source.

| ID | date | status | decision | reason / source |
|---|---|---|---|---|
| D-001 | 2026-11-07 | adopted (role pending Q-04) | Simulator: BlueSky via `jangroter/bluesky-gym` branch `petting_zoo_sac` @ `3a536c0`. Envs `sector_cr` (individual goals) and `merge` (shared goal) | only multi-agent PettingZoo fork. Official repo is single-agent. PLAN.md §0 |
| D-002 | 2026-11-07 | adopted | MARL library: CleanMARL @ `5cf837e` | single-file VDN/QMIX/MAPPO/… easy to copy and modify. PLAN.md §0 |
| D-003 | 2026-11-07 | adopted | Third-party code as git submodules, **not** pip-installed. `make_env` adds bluesky-gym to `sys.path` | fork pins numpy 1.24 / torch 2.2 and doesn't package `bluesky_zoo`. PLAN.md fact 2–3 |
| D-004 | 2026-11-07 | adopted | One BlueSky env per process; `make_env` raises on a second instance | `bs.traf` is a process-wide singleton. PLAN.md fact 1 |
| D-005 | 2026-11-07 | adopted | Python 3.12; numpy 2.3.4, torch 2.9.0, pettingzoo 1.25.0, marlbench 0.0.5, gymnasium 1.2.1, tyro 0.9.35 | CleanMARL requirements; BlueSky verified on numpy 2.3.4. PLAN.md §1.3 |
| D-006 | 2026-11-07 | adopted | Seed with `np.random.seed`; adapter does it in `reset` | envs ignore `reset(seed)`. PLAN.md fact 5 |
| D-007 | 2026-11-07 | adopted (**v0, placeholder**) | Adapter: 15 discrete actions (5 heading × 3 speed), team reward = sum, state = concatenated obs | QMIX needs Discrete + scalar team reward. State replaced in G04.5. Discretization open (Q-03) |
| D-008 | 2026-11-07 | adopted | CleanMARL's fixed-n `MixingNetwork` is kept unmodified as the QMIX baseline | it is exactly the limitation the paper argues against. PLAN.md fact 10 |
| D-009 | 2026-11-07 | adopted | Framework-first workflow: Framework → Gap analysis → Planning → Implementation (§2) | user direction 2026-11-07: plan everything coherently before implementing |
| D-010 | 2026-11-07 | adopted | Documentation structure: this record is the single source of truth. `docs/goals/` mirrors `paper/sections/`. Detailed plans in `docs/plans/`. IDs per `docs/goals/README.md` | so collaborators and their agents share one status and standard set |
| D-011 | 2026-11-07 | adopted | `PLAN.md` is the canonical bootstrap plan. `PLAN_bluesky_marl_repo.md` is a byte-identical copy, kept until an author removes it | avoid two diverging copies. Edit only `PLAN.md` |
| D-012 | 2026-11-07 | adopted | Change discipline S-18…S-21: one issue per change, area-local edits, tiered regression tests, explicit staging, commit and push only after confirmation | user direction 2026-11-07 (item 4) |
| D-013 | 2026-11-07 | **proposed** (pending Q-07) | Artifact store = one private Hugging Face Hub model repo under a project org. Git-tracked `artifacts/registry.toml` as the index. Bundle/manifest format per ARTIFACTS.md | user direction 2026-11-07 (item 2). Rationale and alternatives in ARTIFACTS.md §2 |
| D-014 | 2026-11-07 | adopted | Run IDs gain a `_<machine>` suffix. Every run records `config_sha` (amends S-10) | unique IDs across machines; detect duplicate runs |
| D-015 | 2026-11-07 | adopted | Multi-machine handoff protocol (HANDOFF.md, S-22). Work-log entries end with `State:` and `Next:` | user direction 2026-11-07 (item 1) |
| D-016 | 2026-11-17 | adopted (amends D-007) | Adapter observation = own builder that sees **all** other agents: `obs_dim = 3 + 7·(n−1)` (17, 38, 59 for n = 3, 6, 9). Default `obs_mode="all_agents"`; `"env"` keeps the raw observation. State stays "concatenated obs" (now `n·obs_dim`) | raw env obs is capped at 3 neighbors and is the wrong shape for n ≤ 3 (GAP-21). User direction 2026-11-17. Plan `docs/plans/GAP-01_observation_builder.md` |
| D-017 | 2026-11-17 | adopted | Training fleet sizes are **n ∈ {3, 6, 9}**, trained jointly (n = MARL-controlled agents). The paper is the source of truth for this. Zero-shot evaluation sizes stay {10, 20, 50} | author decision 2026-11-17. Resolves GAP-01, answers Q-05 |
| D-018 | 2026-11-25 | adopted | Execution model: centralized training, **decentralized execution**, following the TransfQMix principle (arXiv:2301.05334v1). Each vehicle takes the argmax of its own Q_i from its own observation graph. The mixer is used in training only | author decision 2026-11-25. Resolves GAP-02, answers Q-06 |
| D-019 | 2026-11-25 | adopted | Proposed method = **GNN-QMIX**: a shared GCN in each agent encodes the agent's observation graph; a GAT mixer over the agent graph generates the monotonic mixing weights from per-agent node embeddings (W1 row per agent, mean‖max readout for b1, W2, b2, absolute values). No layer depends on n. Replaces "fixed latent z into a centralized Q-network" | author decision 2026-11-25 ("double GNN"). Resolves GAP-03 and GAP-20. Plan `docs/plans/G05.3_gnn_qmix.md` |
| D-020 | 2026-11-25 | adopted | The sensor radius r_detect decides who is in a vehicle's observation graph: another vehicle is added when it is inside the radius. The same per-vehicle rule is the activation trigger of the hybrid variant. The learned safety score is not the switching rule | author decision 2026-11-25. Resolves GAP-04. GAP-05 deferred |
| D-021 | 2026-11-25 | adopted | The PID controller and the learned policy both act through BlueSky's heading and speed commands (HDG/SPD). The paper's thrust/pitch/roll/yaw-rate and 6-DOF statements are removed | author decision 2026-11-25. Resolves GAP-06. Answers the dynamics part of Q-01; the UAS vs ATM framing stays open |
| D-022 | 2026-11-25 | adopted | Work order: (1) GNN-QMIX, (2) PID + GNN-QMIX. On hold until both work: latency / broadcast / GRU (GAP-07), intruders and obstacles (GAP-09), action design and continuous methods (GAP-12; the 15 discrete actions of D-007 stay) | author decision 2026-11-25 |
| D-023 | 2026-11-25 | adopted | BlueSky **replaces** both the 2D navigation benchmark and the custom 3D UAV environment | author decision 2026-11-25. Resolves GAP-11, answers Q-04. GAP-10 becomes accepted-risk |
| D-024 | 2026-11-25 | adopted | Baselines are **QMIX, VDN and IQL** only. MAPPO and GCBF are not compared for now (G03.2, G03.3 deferred). QMIX-GNN (MDPI) is not compared. Reported baseline results come from `algorithms/gnn_qmix/train.py` (same loop, state and metrics for every method; CleanMARL's mixer logic unchanged, D-008); `qmix_bluesky.py` and `mappo_bluesky.py` stay as smoke scripts | author decision 2026-11-25. Resolves GAP-13 |
| D-025 | 2026-11-25 | adopted | Emergence analysis (heading-direction entropy, trajectory mutual information, deadlock count) is removed from the paper. G06.8 retired | author decision 2026-11-25. GAP-14 deferred |
| D-026 | 2026-11-25 | adopted, amended by D-027…D-030 (r_detect still pending Q-10) | Experiment protocol: 2 000 000 environment steps per run (BlueSky-Gym's examples use `total_timesteps=2e6`; TransfQMix trains 2M), 150 steps per episode, 3 seeds, team reward = mean over agents, global state = n × 7 entity matrix (`state_mode="entities"`), r_detect = 20 NM, metrics and result files per plan §3.5–3.6, final evaluation 100 episodes per fleet size | plan `docs/plans/G05.3_gnn_qmix.md` §4. The entity state resolves GAP-24(b) |
| D-027 | 2026-11-25 | adopted | Baseline observation: **VDN and IQL read a fixed k-nearest observation** (own features + the k = 3 nearest other agents, width 24 for any n), are trained jointly at n ∈ {3, 6, 9} and are evaluated zero-shot. QMIX keeps the full observation and its fixed-n mixer, one run per fleet size. Node features follow TransfQMix: no reward and no action features | author decisions 2026-11-25. Answers Q-12 and Q-09; resolves GAP-08 and GAP-24(a) |
| D-028 | 2026-11-25 | adopted | No pair of aircraft starts in conflict: `ConfigurableSectorCR` (`simulator/bluesky_marl/custom_envs.py`, a subclass, S-06) spawns aircraft at least `spawn_min_sep_nm` = 6 NM apart, for every method in training and evaluation. Metrics then count only conflicts that arise under the policy. Reported safety metrics: LoS rate, LoS events, conflict-free episode rate | author decision 2026-11-25. Answers Q-14; resolves GAP-25. The 6 NM value (1 NM above the minimum) is proposed |
| D-029 | 2026-11-25 | adopted | Zero-shot evaluation uses **both** airspace rules: `fixed` (original sector, density rises with n) and `density` (sector area × n / 9, constant density). Training uses `fixed` | author decision 2026-11-25. Answers Q-11; resolves GAP-19. The reference size 9 (largest training size) is proposed |
| D-030 | 2026-11-25 | adopted (amends D-026) | Training budget = **2 000 000 environment steps per training fleet size** for every method (joint runs 6M in total, each QMIX run 2M). Reason: a per-run budget would give a single-size model three times the experience at its size; per-size, every method sees the same data at every size, the same total, and the same number of updates. All step counts in configs and logs are per fleet size | author direction 2026-11-25 ("budget should properly reflect experiment and have valid reasoning"). Answers Q-15 |
| D-031 | 2026-11-25 | adopted | The paper scope changes of 2026-11-25 are approved: claim 3 (latency) removed, claim 1 restated as two propositions, the "no prior work" novelty sentence removed, safety score / CBF as future work, MAPPO and GCBF in related work only. TransfQMix as a baseline is on hold until the first results exist; it is then added to compare parameter efficiency and performance | author decision 2026-11-25. Answers Q-16; Q-13 on hold |
| D-032 | 2026-11-26 | adopted by author direction ("fix so that all policies train properly"); the two values were chosen by the agent from short diagnostic runs and **need author review** | QMIX baseline only: (1) the mixer reads the entity state with the airspeed entry divided by 10 (`qmix_airspeed_div = 10`), (2) its target networks follow at `polyak = 0.001` instead of 0.01. Both are set in `configs/qmix_sector_cr.json`; the defaults (1.0, 0.01) and every other method are unchanged, so the 2026-11-25 GNN-QMIX, VDN, IQL and ablation runs stay valid. The QMIX runs of 2026-11-25 (`Nov25_QMIX`) are superseded and must not be reported. Double Q-learning was tested and not adopted: it did not stop the divergence on its own and would have made QMIX's target rule differ from the other methods | GAP-30. Diagnostics (n = 6, seed 1, 200 000 steps, not results) in `/work/flemingc/akhan1/gnn_marl_diag/` on Nova. QMIX now differs from the other methods in one training hyperparameter (polyak); say so in the paper's baseline description (S-04) |
| D-033 | 2026-11-28 | adopted (author decision in the planning session; amends D-027) | Every method gets the **same sensor and the same observation**: `r_detect_nm` = 20 NM as a physical limit, and the agent input is its own features plus at most the 3 nearest aircraft inside that radius. VDN, IQL **and QMIX** are retrained under it (QMIX agents now read the 3-nearest observation too). The proposed method's agent uses **attention** instead of mean aggregation, embedding width 64. All runs keep the GAP-31 stabilizers. | GAP-33, GAP-34. Plan `docs/plans/GAP-33_shared_sensor_attention_agent.md`. A secondary arm lets the attention agent use all aircraft inside the radius. Consequence: GAP-35 |
| D-034 | 2026-11-28 | adopted (author decision; amends D-033) | (1) Agents observe **all aircraft inside the 20 NM sensor radius**, not "the 3 nearest inside it": a fixed 3 is a designer choice. The proposed method's attention agent reads all of them. (2) **Seeds are 1, 2, 3 for every method**; no additional seeds are run or aggregated. Final evaluation keeps scenario seed 20 000, 100 episodes, n ∈ {3, 6, 9, 10, 20, 50}, both airspaces, as in all earlier rounds. | GAP-33. How fixed-width baselines realize (1) is Q-20; the plan implements k = 8 nearest inside the radius (the most that can occur at the training sizes) unless the author chooses otherwise |
| D-035 | 2026-11-28 | adopted (author decisions in the plan review) | For the GAP-33 round, which is the last training round before the paper: (1) headline metrics are safety (`los_rate`, `conflict_free`) **and** return per agent with equal weight; a method is "better" only if better on both. (2) QMIX in the main table: each model at its own training size, the n = 9 model at the unseen sizes; the rest in an appendix. (3) No 3-nearest VDN reference is trained; the fixed-width baselines use the 8-slot radius observation only (answers Q-20: option 1). (4) No cut-off rule: results are taken from the completed 2M-step runs, final checkpoint. | Plan `docs/plans/GAP-33_shared_sensor_attention_agent.md` §4.3, §5.3. Q-17 remains open only for an optional rule-chosen-checkpoint column |
| D-036 | 2026-11-30 | adopted (author decision) | The **PID stage is removed from the paper**: no hybrid PID + GNN-QMIX controller, no activation rule, no intervention count, no "hybrid decomposition" claim (C2), no PID-related hypotheses or future-work item. The paper presents GNN-QMIX only. Goals G05.5–G05.9 and the PID parts of G02.x, G06.4, G06.7 are **dropped**; GAP-04, GAP-05, GAP-12 (PID part) and GAP-15 no longer apply. Supersedes the stage-2 part of D-022 | author instruction in session 2026-11-30: "remove everything related with PID - we will not have it as part of the paper anymore" |
| D-037 | 2026-11-30 | adopted (author decisions) | Paper decisions: (1) keep the UAS framing and title (Q-01); (2) QMIX wording of GAP-35 confirmed; (3) abstract rewritten as problem → method → overall outcome, with no exact results; (4) no results bullet in the introduction; (5) no tuning disclosure and (6) no stability-history statement in the method section; (7) code and data available upon acceptance; (8) no run was restarted or resumed; (9) GCBF stays as future work; (10) GATv2 is not cited; (11) mixer equation (residual, ELU) confirmed; (12) r_detect = 20 NM confirmed (Q-10); (13) no mission-success rate (GAP-18); (14) bibliography choices `qmix-gnn`, `gnn_marl`, `iql` confirmed; the appendix paragraph on the 3-nearest VDN is dropped (run data not in the repo); `TODO(authors)` and "deferred" comments deleted from the paper. PID material stays in `docs/` for later work (amends D-036: goal files are not to be cleaned of PID) | author answers in session 2026-11-30 |
| D-038 | 2026-11-30 | adopted (author decisions) | (1) GAP-36 is accepted, not fixed: the paper states the 350 m altitude and explains it by the use of BlueSky-Gym for U-space / UAS traffic management, with the A320 model as a stand-in for a large passenger-carrying uncrewed aircraft. The first part is cited to the BlueSky-Gym paper; the stand-in reading is the authors' own statement (the BlueSky-Gym paper does not mention the A320; the author refers to the simulator's presentation, which was not available to check). (2) The appendix paragraph "History of the configuration" and its pointer in the results section are removed | author answers in session 2026-11-30; BlueSky-Gym paper (SESAR Innovation Days 2024) read 2026-11-30 |

---

## 6. Gap register

Seeded during Stage 1 by reading the paper against the simulator and PLAN.md. **Entries
are observations, not yet analyzed** (Stage 2 does that). Status: `open` → `resolved` (D-xxx)
| `accepted-risk` | `deferred` | `escalated` (Q-xx).

Severity: **H** blocks a core claim or goal · **M** affects an experiment or its fairness · **L** wording/consistency.

| ID | sev | observation | affects | status |
|---|---|---|---|---|
| GAP-01 | M | Training fleet sizes are inconsistent: §02 and Table 1 say "training at n=5"; §05 says n∈{2,4,8,16,…,n_max}; §06 says n∈{3,5,8}. | G05.4, G06.1, G06.9 | **resolved** (D-017): paper §02, §05, §06 and Table 1 now all say n ∈ {3, 6, 9} |
| GAP-02 | H | Execution model is unclear: §05 says that at activation the policy builds G and "queries the centralized Q-network to select the optimal joint corrective action". That is centralized execution, which conflicts with the CTDE framing and the decentralized broadcast channel (in QMIX the mixer is used only in training). | G05.3, G04.5, C1 | **resolved** (D-018): decentralized execution, mixer in training only |
| GAP-03 | H | A centralized Q-network on a fixed z can't by itself output per-agent actions for variable n. The paper doesn't say how per-agent utilities, z and $Q_{tot}$ combine, or how monotonicity/IGM is kept. | G05.3, T1 | **resolved** (D-019): per-agent utilities from the GCN agent, monotonic GAT mixer; monotonicity and any-n forward/backward are tested |
| GAP-04 | M | Two activation triggers: "when any other agent enters $r_{\text{detect}}$" vs the per-vehicle rule $s^i<\theta$ (Eq. 4). Which governs, and is activation per-vehicle or fleet-wide? | G05.6 | **resolved** (D-020): the sensor-radius rule governs, per vehicle |
| GAP-05 | M | Training of $s^i$ is under-specified: §03 says it approximates the CBF condition (needs a supervised/auxiliary loss and a defined $h^{ij}$); §05 gives no loss. Also, $h^{ij}$ (CBF) collides with $h^i_t$ (GRU) in notation. | G03.4, G05.6, G01.1 | deferred (D-020): the safety score is no longer the switch; kept as a possible extension. Notation clash still to fix if it returns |
| GAP-06 | H | Dynamics mismatch: the paper's PID outputs thrust/pitch/roll/yaw rate (6-DOF UAS). BlueSky is a point-mass airliner model with HDG/SPD/ALT commands (A320, FL350, 5 NM separation, 150 kt). | G05.5, G03.3, G04.1, G00.2 | **resolved** (D-021): HDG/SPD commands; paper updated. Framing part stays in Q-01 |
| GAP-07 | M | Latency scale: δ∈{0,0.1,0.5,1.0} s, but a `sector_cr` control step is `ACTION_FREQUENCY`=5 × `DT`=1 s = **5 s** of sim time. All proposed δ fall inside one step unless step timing changes. | G04.3, G06.6, T3 | deferred (D-022) |
| GAP-08 | L | Node features include "received reward" and "current action". Reward isn't available at decentralized execution time, and current action is circular at decision time. | G05.1 | **resolved** (D-027): both features dropped, as in TransfQMix |
| GAP-09 | M | Static obstacles and non-cooperative intruders (m) don't exist in the BlueSky envs. They must be added (e.g. `bs.traf.cre` aircraft not in `env.agents`). | G04.1, G04.3 | deferred (D-022) |
| GAP-10 | M | The motivation (and the §06 custom 3D env) relies on vehicles entering and leaving mid-episode. The BlueSky envs have fixed n per episode and all-or-nothing termination (PLAN.md fact 7), and there's no per-agent death masking. | G04.1, G05.4, G06.10 | accepted-risk (D-023): fleet size is fixed within an episode and varies between episodes; the observation graph still changes as vehicles enter and leave the sensor radius. Stated as a limitation in the paper |
| GAP-11 | M | Validation environments: the paper names a 2D navigation benchmark + a custom 3D 6-DOF env. The implementation uses BlueSky. Replace or add? (`% TODO(authors)` in `06_experiments.tex`) | G06.10, G00.2 | **resolved** (D-023) |
| GAP-12 | M | Action design: 15 discrete absolute actions (D-007) vs "corrective commands relative to the PID baseline". MAPPO/GCBF are naturally continuous. | G05.7, G03.2 | deferred (D-022) |
| GAP-13 | H | Baseline fairness: VDN/IQL and parameter-shared IPPO/MAPPO-with-local-critic *are* n-transferable. The "QMIX/MAPPO not transferable" row may be challenged, and InforMARL/GraphMIX/QMIX-GNN are discussed but not compared against. | G03.1, G03.2, G06.4, G06.9 | **resolved** (D-024, D-027): baselines QMIX, VDN, IQL; VDN and IQL on the fixed k-nearest observation are evaluated zero-shot |
| GAP-14 | M | Emergence metrics (heading-direction entropy, trajectory MI, deadlock) have no operational definitions yet. | G06.2, G06.8 | deferred (D-025): concepts removed from the paper |
| GAP-15 | M | C2 needs a defined "end-to-end MARL" comparator and a rule for transitions where no agent is overridden (do they train the Q-net?). | G05.11, G06.7, T2 | half resolved: the end-to-end comparator is GNN-QMIX without the PID layer (D-022). The rule for transitions with no active vehicle is open (PID + GNN-QMIX plan) |
| GAP-16 | L | Bibliography TODO-VERIFY: `qmix-gnn`, `gnn_marl` (placeholders), GCBF author list, GraphMIX year/venue. | paper | **resolved** 2026-11-30: every entry checked online, see work log 2026-11-30 (4). Authors to confirm the three entries marked `CHOSEN` (`qmix-gnn`, `gnn_marl`, `iql`) |
| GAP-17 | L | Missing nomenclature symbols: $L$ (GNN layers), $h^{ij}$, $\alpha$, $d$ readout composition. | G01.1 | open: the paper's nomenclature was rewritten on 2026-11-25; `docs/goals/01_nomenclature.md` still has to follow |
| GAP-18 | M | "Mission success" per env: `merge` ends for everyone when any aircraft finishes; `sector_cr` truncates when all have left. Per-agent success needs a definition. | G04.2, G06.2 | **resolved** 2026-11-30 (D-037): no mission-success rate; the paper reports conflict-free episode rate and LoS rate |
| GAP-19 | M | Scaling rule for zero-shot tests: does airspace size grow with n (constant density) or stay fixed (rising density)? This changes what "generalization" means. | G06.1, G04.1, D1 | **resolved** (D-029): both rules are evaluated |
| GAP-20 | M | Sum pooling in the readout scales with n, so z's distribution shifts at unseen n. That may hurt zero-shot even though the dimension is fixed (C1 is about dimension/invariance, not distribution). | G05.2, T1, D1 | **resolved** (D-019): mean and max readouts, mean aggregation in the mixer, mean team reward |
| GAP-21 | M | Env observations hold only the `NUM_AC_STATE`=3 nearest *agents*. For n≤3 the obs is shorter than the declared `Box(24,)` (17 at n=3, 10 at n=2), which breaks fixed-shape code for the n=3 sweep (INF-4) and the {3,5,8} / {2,4,…} training sets. For n>4, agents beyond the 3rd neighbor are invisible to the policy. | INF-4, D-007, G04.1, G05.1 | **resolved** for the adapter (D-016). The raw env (`obs_mode="env"`) is unchanged |
| GAP-22 | L | Env-wrapper unit/doc mismatches: the speed action adds a "kt" delta (20/3) to CAS in m/s before converting, so the effective step is ≈±13 kt, not ±6.7 kt. `merge` compares `DISTANCE_MARGIN` (labeled km) with a distance in NM. The obs docstrings say "heading difference", but the code computes the relative-velocity track angle. The `merge` docstring lists FAF distance and a FAF-reached flag that the obs doesn't contain. | G04.1, G05.1, G05.7 | open |
| GAP-24 | M | With D-016 the per-agent obs width depends on n. (a) Any network that reads `obs` directly (QMIX/MAPPO agents, not only the mixer/critic) is now n-specific, so the baselines' "not transferable" result is partly a product of our observation design; a reviewer may ask for a fixed-width (k-nearest or pooled) baseline. This changes the GAP-13 picture. (b) The concatenated state grows as n·(7n−4): 51, 228, 531 for n = 3, 6, 9 and 17 300 at n = 50. | G03.1, G03.2, G04.5, G05.1, G06.4 | **resolved**: (a) D-027 (k-nearest observation for VDN and IQL; QMIX stays n-specific by design), (b) D-026 (entity state) |
| GAP-23 | L | `algorithms/qmix_bluesky.py` has no origin header (source path, pinned commit, list of changes), which S-06 requires. `mappo_bluesky.py` has one to copy from. | G03.1 | open |
| GAP-25 | M | `sector_cr` spawns aircraft uniformly at random, so pairs can start inside the 5 NM minimum. Such pairs count in `los_pair_steps` and make `conflict_free` 0 whatever the policy does (seen in smoke runs at n = 9; expected for almost every episode at n = 20 and 50), but they are not counted in `los_events`. The conflict-free rate cannot be a primary metric at large n unless spawning or the metric changes. | G06.2, G06.5, G06.9, G04.1 | **resolved** (D-028): 6 NM minimum spawn separation; tested at n = 9 and n = 50 |
| GAP-26 | L | `algorithms/gnn_qmix/train.py` cannot resume from a checkpoint. A killed HPC job has to start again. | G05.4 | open; planned in `docs/plans/GAP-33_shared_sensor_attention_agent.md` §3.5 (resume saves, idempotent `run_task.sh`, watchdog), author direction 2026-11-28 |
| GAP-27 | L | The paper was rewritten on 2026-11-25 (new sections `06a`, `06b`, new claims and contribution list). `docs/goals/*` still quote the old text in their "Paper basis" lines, and the paper has not been compiled (INF-2). | all goals, INF-2 | open |
| GAP-28 | L | In the fixed airspace at n = 50 with 6 NM spawn separation the sector is nearly full; sectors that cannot hold the fleet are redrawn, so the n = 50 fixed-airspace scenarios are biased toward the larger sectors (2400–3750 NM² range). | G06.5, D-028 | open |
| GAP-29 | L | The k-nearest baselines see the 3 nearest aircraft at any distance, while GNN-QMIX sees only aircraft inside r_detect = 20 NM. The two observations differ in range as well as in structure. | G03.1, G06.4, D-027 | open |
| GAP-30 | H | The QMIX baseline's value estimate diverged in all nine runs of 2026-11-25 (loss 1e5 to 1e11, Q_tot of 1e4 to 1e6 where the true value is about -14). Measured causes: (a) the env's airspeed feature, (tas - 150) / 6, has std 4.3 and max 13.7 in the entity state while all other entries are within about ±3, and CleanMARL's mixer builds its weights as abs(Linear(state)), so at initialization dQ_tot/dq_i is about 53; (b) with (a) removed the loss still rises (2 to 300 over 200 000 steps at n = 6) unless the target networks move more slowly. | G03.1, G06.4, D-008, D-032 | fixed for QMIX by D-032, **verified only to 200 000 steps at n = 6, seed 1**; confirm on the full 2026-11-26 runs. The same airspeed feature is still unscaled in every agent's observation and in the GAT mixer's state (no divergence seen there) |
| GAP-31 | M | VDN (3-nearest) drifts late in training in the 2026-11-25 runs: loss rises from about 0.005 to 3.8 and 5.2 (seeds 3 and 2) and to 0.12 (seed 1) by 2 000 000 steps, and the training-time evaluation return gets worse after about 800 000 steps in seed 2 (n = 9: -3.5 to -11.4). The final checkpoint is therefore not the best VDN policy. IQL and the GCN + VDN ablation show no such drift. Update 2026-11-27: GNN-QMIX seeds 2 and 3 show it too (loss up to 1.2 and 2.2; seed 3 at n = 9: best return -4.2 at 1 560 000 steps, -14.2 over the last ten evaluations). Cause not investigated. | G03.1, G06.4 | open; decide before VDN numbers are reported (report as is, select the checkpoint by a rule, or stabilize and rerun). Update 2026-11-27: analysis and rerun plan in `docs/plans/GAP-31_training_stability.md` (in-review) |
| GAP-32 | H | GNN-QMIX is not failing to learn: in the 2026-11-25 runs its training-time return matches or beats the GCN + VDN ablation until about 1.5M steps (n = 9, mean of 3 seeds, 1.0M–1.5M: about -5.8 against -7.0), then its loss rises in all three seeds (0.03 → 0.10 / 0.28 / 0.95 in the last 250 000 steps) and the return falls (about -9.9 against -5.2); only `final.pt` was evaluated. Read from the code, the GAT mixer has three amplifiers the ablation lacks: (a) its state input carries the unscaled airspeed of GAP-30 (`qmix_airspeed_div` reaches only `QMixer`), (b) `h` reaches the mixer with gradients, so the mixer loss reshapes the GCN trunk that selects actions, (c) `w1`, `w2` = `abs(Linear(g))` on unnormalized residual GAT features, so dQ_tot/dQ_i is unbounded. Also noted: with `mixer_graph="full"` the attention ranks neighbors identically for every agent. Which of these (or of the shared causes in GAP-31) drives the drift is **not measured** | G05.3, G05.4, G06.4, G06.7 | open; plan `docs/plans/GAP-31_training_stability.md` (in-review) |
| GAP-33 | H | The compared methods did not observe the same thing in any run so far: the GCN agent sees every aircraft inside `r_detect_nm` = 20 NM, VDN and IQL see the 3 nearest at any distance (D-027), QMIX sees all aircraft at any distance. Results therefore mix what is observed with how it is processed. GAP-29 logged the VDN/IQL part on 2026-11-25 with severity L and it was not acted on before two full run rounds. | G03.1, G05.1, G06.4, D-027 | open; decided by D-033; plan `docs/plans/GAP-33_shared_sensor_attention_agent.md` (in-review). Supersedes GAP-29 |
| GAP-34 | M | In the 2026-11-27 rerun the GCN agent with a sum mixer loses to the 3-nearest MLP with the same mixer from n = 6 up, and the gap grows with density (return per agent, final checkpoint: n = 9 -3.03 against -1.97, n = 50 -42.6 against -28.3; HPC summary, ad-hoc aggregation). Read from the code: `GCNAgent` averages neighbors with degree-normalized weights, so the nearest aircraft is diluted as density rises and node degree at n = 20, 50 is outside the training range. Not isolated by a run (observation also differed, GAP-33). | G05.2, G05.3 | open; same plan (attention agent, mean-vs-attention ablation at identical observation) |
| GAP-35 | M | With a fixed 3-nearest observation the QMIX baseline's agents run at any fleet size under decentralized execution (D-018); only its mixer training is tied to one n. The statement that QMIX "cannot be evaluated at another n" then describes the old full observation, not QMIX. The paper's motivation and the `not_evaluable` row of Table 1 need rewording as a training-time limitation. | G03.1, G06.9, D-018, D-024 | **resolved** 2026-11-30 (D-037): wording confirmed (QMIX's mixer training is tied to n; its agents can run at another n) |
| GAP-36 | M | **Measured** 2026-11-30 in the running env: aircraft fly at **350 m** altitude and 150 m/s CAS (about 292 kt), not at FL350. The env source comments `ALTITUDE = 350` as "In FL" but `bs.traf.cre()` takes SI units. The speed step is 6.67 m/s (about 13 kt), not 6.67 kt (see GAP-22). The paper stated FL350 and now states the measured values. All results were produced under these conditions; an A320 at 292 kt at 350 m is not a realistic cruise condition, and a reviewer may ask. | G04.1, G06.1, paper `06a` | **accepted** 2026-11-30 (D-038): stated in the paper with the UAS motivation; no rerun |

---

## 7. Open questions for the authors

Agents and code contributors **don't decide these**. Record the answer as a D- entry when given.

| ID | question | from | status |
|---|---|---|---|
| Q-01 | UAS vs airliners: keep the "UAS" framing with scaled separation/speeds in BlueSky, or reframe as ATM/AAM? What dynamics level does the PID act on? | PLAN.md §6; GAP-06 | **answered** 2026-11-30 (D-037): keep the UAS / AAM framing and the title |
| Q-02 | Primary env: `sector_cr` (individual goals), `merge` (shared goal), or both? | PLAN.md §6; GAP-18 | open |
| Q-03 | Action discretization (15 now) vs a continuous method (FACMAC / MAPPO-continuous); absolute vs residual-on-PID actions | PLAN.md §6; GAP-12 | deferred (D-022) |
| Q-04 | Does BlueSky replace the "2D navigation benchmark", or come in addition? What happens to the custom 3D env? | PLAN.md §6; GAP-11 | **answered** 2026-11-25: BlueSky replaces both (D-023) |
| Q-05 | Which training fleet sizes are canonical: n=5, {3,5,8}, or {2,4,8,16,…}? | GAP-01 | **answered** 2026-11-17: {3, 6, 9} (D-017) |
| Q-06 | Is execution meant to be decentralized (CTDE) or centralized-on-activation? | GAP-02 | **answered** 2026-11-25: decentralized, TransfQMix principle (D-018) |
| Q-07 | Confirm the artifact backend (HF Hub proposed, D-013). Who creates the org, and what is it named? | 2026-11-07 item 2 | open |
| Q-08 | Work-coordination mechanism (who is working on what, claims, "next"): under discussion, not implemented | 2026-11-07 item 3 | open (discussion) |
| Q-09 | GAP-08 in plain words: the old paper put each vehicle's "received reward" and "current action" on its graph node. A vehicle decides from its node features, but the reward only exists after it has acted, and the current action is the thing being decided, so neither can be an input at decision time. Options: (a) drop both (proposed, and what the code does; TransfQMix also drops last actions), (b) use the previous step's action, (c) previous action and previous reward. Which? | GAP-08 | **answered** 2026-11-25: drop both, follow TransfQMix (D-027) |
| Q-10 | Value of the sensor radius r_detect. Proposed 20 NM (sector diameter ≈ 55–70 NM, separation minimum 5 NM, head-on closing ≈ 100 s before a 5 NM loss at 20 NM). | D-020, D-026 | **answered** 2026-11-30 (D-037): 20 NM confirmed |
| Q-11 | Zero-shot scaling rule: keep the sector size fixed (density rises with n, current behavior) or grow the area with n (constant density)? Also: are the evaluation sizes {10, 20, 50} final (is n = 12 wanted)? | GAP-19 | **answered** 2026-11-25: both rules (D-029). Evaluation sizes stay {10, 20, 50} |
| Q-12 | Baseline observation. Now QMIX/VDN/IQL read the all-agents vector (width depends on n), so they cannot be evaluated at another n at all. Alternative: give them a fixed k-nearest observation so VDN and IQL can be evaluated zero-shot, which is the stronger comparison. Which goes in the paper? | GAP-24a, GAP-13 | **answered** 2026-11-25: fixed k-nearest observation for VDN and IQL (D-027) |
| Q-13 | Should TransfQMix itself be a baseline? It is the closest prior method and reviewers are likely to ask. Not implemented. | D-018, D-024 | on hold (D-031): add after the first results |
| Q-14 | Success metric. `sector_cr` has no "mission complete" event, and aircraft can spawn already in conflict (GAP-25). Options: change spawning so no pair starts inside 5 NM (needs an env subclass), ignore pairs in conflict at t = 0, or report LoS rate and LoS events only. Is a mission-success rate still wanted? | GAP-18, GAP-25 | **answered** 2026-11-25: change spawning so no pair starts in conflict (D-028) |
| Q-15 | Step budget. A jointly trained GNN-QMIX run spends 2M steps over three fleet sizes; each baseline spends 2M at one size. Keep equal budget per run (current), or equal budget per fleet size? | D-026 | **answered** 2026-11-25: budget per fleet size (D-030) |
| Q-16 | Paper scope changes made on 2026-11-25 need author sign-off (S-04): theoretical claim 3 (latency) removed; claim 1 restated as two propositions; the novelty sentence "no prior work resolves the agent-count coupling" removed because TransfQMix does; safety score / CBF threshold moved to future work; "PID action as input to the policy" left undecided; MAPPO and GCBF only in related work. | D-018…D-025 | **answered** 2026-11-25: approved (D-031) |
| Q-17 | Which checkpoint is reported for every method: the final one (current rule, D-026), or one selected by a fixed rule on training-size evaluations only (proposed in `docs/plans/GAP-31_training_stability.md` §3.3: centred 5-evaluation mean of the return at the training sizes)? The rerun writes both. | GAP-31 | open |
| Q-18 | After the GAP-31 rerun: (a) which GNN-QMIX arm is "the proposed method" (A shared stabilizers, B + detached `h`, C + LayerNorm in the mixer, which changes the mixer equation in the paper); (b) do the stabilized runs of every method replace the 2026-11-25/26 result sets, which would also remove the QMIX-only settings of D-032? | GAP-31, GAP-32, D-032 | open |
| Q-19 | In the 2026-11-27 rerun plain VDN on a 3-nearest MLP is n-agnostic and the best method at n ≥ 6. If, with identical observations (D-033), the proposed method matches VDN but does not beat it, what does the paper claim? Options seen so far: the mixer's gain over the sum at identical agent; scaling when the agent may use all aircraft inside the sensor radius (`attn_qmix_all`); a negative result on mixers for this reward structure. | GAP-33, GAP-35 | **answered** 2026-11-30 (D-037): the paper claims that the graph encoder + graph mixer matches or exceeds the baselines at the training sizes and outperforms them at unseen sizes; no exact numbers in the abstract |
| Q-20 | VDN, IQL and QMIX have fixed-width inputs. How do they observe "all aircraft inside 20 NM" (D-034)? Options in `docs/plans/GAP-33_shared_sensor_attention_agent.md` §3.4: (1) k = 8 nearest inside the radius, k = largest training fleet − 1, so nothing is cut at the training sizes (implemented by the plan); (2) pooled, which is the existing GCN + VDN ablation; (3) hand-made fixed summary; (4) QMIX only: full observation at its own n. | D-034, GAP-33, GAP-35 | **answered** 2026-11-28: option 1 (D-035) |

---

## 8. Work log

Append-only, newest last. Format: date · who / agent · machine · what · tests (S-20) · IDs
touched, then `State:` (branch, last commit, running jobs) and `Next:` (concrete next step), per S-22.

- **2026-11-07** · Aadit-Farhan Khan with Claude Code (Claude Opus 5.5) · Stage 1 started.
  Initialized git repo (`main`). Added submodules `simulator/third_party/bluesky-gym` @
  `3a536c0` and `algorithms/third_party/cleanmarl` @ `5cf837e`. Created `.gitignore`,
  `pyproject.toml`, `CLAUDE.md`, `AGENTS.md`, `README.md`, this record, `docs/goals/*`
  (paper → goals), `docs/plans/_TEMPLATE.md`, `configs/README.md`, PR template. Seeded GAP-01…20
  and Q-05/Q-06. Not done: no venv (dev machine lacks Python 3.12/`uv`), so `random_rollout` and
  `pytest` were **not run** before the initial commit (S-12 exception for the scaffold commit
  only). Paper not built (no `new-aiaa.cls` / `latexmk`).
  IDs: INF-1, D-001…D-011, G01.1, G00.3, GAP-01…20, Q-05, Q-06.
- **2026-11-07 (2)** · Aadit-Farhan Khan with Claude Code (Claude Opus 5.5) · aadit-mbp ·
  Added the multi-machine and collaboration standards: change discipline S-18…S-21 (D-012),
  `docs/HANDOFF.md` + `.env.example` (S-22, D-015), `docs/ARTIFACTS.md` +
  `artifacts/registry.toml` (S-23, D-013 *proposed*), run-ID machine suffix + `config_sha`
  (D-014, amends S-10), `tools/check_docs.py` (INF-10). Updated CLAUDE.md, AGENTS.md, PR template,
  README, `.gitignore`. Item 3 (who-works-on-what board) is **not implemented**; it's under
  discussion as Q-08. Tests: T0 pass (also checked that it catches planted errors); T1/T2 not
  applicable (no code touched in an area with tests).
  IDs: D-012…D-015, S-18…S-23, INF-7…INF-10, Q-07, Q-08.
  State: `main`, uncommitted, awaiting confirmation to commit (S-21); no git remote yet (INF-9).
  Next: decide Q-08 (coordination board) and Q-07 (artifact backend); create the GitHub remote; then Stage 2 gap analysis.
- **2026-11-09** · Aadit-Farhan Khan with Claude Code (Claude Opus 5.5) · aadit-mbp ·
  Read-only inventory: compared the states, actions and reward variables the paper proposes with
  what `sector_cr` / `merge` (mergev3) expose (answer given in chat, not saved as a doc). BlueSky
  isn't installed here, so `bs.traf` fields weren't introspected. Logged GAP-21 (obs length depends
  on n for n≤3; only 3 neighbors visible) and GAP-22 (unit/doc mismatches in the env wrappers).
  No code changed. Tests: T0 pass; T1/T2 not applicable.
  IDs: GAP-21, GAP-22.
  State: `main`, uncommitted (on top of the 2026-11-07 (2) changes), no remote.
  Next: same as the previous entry. GAP-21 should be considered before INF-4.
- **2026-11-09 (2)** · Aadit-Farhan Khan with Claude Code (Claude Opus 5.5) · aadit-mbp ·
  INF-6: installed `uv` 0.13.7 (Homebrew), created `.venv` (CPython 3.12.16, gitignored), ran the
  PLAN.md §1.3 installs and `uv pip install -e .`. Resolved: bluesky-simulator 1.1.1,
  bluesky-navdata 1.0.0, numpy 2.3.4, torch 2.9.0, pettingzoo 1.25.0, marlbench 0.0.5,
  gymnasium 1.2.1, tyro 0.9.35, stable-baselines3 2.9.2, pytest 9.2.0. First BlueSky import
  built `~/bluesky/cache/navdata.p`. Smoke test: `make_env` for `sector_cr` and `merge` (n=5),
  50 random steps each, obs (24,), in separate processes. No repo code changed.
  Tests: T0 pass; T2 pass (`random_rollout --env sector_cr` and `--env merge` 100 steps each; `pytest` 1 passed).
  IDs: INF-6.
  State: `main`, uncommitted, no remote. `.venv` is local to this machine.
  Next: INF-7 (lock file, so other machines get the same env), then INF-3/INF-4 (mind GAP-21 at n=3).
- **2026-11-09 (3)** · Aadit-Farhan Khan with Claude Code (Claude Opus 5.5) · aadit-mbp ·
  Baselines. INF-5 (part): QMIX smoke run (`qmix_bluesky.py`, sector_cr, n=5, 3000 steps) passes
  in `.venv` and logs rollout/eval/train scalars; `train/loss` ≈1e3 as before (rewards unnormalized).
  G03.2: wrote `docs/plans/G03.2_mappo_baseline.md`, **approved by Aadit-Farhan Khan 2026-11-09**,
  then created `algorithms/mappo_bluesky.py` (CleanMARL `mappo.py` @ `5cf837e` + origin header + the
  same 3 edits as the QMIX copy). Smoke runs on `sector_cr` and `merge` (n=5, 3000 steps) wrote all
  plan §2 tags; entropy ≈2.69 ≈ ln 15. Logged GAP-23 (QMIX copy lacks its S-06 header). The plan's
  §6 notes that a MAPPO actor with `agent_ids=False` is n-transferable, which bears on Table 1 (GAP-13).
  Tests: T0 pass; T2 pass (`random_rollout` both envs; `pytest` 1 passed). No T1 tests exist for `algorithms/`.
  IDs: INF-5, G03.2, GAP-23, GAP-13.
  State: `main`, uncommitted, no remote. Smoke-run outputs only in the session scratchpad (not kept).
  Next: authors decide how Table 1 treats MAPPO transfer (GAP-13); INF-5 simple_spread sanity run;
  INF-7 lock file.
- **2026-11-17** · Aadit-Farhan Khan with Claude Code (Claude Fable 5.2) · aadit-mbp · branch `gap_address` ·
  GAP-01. Probed the raw envs first: per-agent obs is 17 / 24 / 24 for n = 3 / 6 / 9 (not linear; n = 3
  mismatches the declared 24), and extra non-agent aircraft are accepted by BlueSky but invisible to
  obs and reward. Author decision: training sizes n ∈ {3, 6, 9} agents (D-017). Built the observation
  builder (`marl/interfaces/observation.py`, adapter `obs_mode`, D-016; plan
  `docs/plans/GAP-01_observation_builder.md`). **Measured** in both envs: obs width 17 / 38 / 59 / 80
  for n = 3 / 6 / 9 / 12 (declared = actual, +21 per +3 agents); concatenated state 51 / 228 / 531 / 960
  (quadratic, GAP-24). QMIX and MAPPO smoke runs pass at n = 3 and n = 9 (n = 3 could not run before).
  Paper: §02, §05, §06 and Table 1 now state n ∈ {3, 6, 9}; evaluation sizes {10, 20, 50} untouched.
  Updated README, PLAN.md, ARTIFACTS.md and goals 00/03/05/06 to match.
  Tests: T0 pass; T1 pass (`pytest marl/tests`, 6 passed; 1 passed before the change); T2 pass
  (`random_rollout` both envs; `pytest` 6 passed).
  IDs: GAP-01, GAP-21, GAP-24, D-016, D-017, Q-05, G04.1, G05.1, G06.1.
  State: `gap_address`, uncommitted, no remote.
  Next: GAP-02 (execution model). Authors: confirm evaluation sizes (is n = 12 wanted?) and see GAP-24.
- **2026-11-25** · Aadit-Farhan Khan with Claude Code (Claude Fable 5.2; one sub-agent rewrote `paper/`) ·
  aadit-mbp · branch `gap_address` ·
  Author decisions on the gap register (D-018…D-025): TransfQMix-style decentralized execution; GNN-QMIX =
  GCN agents + monotonic GAT mixer; sensor-radius graph and trigger; HDG/SPD actions; BlueSky replaces the
  other environments; baselines QMIX, VDN, IQL; latency, intruders/obstacles and action design on hold;
  emergence analysis removed. By author direction this session covered several gaps and areas at once
  (exception to S-18/S-19). Wrote and got approved `docs/plans/G05.3_gnn_qmix.md`, then built:
  `algorithms/gnn_qmix/` (networks, train, evaluate, common), `marl/metrics.py`, adapter `state_mode="entities"`
  plus per-step safety metrics, `configs/*.json`, `tools/plot_results.py`, `tools/hpc/` (matrix, task
  launcher, Slurm template), `docs/RUNBOOK.md`. Step limit: 2 000 000 per run (BlueSky-Gym's examples use
  2e6). Paper: all sections rewritten to the new scope following TransfQMix's structure; results section
  `06b_results.tex` is an empty skeleton with `% TODO(results)` markers; no numbers entered (S-14);
  bibliography entries added only from the TransfQMix PDF, `gcn`, `gat`, `iql` are TODO-VERIFY (S-15).
  The paper was **not compiled** (INF-2). **Smoke runs only** (3000 steps, not results): all four algorithms
  and the GCN + VDN ablation train; GNN-QMIX trained on {3, 6, 9} evaluates at n = 10, 20, 50 with the same
  weights; a QMIX n = 3 checkpoint reports `not_evaluable` at n = 10; the plotting tool produced tables and
  figures. About 200 env steps/s for the joint run on this laptop. Slurm template not run on a cluster.
  Found: aircraft can spawn in conflict (GAP-25); no resume (GAP-26); goal files lag the paper (GAP-27).
  Tests: T0 pass; T1 pass (`pytest marl/tests` 10 passed, `pytest algorithms/tests` 17 passed; 6 passed before
  the change); T2 pass (`random_rollout` both envs; `pytest` 27 passed).
  IDs: D-018…D-026, GAP-02…GAP-15, GAP-17…GAP-20, GAP-24…GAP-27, Q-01, Q-03, Q-04, Q-06, Q-09…Q-16, G03.1,
  G04.5, G05.1…G05.4, G06.2, G06.3, G06.8, G06.10.
  State: `gap_address`, uncommitted (includes the 2026-11-17 changes), no remote. Nothing running.
  Next: authors answer Q-09…Q-16 (Q-12 and Q-14 change what is run). Fill the cluster lines in
  `tools/hpc/train_array.sbatch`, then launch tasks 1–30 per `docs/RUNBOOK.md`. Then the PID + GNN-QMIX plan.
- **2026-11-25 (2)** · Aadit-Farhan Khan with Claude Code (Claude Fable 5.2) · aadit-mbp · branch `gap_address` ·
  Applied the author's answers to Q-09…Q-16 (D-027…D-031). (1) VDN and IQL read a fixed 3-nearest
  observation, train jointly at {3, 6, 9} and are evaluated zero-shot; QMIX stays full-observation and
  fixed-n. (2) `simulator/bluesky_marl/custom_envs.py`: `ConfigurableSectorCR` with 6 NM minimum spawn
  separation and sector-area scaling; **measured** minimum initial separation > 5 NM over 8 seeds each at
  n = 9 and n = 50. (3) Zero-shot evaluation runs every fleet size in both airspaces (`fixed`, `density`).
  (4) Budget is 2 000 000 steps per training fleet size; all step counts are per fleet size. (5) Paper
  updated for all of this; signed-off items marked. Run matrix is now 18 core tasks + 3 ablation tasks.
  Table 1 gained a VDN / IQL row that only restates the central hypothesis (authors to review).
  **Smoke runs only** (1500 steps per size, not results): tasks 1, 4, 7, 10, 19 ran through
  `tools/hpc/run_task.sh` (train, evaluate at n = 3…50 in both airspaces, aggregate). Logged GAP-28, GAP-29.
  Still open: Q-10 (r_detect = 20 NM is a proposed value), Q-01 framing/title, Q-02, Q-07, Q-08.
  Tests: T0 pass; T1 pass (`simulator/tests` 4, `marl/tests` 10, `algorithms/tests` 22); T2 pass
  (`random_rollout` both envs; `pytest` 36 passed).
  IDs: D-026…D-031, GAP-08, GAP-13, GAP-18, GAP-19, GAP-24, GAP-25, GAP-28, GAP-29, Q-09…Q-16, G03.1, G04.1,
  G06.1, G06.3.
  State: `gap_address`, committed and pushed to `origin` (see `git log`). Nothing running.
  Next: confirm Q-10; fill the cluster lines in `tools/hpc/train_array.sbatch` and launch tasks 1–18
  (`docs/RUNBOOK.md`). Then the PID + GNN-QMIX plan (G05.5–G05.9).
- **2026-11-25 (3)** · Aadit-Farhan Khan with Claude Code (Claude Fable 5.2) · nova (ISU Nova HPC, first use) · branch `gap_address` ·
  Set the project up on the cluster and launched the run matrix. Clone at `/work/flemingc/akhan1/gnn_marl`
  (commit `5eb5f5f`), venv `.venv` with the D-005 pins and CPU-only `torch==2.9.0`. Filled the cluster lines of
  `tools/hpc/train_array.sbatch` (partition `nova`, account `flemingc`, 72 h, optional `RUNS_DIR` and extra
  training flags) and the "Cluster specifics" of `docs/HANDOFF.md`. No config, method or hyperparameter changed;
  `artifacts/registry.toml` has no entry, so nothing to reuse (S-23).
  Launched 18:47 CST, one Slurm array per method, results under
  `/work/flemingc/akhan1/gnn_marl_experiments/Nov25_<METHOD>/`: GNN-QMIX tasks 1–3 job `17768552`, VDN 4–6 job
  `17768553`, IQL 7–9 job `17768554`, QMIX 10–18 job `17768555`, ablation 19–21 job `17768571`. All 21 started;
  status table in `Nov25_STATUS.md` in that folder (refresh with `make_status.py`).
  **Measured** in the first 10 minutes (not results): 18 to 29 steps/s per fleet size for the joint runs, 48 to
  121 for QMIX, which is 2 to 3 times slower than the `aadit-mbp` estimate in the runbook; projected end of
  training Thu Nov 26 for most runs, about 02:00 Fri Nov 27 for the slowest joint runs, inside the 72 h limit.
  Observed, not investigated: (a) BlueSky prints a caught `ArgumentError: txt2hdg needs either a float`
  traceback now and then (tasks 8, 18) and training continues; (b) the QMIX training loss grew to 1e5–1e6 in
  all nine QMIX runs within 40 000 steps while the joint methods stay near 0.02. Neither has a GAP entry yet.
  Tests: T0 pass (`check_docs` 0 problems, before and after); T2 pass (`random_rollout`; `pytest` 36 passed);
  smoke task 1 through the Slurm script (job `17768517`, 1500 steps per size) ended with `wrote …/eval_zero_shot.csv`.
  IDs: G05.4, G06.3, G06.4, G03.1, D-005, D-030, GAP-26, S-22, S-23.
  State: `gap_address`, committed and pushed to `origin` (see `git log`); the jobs run the code of `5eb5f5f`.
  Running: Slurm jobs `17768552`, `17768553`, `17768554`, `17768555`, `17768571` on Nova, writing to
  `/work/flemingc/akhan1/gnn_marl_experiments/Nov25_*`; they are killed at about 18:47 on Sat Nov 28 if unfinished.
  Next: after the jobs end, rerun `make_status.py` and check that all 21 run directories have `final.pt` and
  `eval_zero_shot.csv`; resubmit any dead task id (no resume, GAP-26). Authors to look at the QMIX loss before
  its numbers are used. Then aggregate per RUNBOOK §6 over a folder of symlinks to the run directories, and
  publish the checkpoints (Q-07 still open).
- **2026-11-25 (4)** · Aadit-Farhan Khan with Claude Code (Claude Fable 5.2) · aadit-mbp · branch `gap_address` ·
  INF-2 (part): added `paper/render.sh` (pdflatex → bibtex → pdflatex ×2; by-products go to
  `$TMPDIR/gnn-marl-paper-build`, only `paper/main.pdf` is written to the repo and it is gitignored; opens
  the PDF in a VS Code tab) and `.vscode/tasks.json` (default build task "Render paper", Cmd+Shift+B).
  README build instructions updated. This machine has BasicTeX 2026 without `latexmk`, so the script does
  not use it. **The paper itself was not compiled**: `new-aiaa.cls` is still missing, the script stops with
  a message saying so. The script was exercised on a toy `article` document only (success, undefined
  citation warning, and LaTeX error paths). Unknown until the class is present: whether BasicTeX has every
  package the class needs, and whether `new-aiaa.bst` ships with the template.
  Tests: T0 pass (before and after). T1/T2 not run (no Python code changed).
  IDs: INF-2.
  State: `gap_address`, uncommitted (committed with entry (5)). Nothing running.
  Next: copy `new-aiaa.cls` (and `.bst`) into `paper/`, run `paper/render.sh`, install any missing
  packages with `tlmgr`, then close INF-2. Otherwise unchanged from entry 2026-11-25 (3).
- **2026-11-25 (5)** · Aadit-Farhan Khan with Claude Code (Claude Fable 5.2) · aadit-mbp · branch `gap_address` ·
  INF-2: the author added `new-aiaa.cls` and `new-aiaa.bst` to `paper/` (untracked). `paper/render.sh` then
  failed on `newtxtext.sty` not found: BasicTeX lacks packages the class loads. Installed into the user tree
  (`tlmgr --usermode install`, no sudo): abstract, preprint (authblk), enumitem, footmisc, lettrine, newtx,
  quoting, titlesec, xstring, kastrup, fontaxes, tex-gyre, txfonts. The paper now **compiles**: no LaTeX
  errors, no undefined citations or references. Remaining output, not fixed here (S-18): one overfull hbox
  (8.6 pt) in `03_background.tex`; BibTeX warnings for empty `pages` (10 entries) and empty `year`
  (`cleanmarl`, `gat`, `gcn`, `gnn_marl`, `iql`, `qmix-gnn`), left as is under S-15. No paper text was
  changed. README lists the package install line; the script's hint now points to it.
  Tests: T0 pass (before and after). T1/T2 not run (no Python code changed).
  IDs: INF-2, GAP-27 (the "not compiled" part is now met).
  The author approved committing `new-aiaa.cls` / `.bst` (publicly available template files) with the
  render script.
  State: `gap_address`, committed and pushed to `origin` (see `git log`). Nothing running.
  Next: fill the missing bibliography years from the publisher pages (S-15). Otherwise unchanged from entry 2026-11-25 (3) (Nova jobs still running).
- **2026-11-26** · Aadit-Farhan Khan with Claude Code (Claude Fable 5.2) · nova · branch `qmix_fix` (from `gap_address` @ `a1ddb01`, clone `/work/flemingc/akhan1/gnn_marl_nov26`) ·
  Status of the 2026-11-25 jobs at 15:40 CST: QMIX 10–18, VDN 4–6 and IQL 7–9 completed (exit 0, `final.pt` and
  `eval_zero_shot.csv` present); GNN-QMIX 1–3 and ablation 19–21 still running. Investigated the QMIX divergence
  (GAP-30) with offline replays and 15 short online runs, and by author direction fixed it for QMIX only
  (D-032): `QMixer(airspeed_div=…)`, `Args.qmix_airspeed_div`, two lines in `configs/qmix_sector_cr.json`, two
  tests. The work was done in a second clone with its own `.venv` because the running jobs execute
  `tools/hpc/run_task.sh` and the final evaluation from the first clone; do not edit code in a clone that has jobs running.
  **Measured** (diagnostics, n = 6, seed 1, not results): loss at 150 000 steps 2.6e6 unchanged, 52 with the
  airspeed entry ÷ 10 and double Q, 0.07 with ÷ 10 and polyak 0.001 (adopted), 0.04 with both plus double Q.
  With polyak 0.001 the return improves later than with 0.01 (about -15 at 140 000–160 000 steps, from -31).
  Other methods unchanged: `td_loss` and its gradients are bit-identical between the two clones for GNN-QMIX,
  VDN, IQL and the ablation at n = 3, 6, 9, and smoke tasks 1, 4, 7, 19 print identical training and evaluation
  lines from both clones. Found GAP-31 (VDN drifts late in training). Slurm defaults reduced to the measured
  need: joint run 4 CPUs / 8 GB (used about 1.1 cores, 4.2 GB peak), QMIX 2 CPUs / 4 GB / 24 h (1.0 core, 2.0 GB, at most 10 h).
  Account limits on Nova: group `flemingc` 9026 CPUs and about 41 TB memory in use at once, 80 running jobs per user.
  Launched 16:16 CST: QMIX tasks 10–18 as Slurm array `17784474`, writing to
  `/work/flemingc/akhan1/gnn_marl_experiments/Nov26_QMIX/`; launched from the uncommitted tree
  (`repo_dirty: true` in each `config.json`; the exact diff is saved there as `code_changes_vs_a1ddb01.patch`).
  Tests: T0 pass (before and after); T1 pass (`algorithms/tests` 24); T2 pass (`random_rollout`; `pytest` 38
  passed, 36 before); smoke through Slurm for tasks 1, 4, 7, 10, 13, 16, 19, each ending with `wrote …/eval_zero_shot.csv`.
  IDs: GAP-30, GAP-31, D-032, D-008, G03.1, G06.4, S-10, S-22.
  State: `qmix_fix`, committed and pushed to `origin` (see `git log`); `gap_address` unchanged. Running on Nova: `17768552`
  (GNN-QMIX 1–3), `17768571` (ablation 19–21) into `Nov25_*`; `17784474` (QMIX 10–18) into `Nov26_QMIX`.
  Next: confirm on the full Nov26 QMIX runs that the loss stays bounded at n = 3, 6, 9 and that the return keeps
  improving; authors review D-032 and decide GAP-31. Results set for aggregation: `Nov25_GNN-QMIX`, `Nov25_VDN`,
  `Nov25_IQL`, `Nov25_ABL-VDN-GCN`, `Nov26_QMIX` (not `Nov25_QMIX`).
- **2026-11-27** · Aadit-Farhan Khan with Claude Code (Claude Fable 5.2) · nova · branch `main` ·
  All 30 result tasks of 2026-11-25 and 2026-11-26 ended `COMPLETED` (exit 0), each with `final.pt` and
  `eval_zero_shot.csv`. `main` was fast-forwarded to `qmix_fix` (which contains `gap_address`), so `main` now
  holds all work; no merge commit was needed. By author direction the run data were copied from
  `/work/flemingc/akhan1/gnn_marl_{experiments,diag,smoke}` into `experiments/nova_2026-11/` (results,
  diagnostics, smoke runs, launch scripts; inventory and file schemas in its `README.md`, run list in
  `runs_index.csv`). This is an exception to "results travel through the artifact store" (S-23), which does not
  exist yet (Q-07). Weights (`*.pt`) stay out of git (S-21) and exist only on Nova; TensorBoard files are not
  committed (same numbers as `metrics.csv`).
  **Measured** (final checkpoint, 3 seeds, 100 episodes each, fixed airspace, return per agent at n = 9):
  GCN + VDN ablation -4.68 ± 0.31, IQL -5.41 ± 1.7, QMIX -8.92 ± 0.31, VDN -9.63 ± 3.6, GNN-QMIX -15.2 ± 6.1.
  These come from an ad-hoc aggregation of the zero-shot files, not from `tools/plot_results.py`; no number has
  been entered in the paper (S-14). The QMIX fix (D-032) held for 2 000 000 steps in all nine runs (final loss
  0.03 to 0.6). GNN-QMIX seeds 2 and 3 show the same late loss rise as VDN (GAP-31 now covers both); only final
  weights were kept, so the best-during-training policies cannot be recovered.
  Tests: T0 pass (before and after); T2 pass (`random_rollout`; `pytest` 38 passed).
  IDs: G05.4, G06.3, G06.4, G03.1, D-032, GAP-30, GAP-31, S-14, S-21, S-23, Q-07.
  State: `main` = `d1d66b1` plus this entry and `experiments/` (see `git log`). Nothing running on Nova.
  Next: authors review D-032 and decide GAP-31 (GNN-QMIX and VDN late drift: report final checkpoints, or rerun
  with intermediate checkpoints kept). Run `tools/plot_results.py` over the five result sets (not `Nov25_QMIX`)
  before any number goes into the paper. Branches `gap_address` and `qmix_fix` are fully contained in `main` and
  can be deleted.
- **2026-11-27** · Aadit-Farhan Khan with Claude (Claude Fable 5.2, Claude app) · aadit-mbp · branch `main` ·
  Read-only analysis of `experiments/nova_2026-11/results/*/metrics.csv` and of `algorithms/gnn_qmix/`, to
  find why GNN-QMIX is the weakest method at the final checkpoint. **Measured** (training-time evaluation,
  10 episodes each, 250 000-step windows): GNN-QMIX matches or beats the GCN + VDN ablation until about 1.5M
  steps and then destabilizes (GAP-32); the drift of GAP-31 is shared with VDN. Causes were read from the
  code, not isolated by experiment. Wrote `docs/plans/GAP-31_training_stability.md` (status `in-review`):
  flags for double Q, slower targets, learning-rate decay, airspeed scaling, kept checkpoints and
  diagnostics for every method; three GAT-mixer options as separate arms; 30-run matrix and Nova launch
  script. Added GAP-32, Q-17, Q-18. No code, config or paper file was changed; nothing was run or committed.
  Tests: T0 pass before; T0 pass after. T1/T2 not run (docs-only change).
  IDs: GAP-31, GAP-32, GAP-30, Q-17, Q-18, D-032, G05.3, G05.4, G03.1, G06.3, G06.4, G06.7, S-05, S-14, S-18.
  State: plan and record edits committed and pushed on `main` (see `git log`), on top of `4f6d321`. Nothing running.
  Next: author approves the plan (set its status) in the Nova session, which then implements
  §3, runs §5.1–5.2 and launches §4.3. Authors answer Q-17 and Q-18 when the runs are in.
- **2026-11-27 (2)** · Aadit-Farhan Khan with Claude Code (Claude Fable 5.2) · nova · branch `fix/GAP-31-training-stability`, merged to `main` ·
  Executed `docs/plans/GAP-31_training_stability.md` (approved by the author in this session, status line
  updated). Change A (`995c67b`): `double_q`, `lr_final_frac`, `obs_airspeed_div`, `checkpoint_every`,
  `log_diagnostics`; `td_loss` split into `next_values` / `_td_terms`, new `lr_at`, `td_diagnostics`. Change B
  (`ef12e3a`): `mixer_airspeed_div`, `mixer_detach_h`, `mixer_norm` for the GAT mixer. Change C (`a53f1f8`,
  `a01c148`): `configs/gap31/` (8 files), `tools/hpc/matrix_gap31.txt`, `tools/select_checkpoint.py`,
  `tools/hpc/submit_gap31.sh`, `run_task.sh` (MATRIX, second evaluation of the rule-chosen checkpoint),
  `--requeue` in the Slurm script, runbook section. Every flag defaults to the previous behavior: with the
  defaults the loss and its gradients are bit-identical to `d1d66b1` for all five base configs at n = 3, 6, 9.
  `config_sha` of every config changed because `Args` gained fields.
  Deviations from the plan, told to the author before approval: joint tasks request 8 GB instead of 16 GB
  (measured peak 4.2 GB); each smoke task has its own folder and ran as a Slurm job; four commits as named in
  §5.1. Also: the author's "implement, smoke, then run the jobs" was taken as the one commit confirmation of
  §5.1, so the commits, the merge to `main` and the push were made without a second question.
  Launched 11:45 CST from the dedicated clone `/work/flemingc/akhan1/gnn_marl_gap31` @ `a01c148`
  (`repo_dirty: false` in all 30 `config.json`), results in
  `/work/flemingc/akhan1/gnn_marl_experiments/Nov27_GAP31_<suffix>/`: GNNQMIX-R tasks 1–3 job `17804441`,
  GNNQMIX-A 4–6 `17804442`, GNNQMIX-B 7–9 `17804443`, GNNQMIX-C 10–12 `17804444`, VDN 13–15 `17804445`, IQL
  16–18 `17804446`, ABL-VDN-GCN 19–21 `17804447`, QMIX 22–30 `17804448`. Joint tasks 4 CPUs / 8 GB / 72 h,
  QMIX 2 CPUs / 4 GB / 24 h. All 30 started; each has its `run_dir:` line, the step-0 evaluations,
  `step_*.pt` files and the diagnostic rows. Job `17804449` resubmits once any task that ends FAILED or
  OUT_OF_MEMORY (script `gap31_retry_failed.sh` in the experiments folder, dry-run tested only); job
  `17804450` writes `Nov27_GAP31_FINAL_REPORT.md`.
  **Measured** in the first 12 minutes (not results): joint runs 18 to 34 steps/s per fleet size, QMIX 52 to
  118. Projected end of training: QMIX 16:30 to 22:30 on Nov 27, joint runs 04:00 to 19:00 on Nov 28, plus
  about 4 h for the two zero-shot evaluations of a joint run (estimate from the 2026-11-25 runs).
  Arm R is not bit-identical to the 2026-11-25 GNN-QMIX runs: the diagnostics draw extra replay batches,
  which shifts the random stream; the settings are the same.
  Tests: T0 pass (before and after each change); T1 pass (`algorithms/tests` 49; 24 before); T2 pass
  (`random_rollout`; `pytest` 63 passed, 38 before, in both clones). Smoke §5.2 from the dedicated clone,
  tasks 1, 10, 22 (jobs `17804188`–`17804190`): each ended with two `wrote …` lines and has both step
  checkpoints, `best_checkpoint.json`, both zero-shot files and the diagnostic rows; `plot_results.py` ran on
  each folder. A wider smoke before the commits covered tasks 1, 4, 7, 10, 13, 16, 19, 22, 28.
  IDs: GAP-31, GAP-32, GAP-26, GAP-30, D-030, D-032, Q-17, Q-18, G05.3, G05.4, G03.1, G06.3, G06.4, G06.7, S-05, S-10, S-21.
  State: `main` = `a01c148` plus this entry (see `git log`). Running on Nova: `17804441`–`17804448`, then
  `17804449`, `17804450`. Joint tasks are killed about 11:45 on Mon Nov 30 if unfinished, QMIX about 11:45 on Sat Nov 28.
  Next: when the jobs have ended, read `Nov27_GAP31_FINAL_REPORT.md` and `Nov27_GAP31_RETRY.log`; build the
  §5.3 evidence (250 000-step windows of loss, mixer gain, Q_tot and return per run; `plot_results.py` per
  folder; the same table from `eval_zero_shot_best.csv`) and check H1–H3. Authors answer Q-17 and Q-18. Copy the
  Nov27 data into `experiments/` only after that. Do not edit `/work/flemingc/akhan1/gnn_marl_gap31` before then.
- **2026-11-28** · Aadit-Farhan Khan with Claude (Claude Fable 5.2, Claude app) · aadit-mbp · branch `main` ·
  Planning only. From the HPC summary of the 2026-11-27 rerun (stabilizers removed the drift; VDN best from
  n = 6 up; arm B best GNN-QMIX arm, 2 of 3 seeds) and the code at `32c2aea`: the agent, not the mixer, is now
  the bottleneck (GAP-34), and the methods never shared one observation (GAP-33, logged as GAP-29 on
  2026-11-25 and missed in the GAP-31 plan). Author decisions recorded as D-033. Wrote
  `docs/plans/GAP-33_shared_sensor_attention_agent.md` (approved by the author the same evening): shared `sensor_blocks`
  observation for all agents, `AttentionAgent`, 5 configs, 21-task matrix, launcher, a deadline cut-off
  rule, and an audit of remaining comparison risks (§6). Added GAP-33, GAP-34, GAP-35, Q-19, D-033.
  Revised the same evening by author direction (D-034, Q-20): all aircraft inside the radius instead of the
  3 nearest, k = 8 radius-masked input for the fixed-width baselines, seeds 1, 2, 3 only.
  Plan review questions answered by the author (D-035): equal-weight headline metrics, QMIX table rows, no
  3-nearest VDN reference, no cut-off rule. By author direction the plan also adds resume after an
  interrupted job, an idempotent task script and a watchdog that resubmits tasks (GAP-26, §3.5).
  The local clone was brought from `47bffd5` to `32c2aea` by writing the changed files in place (no merge
  commit; a full copy of the old tree is in `~/Dev/gnn-marl-bluesky_stash_20261128`). No code, config or
  paper file was changed by this session; nothing was run on Nova or committed.
  Tests: T0 pass before; T0 pass after. T1/T2 not run (docs-only change).
  IDs: GAP-33, GAP-34, GAP-35, GAP-29, GAP-31, GAP-26, Q-19, Q-20, D-033, D-034, D-035, D-027, D-018, G05.1, G05.2, G05.3, G03.1, G06.4, G06.7, S-05, S-14.
  State: plan and record edits committed on `main` on top of `32c2aea` and pushed (see `git log`). On Nova
  three tasks of the 2026-11-27 rerun were still running at the time of the summary.
  Next: the Nova session pulls `main`, implements §3, runs §5.1–5.2 (kill test included) and launches §4.3
  the same evening. Authors answer Q-19 and GAP-35 before the results section is written.
- **2026-11-28 (paper edits)** · Aadit-Farhan Khan with Claude (Claude Fable 5.2, Claude app) · aadit-mbp · branch `main` ·
  By author direction, updated the paper sections to the decisions D-033, D-034, D-035 and the two approved
  plans. `05_methodology`: star observation graph with all aircraft inside the sensor radius (no fixed size,
  no neighbor-to-neighbor edges), graph attention agent (equations from plan GAP-33 §3.2) in place of the GCN
  agent, agent embedding enters the mixer without gradient, double-Q target and learning-rate decay,
  Proposition 2 proof sketch adapted. `06_experiments`: one sensor for every method, 8-slot fixed-width
  observation for QMIX, VDN and IQL, hyperparameter table (embedding 64, tau 0.001, decay, double Q), safety
  and return as equal primary metrics, QMIX reporting rule, checkpoints and resume, hypotheses and Table 1
  rows. `06a`: shared sensor limit and airspeed scaling. `06b` (still a skeleton, no numbers): return rows,
  QMIX cells no longer "n/e", mixer and aggregation ablations. Abstract, nomenclature, introduction,
  background and conclusion: GCN agent → attention agent, baseline observation, QMIX wording.
  Open items were marked `% TODO(authors)` and not decided: QMIX "cannot be evaluated at another n" (GAP-35),
  what is claimed if the method ties the baselines (Q-19), tuning disclosure, the reference for the
  attention score form (S-15: none added), ablations that have no runs, conclusion item (v) on density.
  **Not verified:** the agent equations describe the approved design; the code does not exist yet and must be
  checked against them. The paper was not compiled (the TeX install reachable here lacks `newtxtext`);
  a static check found no undefined reference, duplicate label, missing citation key or unbalanced environment.
  Tests: T0 pass before; T0 pass after. T1/T2 not run (no code change).
  IDs: D-033, D-034, D-035, GAP-33, GAP-34, GAP-35, GAP-31, GAP-30, Q-19, G05.1, G05.2, G05.3, G05.4, G03.1, G06.4, G06.7, S-04, S-14, S-15.
  State: paper, goal-file and record edits uncommitted in the working tree on `aadit-mbp` (`main` = `b6f21aa`).
  Next: author runs `paper/render.sh` and reviews the diff; after the Nova implementation, check Eqs. of
  §05 "Graph Attention Agent" against `AttentionAgent`; resolve the `TODO(authors)` items above.
- **2026-11-28 (2)** · Aadit-Farhan Khan with Claude Code (Claude Fable 5.2) · nova · branch `feat/GAP-33-shared-sensor-attention`, merged to `main` ·
  Executed `docs/plans/GAP-33_shared_sensor_attention_agent.md`. Status of the 2026-11-27 rerun first: 29 of 30
  tasks COMPLETED; task 7 (GNN-QMIX arm B, seed 1) was still training at the time of this entry; its clone
  `/work/flemingc/akhan1/gnn_marl_gap31` was not touched.
  Code: `612f000` `sensor_blocks`, `Args.obs_radius`, `AttentionAgent` (`agent_net = "attn"`), GAP-33 and
  GAP-34 in one commit because both live in the same two files; `6cd1d5d` resume (`algorithms/gnn_qmix/resume.py`,
  `Args.resume_every`, `train --resume-dir`, atomic `evaluate.py` output); `b705227` `configs/gap33/` (5) and
  `tools/hpc/matrix_gap33.txt` (21 tasks); `113f985` re-runnable `run_task.sh`, `watch_gap33.sh`,
  `submit_gap33.sh`, `gap33_tasks.sh`, runbook section.
  **Stabilizers intact (§5.1 items 1–2):** the 63 earlier tests pass unchanged; `td_loss` and every parameter
  gradient are bit-identical to `a01c148` for the 8 files of `configs/gap31/` at n = 3, 6, 9 (24 cases); smoke
  tasks 1 and 22 of `matrix_gap31.txt` print the same training and evaluation lines as the `a01c148` smoke.
  Deviations from the plan: (1) the plan's smoke flags set `eval_every` 750 while the configs carry
  `resume_every` 40000, which `validate()` rejects, so the smoke runs add `--resume-every 750`; (2) one commit
  for changes A and B; (3) `tools/plot_results.py` needed no `STYLE` entry (it falls back to a default);
  (4) the author's "read the plan and execute" was taken as the one commit confirmation of §5.1.
  Tests: T0 pass (before and after each change); T1 pass (`algorithms/tests` 94; 49 before); T2 pass
  (`random_rollout`; `pytest` 108 passed, 63 before, in both clones). Smoke §5.2 from the dedicated clone, tasks
  1, 4, 7, 16, 19 (jobs `17887227`–`17887231`): two `wrote …` lines each, step checkpoints, diagnostic rows,
  `status = ok` at n = 10, 20, 50 for every task including QMIX, `plot_results.py` ran, `repo_dirty: false`.
  **Kill test passed** (jobs `17886237`, `17886239`, watchdog `17886240`, 1-minute interval): QMIX task 7
  cancelled after its save at step 3000 and attention task 19 after its save at step 1500; the watchdog
  resubmitted both within a minute and they resumed (`resume_log.json`: one entry each, steps 3000 and 1500);
  task 19 was cancelled again during its zero-shot evaluation and the third job skipped training. Each task
  ended with its `.done` marker, one run directory, no duplicated `(step, split, n_agents, metric)` row and
  evaluation steps 0, 750, …, 3750, 4000 without a gap. The QMIX cancellation came at step 3000, not before it.
  Launched 20:23 CST from the dedicated clone `/work/flemingc/akhan1/gnn_marl_gap33` @ `113f985`, results in
  `/work/flemingc/akhan1/gnn_marl_experiments/Nov28_GAP33_<suffix>/`: VDN tasks 1–3 job `17888074`, IQL 4–6
  `17888076`, QMIX 7–15 `17888077`, ATT-VDN 16–18 `17888078`, ATT-QMIX 19–21 `17888079`, watchdog `17888080`.
  Joint tasks 4 CPUs / 8 GB / 40 h, QMIX 2 CPUs / 4 GB / 24 h. All 21 started fresh with seeds 1, 2, 3, the
  planned settings in `config.json` and `repo_dirty: false`. Parameter counts printed at start: VDN and IQL
  8 975; QMIX 17 488 (n = 3), 33 808 (n = 6), 58 192 (n = 9); attention + VDN 26 511; attention + GAT mixer 54 064.
  **Measured** in the first 14 minutes (not results), steps/s per fleet size: VDN 31–32, IQL 28–31, QMIX
  56–116, ATT-VDN 21–22, ATT-QMIX 17.5–20. Projected end of training: QMIX 01:10–06:20 on Nov 29, VDN and IQL
  13:45–16:30 on Nov 29, ATT-VDN 21:40–23:15 on Nov 29, ATT-QMIX 00:30–04:10 on Nov 30; add about 2 h for the
  zero-shot evaluation of a joint run, and about 4 h for QMIX, which now evaluates at all six sizes twice
  (estimates from the earlier rounds). The slowest ATT-QMIX run needs about 34 h against the 40 h limit; a
  timeout would be resubmitted by the watchdog and resume.
  Restarts so far: none.
  IDs: GAP-33, GAP-34, GAP-26, GAP-35, GAP-29, GAP-31, D-033, D-034, D-035, D-030, Q-17, Q-19, Q-20, G05.1,
  G05.2, G05.3, G05.4, G03.1, G06.3, G06.4, G06.7, S-05, S-10, S-14, S-21.
  State: `main` = `113f985` plus this entry (see `git log`). Running on Nova: `17888074`, `17888076`–`17888080`
  into `Nov28_GAP33_*`; `17804443_7` (2026-11-27 arm B seed 1) into `Nov27_GAP31_GNNQMIX-B`.
  Next: read `Nov28_GAP33_WATCH.log` when looking at the jobs; a `NEEDS ATTENTION` task is fixed and resubmitted
  without editing the dedicated clone, and every restart goes into the work log. When
  `Nov28_GAP33_FINAL_REPORT.md` exists: `plot_results.py` per folder, the §5.3 tables (safety and return with
  equal weight, both airspaces, QMIX rows as in D-035), the drift windows and H4–H7. Authors answer Q-19 and GAP-35.
- **2026-11-30** · Aadit-Farhan Khan with Claude Code (Claude Fable 5.2) · nova · branch `main` ·
  The GAP-33 round finished: all 21 tasks COMPLETED at 2 000 000 steps per size, last one 06:36 CST on Nov 30;
  no restart, no resume, no abandoned directory (`Nov28_GAP33_WATCH.log`, `Nov28_GAP33_FINAL_REPORT.md`). The
  2026-11-27 arm B seed 1 also completed (21:18 on Nov 28), so that set is 30 of 30. Peak memory 5.5–6.0 GB for
  joint runs (8 GB requested), 1.5–2.9 GB for QMIX.
  Compiled per plan §5.3–5.4 into `/work/flemingc/akhan1/gnn_marl_experiments/Nov28_GAP33_RESULTS/`:
  `tools/plot_results.py` output per folder (and for the two 2026-11-27 GCN reference folders),
  `combined_zero_shot.csv` (per-seed and mean ± sd, QMIX rows split as in D-035), `drift_windows.csv`, and the
  script `compile_tables.py` that wrote them.
  **Measured** (final checkpoint, seeds 1, 2, 3, 100 episodes each, fixed airspace; return per agent |
  conflict-free | LoS rate): n = 9: ATT-QMIX -1.24 ± 0.09 | 0.86 ± 0.01 | 0.0002; ATT-VDN -1.49 ± 0.18 | 0.81 ±
  0.02 | 0.0004; VDN-k8 -2.85 ± 0.38 | 0.75 ± 0.06 | 0.0005; IQL-k8 -2.62 ± 0.06 | 0.71 ± 0.04 | 0.0005; QMIX-k8
  -3.20 ± 0.42 | 0.63 ± 0.05 | 0.0010. n = 20: ATT-QMIX -3.21 ± 0.05 | 0.14 ± 0.04 | 0.0006; ATT-VDN -3.88 ±
  0.17 | 0.08 | 0.0007; VDN-k8 -15.99 ± 2.74 | 0.01 | 0.0036; IQL-k8 -15.63 ± 1.54 | 0.00 | 0.0039; QMIX-k8 (n = 9
  model) -20.06 ± 0.80 | 0.00 | 0.0051. n = 50: ATT-QMIX -14.53 ± 0.49 | 0 | 0.0015; ATT-VDN -16.73 ± 0.73 | 0 |
  0.0017; VDN-k8 -84.2 ± 12.1 | 0 | 0.0097. No number has been entered in the paper (S-14).
  Hypotheses: H4 holds (ATT-VDN better than VDN-k8 on return at n = 9, 20, 50, and on both safety metrics).
  H5 holds (ATT-VDN -1.49 against GCN + VDN -3.03 at n = 9; larger gaps above). H6 holds on return at every
  size and on conflict-free from n = 9 up; at n = 3 and 6 ATT-QMIX and ATT-VDN are within one standard
  deviation. H7 holds for all joint runs (last-window loss at most 1.9 × the lowest window, n = 9 return within
  1.0 of the best window); one QMIX run (n = 6, seed 2) lost 1.08 of return in its last window.
  To state with the results: the 8-slot baselines are weaker than the 3-nearest VDN of 2026-11-27 was (n = 9:
  -2.85 against -1.97; n = 50 fixed: -84 against -28), which D-035 excludes from the tables as a different
  sensor; the attention methods end episodes sooner (n = 9: 117–119 steps against 131–150), which lowers
  accumulated penalties, so read return together with the safety metrics (§5.3); at n = 50 in the fixed
  airspace no method has a conflict-free episode.
  Tests: T0 pass. No code changed.
  IDs: GAP-33, GAP-34, GAP-35, GAP-26, D-033, D-034, D-035, Q-17, Q-19, G05.3, G05.4, G03.1, G06.3, G06.4, G06.7, S-14.
  By author direction the results to be published were copied into `experiments/nova_2026-11-28_gap33/`:
  `run_data/` (the 21 runs: `config.json`, `metrics.csv`, `eval_zero_shot.csv`, task logs), `results/` (the
  compiled files above plus `tables.md`; `compile_tables.py` reproduces them from the copied data),
  `reference_nov27_gcn/` (the six 2026-11-27 GCN runs behind the mean-aggregation comparison), `launch_record/`,
  `runs_index.csv` and a README with the file schemas. Weights and TensorBoard files are not in git.
  State: `main`, committed and pushed (see `git log`). Nothing running on Nova. The other 2026-11-27 folders
  are only on Nova.
  Next: authors decide Q-19 and GAP-35 and write the results section from
  `experiments/nova_2026-11-28_gap33/results/` with run IDs (`runs_used.csv` per folder, `runs_index.csv`).
- **2026-11-30 (2)** · Aadit-Farhan Khan with Claude (Claude Fable 5.2, Claude app) · aadit-mbp · branch `main` ·
  Local clone brought from `b6f21aa` to `c6f434e` in place (uncommitted paper edits kept; this record merged
  by hand: both sides had appended work-log entries; a copy of the uncommitted files is in
  `~/Dev/gnn-marl-bluesky_stash_20261128/_uncommitted_20261130/`).
  By author direction, wrote the results into the paper from `experiments/nova_2026-11-28_gap33/`.
  New `tools/make_paper_figures.py` (G06.3, G06.5, G06.9) reads the committed run data and writes
  `paper/figures/{learning_curves,zero_shot_scaling,training_loss}.pdf` and six table bodies in
  `paper/tables/`; no number in a table is typed by hand. `06b_results` is no longer a skeleton: training
  curves, final checkpoints at the training sizes, zero-shot tables for both airspaces, mixer and
  aggregation ablations (GCN rows from `reference_nov27_gcn`, commit `a01c148`), discussion. New
  `09_appendix`: the caveats (episode length and return, saturation of the conflict-free rate, small
  fleets, strength of the 8-slot baselines, seeds, configuration history, parameter counts), all three QMIX
  models at every size, training loss. Abstract and conclusion state the measured outcome; conclusion
  items (v) and (vii) corrected.
  **Checked:** all 756 rows of `results/combined_zero_shot.csv` reproduce from the per-episode files; the
  implemented `AttentionAgent` matches Eqs. (agent-embed)–(agent-q) of §05; run configs match Table "Training
  settings" (embedding 64, tau 0.001, decay to 0.1, double Q, detached embedding).
  **Stated as found:** at n = 3 and 6 GNN-QMIX is better on return only and is not separable from VDN on the
  safety metrics; hypothesis (i) is worded accordingly. Stage 2 has no runs: the unrun ablations were taken
  out of the list and the table (kept as a comment), and the abstract says the stage is not evaluated.
  **Not done / open:** the 3-nearest VDN numbers of 2026-11-27 are not in the appendix (data only on Nova,
  S-14); Table "hypotheses" and Fig. architecture (placeholder) untouched; `TODO(authors)` items of
  2026-11-28 remain except tuning disclosure and conclusion (v). The paper compiled to 23 pages with stand-in
  fonts (`newtxtext`/`newtxmath` are not installed where this ran): no error, no undefined reference; build
  with `paper/render.sh` on a machine with the real fonts before submission.
  Tests: T0 pass before; T0 pass after. T1/T2 not run (no simulator environment in this session; the only
  code added is the stand-alone figure script, which ran end to end).
  IDs: G06.3, G06.5, G06.7, G06.9, G05.3, G03.1, D-033, D-034, D-035, GAP-33, GAP-34, GAP-35, Q-17, Q-19, S-14.
  State: paper, tool, goal-file and record edits uncommitted on `aadit-mbp` (`main` = `c6f434e`); awaiting
  the author's review and OK to commit.
  Next: author reviews the PDF; decide stage 2 in the abstract, Table "hypotheses", the architecture figure
  and the remaining `TODO(authors)` items; then commit and push.
- **2026-11-30 (3)** · Aadit-Farhan Khan with Claude (Claude Fable 5.2, Claude app) · aadit-mbp · branch `main` ·
  Author decisions on the open paper items: the choices of entry (2) are approved (unrun ablations out of the
  results, stage 2 "specified but not evaluated" in the abstract, 3-nearest VDN caveat in words only); the
  architecture figure is to be drawn from the code; the table of hypothesized outcomes is removed; the
  remaining `TODO(authors)` comments stay for the authors. Done: `tools/make_paper_figures.py` now also draws
  `paper/figures/architecture.pdf` (agent: star observation graph with every vehicle in range → attention →
  `h_i` → `Q_i`; mixer, training only: GAT over `[S_i ‖ h_i]` → per-vehicle weight rows and fixed-size
  readout → monotonic `Q_tot`; `h_i` enters the mixer without gradient), which replaces the placeholder in
  `05_methodology`; the hypotheses table and its references are removed from `06_experiments` (the
  hypotheses paragraph stays). The figure says the mixer is used in training only: at execution each vehicle
  acts on its own `Q_i` and no mixer runs (D-018), so the mixer's independence of n matters for training one
  model on several fleet sizes, not for evaluation.
  Compiled again with stand-in fonts: 23 pages, no error, no undefined reference.
  Tests: T0 pass before; T0 pass after. T1/T2 not run (as entry (2)).
  IDs: G05.2, G05.3, G06.9, D-018, D-035, GAP-35, Q-19, S-04.
  State: all paper, tool, goal-file and record edits uncommitted on `aadit-mbp` (`main` = `c6f434e`).
  Next: author builds with `paper/render.sh`, reviews, gives the OK to commit, pushes; then resolves the
  `TODO(authors)` comments.
- **2026-11-30 (4)** · Aadit-Farhan Khan with Claude Code (Claude Opus 5.5) · aadit-mbp · branch `main` ·
  GAP-16: checked every entry of `paper/references.bib` online (PMLR, NeurIPS, ICLR and AAMAS proceedings
  pages, Crossref, arXiv API, publisher pages; no detail taken from memory, S-15). Each entry now has a DOI or
  URL and a comment naming its source; all 27 links returned HTTP 200. Corrected: UPDeT year 2020 → 2021
  (ICLR 2021); BlueSky-Gym fourth author "Moec, A." → "Mo\"ec, A. A. G." and venue 14th SESAR Innovation Days;
  PettingZoo author order and list (13 authors, as on the NeurIPS page); VDN and DQN author lists completed
  (no "others"); Watkins issue 3 → 3--4; TransfQMix pages 1679--1687 added; GraphMIX stays an arXiv preprint
  (no peer-reviewed version found), year 2020; CleanMARL year 2026 (pinned commit date). Removed unverified
  details: PettingZoo pages and VDN volume (not on the publisher pages). Added PMLR volume/pages for QMIX,
  InforMARL, GCBF, QTRAN; DOIs for MAPPO, Mnih, Kraemer, COMA, Dec-POMDP book. Filled the placeholders:
  `gcn` (Kipf and Welling, ICLR 2017), `gat` (Veli\v{c}kovi\'c et al., ICLR 2018), and, as the checker's
  choice for the authors to confirm (`% CHOSEN` in the file): `qmix-gnn` (Zhao, Chen, Zhang, Applied
  Sciences 15(7) 3794, 2025, the MDPI paper named in D-024), `gnn_marl` (DGN, the example the placeholder
  gave), `iql` (Tan, ICML 1993). Added an uncited `gatv2` entry (Brody et al., ICLR 2022) for the TODO in
  `05_methodology.tex`. No paper section was changed. Paper renders: 22 pages, no undefined citation; BibTeX
  now warns only about empty `pages` in 10 entries (conference papers without page numbers).
  Tests: T0 pass before and after. T1/T2 not run (no code changed).
  IDs: GAP-16, D-024, S-15.
  State: `paper/references.bib` and this record uncommitted on `aadit-mbp`. Nothing running.
  Next: authors confirm the three `CHOSEN` entries and whether to cite `gatv2` at the GATv2 TODO; commit.
- **2026-11-30 (5)** · Aadit-Farhan Khan with Claude Code (Claude Fable 5.2) · aadit-mbp · branch `main` ·
  D-036: removed the PID stage from the paper on the author's instruction. Abstract, introduction
  (two-stage paragraph, claim 2, contribution item), nomenclature (5 symbols), background (GCBF sentence),
  method (intro sentence; whole subsection "Hybrid Control: PID + GNN-QMIX" with Eqs. activation, switching,
  interventions), experimental setup (proposed methods, intervention metric, training list, hypotheses (ii)
  and (iii)), results (one sentence) and conclusion (summary, limitations (vi) and (vii)). The single
  remaining theoretical claim is no longer numbered. One sentence is new and needs author confirmation:
  limitation (vi) now names "combining the learned policy with certificate-based control" as the possible
  extension, since the safety-score threshold belonged to the removed switching rule. Eleven
  `TODO(authors)` comments went away with the text. Paper renders: 21 pages, no undefined reference.
  **Not updated** (S-18, logged here instead): `docs/goals/*` still describe G05.5–G05.9 and PID symbols
  (adds to GAP-27); the status board rows of the dropped goals; line "Order of work" in §3.
  Tests: T0 pass before and after. T1/T2 not run (no code changed).
  IDs: D-036, D-022, GAP-04, GAP-05, GAP-12, GAP-15, GAP-27, G05.5, G05.6, G05.7, G05.8, G05.9.
  State: `main`, committed locally, **not pushed** (author pushes after the TODOs are resolved); 5 commits
  ahead of `origin/main`. Nothing running.
  Next: author answers the open paper TODOs (list given in the session); then goal files are brought in
  line with the paper (GAP-27).
- **2026-11-30 (6)** · Aadit-Farhan Khan with Claude Code (Claude Fable 5.2) · aadit-mbp · branch `main` ·
  Applied the author's paper decisions (D-037). Abstract rewritten (the old one also had the sentence
  "We present GNN-QMIX, a monotonic value-decomposition" on a comment line, so it was missing from the
  PDF). Added to `06_experiments`: none of the runs was restarted or resumed; code and run data available
  upon acceptance. Dropped the appendix paragraph on the 3-nearest VDN and its mention in `06b_results`.
  Removed 34 `TODO` comment blocks; no `TODO` is left in `paper/`. Removed the uncited `gatv2` entry.
  **Measured** in the running env (3 aircraft, seed 0; `bs.traf.alt`, `bs.traf.cas`, `bs.traf.selspd`):
  altitude 350 m, CAS 150 m/s, speed step ±6.67 m/s. `06a_simulation_environment` said FL350 and gave no
  speed values; it now states the measured values, and the conclusion says "single altitude" (GAP-36).
  Left in place and flagged to the author: the appendix paragraph "History of the configuration", which
  reports the variants tried and the stabilizing settings (decisions 5 and 6 were about the method and
  setup sections). Paper renders: 20 pages, no undefined reference.
  Tests: T0 pass before and after. T1/T2 not run (no code changed; the measurement script was not kept).
  IDs: D-037, D-036, GAP-36, GAP-18, GAP-22, GAP-35, Q-01, Q-10, Q-19, S-14.
  State: `main`, committed locally, **not pushed** (6 commits ahead of `origin/main`). Nothing running.
  Next: author decides GAP-36 and the appendix history paragraph, reads the new abstract, then pushes.
- **2026-11-30 (7)** · Aadit-Farhan Khan with Claude Code (Claude Fable 5.2) · aadit-mbp · branch `main` ·
  D-038. `06a_simulation_environment`: added the motivation for the 350 m altitude and the A320 model
  (U-space / UAS traffic management use of BlueSky-Gym, cited; A320 as a stand-in for a large
  passenger-carrying uncrewed aircraft, the authors' statement). Checked the BlueSky-Gym paper text first:
  it names U-Space / UTM tasks and says the horizontal conflict-resolution environment has "applications
  in ATM and UTM"; it does not mention the A320, an altitude, or a stand-in role. Conclusion limitation
  (iv) reworded to match. Removed the appendix paragraph "History of the configuration" and its pointer
  in `06b_results`. Paper renders with no undefined reference.
  Tests: T0 pass before and after. T1/T2 not run (no code changed).
  IDs: D-038, GAP-36, Q-01, S-15.
  State: `main`, committed locally, **not pushed** (7 commits ahead of `origin/main`). Nothing running.
  Next: author reads the PDF and pushes. If the simulator's presentation is citable, add it as the source
  of the A320 stand-in statement.
- **2026-11-30 (8)** · Aadit-Farhan Khan with Claude Code (Claude Fable 5.2) · aadit-mbp · branch `main` ·
  Architecture figure (G05.2, G05.3), three layout changes asked for by the author: one common grey
  background for panels (a) and (b); the "(b) Mixer" label moved below the mixer boxes so the dashed
  `h_i` line crosses no text; the "execution: ..." line moved above the Combine box and centred on it.
  Changed `architecture` in `tools/make_paper_figures.py` and regenerated `paper/figures/architecture.pdf`
  only (other figures and tables not regenerated). No content of the figure changed. Author inspected the
  rendered paper and approved. Paper renders: 20 pages, no undefined reference.
  Tests: T0 pass before and after. T1/T2 not run (figure script only; no test covers it).
  IDs: G05.2, G05.3.
  State: `main`, committed and pushed to `origin` (see `git log`). Nothing running.
  Next: unchanged from entry (7).
