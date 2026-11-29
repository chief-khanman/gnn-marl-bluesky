"""GAP-33 configs, seeds and the re-runnable task script.

Plan docs/plans/GAP-33_shared_sensor_attention_agent.md §5.1 items 8, 9, 12.
"""
import json
import os
import subprocess
from pathlib import Path

import pytest

from algorithms.gnn_qmix.common import args_from_dict, method_name
from algorithms.gnn_qmix.evaluate import EvalArgs

REPO = Path(__file__).resolve().parents[2]
K8 = {"baseline_k_nearest": 8, "obs_radius": True, "resume_every": 40000}
ATTN = {"agent_net": "attn", "embed_dim": 64, "resume_every": 40000}
GAP33_CONFIGS = {  # file -> (base in configs/gap31, keys set on top of it, method name in run ids)
    "vdn_k8r": ("vdn_stab", K8, "vdn-k8"),
    "iql_k8r": ("iql_stab", K8, "iql-k8"),
    "qmix_k8r": ("qmix_stab", K8, "qmix-k8"),
    "attn_vdn": ("ablation_vdn_gcn_stab", ATTN, "vdn-attn"),
    "attn_qmix": ("gnn_qmix_stab_detach", ATTN, "gnn_qmix-attn"),
}
STABILIZERS = {"double_q": True, "polyak": 0.001, "lr_final_frac": 0.1, "obs_airspeed_div": 10.0,
               "checkpoint_every": 20000, "log_diagnostics": True}


def matrix():
    return [line.split() for line in (REPO / "tools/hpc/matrix_gap33.txt").read_text().splitlines()
            if line and not line.startswith("#")]


def test_gap33_configs_differ_from_their_gap31_base_only_by_the_planned_keys():
    assert {f.stem for f in (REPO / "configs/gap33").glob("*.json")} == set(GAP33_CONFIGS)
    for name, (base_name, added, method) in GAP33_CONFIGS.items():
        cfg = json.loads((REPO / "configs/gap33" / f"{name}.json").read_text())
        base = json.loads((REPO / "configs/gap31" / f"{base_name}.json").read_text())
        args = args_from_dict(cfg)
        args.validate()
        assert method_name(args) == method and "GAP-33" in cfg["_goals"]
        changed = {k: v for k, v in cfg.items() if k != "_goals" and base.get(k, "<absent>") != v}
        assert changed == added, name
        assert {k for k in base if k != "_goals"} <= set(cfg), name
        assert all(cfg[k] == v for k, v in STABILIZERS.items()), name      # every stabilizer is still there
        assert cfg["r_detect_nm"] == 20.0 and cfg["steps_per_size"] == 2_000_000
    proposed = json.loads((REPO / "configs/gap33/attn_qmix.json").read_text())
    assert proposed["mixer_detach_h"] is True and proposed["mixer_airspeed_div"] == 10.0 and "mixer_norm" not in proposed


def test_gap33_matrix_has_seeds_1_2_3_for_every_config_and_size_and_nothing_else():
    rows = matrix()
    assert len(rows) == 21 and all((REPO / cfg).exists() for cfg, _, _ in rows)
    seeds = {}
    for cfg, train_n, seed in rows:
        seeds.setdefault((cfg, train_n), []).append(int(seed))
    assert all(sorted(v) == [1, 2, 3] for v in seeds.values())
    assert set(seeds) == {("configs/gap33/vdn_k8r.json", "3,6,9"), ("configs/gap33/iql_k8r.json", "3,6,9"),
                          ("configs/gap33/qmix_k8r.json", "3"), ("configs/gap33/qmix_k8r.json", "6"),
                          ("configs/gap33/qmix_k8r.json", "9"), ("configs/gap33/attn_vdn.json", "3,6,9"),
                          ("configs/gap33/attn_qmix.json", "3,6,9")}
    assert [r[0].split("/")[-1] for r in rows] == (["vdn_k8r.json"] * 3 + ["iql_k8r.json"] * 3 + ["qmix_k8r.json"] * 9
                                                   + ["attn_vdn.json"] * 3 + ["attn_qmix.json"] * 3)


def test_final_evaluation_defaults_are_the_same_scenarios_as_in_every_earlier_round():
    ev = EvalArgs(run_dir="x")
    assert (ev.seed, ev.episodes, ev.eval_n, ev.airspace) == (20_000, 100, (3, 6, 9, 10, 20, 50), ("fixed", "density"))
    for script in ("tools/hpc/run_task.sh", "tools/hpc/submit_gap33.sh"):
        text = (REPO / script).read_text()
        assert "--seed 20" not in text and "--episodes 100" not in text
    assert '--episodes "${EVAL_EPISODES:-100}"' in (REPO / "tools/hpc/run_task.sh").read_text()


def test_gap33_task_to_folder_map_matches_the_plan():
    out = subprocess.run(["bash", "-c", "source tools/hpc/gap33_tasks.sh; for t in $GAP33_ALL_TASKS; do "
                          "echo \"$t $(gap33_suffix_of $t)\"; done; gap33_expand 7-9,19 | paste -sd,"],
                         cwd=REPO, capture_output=True, text=True, check=True).stdout.split("\n")
    suffix = dict(line.split() for line in out[:21])
    expected = ["VDN"] * 3 + ["IQL"] * 3 + ["QMIX"] * 9 + ["ATT-VDN"] * 3 + ["ATT-QMIX"] * 3
    assert [suffix[str(t)] for t in range(1, 22)] == expected and out[21] == "7,8,9,19"


# ---------------------------------------------------------------- run_task.sh decision table (item 12)

STUB = r"""#!/usr/bin/env bash
# Stand-in for the Python interpreter: records each call and creates the files the real programs would.
echo "$*" >> "$STUB_LOG"
case "$*" in
  *"algorithms.gnn_qmix.resume --check "*) d="${@: -1}"; [ -f "$d/checkpoints/resume.pt" ] && { echo 1500; exit 0; }; exit 1 ;;
  *"algorithms.gnn_qmix.resume --clean "*) d="${@: -1}"; rm -f "$d"/checkpoints/resume*; exit 0 ;;
  *"algorithms.gnn_qmix.train --resume-dir "*) d="${@: -1}"; echo "run_dir: $d"; touch "$d/checkpoints/final.pt" "$d/checkpoints/step_0000750.pt"; exit 0 ;;
  *"algorithms.gnn_qmix.train --config "*) d="$RUNS_DIR/fresh_run_$RANDOM"; mkdir -p "$d/checkpoints"; echo "run_dir: $d"
       [ -n "${STUB_DIE_IN_TRAINING:-}" ] && exit 9
       touch "$d/checkpoints/final.pt" "$d/checkpoints/step_0000750.pt"; exit 0 ;;
  *"select_checkpoint.py"*) echo step_0000750.pt; exit 0 ;;
  *"algorithms.gnn_qmix.evaluate"*"--out eval_zero_shot_best.csv"*) d=$(echo "$*" | sed 's/.*--run-dir \([^ ]*\).*/\1/'); touch "$d/eval_zero_shot_best.csv"; exit 0 ;;
  *"algorithms.gnn_qmix.evaluate"*) d=$(echo "$*" | sed 's/.*--run-dir \([^ ]*\).*/\1/'); touch "$d/eval_zero_shot.csv"; exit 0 ;;
esac
exit 3
"""


@pytest.fixture
def task(tmp_path):
    stub = tmp_path / "python_stub.sh"
    stub.write_text(STUB)
    stub.chmod(0o755)
    runs = tmp_path / "runs"
    runs.mkdir()

    def run(extra_env=None, check=True):
        env = {**os.environ, "PYTHON": str(stub), "STUB_LOG": str(tmp_path / "calls.log"), "RUNS_DIR": str(runs),
               "MATRIX": "tools/hpc/matrix_gap33.txt", **(extra_env or {})}
        env.pop("EVAL_BEST", None) if "EVAL_BEST" not in (extra_env or {}) else None
        (tmp_path / "calls.log").write_text("")
        result = subprocess.run(["bash", "tools/hpc/run_task.sh", "19", "--runs-dir", str(runs)], cwd=REPO, env=env,
                                capture_output=True, text=True)
        if check:
            assert result.returncode == 0, result.stdout + result.stderr
        return result, (tmp_path / "calls.log").read_text().splitlines()

    return runs, run


def kinds(calls):
    out = []
    for c in calls:
        if "resume --check" in c:
            out.append("check")
        elif "resume --clean" in c:
            out.append("clean")
        elif "train --resume-dir" in c:
            out.append("resume")
        elif "train --config" in c:
            out.append("train")
        elif "select_checkpoint" in c:
            out.append("select")
        elif "eval_zero_shot_best" in c:
            out.append("eval-best")
        elif "evaluate" in c:
            out.append("eval")
    return out


def test_run_task_fresh_then_nothing_left_to_do(task):
    runs, run = task
    result, calls = run()
    assert "mode=fresh" in result.stdout and kinds(calls) == ["train", "eval", "select", "eval-best", "clean"]
    assert "configs/gap33/attn_qmix.json --train-n 3 6 9 --seed 1" in calls[0]
    run_dir = Path((runs / "task_19.run_dir").read_text().strip())
    assert run_dir.is_dir() and (runs / "task_19.done").exists()
    result, calls = run()                                            # the same task again: nothing is recomputed
    assert "mode=skip" in result.stdout and kinds(calls) == ["clean"]


def test_run_task_resumes_when_a_complete_save_exists(task):
    runs, run = task
    run_dir = runs / "interrupted_run"
    (run_dir / "checkpoints").mkdir(parents=True)
    (run_dir / "checkpoints" / "resume.pt").touch()
    (runs / "task_19.run_dir").write_text(f"{run_dir}\n")
    result, calls = run({"EVAL_BEST": "0"})
    assert "mode=resume" in result.stdout and kinds(calls) == ["check", "resume", "eval", "clean"]
    assert not (run_dir / "checkpoints" / "resume.pt").exists() and (runs / "task_19.done").exists()
    assert [d.name for d in runs.iterdir() if d.is_dir()] == ["interrupted_run"]      # exactly one run directory


def test_run_task_abandons_a_run_without_a_save_and_starts_fresh(task):
    runs, run = task
    run_dir = runs / "killed_before_first_save"
    (run_dir / "checkpoints").mkdir(parents=True)
    (runs / "task_19.run_dir").write_text(f"{run_dir}\n")
    result, calls = run({"EVAL_BEST": "0"})
    assert "mode=fresh" in result.stdout and kinds(calls) == ["check", "train", "eval", "clean"]
    assert not run_dir.exists() and len(list((runs / "_abandoned").iterdir())) == 1
    new_dir = Path((runs / "task_19.run_dir").read_text().strip())
    assert new_dir != run_dir and (new_dir / "checkpoints" / "final.pt").exists()


def test_run_task_skips_training_and_finished_evaluations(task):
    runs, run = task
    run_dir = runs / "trained_run"
    (run_dir / "checkpoints").mkdir(parents=True)
    for name in ("final.pt", "step_0000750.pt"):
        (run_dir / "checkpoints" / name).touch()
    (run_dir / "eval_zero_shot.csv").touch()                           # killed during the second evaluation
    (runs / "task_19.run_dir").write_text(f"{run_dir}\n")
    result, calls = run()
    assert "mode=skip" in result.stdout and kinds(calls) == ["select", "eval-best", "clean"]


def test_run_task_leaves_the_marker_and_no_done_file_when_training_dies(task):
    runs, run = task
    result, calls = run({"STUB_DIE_IN_TRAINING": "1"}, check=False)
    assert result.returncode != 0 and kinds(calls) == ["train"]
    assert (runs / "task_19.run_dir").exists() and not (runs / "task_19.done").exists()
