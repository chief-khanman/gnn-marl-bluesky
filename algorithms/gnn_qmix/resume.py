"""Save and restore what is needed to continue an interrupted training run (GAP-26).

Goals: G05.4. Plan: docs/plans/GAP-33_shared_sensor_attention_agent.md §3.5.

A checkpoint (`final.pt`, `step_*.pt`) holds only the agent and mixer weights. Continuing also needs
the target networks, the optimizer, the replay buffers, the loop counters and the random-number
state. They go to `checkpoints/resume.pt` and one `checkpoints/resume_buffer_n<k>.npz` per fleet size.
The simulator processes cannot be saved, so a resumed run starts fresh episodes: it is the same
training statistically, not bit-identical to an uninterrupted run. `resume_log.json` lists every resume.

    python -m algorithms.gnn_qmix.resume --check <run_dir>     # prints the saved step; exit 1 if no usable save
"""
from __future__ import annotations

import csv
import datetime
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch

RESUME_FILE = "resume.pt"
BUFFER_ARRAYS = ("obs", "next_obs", "state", "next_state", "action", "reward", "terminated")
COUNTERS = ("step", "next_eval", "next_log", "next_train")


def buffer_file(n: int) -> str:
    return f"resume_buffer_n{n}.npz"


def save_resume_state(run_dir: Path, *, counters: dict[str, int], agent, mixer, target_agent, target_mixer,
                      optimizer, buffers: dict, config_sha: str) -> None:
    """Write a complete save. Everything is written to `<name>.tmp` first and moved into place at the end
    (buffers first, `resume.pt` last), so a job killed while writing leaves the previous save usable."""
    ckpt_dir = Path(run_dir) / "checkpoints"
    step = int(counters["step"])
    moves = []
    for n, buf in buffers.items():
        tmp = ckpt_dir / (buffer_file(n) + ".tmp")
        with open(tmp, "wb") as f:
            np.savez(f, size=buf.size, pos=buf.pos, step=step, **{name: getattr(buf, name) for name in BUFFER_ARRAYS})
        moves.append((tmp, ckpt_dir / buffer_file(n)))
    tmp = ckpt_dir / (RESUME_FILE + ".tmp")
    torch.save({
        "agent": agent.state_dict(), "mixer": mixer.state_dict() if mixer is not None else None,
        "target_agent": target_agent.state_dict(),
        "target_mixer": target_mixer.state_dict() if target_mixer is not None else None,
        "optimizer": optimizer.state_dict(), **{k: int(counters[k]) for k in COUNTERS},
        "rng_python": random.getstate(), "rng_numpy": np.random.get_state(), "rng_torch": torch.get_rng_state(),
        "config_sha": config_sha, "sizes": [int(n) for n in buffers],
    }, tmp)
    moves.append((tmp, ckpt_dir / RESUME_FILE))
    for src, dst in moves:
        os.replace(src, dst)


def resume_step(run_dir: Path) -> int | None:
    """Step of the save in `run_dir`, or None if there is no complete, consistent save."""
    ckpt_dir = Path(run_dir) / "checkpoints"
    try:
        state = torch.load(ckpt_dir / RESUME_FILE, map_location="cpu", weights_only=False)
        for n in state["sizes"]:
            with np.load(ckpt_dir / buffer_file(n)) as data:
                if int(data["step"]) != int(state["step"]):
                    return None
        return int(state["step"])
    except (OSError, KeyError, ValueError, EOFError, RuntimeError, AttributeError):
        return None


def load_resume_state(run_dir: Path, *, agent, mixer, target_agent, target_mixer, optimizer, buffers: dict,
                      config_sha: str) -> dict[str, int]:
    """Restore networks, targets, optimizer, buffers and the learner's random state in place. Returns the counters."""
    ckpt_dir = Path(run_dir) / "checkpoints"
    if resume_step(run_dir) is None:
        raise ValueError(f"no complete resume save in {ckpt_dir}")
    state = torch.load(ckpt_dir / RESUME_FILE, map_location="cpu", weights_only=False)
    if state["config_sha"] != config_sha:
        raise ValueError(f"resume save was written with config_sha {state['config_sha'][:12]}, "
                         f"this run has {config_sha[:12]}: refusing to continue a different experiment")
    agent.load_state_dict(state["agent"])
    target_agent.load_state_dict(state["target_agent"])
    if mixer is not None:
        mixer.load_state_dict(state["mixer"])
        target_mixer.load_state_dict(state["target_mixer"])
    optimizer.load_state_dict(state["optimizer"])
    for n, buf in buffers.items():
        with np.load(ckpt_dir / buffer_file(n)) as data:
            for name in BUFFER_ARRAYS:
                getattr(buf, name)[...] = data[name]
            buf.size, buf.pos = int(data["size"]), int(data["pos"])
    random.setstate(state["rng_python"])
    np.random.set_state(state["rng_numpy"])
    torch.set_rng_state(state["rng_torch"])
    return {k: int(state[k]) for k in COUNTERS}


def truncate_metrics(path: Path, step: int) -> int:
    """Drop the rows of `metrics.csv` written after `step`, so appending creates no duplicates. Returns rows kept."""
    path = Path(path)
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    kept = [rows[0]] + [r for r in rows[1:] if r and int(r[0]) <= step]
    tmp = path.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="") as f:
        csv.writer(f).writerows(kept)
    os.replace(tmp, path)
    return len(kept) - 1


def append_resume_log(run_dir: Path, step: int, repo_commit: str) -> int:
    """Add one entry to `resume_log.json`. Returns the number of resumes so far."""
    path = Path(run_dir) / "resume_log.json"
    log = json.loads(path.read_text()) if path.exists() else []
    log.append({"step": int(step), "time": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
                "repo_commit": repo_commit, "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
                "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID", "")})
    path.write_text(json.dumps(log, indent=2) + "\n")
    return len(log)


def remove_resume_files(run_dir: Path) -> None:
    for f in (Path(run_dir) / "checkpoints").glob("resume*"):
        f.unlink()


def main(argv: list[str]) -> int:
    if len(argv) == 2 and argv[0] in ("--check", "--clean"):
        if argv[0] == "--clean":
            remove_resume_files(Path(argv[1]))
            return 0
        step = resume_step(Path(argv[1]))
        if step is None:
            return 1
        print(step)
        return 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
