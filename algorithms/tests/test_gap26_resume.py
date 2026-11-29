"""Resume after an interrupted job (GAP-26). Plan docs/plans/GAP-33_shared_sensor_attention_agent.md §5.1 items 10-11.

No simulator needed: the state round trip is tested on freshly built objects.
"""
import copy
import json
import random

import numpy as np
import pytest
import torch

from algorithms.gnn_qmix import resume
from algorithms.gnn_qmix.common import Args, build_networks, config_sha
from algorithms.gnn_qmix.networks import N_OWN, N_PER_OTHER, N_STATE
from algorithms.gnn_qmix.train import TransitionBuffer, parse_cli, soft_update, td_loss

N_ACTIONS = 15


def build(args: Args, sizes, capacity=64):
    obs_dim = {n: N_OWN + N_PER_OTHER * (n - 1) for n in sizes}
    agent, mixer = build_networks(args, obs_dim[sizes[0]], sizes[0] * N_STATE, sizes[0], N_ACTIONS)
    target_agent, target_mixer = copy.deepcopy(agent), copy.deepcopy(mixer)
    params = list(agent.parameters()) + (list(mixer.parameters()) if mixer is not None else [])
    optimizer = torch.optim.Adam(params, lr=args.learning_rate)
    buffers = {n: TransitionBuffer(capacity, n, obs_dim[n], n * N_STATE) for n in sizes}
    return agent, mixer, target_agent, target_mixer, optimizer, buffers


def train_a_little(args, objs, sizes, updates=5):
    agent, mixer, target_agent, target_mixer, optimizer, buffers = objs
    for n in sizes:
        d = N_OWN + N_PER_OTHER * (n - 1)
        for _ in range(40):
            buffers[n].add(np.random.randn(n, d), np.random.randn(n * N_STATE), np.random.randint(0, N_ACTIONS, n),
                           np.random.randn(), np.random.randn(n, d), np.random.randn(n * N_STATE), False)
    for _ in range(updates):
        loss = sum(td_loss(args, agent, mixer, target_agent, target_mixer, buffers[n].sample(16, torch.device("cpu")))
                   for n in sizes)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        soft_update(target_agent, agent, 0.1)
        if mixer is not None:
            soft_update(target_mixer, mixer, 0.1)


def save(run_dir, args, objs, step):
    agent, mixer, target_agent, target_mixer, optimizer, buffers = objs
    resume.save_resume_state(run_dir, counters={"step": step, "next_eval": step + 20, "next_log": step + 2,
                                                "next_train": step + 8},
                             agent=agent, mixer=mixer, target_agent=target_agent, target_mixer=target_mixer,
                             optimizer=optimizer, buffers=buffers, config_sha=config_sha(args))


def load(run_dir, args, objs):
    agent, mixer, target_agent, target_mixer, optimizer, buffers = objs
    return resume.load_resume_state(run_dir, agent=agent, mixer=mixer, target_agent=target_agent,
                                    target_mixer=target_mixer, optimizer=optimizer, buffers=buffers,
                                    config_sha=config_sha(args))


def same_tensors(a, b) -> bool:
    return all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))


@pytest.mark.parametrize("options,sizes", [
    ({"algo": "gnn_qmix", "agent_net": "attn", "embed_dim": 64, "mixer_detach_h": True, "double_q": True}, (3, 6)),
    ({"algo": "vdn", "baseline_k_nearest": 8, "obs_radius": True}, (3, 6)),
    ({"algo": "iql", "baseline_k_nearest": 8, "obs_radius": True}, (3,)),
    ({"algo": "qmix", "baseline_k_nearest": 8, "obs_radius": True}, (6,)),
])
def test_resume_state_round_trip_restores_everything(tmp_path, options, sizes):
    (tmp_path / "checkpoints").mkdir()
    args = Args(train_n=sizes, **options)
    random.seed(3), np.random.seed(3), torch.manual_seed(3)
    objs = build(args, sizes)
    train_a_little(args, objs, sizes)
    save(tmp_path, args, objs, step=120)
    assert resume.resume_step(tmp_path) == 120
    # what the original process does next
    expected_draws = (random.random(), np.random.random(4).tolist(), torch.rand(4).tolist())
    batches = {n: objs[5][n].sample(16, torch.device("cpu")) for n in sizes}
    expected_loss = [float(td_loss(args, objs[0], objs[1], objs[2], objs[3], batches[n])) for n in sizes]

    random.seed(99), np.random.seed(99), torch.manual_seed(99)          # a new process: different seeds, fresh objects
    fresh = build(args, sizes)
    assert not same_tensors(fresh[0], objs[0])
    counters = load(tmp_path, args, fresh)
    assert counters == {"step": 120, "next_eval": 140, "next_log": 122, "next_train": 128}
    for i in (0, 2):
        assert same_tensors(fresh[i], objs[i])
    if objs[1] is not None and list(objs[1].parameters()):
        assert same_tensors(fresh[1], objs[1]) and same_tensors(fresh[3], objs[3])
    old_opt, new_opt = objs[4].state_dict(), fresh[4].state_dict()
    assert old_opt["param_groups"] == new_opt["param_groups"]
    for key, slot in old_opt["state"].items():
        for name, value in slot.items():
            other = new_opt["state"][key][name]
            assert torch.equal(value, other) if torch.is_tensor(value) else value == other
    for n in sizes:
        assert (fresh[5][n].size, fresh[5][n].pos) == (objs[5][n].size, objs[5][n].pos)
        for name in resume.BUFFER_ARRAYS:
            assert np.array_equal(getattr(fresh[5][n], name), getattr(objs[5][n], name))
    assert (random.random(), np.random.random(4).tolist(), torch.rand(4).tolist()) == expected_draws
    new_batches = {n: fresh[5][n].sample(16, torch.device("cpu")) for n in sizes}
    assert [float(td_loss(args, fresh[0], fresh[1], fresh[2], fresh[3], new_batches[n])) for n in sizes] == expected_loss


def test_an_interrupted_save_leaves_the_previous_save_loadable(tmp_path, monkeypatch):
    (tmp_path / "checkpoints").mkdir()
    args, sizes = Args(algo="vdn", baseline_k_nearest=8, obs_radius=True, train_n=(3, 6)), (3, 6)
    objs = build(args, sizes)
    train_a_little(args, objs, sizes)
    save(tmp_path, args, objs, step=40)
    reference = copy.deepcopy(objs[0])
    train_a_little(args, objs, sizes)

    def killed(*_a, **_k):
        raise KeyboardInterrupt("job killed while writing resume.pt")

    monkeypatch.setattr(torch, "save", killed)                           # buffers written to .tmp, resume.pt never replaced
    with pytest.raises(KeyboardInterrupt):
        save(tmp_path, args, objs, step=80)
    monkeypatch.undo()
    assert resume.resume_step(tmp_path) == 40
    fresh = build(args, sizes)
    assert load(tmp_path, args, fresh)["step"] == 40 and same_tensors(fresh[0], reference)


def test_missing_or_inconsistent_saves_count_as_no_save(tmp_path):
    (tmp_path / "checkpoints").mkdir()
    assert resume.resume_step(tmp_path) is None
    args, sizes = Args(algo="vdn", baseline_k_nearest=8, obs_radius=True, train_n=(3, 6)), (3, 6)
    objs = build(args, sizes)
    train_a_little(args, objs, sizes)
    save(tmp_path, args, objs, step=40)
    buf = tmp_path / "checkpoints" / resume.buffer_file(6)
    with np.load(buf) as data:
        content = dict(data)
    content["step"] = np.array(80)                                       # a buffer file from a later, unfinished save
    with open(buf, "wb") as f:
        np.savez(f, **content)
    assert resume.resume_step(tmp_path) is None
    with pytest.raises(ValueError):
        load(tmp_path, args, build(args, sizes))
    buf.unlink()
    assert resume.resume_step(tmp_path) is None


def test_load_refuses_a_save_from_another_configuration(tmp_path):
    (tmp_path / "checkpoints").mkdir()
    args, sizes = Args(algo="vdn", baseline_k_nearest=8, obs_radius=True, train_n=(3,)), (3,)
    objs = build(args, sizes)
    save(tmp_path, args, objs, step=40)
    other = Args(algo="vdn", baseline_k_nearest=8, obs_radius=True, train_n=(3,), learning_rate=1e-3)
    with pytest.raises(ValueError, match="config_sha"):
        load(tmp_path, other, build(other, sizes))


def test_resume_dir_takes_the_run_config_and_refuses_changed_settings(tmp_path):
    args = Args(algo="gnn_qmix", agent_net="attn", embed_dim=64, mixer_detach_h=True, double_q=True, seed=2,
                resume_every=40_000, checkpoint_every=20_000, runs_dir="/somewhere", machine="nova")
    from dataclasses import asdict

    (tmp_path / "config.json").write_text(json.dumps({"config_sha": config_sha(args), "args": asdict(args)}))
    parsed, resume_dir = parse_cli(["--resume-dir", str(tmp_path)])
    assert resume_dir == tmp_path and parsed == args                      # through JSON and back, same settings
    parsed, _ = parse_cli(["--resume-dir", str(tmp_path), "--device", "cpu", "--log-every", "500"])   # non-semantic
    assert parsed.log_every == 500
    for changed in (["--seed", "3"], ["--learning-rate", "0.001"], ["--no-double-q"], ["--steps-per-size", "100"]):
        with pytest.raises(ValueError, match="config_sha"):
            parse_cli(["--resume-dir", str(tmp_path), *changed])
    with pytest.raises(ValueError):
        parse_cli(["--resume-dir", str(tmp_path), "--config", "configs/vdn_sector_cr.json"])
    assert parse_cli([])[1] is None


def test_truncate_metrics_keeps_rows_up_to_the_resume_step(tmp_path):
    path = tmp_path / "metrics.csv"
    rows = ["step,split,n_agents,metric,value,n_episodes"]
    for step in (0, 20, 40, 42, 44, 60):
        rows += [f"{step},eval,3,ep_return_per_agent,-1,10", f"{step},train,0,loss,0.1,0"]
    path.write_text("\n".join(rows) + "\n")
    assert resume.truncate_metrics(path, 40) == 6
    kept = path.read_text().splitlines()
    assert kept[0] == rows[0] and {int(r.split(",")[0]) for r in kept[1:]} == {0, 20, 40}
    assert resume.append_resume_log(tmp_path, 40, "abc") == 1 and resume.append_resume_log(tmp_path, 80, "abc") == 2
    assert [e["step"] for e in json.loads((tmp_path / "resume_log.json").read_text())] == [40, 80]


def test_resume_every_is_off_by_default_and_must_follow_the_evaluations(tmp_path):
    assert Args().resume_every == 0
    Args(eval_every=20_000, resume_every=40_000).validate()
    for bad in (30_000, -1):
        with pytest.raises(ValueError):
            Args(eval_every=20_000, resume_every=bad).validate()
    assert config_sha(Args(resume_every=40_000)) == config_sha(Args())    # not part of what a run computes
    (tmp_path / "checkpoints").mkdir()
    assert resume.main(["--check", str(tmp_path)]) == 1
