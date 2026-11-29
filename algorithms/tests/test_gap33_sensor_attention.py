"""Shared sensor observation (GAP-33) and attention agent (GAP-34).

Plan docs/plans/GAP-33_shared_sensor_attention_agent.md §5.1 items 3-7. Pure torch: no BlueSky needed.
"""
import copy

import pytest
import torch

from algorithms.gnn_qmix.common import Args, build_networks, method_name
from algorithms.gnn_qmix.networks import (
    DIST_INDEX,
    N_OWN,
    N_PER_OTHER,
    N_STATE,
    PAD_DISTANCE,
    AttentionAgent,
    GCNAgent,
    MLPAgent,
    k_nearest_observation,
    sensor_blocks,
)
from algorithms.gnn_qmix.train import _td_terms, td_diagnostics, td_loss

N_ACTIONS = 15
R = 0.74  # normalized sensor radius (20 NM / 50 km)


def make_sorted_obs(batch: int, n: int, n_in_range: int) -> torch.Tensor:
    """Observations with the others sorted nearest first; the first `n_in_range` are inside the radius."""
    k = n - 1
    dist = torch.cat([torch.rand(batch, min(n_in_range, k)) * (R - 0.05) + 0.01,
                      torch.rand(batch, max(k - n_in_range, 0)) * 2.0 + R + 0.05], dim=1).sort(dim=1).values
    angle = torch.rand(batch, k) * 6.283
    others = torch.randn(batch, k, N_PER_OTHER)
    others[..., 0], others[..., 1], others[..., DIST_INDEX] = dist * angle.cos(), dist * angle.sin(), dist
    return torch.cat([torch.randn(batch, N_OWN), others.reshape(batch, -1)], dim=1)


def block(obs: torch.Tensor, j: int) -> slice:
    return slice(N_OWN + N_PER_OTHER * j, N_OWN + N_PER_OTHER * (j + 1))


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


def agents():
    return {"mlp-k8r": MLPAgent(0, N_ACTIONS, k_nearest=8, obs_radius=True, r_detect_norm=R),
            "gcn": GCNAgent(N_ACTIONS, r_detect_norm=R),
            "attn": AttentionAgent(N_ACTIONS, r_detect_norm=R)}


# ---------------------------------------------------------------- sensor_blocks (item 3)

@pytest.mark.parametrize("n", [3, 9, 50])
def test_sensor_blocks_has_fixed_width_and_masks_what_is_out_of_range(n):
    in_range_count = min(4, n - 1)
    obs = make_sorted_obs(6, n, in_range_count)
    own, others, in_range = sensor_blocks(obs, 8, R)
    assert own.shape == (6, N_OWN) and others.shape == (6, 8, N_PER_OTHER) and in_range.shape == (6, 8)
    assert torch.equal(own, obs[:, :N_OWN])
    assert (in_range.sum(dim=1) == in_range_count).all()
    assert (in_range[:, :in_range_count]).all()                       # the in-range blocks are a prefix
    raw = obs[:, N_OWN:].reshape(6, n - 1, N_PER_OTHER)
    assert torch.equal(others[:, :in_range_count], raw[:, :in_range_count])   # kept in order, unchanged
    missing = torch.zeros(N_PER_OTHER)
    missing[DIST_INDEX] = PAD_DISTANCE
    assert (others[:, in_range_count:] == missing).all()              # beyond the radius or absent: the same block
    _, all_others, all_in_range = sensor_blocks(obs, 0, R)             # k = 0 keeps every in-range block
    assert all_others.shape == (6, n - 1, N_PER_OTHER) and (all_in_range.sum(dim=1) == in_range_count).all()


def test_sensor_blocks_without_radius_limit_equals_the_k_nearest_observation():
    for n in (3, 6, 20):
        obs = make_sorted_obs(5, n, n - 1)
        own, others, _ = sensor_blocks(obs, 3, 1e9)
        assert torch.equal(torch.cat([own, others.flatten(-2)], dim=-1), k_nearest_observation(obs, 3))


# ---------------------------------------------------------------- one sensor for every method (item 4)

@pytest.mark.parametrize("n", [3, 9, 50])
def test_every_agent_ignores_aircraft_outside_the_radius_and_reacts_to_those_inside(n):
    in_range_count = min(5, n - 1) if n > 3 else 1
    obs = make_sorted_obs(8, n, in_range_count)
    far = obs.clone()
    if n - 1 > in_range_count:                                         # change an aircraft outside 20 NM
        j = in_range_count
        far[:, block(far, j)] = torch.randn(8, N_PER_OTHER)
        far[:, N_OWN + N_PER_OTHER * j + DIST_INDEX] = R + 0.5
    near = obs.clone()                                                 # change one inside it, among the 8 nearest
    keep = near[:, N_OWN + DIST_INDEX].clone()
    near[:, block(near, 0)] = torch.randn(8, N_PER_OTHER)
    near[:, N_OWN + DIST_INDEX] = keep
    for name, agent in agents().items():
        q = agent(obs)[0]
        assert torch.allclose(q, agent(far)[0], atol=1e-6), name
        assert not torch.allclose(q, agent(near)[0], atol=1e-6), name


@pytest.mark.parametrize("n", [3, 6, 9])
def test_at_the_training_sizes_the_mlp_input_holds_every_aircraft_in_range(n):
    obs = make_sorted_obs(5, n, n - 1)                                 # everybody inside the radius
    own, others, in_range = sensor_blocks(obs, 8, R)
    assert (in_range.sum(dim=1) == n - 1).all()
    assert torch.equal(others[:, :n - 1].flatten(1), obs[:, N_OWN:])


# ---------------------------------------------------------------- AttentionAgent (item 5)

def test_attention_agent_is_invariant_to_neighbor_order():
    agent, n = AttentionAgent(N_ACTIONS, r_detect_norm=R), 9
    obs = make_sorted_obs(6, n, 6)
    perm = torch.randperm(n - 1)
    shuffled = torch.cat([obs[:, :N_OWN], obs[:, N_OWN:].reshape(6, n - 1, N_PER_OTHER)[:, perm].reshape(6, -1)], dim=1)
    q, h = agent(obs)
    q_perm, h_perm = agent(shuffled)
    assert torch.allclose(q, q_perm, atol=1e-5) and torch.allclose(h, h_perm, atol=1e-5)


@pytest.mark.parametrize("n", [3, 9, 50])
def test_one_attention_parameter_set_runs_at_any_fleet_size(n):
    args = Args(algo="gnn_qmix", agent_net="attn", embed_dim=64)
    args.validate()
    agent, mixer = build_networks(args, obs_dim=0, state_dim=0, n_agents=0, n_actions=N_ACTIONS)
    assert isinstance(agent, AttentionAgent)
    b = 4
    q, h = agent(make_sorted_obs(b * n, n, min(n - 1, 8)))
    assert q.shape == (b * n, N_ACTIONS) and h.shape == (b * n, 64)
    q_tot = mixer(q.max(-1).values.reshape(b, n), torch.randn(b, n * N_STATE), h.reshape(b, n, -1))
    assert q_tot.shape == (b,)
    q_tot.sum().backward()


def test_attention_parameter_shapes_do_not_depend_on_n():
    args = Args(algo="gnn_qmix", agent_net="attn", embed_dim=64)
    shapes = []
    for n in (3, 50):
        agent, mixer = build_networks(args, N_OWN + N_PER_OTHER * (n - 1), n * N_STATE, n, N_ACTIONS)
        shapes.append({k: tuple(v.shape) for net in (agent, mixer) for k, v in net.state_dict().items()})
    assert shapes[0] == shapes[1]


def test_attention_agent_is_finite_with_nobody_in_range():
    agent = AttentionAgent(N_ACTIONS, r_detect_norm=R)
    for n in (2, 3, 9):
        obs = make_sorted_obs(5, n, 0)
        q, h = agent(obs)
        assert torch.isfinite(q).all() and torch.isfinite(h).all()
        q.sum().backward()
        assert all(torch.isfinite(p.grad).all() for p in agent.parameters() if p.grad is not None)
        other = obs.clone()
        other[:, N_OWN:] = make_sorted_obs(5, n, 0)[:, N_OWN:]         # other out-of-range aircraft: same Q
        assert torch.allclose(q, agent(other)[0], atol=1e-6)
        agent.zero_grad()


def test_attention_agent_sees_a_ninth_aircraft_in_range_and_the_eight_slot_mlp_does_not():
    n = 12
    obs = make_sorted_obs(6, n, 9)                                      # 9 aircraft inside the radius
    changed = obs.clone()
    keep = changed[:, N_OWN + N_PER_OTHER * 8 + DIST_INDEX].clone()
    changed[:, block(changed, 8)] = torch.randn(6, N_PER_OTHER)         # the 9th nearest, still in range
    changed[:, N_OWN + N_PER_OTHER * 8 + DIST_INDEX] = keep
    a = agents()
    assert not torch.allclose(a["attn"](obs)[0], a["attn"](changed)[0], atol=1e-6)
    assert not torch.allclose(a["gcn"](obs)[0], a["gcn"](changed)[0], atol=1e-6)
    assert torch.allclose(a["mlp-k8r"](obs)[0], a["mlp-k8r"](changed)[0], atol=1e-6)


def test_attention_agent_masks_unavailable_actions_like_the_gcn_agent():
    agent = AttentionAgent(N_ACTIONS, r_detect_norm=R)
    avail = torch.ones(4, N_ACTIONS, dtype=torch.bool)
    avail[:, 0] = False
    assert (agent(make_sorted_obs(4, 6, 3), avail)[0][:, 0] == -1e8).all()


# ---------------------------------------------------------------- training path (item 6)

def _batch(n: int, b: int = 16):
    obs = torch.stack([make_sorted_obs(b, n, min(n - 1, 4)) for _ in range(n)], dim=1)
    next_obs = torch.stack([make_sorted_obs(b, n, min(n - 1, 4)) for _ in range(n)], dim=1)
    return (obs, torch.randn(b, n * N_STATE), torch.randint(0, N_ACTIONS, (b, n)), torch.randn(b),
            next_obs, torch.randn(b, n * N_STATE), torch.zeros(b))


@pytest.mark.parametrize("options", [
    {"algo": "vdn", "agent_net": "attn", "embed_dim": 64},
    {"algo": "gnn_qmix", "agent_net": "attn", "embed_dim": 64, "mixer_detach_h": True},
    {"algo": "qmix", "baseline_k_nearest": 8, "obs_radius": True, "train_n": (6,)},
    {"algo": "vdn", "baseline_k_nearest": 8, "obs_radius": True},
    {"algo": "iql", "baseline_k_nearest": 8, "obs_radius": True},
])
def test_td_loss_and_diagnostics_work_for_the_gap33_methods(options):
    n = 6
    args = Args(**{"train_n": (n,), "double_q": True, **options})
    args.validate()
    obs_dim = N_OWN + N_PER_OTHER * (n - 1)
    agent, mixer = build_networks(args, obs_dim, n * N_STATE, n, N_ACTIONS)
    batch = _batch(n)
    loss = td_loss(args, agent, mixer, copy.deepcopy(agent), copy.deepcopy(mixer), batch)
    loss.backward()
    assert torch.isfinite(loss) and any(p.grad is not None and p.grad.abs().sum() > 0 for p in agent.parameters())
    out = td_diagnostics(args, agent, mixer, copy.deepcopy(agent), copy.deepcopy(mixer), batch)
    assert {"q_taken_mean", "q_tot_mean", "td_target_mean"} <= set(out)
    assert ("mixer_gain_mean" in out) == (args.algo in ("gnn_qmix", "qmix"))


def _mixer_gradient_on_attention_agent(detach: bool) -> float:
    n = 3
    args = Args(algo="gnn_qmix", agent_net="attn", embed_dim=64, train_n=(n,), mixer_detach_h=detach)
    agent, mixer = build_networks(args, 0, 0, n, N_ACTIONS)
    q_tot, _, q_taken = _td_terms(args, agent, mixer, agent, mixer, _batch(n, 8))
    (grad_q,) = torch.autograd.grad(q_tot.sum(), q_taken, retain_graph=True)
    (q_tot.sum() - (grad_q.detach() * q_taken).sum()).backward()        # what reaches the agent through h only
    return sum(float(p.grad.abs().sum()) for name, p in agent.named_parameters()
               if p.grad is not None and not name.startswith("q_head"))


def test_mixer_detach_h_stops_the_mixer_loss_from_reaching_the_attention_agent():
    assert _mixer_gradient_on_attention_agent(detach=False) > 1e-6
    assert _mixer_gradient_on_attention_agent(detach=True) < 1e-6


# ---------------------------------------------------------------- validation and names (item 7)

def test_obs_radius_needs_k_nearest_and_qmix_k8_takes_one_training_size():
    with pytest.raises(ValueError):
        Args(algo="vdn", obs_radius=True).validate()
    with pytest.raises(ValueError):
        MLPAgent(10, N_ACTIONS, obs_radius=True)
    Args(algo="vdn", baseline_k_nearest=8, obs_radius=True).validate()
    Args(algo="qmix", baseline_k_nearest=8, obs_radius=True, train_n=(9,)).validate()
    with pytest.raises(ValueError):
        Args(algo="qmix", baseline_k_nearest=8, obs_radius=True, train_n=(3, 6, 9)).validate()
    with pytest.raises(ValueError):
        Args(agent_net="transformer").validate()
    assert Args().obs_radius is False


def test_method_names_and_zero_shot_capability_of_the_gap33_methods():
    cases = {"vdn-k8": Args(algo="vdn", baseline_k_nearest=8, obs_radius=True),
             "iql-k8": Args(algo="iql", baseline_k_nearest=8, obs_radius=True),
             "qmix-k8": Args(algo="qmix", baseline_k_nearest=8, obs_radius=True, train_n=(9,)),
             "vdn-attn": Args(algo="vdn", agent_net="attn"),
             "gnn_qmix-attn": Args(algo="gnn_qmix", agent_net="attn")}
    for name, args in cases.items():
        args.validate()
        assert method_name(args) == name
        assert args.agent_runs_at_any_n()                               # GAP-35: QMIX agents too
        assert args.is_n_agnostic() == (args.algo != "qmix")
