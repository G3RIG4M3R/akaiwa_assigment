from dataclasses import replace
import math

import numpy as np
import pytest
import torch

from akaiwa.params import A_MINE, A_TRANSFER
from project.kit.core.actions import ResolvedActions
from project.kit.core.policy import Policy
from project.kit.core.runtime import batch_turns
from project.scripts.seeds import SEED_RANGES, held_out_manifest
from project.training.config import TrainConfig
from project.training.episode import SoloEpisode, training_case
from project.training.ppo import Rollout, gae, optimize, ratios
from project.training.reward import transition_reward


def _episode(seat=0):
    episode = SoloEpisode(use_memory=True, spawn_target=6, metal_buffer=10)
    turn = episode.reset(100000, seat)
    return episode, turn


def test_public_reward_mine_delivery_spending_death_spawn_and_terminal():
    _, turn = _episode()
    before = turn.frame.observation
    units = before.units_stat.copy()
    units[0, 0, 1:] = [0, 8]
    units[0, 1, 1:] = [9, 0]
    before = replace(before, units_stat=units)
    after_units = units.copy()
    after_units[0, 0, 2] += 3
    after_units[0, 1, 1] = 0
    after_mask = before.units_mask.copy()
    after_mask[0, 2] = True
    after_units[0, 2] = [4, 0, 0]
    after = replace(before, step=before.step + 1, units_stat=after_units, units_mask=after_mask,
                    teams_tp=before.teams_tp + [5, 1], teams_stage=before.teams_stage + [1, 0],
                    my_metal=0, my_water=0)
    actions = np.zeros((16, 3), dtype=np.int64)
    actions[0, 0], actions[1, 0], actions[2, 0] = A_MINE, A_TRANSFER, A_MINE
    issued = ResolvedActions(actions, np.zeros(24, dtype=np.int64), ())
    r = transition_reward(before, issued, after, terminal_reward=1)
    assert (r.mined_units, r.delivered_units, r.extra_tp, r.stage_delta, r.terminal_reward) == (3, 9, 4, 1, 1.0)
    assert r.shaped == pytest.approx(10.79)

    after_mask[0, 1] = False
    r = transition_reward(before, issued, replace(after, my_metal=50))
    assert r.delivered_units == 0 and r.mined_units == 3 and r.shaped == pytest.approx(0.61)
    after_mask[0, 1] = True

    # A same-slot respawn after death could look like a transfer at the habitat.
    slots = before.units_pos.copy()
    slots[0, 1] = before.buildings_pos[0, 0]
    issued.spawn[0] = 1
    r = transition_reward(replace(before, units_pos=slots), issued, replace(after, units_pos=slots))
    assert r.delivered_units == 0


def test_noop_spending_and_starting_habitat_trickle_have_zero_reward():
    _, turn = _episode()
    before = turn.frame.observation
    after = replace(before, step=1, my_metal=0, teams_tp=np.array([1, 1]))
    actions = ResolvedActions(np.zeros((16, 3), dtype=np.int64), np.zeros(24, dtype=np.int64), ())
    assert transition_reward(before, actions, after).shaped == 0


@pytest.mark.parametrize("seat", [0, 1])
@pytest.mark.parametrize("domination", [False, True])
def test_real_engine_match_terminal_flags_rewards_and_fresh_reset(seat, domination):
    episode, turn = _episode(seat)
    if domination:
        st = episode.env.state
        for building in st.team_buildings(1 - seat):
            episode.env._remove_building(building)
        episode.env._check_eliminations()
    else:
        episode.env.state.step = 1023
        episode.runtime.encoder.reset()
        episode.turn = episode.runtime.prepare(episode.env._observations()[episode.agent])
    before = episode.runtime.encoder
    transition, _ = episode.step(np.zeros(16, dtype=np.int64))
    assert transition.done and transition.turn is None and episode.turn is None
    assert transition.terminated == domination and transition.truncated != domination
    assert transition.observation.seat == seat
    assert transition.reward.terminal_reward == int(transition.winner == seat)
    assert transition.reward.terminal_reward in (0, 1)
    turn = episode.reset(200000, 1 - seat)
    assert episode.runtime.encoder is not before and turn.frame.observation.step == 0


def test_gae_manual_terminal_and_collector_cutoff():
    reward = torch.tensor([[2.0, 2.0], [3.0, 3.0], [4.0, 4.0]])
    value = torch.tensor([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
    done = torch.tensor([[False, False], [True, False], [False, True]])
    adv, ret = gae(reward, value, done, torch.tensor([4.0, 99.0]), gamma=0.5, gae_lambda=0.5)
    torch.testing.assert_close(adv, torch.tensor([[2.25, 2.6875], [1.0, 2.75], [3.0, 1.0]]))
    torch.testing.assert_close(ret, adv + value)


def test_rollout_preserves_masks_ratio_and_updates_actor_and_cnn():
    torch.set_num_threads(1)
    _, turn = _episode()
    device = torch.device("cpu")
    batch = batch_turns([turn, turn], device)
    policy = Policy()
    rollout = Rollout(batch, horizon=2)
    with torch.no_grad():
        for t in (0, 1):
            rollout.record(t, batch, policy.select(batch), [float(t + 1), -0.5], [False, True])
        indices = np.array([3, 0, 2, 1])
        shuffled = rollout.batch(indices, device)
        stored_macros = rollout.macros.flatten(0, 1)[indices]
        assert torch.equal(shuffled.mask, batch.mask.repeat(2, 1, 1)[indices])
        assert shuffled.mask.gather(-1, stored_macros.unsqueeze(-1)).all()
        assert stored_macros[~shuffled.alive].count_nonzero() == 0
        new = policy.select(shuffled, macros=stored_macros).log_prob
        torch.testing.assert_close(ratios(new, rollout.log_prob.flatten()[indices]), torch.ones(4))
    actor = policy.actor.weight.detach().clone()
    cnn = policy.spatial[0].weight.detach().clone()
    optim = torch.optim.Adam(policy.parameters(), lr=3e-4)
    cfg = TrainConfig(num_envs=2, horizon=2, minibatch_size=2, epochs=1, cpu_threads=1)
    metrics = optimize(policy, optim, rollout, torch.zeros(2), cfg, np.random.default_rng(42), device)
    assert all(map(math.isfinite, metrics.values()))
    assert not torch.equal(actor, policy.actor.weight)
    assert not torch.equal(cnn, policy.spatial[0].weight)


def test_seed_schedule_is_unique_disjoint_and_balanced():
    cases = [training_case(31, worker, ep, 8) for ep in range(50) for worker in range(8)]
    seeds = {seed for seed, _ in cases}
    held_out = {case["map_seed"] for case in held_out_manifest()["cases"]}
    assert len(seeds) == len(cases) and not held_out & seeds
    assert all(seed in SEED_RANGES["train"] for seed in seeds)
    assert sum(seat for _, seat in cases) == len(cases) // 2
