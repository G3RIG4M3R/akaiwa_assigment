from dataclasses import replace
import json

import numpy as np
import pytest
import torch

from akaiwa import AkaiwaEnv
from project.kit import agent as kit_agent
from project.kit.core.checkpoint import ModelMetadata, load_inference, save_inference
from project.kit.core.planner import Macro
from project.kit.core.policy import Policy, select_macros
from project.kit.core.runtime import MatchRuntime, batch_turns


@pytest.fixture(autouse=True, scope="module")
def one_thread():
    torch.set_num_threads(1)


def _setup(seed=42, seat=0, memory=True):
    env = AkaiwaEnv()
    obs, infos = env.reset(seed=seed)
    agent = f"player_{seat}"
    params = infos[agent]["revealed_params"]
    return env, agent, obs[agent], params, MatchRuntime(agent, params, use_memory=memory)


def test_masked_selection_and_joint_terms():
    logits = torch.zeros(2, 3, 9)
    logits[..., Macro.ATMO] = 100
    mask = torch.zeros_like(logits, dtype=torch.bool)
    mask[..., Macro.IDLE] = True
    mask[0, 0, Macro.ORE] = mask[0, 1, Macro.ICE] = True
    alive = torch.tensor([[True, True, True], [False, False, False]])
    logits[0, 0, Macro.ORE] = 1
    logits[0, 1, Macro.ICE] = 2
    selection = select_macros(logits, torch.zeros(2), mask, alive, greedy=True)
    assert selection.macros.tolist() == [[Macro.ORE, Macro.ICE, Macro.IDLE], [0, 0, 0]]
    expected = torch.nn.functional.logsigmoid(torch.tensor([1.0, 2.0])).sum()
    torch.testing.assert_close(selection.log_prob[0], expected)
    assert selection.log_prob[1] == selection.entropy[1] == 0
    assert torch.isfinite(selection.entropy).all()
    for _ in range(25):
        actions = select_macros(logits, torch.zeros(2), mask, alive).macros
        assert mask.gather(-1, actions.unsqueeze(-1)).all()


def test_circular_convolution():
    model = Policy()
    layer = model.spatial[0]
    with torch.no_grad():
        layer.weight.zero_()
        layer.bias.zero_()
        layer.weight[0, 0, 0, 1] = 1
    spatial = torch.zeros(1, 28, 32, 32)
    spatial[0, 0, -1, 7] = 3
    assert layer(spatial)[0, 0, 0, 7] == 3


def test_spatial_features_reach_actor_and_critic_and_update_parameters():
    _, _, obs, _, runtime = _setup()
    batch = batch_turns([runtime.prepare(obs), runtime.prepare(obs)], torch.device("cpu"))
    torch.manual_seed(17)
    model = Policy()
    expected_logits, expected_value = model(batch)
    assert expected_logits.shape == (2, 16, 9)
    assert expected_value.shape == (2,)
    for indices in (slice(0, 6), slice(6, 7), slice(7, 13), slice(13, 21), slice(21, 28)):
        changed = batch.spatial.clone()
        changed[:, indices] += 0.75
        logits, value = model(replace(batch, spatial=changed))
        assert not torch.equal(logits[batch.alive], expected_logits[batch.alive])
        assert not torch.equal(value, expected_value)

    selected = model.select(batch)
    before_actor = model.actor.weight.detach().clone()
    before_conv = model.spatial[0].weight.detach().clone()
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    loss = -selected.log_prob.mean() + (selected.value - 1).square().mean()
    assert all(torch.isfinite(t).all() for t in (loss, selected.entropy, expected_logits))
    loss.backward()
    assert torch.count_nonzero(model.spatial[0].weight.grad) > 0
    optimizer.step()
    assert not torch.equal(before_actor, model.actor.weight)
    assert not torch.equal(before_conv, model.spatial[0].weight)


def test_shared_actor_equivariance_and_all_dead_value():
    _, _, obs, _, runtime = _setup()
    batch = runtime.prepare(obs).batch()
    model = Policy()
    order = torch.arange(15, -1, -1)
    permuted = replace(batch, rover_features=batch.rover_features[:, order],
                       candidate_features=batch.candidate_features[:, order],
                       positions=batch.positions[:, order], alive=batch.alive[:, order],
                       mask=batch.mask[:, order])
    logits, value = model(batch)
    other_logits, other_value = model(permuted)
    torch.testing.assert_close(logits[:, order], other_logits)
    torch.testing.assert_close(value, other_value)
    dead = replace(batch, alive=torch.zeros_like(batch.alive),
                   positions=torch.full_like(batch.positions, -123))
    selection = model.select(dead)
    assert torch.isfinite(selection.value).all()
    assert selection.macros.count_nonzero() == selection.log_prob.count_nonzero() == 0
    assert selection.entropy.count_nonzero() == 0


def test_network_intervention_selects_different_primitive_actions():
    _, _, obs, _, runtime = _setup()
    turn = runtime.prepare(obs)
    assert turn.plan.mask[0, Macro.ORE]
    selected = []
    model = Policy()
    for macro in (Macro.IDLE, Macro.ORE):
        with torch.no_grad():
            model.actor.weight.zero_()
            model.actor.bias.zero_()
            model.actor.bias[macro] = 4
            model.actor.bias[Macro.ATMO] = 100
            macros = model.select(turn.batch(), greedy=True).macros[0].numpy()
        selected.append(runtime.resolve(turn, macros).units[0].copy())
    assert selected[0].tolist() == [0, 0, 0] and selected[1][0] != 0


@pytest.mark.parametrize("seat", [0, 1])
@pytest.mark.parametrize("memory", [False, True])
def test_checkpoint_and_submission_parity(tmp_path, monkeypatch, seat, memory):
    env, agent, obs, params, runtime = _setup(seat=seat, memory=memory)
    model = Policy().eval()
    meta = ModelMetadata("parity", 0, memory, "debug-untrained")
    save_inference(tmp_path, model, meta)
    monkeypatch.setattr(kit_agent, "KIT_DIR", tmp_path)
    real_load = kit_agent.load_inference
    calls = []

    def counted_load(path):
        calls.append(path)
        return real_load(path)

    monkeypatch.setattr(kit_agent, "load_inference", counted_load)
    kit = kit_agent.Agent(agent, params)
    loaded, loaded_meta = load_inference(tmp_path)
    assert loaded_meta == meta and not kit.policy.training
    assert next(kit.policy.parameters()).device.type == "cpu"
    for _ in range(8):
        turn = runtime.prepare(obs)
        with torch.inference_mode():
            for a, b in zip(model(turn.batch()), loaded(turn.batch())):
                torch.testing.assert_close(a, b, atol=0, rtol=0)
            macros = model.select(turn.batch(), greedy=True).macros[0].numpy()
        expected = runtime.resolve(turn, macros).as_dict()
        actual = kit.act(obs, 60.0)
        for key in expected:
            np.testing.assert_array_equal(expected[key], actual[key])
        next_obs, *_ = env.step({agent: actual})
        obs = next_obs[agent]
    assert calls == [tmp_path]
    assert (kit.runtime.encoder.memory is not None) == memory


def test_checkpoint_rejects_missing_wrong_and_invalid_weights(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_inference(tmp_path)
    model = Policy()
    save_inference(tmp_path, model, ModelMetadata("test", 0, True, "debug-untrained"))
    path = tmp_path / "model.json"
    raw = json.loads(path.read_text())
    path.write_text(json.dumps({**raw, "observation_version": 9}))
    with pytest.raises(ValueError, match="observation_version"):
        load_inference(tmp_path)
    path.write_text(json.dumps(raw))
    torch.save({"extra": torch.tensor(1.0)}, tmp_path / "weights.pt")
    with pytest.raises(RuntimeError, match="Missing key"):
        load_inference(tmp_path)
