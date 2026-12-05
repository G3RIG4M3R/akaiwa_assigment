"""Exact rollout storage, GAE and masked PPO updates."""

from dataclasses import fields
import math

import numpy as np
import torch

from project.kit.core.policy import PolicyBatch


def gae(rewards: torch.Tensor, values: torch.Tensor, done: torch.Tensor,
        bootstrap: torch.Tensor, gamma: float, gae_lambda: float) -> tuple[torch.Tensor, torch.Tensor]:
    advantages = torch.empty_like(rewards)
    accumulator = torch.zeros_like(bootstrap)
    next_value = bootstrap
    for t in reversed(range(len(rewards))):
        continuing = ~done[t]
        delta = rewards[t] + gamma * next_value * continuing - values[t]
        accumulator = delta + gamma * gae_lambda * continuing * accumulator
        advantages[t] = accumulator
        next_value = values[t]
    return advantages, advantages + values


class Rollout:
    def __init__(self, example: PolicyBatch, horizon: int):
        self.inputs = PolicyBatch(*(torch.empty((horizon, *tensor.shape), dtype=tensor.dtype)
                                    for tensor in (getattr(example, f.name) for f in fields(PolicyBatch))))
        workers, slots = example.alive.shape
        self.macros = torch.empty((horizon, workers, slots), dtype=torch.long)
        self.log_prob = torch.empty((horizon, workers))
        self.values = torch.empty_like(self.log_prob)
        self.reward = torch.empty_like(self.log_prob)
        self.done = torch.empty_like(self.log_prob, dtype=torch.bool)

    @property
    def size_bytes(self) -> int:
        arrays = [getattr(self.inputs, f.name) for f in fields(PolicyBatch)]
        arrays += [self.macros, self.log_prob, self.values, self.reward, self.done]
        return sum(t.numel() * t.element_size() for t in arrays)

    def record(self, t, batch, selection, rewards, done):
        for field in fields(PolicyBatch):
            getattr(self.inputs, field.name)[t].copy_(getattr(batch, field.name))
        self.macros[t].copy_(selection.macros)
        self.log_prob[t].copy_(selection.log_prob)
        self.values[t].copy_(selection.value)
        self.reward[t] = torch.as_tensor(rewards)
        self.done[t] = torch.as_tensor(done)

    def batch(self, indices, device):
        return PolicyBatch(*(getattr(self.inputs, field.name).flatten(0, 1)[indices].to(device)
                             for field in fields(PolicyBatch)))


def ratios(new_log_prob, old_log_prob):
    return (new_log_prob - old_log_prob).exp()


def optimize(policy, optimizer, rollout, bootstrap, config, rng, device):
    adv, returns = gae(rollout.reward, rollout.values, rollout.done, bootstrap,
                       config.gamma, config.gae_lambda)
    value_error = returns - rollout.values
    var = returns.var(unbiased=False).item()
    explained = 1 - value_error.var(unbiased=False).item() / var if var > 0 else 0.0
    adv = adv.flatten()
    adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
    returns = returns.flatten()
    macros = rollout.macros.flatten(0, 1)
    old_log = rollout.log_prob.flatten()
    measurements = []
    for _ in range(config.epochs):
        epoch_start = len(measurements)
        for indices in np.split(rng.permutation(len(adv)), len(adv) // config.minibatch_size):
            batch = rollout.batch(indices, device)
            selection = policy.select(batch, macros=macros[indices].to(device))
            log_ratio = selection.log_prob - old_log[indices].to(device)
            ratio = ratios(selection.log_prob, old_log[indices].to(device))
            advantage = adv[indices].to(device)
            surrogate = torch.minimum(ratio * advantage,
                                      ratio.clamp(1 - config.clip, 1 + config.clip) * advantage)
            actor_loss = -surrogate.mean()
            value_loss = (selection.value - returns[indices].to(device)).square().mean()
            entropy = (selection.entropy / batch.alive.sum(dim=-1).clamp_min(1)).mean()
            loss = actor_loss + config.value_coef * value_loss - config.entropy_coef * entropy
            if not torch.isfinite(ratio).all() or not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite PPO ratio or loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(policy.parameters(), config.grad_norm,
                                                  error_if_nonfinite=True)
            optimizer.step()
            with torch.no_grad():
                kl = (ratio - 1 - log_ratio).mean()
                clipped = ((ratio - 1).abs() > config.clip).float().mean()
                metrics = [v.item() for v in (loss, actor_loss, value_loss, entropy, kl, clipped, grad,
                                              ratio.min(), ratio.max())]
            if not all(map(math.isfinite, metrics)):
                raise FloatingPointError("Nonfinite PPO diagnostics")
            measurements.append(metrics)
        epoch_kl = np.mean(np.asarray(measurements[epoch_start:])[:, 4])
        if config.target_kl and epoch_kl > config.target_kl:
            break

    names = ("loss", "policy_loss", "value_loss", "entropy_per_live_slot", "approx_kl",
             "clip_fraction", "grad_norm", "ratio_min", "ratio_max")
    summary = dict(zip(names, np.mean(measurements, axis=0).tolist()))
    summary["ratio_min"] = min(row[-2] for row in measurements)
    summary["ratio_max"] = max(row[-1] for row in measurements)
    summary.update(explained_variance=explained, optimizer_steps=len(measurements))
    return summary
