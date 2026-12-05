"""In-process learner seat against the official RulesBot implementation."""

from dataclasses import dataclass

from akaiwa import AkaiwaEnv
from akaiwa.bots import RulesBot
from project.kit.core.actions import ActionEvidence, ResolvedActions, observe_actions
from project.kit.core.obs import Observation
from project.kit.core.runtime import MatchRuntime, PreparedTurn
from project.scripts.seeds import SEED_RANGES, opponent_seed
from .reward import Reward, transition_reward


def training_case(seed: int, worker: int, episode: int, workers: int) -> tuple[int, int]:
    pool = SEED_RANGES["train"]
    index = episode * workers + worker
    if index >= len(pool):
        raise ValueError("Training seed stream exhausted")
    # 104729 is coprime to this seed pool's length. Each stream has no repeats.
    map_seed = pool.start + (seed * 65537 + index * 104729) % len(pool)
    return map_seed, (worker + episode) % 2


@dataclass(frozen=True)
class Transition:
    turn: PreparedTurn | None
    observation: Observation
    reward: Reward
    evidence: ActionEvidence
    terminated: bool
    truncated: bool
    winner: int | None

    @property
    def done(self) -> bool:
        return self.terminated or self.truncated


class SoloEpisode:
    def __init__(self, *, use_memory: bool, spawn_target: int, metal_buffer: int):
        self.settings = dict(use_memory=use_memory, spawn_target=spawn_target,
                             metal_buffer=metal_buffer)
        self.env = AkaiwaEnv(num_teams=2, fog=True)

    def reset(self, map_seed: int, seat: int, *, rules_seed: int | None = None) -> PreparedTurn:
        self.seat = seat
        self.agent = f"player_{seat}"
        self.rival = f"player_{1 - seat}"
        raw, infos = self.env.reset(seed=map_seed)
        params = infos[self.agent]["revealed_params"]
        self.habitat_trickle = params["tp_per_habitat"]
        self.rules_seed = opponent_seed(map_seed, 1 - seat) if rules_seed is None else rules_seed
        self.rules = RulesBot(self.rival, infos[self.rival]["revealed_params"], seed=self.rules_seed)
        self.rival_obs = raw[self.rival]
        self.runtime = MatchRuntime(self.agent, params, **self.settings)
        self.turn = self.runtime.prepare(raw[self.agent])
        return self.turn

    def step(self, macros) -> tuple[Transition, ResolvedActions]:
        # Prepare each post-step observation once. An episode-end frame needs no planner.
        before = self.turn.frame.observation
        actions = self.runtime.resolve(self.turn, macros)
        raw, rewards, terminated, truncated, info = self.env.step({
            self.agent: actions.as_dict(), self.rival: self.rules.act(self.rival_obs),
        })
        match_terminated, match_truncated = terminated[self.agent], truncated[self.agent]
        done = match_terminated or match_truncated
        if done:
            after = self.runtime.encoder.encode(raw[self.agent]).observation
            next_turn = None
        else:
            next_turn = self.runtime.prepare(raw[self.agent])
            after = next_turn.frame.observation
        self.turn = next_turn
        self.rival_obs = raw[self.rival]
        shaped = transition_reward(before, actions, after, terminal_reward=rewards[self.agent] if done else 0,
                                    habitat_trickle=self.habitat_trickle)
        evidence = observe_actions(before, actions, after)
        return Transition(next_turn, after, shaped, evidence, match_terminated, match_truncated,
                          info[self.agent].get("winner")), actions
