"""Observable reward version 1 for the in-process learner."""

from dataclasses import dataclass

import numpy as np

from akaiwa.params import A_MINE, A_TRANSFER
from project.kit.core.actions import ResolvedActions
from project.kit.core.obs import Observation, building_tiles


@dataclass(frozen=True)
class Reward:
    mined_units: int
    delivered_units: int
    extra_tp: int
    stage_delta: int
    terminal_reward: float

    @property
    def shaped(self) -> float:
        return (0.01 * self.mined_units + 0.02 * self.delivered_units
                + 0.02 * self.extra_tp + 0.5 * self.stage_delta + 10 * self.terminal_reward)


def transition_reward(before: Observation, actions: ResolvedActions, after: Observation, *,
                      terminal_reward: float = 0.0, habitat_trickle: int = 1) -> Reward:
    if before.seat != after.seat or after.step != before.step + 1:
        raise ValueError("Reward requires consecutive observations from the same seat")
    live = before.units_mask[0] & after.units_mask[0]
    stationary = (before.units_pos[0] == after.units_pos[0]).all(axis=-1)
    continuity = live & stationary
    cargo_before = before.units_stat[0, :, 1:].sum(axis=-1)
    cargo_after = after.units_stat[0, :, 1:].sum(axis=-1)
    delta = cargo_after - cargo_before
    codes = actions.units[:, 0]
    mined = (codes == A_MINE) & continuity & (delta > 0)
    delivered = (codes == A_TRANSFER) & continuity & (cargo_after == 0) & (delta < 0)
    # A same-turn spawn could reuse a killed rover's slot on a spawning habitat.
    for slot in np.flatnonzero(actions.spawn):
        position = before.buildings_pos[0, slot]
        kind = int(before.buildings_stat[0, slot, 0])
        for tile in building_tiles(*map(int, position), kind):
            delivered &= ~(before.units_pos[0] == tile).all(axis=-1)
    tp = int(after.teams_tp[0]) - int(before.teams_tp[0])
    stage = int(after.teams_stage[0]) - int(before.teams_stage[0])
    return Reward(int(delta[mined].sum()), int(-delta[delivered].sum()),
                  max(0, tp - habitat_trickle), max(0, stage), terminal_reward)
