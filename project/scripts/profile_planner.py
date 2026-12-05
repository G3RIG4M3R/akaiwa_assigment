"""Time public observation encoding, planning and resolution on debug engine observations."""

from __future__ import annotations

import argparse
import json
from time import perf_counter

import numpy as np

from akaiwa import AkaiwaEnv
from akaiwa.params import CRATER, HABITAT, PLAIN, SOLAR
from project.kit.core.actions import resolve_actions
from project.kit.core.obs import ObservationEncoder
from project.kit.core.planner import Macro, MacroPlanner
from project.scripts.seeds import SEED_RANGES


def _populate(env: AkaiwaEnv, seat: int, building_count: int) -> None:
    """Populate added slots for profiling, then observe and step the real engine."""
    state = env.state
    terrain = state.terrain
    rng = np.random.default_rng(70)
    occupied = {(unit.x, unit.y) for unit in state.units.values()}
    occupied.update(state.building_tile_map())
    used = state.team_buildings(seat)
    for x, y in rng.permutation(np.argwhere(terrain == PLAIN)).tolist():
        if len(used) >= building_count:
            break
        if (x, y) not in occupied:
            used.append(env._add_building(state, seat, SOLAR, x, y))
            occupied.add((x, y))

    count = len(state.team_units(seat))
    for x, y in rng.permutation(np.argwhere(terrain != CRATER)).tolist():
        if count >= state.params.max_units:
            break
        if (x, y) not in occupied:
            unit = env._add_unit(state, seat, x, y)
            unit.ore = state.params.rover_cargo // 2
            occupied.add((x, y))
            count += 1
    assert count == state.params.max_units and len(used) == building_count
    team = state.teams[seat]
    team.stage, team.tp = 3, state.params.stage3_tp
    team.metal, team.water = 200, 200
    assert state.team_buildings(seat, HABITAT)


def profile(seed: int, seat: int, teams: int, ticks: int, buildings: int,
            use_memory: bool) -> dict:
    if seed not in SEED_RANGES["debug"] or not 1 <= ticks < 1024:
        raise ValueError("Use a debug seed and 1–1023 profiling ticks")
    env = AkaiwaEnv(num_teams=teams)
    raw, infos = env.reset(seed=seed)
    agent = f"player_{seat}"
    params = infos[agent]["revealed_params"]
    if buildings:
        _populate(env, seat, buildings)
        raw = env._observations()
    encoder = ObservationEncoder(agent, params, use_memory=use_memory)
    planner = MacroPlanner(params)
    timings = {"encode": [], "plan": [], "resolve": [], "total": []}
    available_builds = 0
    # Warm up the public geometry cache. Run every timed tick on fresh engine observations.
    planner.plan(encoder.encode(raw[agent]))
    for _ in range(ticks):
        t0 = perf_counter()
        frame = encoder.encode(raw[agent])
        t1 = perf_counter()
        plan = planner.plan(frame)
        t2 = perf_counter()
        # Alternate available choices to exercise the resolver without deploying a policy.
        macro_order = (np.arange(len(Macro)) + frame.observation.step) % len(Macro)
        choices = macro_order[plan.mask[:, macro_order].argmax(axis=1)]
        resolve_actions(plan, choices)
        t3 = perf_counter()
        for key, elapsed in zip(timings, (t1 - t0, t2 - t1, t3 - t2, t3 - t0)):
            timings[key].append(1000 * elapsed)
        available_builds += int(plan.mask[:, Macro.SOLAR:Macro.EXPLORE].sum())
        raw, *_ = env.step({})
    return {
        "seed": seed, "seat": seat, "teams": teams, "ticks": ticks, "memory": use_memory,
        "own_rovers": int(raw[agent]["units_mask"][seat].sum()),
        "own_buildings": int(raw[agent]["buildings_mask"][seat].sum()),
        "available_build_candidates_total": available_builds,
        "timing_ms": {
            name: {"median": round(float(np.median(values)), 3),
                   "p95": round(float(np.percentile(values, 95)), 3),
                   "max": round(max(values), 3)}
            for name, values in timings.items()
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seat", type=int, default=0)
    parser.add_argument("--teams", type=int, choices=(2, 3, 4), default=2)
    parser.add_argument("--ticks", type=int, default=100)
    parser.add_argument("--buildings", type=int, choices=(0, 23, 24), default=0)
    parser.add_argument("--no-memory", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.seat < args.teams:
        parser.error("--seat must be a valid team index")
    print(json.dumps(profile(args.seed, args.seat, args.teams, args.ticks,
                             args.buildings, not args.no_memory), indent=2))
