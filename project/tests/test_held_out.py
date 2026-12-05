import pytest

from project.scripts.analyze_held_out import analyze, wilson
from project.scripts.evaluate_held_out import classify


def test_seat_draw_and_crash_count_in_official_denominator():
    cases = [{"case_id": "a", "learner_seat": 0, "map_seed": 1},
             {"case_id": "b", "learner_seat": 1, "map_seed": 2}]
    weights = {"memory": "m", "no_memory": "n"}
    rows = []
    for variant, winners in (("memory", (0, None)), ("no_memory", (1, 1))):
        for case, winner in zip(cases, winners):
            seat = case["learner_seat"]
            rows.append({**case, "variant": variant, "winner": winner, "outcome": classify(winner, seat),
                         "weights_sha256": weights[variant], "learner_tp": 100, "opponent_tp": 200,
                         "learner_stage": 1, "frozen": {"player_0": "process exited"} if winner == 1 and not seat else {},
                         "issued": {"move": 1}, "confirmed": {"move": 0},
                         "timing": {f"player_{seat}": {"max_step_s": 0.1}}})
    protocol = {"cases": cases, "weights_sha256": weights}
    summary, paired = analyze(rows, protocol)
    assert summary["variants"]["memory"]["win_rate"] == 0.5
    assert summary["variants"]["memory"]["draws"] == 1
    assert summary["variants"]["no_memory"]["losses"] == summary["variants"]["no_memory"]["freezes"] == 1
    assert [row["win_delta"] for row in paired] == [1, -1]
    with pytest.raises(ValueError, match="one result"):
        analyze(rows[:-1], protocol)


def test_wilson_interval_endpoints():
    assert wilson(0, 24) == pytest.approx((0, 0.138), abs=0.001)
    assert wilson(24, 24) == pytest.approx((0.862, 1), abs=0.001)
