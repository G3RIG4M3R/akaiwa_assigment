import json

import numpy as np
import pytest

from project.scripts.evaluate_development import development_cases
from project.scripts.freeze_experiment import select_checkpoint
from project.scripts.warm_start import demonstrate
from project.training.episode import SoloEpisode


def test_checkpoint_selection_uses_wins_then_tp_then_earliest_step():
    data = [
        {"wins": 0, "mean_tp": 30000, "metadata": {"steps": 8192}},
        {"wins": 2, "mean_tp": 3600, "metadata": {"steps": 24576}},
        {"wins": 2, "mean_tp": 3600, "metadata": {"steps": 16384}},
        {"wins": 2, "mean_tp": 3000, "metadata": {"steps": 8192}},
    ]
    assert select_checkpoint(data) is data[2]


@pytest.mark.parametrize("seeds", [[5], [300123456], [200123456, 200123456]])
def test_development_manifest_refuses_debug_held_out_and_duplicate_seeds(tmp_path, seeds):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"cases": [{"map_seed": seed, "learner_seat": 0}
                                              for seed in seeds]}))
    with pytest.raises(ValueError, match="development-only"):
        development_cases(manifest)


@pytest.mark.parametrize("memory", [False, True])
def test_training_only_teacher_outputs_masked_choices(memory):
    game = SoloEpisode(use_memory=memory, spawn_target=6, metal_buffer=10)
    turn = game.reset(18703159, 0)
    for _ in range(10):
        choices = demonstrate(turn)
        assert np.all(turn.plan.mask[np.arange(len(choices)), choices])
        assert not choices[~turn.frame.alive].any()
        transition, _ = game.step(choices)
        turn = transition.turn
