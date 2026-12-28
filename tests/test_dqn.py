"""Checks of the DQN part. The full run of all stages needs PyTorch, so it runs in Colab."""

import pickle

import pytest
import yaml
from gymnasium.spaces import Discrete

from evaluate import ROOT
from models import train_dqn
from models.flap_exploration import FlapDiscrete

CONFIG = yaml.safe_load((ROOT / "configs" / "dqn.yaml").read_text())


def test_random_actions_flap_rarely():
    space = FlapDiscrete(0.1, seed=0)
    samples = [int(space.sample()) for _ in range(20_000)]
    assert set(samples) == {0, 1}
    assert 0.09 < sum(samples) / len(samples) < 0.11
    assert space == Discrete(2), "SB3 compares spaces when it loads a model"
    assert pickle.loads(pickle.dumps(space)).flap_chance == 0.1


def test_combinations_are_different_and_stable():
    tuning = CONFIG["tuning"]
    combos = train_dqn.sample_combos(tuning)
    assert len(combos) == 8 and len({str(c) for c in combos}) == 8
    assert train_dqn.sample_combos({**tuning, "combos": 6}) == combos[:6]
    for combo in combos:
        assert set(combo) == set(train_dqn.TUNED)
        assert isinstance(combo["learning_rate"], float)


def test_all_stages_with_tiny_runs(tmp_path):
    pytest.importorskip("stable_baselines3")
    tiny = yaml.safe_load(yaml.safe_dump(CONFIG))
    tiny["eval_freq"] = 200
    tiny["fixed"].update(buffer_size=1000, learning_starts=100, batch_size=16, target_update_interval=100)
    tiny["trial"]["steps"] = 800
    tiny["tuning"].update(combos=2, steps=400)
    tiny["final"].update(steps=400, train_seeds=[1, 2])
    tiny["reward_test"]["steps"] = 400
    config = tmp_path / "tiny.yaml"
    config.write_text(yaml.safe_dump(tiny))
    out = tmp_path / "out"

    for stage in ("trial", "tune", "final", "rewards", "report"):
        train_dqn.main([stage, "--out", str(out), "--config", str(config), "--workers", "2"])
    # Training the final runs for longer must also work.
    train_dqn.main(["final", "--steps", "800", "--out", str(out), "--config", str(config), "--workers", "1"])

    for file in ("metrics/dqn_tuning.csv", "metrics/dqn_final_seed1.csv", "metrics/dqn_rewards_all.csv",
                 "plots/dqn_final.png", "plots/dqn_rewards.png", "videos/dqn_trained.mp4", "models/dqn_final_seed2.zip"):
        assert (out / "report" / file).exists(), file
