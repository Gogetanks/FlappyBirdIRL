"""Checks of the shared training loop with tiny models. Needs PyTorch, so run it in Colab."""

import json

import pytest

sb3 = pytest.importorskip("stable_baselines3")

from evaluate import load_model, load_seeds, model_policy, play_games  # noqa: E402
from models.common import read_evals, read_state, train_run  # noqa: E402


def make_dqn(env, config):
    return sb3.DQN(
        "MlpPolicy", env, buffer_size=1000, learning_starts=100, seed=config["seed"],
        policy_kwargs={"net_arch": [16]}, device="cpu",
    )


def make_ppo(env, config):
    return sb3.PPO(
        "MlpPolicy", env, n_steps=100, batch_size=50, seed=config["seed"],
        policy_kwargs={"net_arch": [16]}, device="cpu",
    )


CASES = {"dqn": (make_dqn, sb3.DQN), "ppo": (make_ppo, sb3.PPO)}


def settings(algo, steps, **extra):
    return {"name": algo, "reward": "default", "seed": 0, "total_steps": steps, "eval_freq": 200,
            "keep_buffer": True, **extra}


@pytest.mark.parametrize("algo", CASES)
def test_train_resume_and_reload(tmp_path, algo):
    make_model, model_class = CASES[algo]
    train_run(tmp_path, settings(algo, 400), make_model, model_class)
    assert read_state(tmp_path)["steps"] == 400

    # Asking for more steps continues from step 400 instead of starting again.
    train_run(tmp_path, settings(algo, 800), make_model, model_class)
    state = read_state(tmp_path)
    assert state["steps"] == 800 and state["seconds"] > 0
    assert list(read_evals(tmp_path)["steps"]) == [200, 400, 600, 800]

    # A finished run is skipped.
    before = (tmp_path / "checkpoint.zip").stat().st_mtime
    train_run(tmp_path, settings(algo, 800), make_model, model_class)
    assert (tmp_path / "checkpoint.zip").stat().st_mtime == before

    model = load_model(algo, tmp_path / "best_model.zip")
    assert len(play_games(model_policy(model), load_seeds("tuning")[:3])) == 3
    assert (tmp_path / "early_model.zip").exists()


def test_other_settings_in_the_same_folder_are_refused(tmp_path):
    train_run(tmp_path, settings("dqn", 200), make_dqn, sb3.DQN)
    with pytest.raises(RuntimeError, match="reward"):
        train_run(tmp_path, {**settings("dqn", 200), "reward": "pipes"}, make_dqn, sb3.DQN)
    assert json.loads((tmp_path / "config.json").read_text())["reward"] == "default"
