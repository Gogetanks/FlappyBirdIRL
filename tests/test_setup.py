"""Checks of the shared setup. Run from the repo folder: python -m pytest -q"""

import numpy as np
import pytest

from baselines import random_policy, rule_policy
from envs.flappy_env import GUIDE_BONUS, MAX_FRAMES, REWARDS, guide_bonus, make_env
from evaluate import load_seeds, play_games


def play(reward, actions, seed=7):
    env = make_env(reward)
    env.reset(seed=seed)
    steps = []
    for action in actions:
        obs, r, terminated, truncated, info = env.step(action)
        steps.append((obs, r, terminated, info))
        if terminated or truncated:
            break
    return steps


def rule_actions(seed=7, limit=400):
    env = make_env()
    obs, _ = env.reset(seed=seed)
    actions = []
    for _ in range(limit):
        actions.append(int(rule_policy(obs[None])[0]))
        obs, _, terminated, truncated, _ = env.step(actions[-1])
        if terminated or truncated:
            break
    return actions


def test_state_and_actions():
    env = make_env()
    obs, info = env.reset(seed=0)
    assert obs.shape == (12,) and obs.dtype == np.float32
    assert env.action_space.n == 2
    assert info["score"] == 0


def test_seed_lists_do_not_overlap():
    test, tuning = load_seeds("test"), load_seeds("tuning")
    assert len(set(test)) == 100 and len(set(tuning)) == 20
    assert not set(test) & set(tuning)


def test_same_seed_gives_same_pipes_for_different_players():
    def pipe_heights(skip_chance, seed=7):
        """Heights of the upcoming gaps when the rule sometimes forgets to flap."""
        rng = np.random.default_rng(1)
        env = make_env()
        obs, _ = env.reset(seed=seed)
        heights, moves = [], []
        for _ in range(1500):
            moves.append(0 if rng.random() < skip_chance else int(rule_policy(obs[None])[0]))
            obs, _, terminated, truncated, _ = env.step(moves[-1])
            height = round(float(obs[5]), 4)
            if not heights or heights[-1] != height:
                heights.append(height)
            if terminated or truncated:
                break
        return heights, moves

    (a, moves_a), (b, moves_b) = pipe_heights(0), pipe_heights(0.03)
    shared = min(len(a), len(b)) - 1
    assert shared >= 5
    assert moves_a[: len(moves_b)] != moves_b[: len(moves_a)], "the two players must act differently"
    assert a[:shared] == b[:shared]
    assert a[:shared] != pipe_heights(0, seed=8)[0][:shared]


def test_default_reward_is_the_games_own():
    steps = play("default", rule_actions())
    assert all(r == pytest.approx(info["default_reward"]) for _, r, _, info in steps)
    assert {round(r, 2) for _, r, _, _ in steps} >= {0.1, 1.0}


def test_pipes_reward_counts_pipes_and_death():
    steps = play("pipes", rule_actions() + [0] * 100)
    assert steps[-1][2], "the bird should crash once it stops flapping"
    rewards = [r for _, r, _, _ in steps]
    assert rewards[-1] == -1
    assert set(rewards[:-1]) == {0.0, 1.0}
    assert sum(rewards[:-1]) == steps[-1][3]["score"]


def test_guided_reward_is_default_plus_small_bonus():
    actions = rule_actions() + [0] * 100
    default, guided = play("default", actions), play("guided", actions)
    bonus = np.array([g[1] - d[1] for d, g in zip(default, guided)])
    assert bonus.min() >= -1e-9 and bonus.max() <= GUIDE_BONUS + 1e-6
    assert bonus[:-1].max() > 0.05
    assert bonus[-1] == pytest.approx(0), "no bonus for the crash itself"


def test_guide_bonus_is_largest_at_gap_centre():
    obs = np.zeros(12)
    obs[[0, 3, 6]] = [0.5, 0.9, 1.0]
    obs[1], obs[2] = 150 / 512, 250 / 512
    obs[9] = (200 - 12) / 512
    assert guide_bonus(obs) == pytest.approx(GUIDE_BONUS)
    obs[9] = (260 - 12) / 512
    assert 0 < guide_bonus(obs) < GUIDE_BONUS


def test_ceiling_penalty():
    rewards = {round(r, 2) for _, r, _, _ in play("default", [1] * 60)}
    assert -0.5 in rewards


def test_unknown_reward_is_rejected():
    with pytest.raises(ValueError):
        make_env("typo")
    assert len(REWARDS) == 3


def test_games_do_not_depend_on_batch():
    together = play_games(rule_policy, [1, 2, 3])
    alone = [play_games(rule_policy, [s])["pipes"][0] for s in (1, 2, 3)]
    assert list(together["pipes"]) == alone
    assert together["frames"].max() <= MAX_FRAMES


def test_random_player_is_reproducible():
    a = play_games(random_policy(0.1), range(10))
    b = play_games(random_policy(0.1), range(10))
    assert a.equals(b)


def test_saved_model_reloads_with_same_actions(tmp_path):
    sb3 = pytest.importorskip("stable_baselines3")
    states = np.random.default_rng(0).uniform(-1, 1, (50, 12)).astype(np.float32)
    for algo in (sb3.DQN, sb3.PPO):
        model = algo("MlpPolicy", make_env(), seed=0, device="cpu")
        model.save(tmp_path / "model.zip")
        loaded = algo.load(tmp_path / "model.zip", device="cpu")
        before = model.predict(states, deterministic=True)[0]
        assert (before == loaded.predict(states, deterministic=True)[0]).all()
