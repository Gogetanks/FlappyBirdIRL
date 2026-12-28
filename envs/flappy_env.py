"""The Flappy Bird environment used by BOTH models. Do not change it without agreeing first.

State (12 numbers, scaled to about -1..1):
    0-2   last pipe:      x, bottom of the top pipe, top of the bottom pipe
    3-5   next pipe:      same three numbers
    6-8   next next pipe: same three numbers
    9-11  bird: height, vertical speed, rotation
Actions: 0 = do nothing, 1 = flap

Models are always compared on PIPES PASSED (info["score"]), never on the training reward.
"""

import flappy_bird_gymnasium  # noqa: F401  (registers FlappyBird-v0)
import gymnasium as gym
import numpy as np

MAX_FRAMES = 5000  # a perfect game would never end, so every game stops here (about 132 pipes)
REWARDS = ("default", "pipes", "guided")

SCREEN_WIDTH = 288
SCREEN_HEIGHT = 512
PIPE_WIDTH = 52
BIRD_X = 57
BIRD_HEIGHT = 24

GUIDE_BONUS = 0.1  # largest bonus per frame in the "guided" reward
GUIDE_RANGE = 128  # the bonus reaches 0 this many pixels away from the gap centre


def next_gap(obs):
    """Return (top, bottom) in pixels of the next gap. Works for one state or a batch."""
    obs = np.atleast_2d(obs)
    right_edges = obs[:, [0, 3, 6]] * SCREEN_WIDTH + PIPE_WIDTH
    # First pipe that is still (partly) in front of the bird. Pipes are sorted by x.
    index = np.argmax(right_edges > BIRD_X, axis=1) * 3
    rows = np.arange(len(obs))
    return obs[rows, index + 1] * SCREEN_HEIGHT, obs[rows, index + 2] * SCREEN_HEIGHT


def guide_bonus(obs):
    """Bonus between 0 and GUIDE_BONUS: largest when the bird is level with the gap centre."""
    top, bottom = next_gap(obs)
    bird_centre = np.atleast_2d(obs)[:, 9] * SCREEN_HEIGHT + BIRD_HEIGHT / 2
    distance = np.abs(bird_centre - (top + bottom) / 2)
    return float(GUIDE_BONUS * np.clip(1 - distance / GUIDE_RANGE, 0, 1)[0])


class FlappyReward(gym.Wrapper):
    """Swaps the training reward and returns float32 states.

    default: +0.1 per frame, +1 per pipe, -0.5 above the screen, -1 for dying (the game's own)
    pipes:   +1 per pipe, -1 for dying, 0 otherwise
    guided:  default + up to 0.1 per frame for staying level with the next gap's centre
    """

    def __init__(self, env, reward="default"):
        super().__init__(env)
        if reward not in REWARDS:
            raise ValueError(f"Unknown reward '{reward}'. Choose from {REWARDS}.")
        self.reward_name = reward
        self.observation_space = gym.spaces.Box(-1.0, 1.0, (12,), np.float32)
        self._score = 0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._score = info["score"]
        return obs.astype(np.float32), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(int(action))
        passed_pipe = info["score"] > self._score
        self._score = info["score"]
        info["default_reward"] = float(reward)

        if self.reward_name == "pipes":
            reward = -1.0 if terminated else float(passed_pipe)
        elif self.reward_name == "guided" and not terminated:
            reward = reward + guide_bonus(obs)
        return obs.astype(np.float32), float(reward), terminated, truncated, info


def make_env(reward="default", seed=None, render_mode=None):
    """Create the shared environment. Use this everywhere instead of gym.make()."""
    env = gym.make(
        "FlappyBird-v0",
        use_lidar=False,
        render_mode=render_mode,
        max_episode_steps=MAX_FRAMES,
        disable_env_checker=True,
    )
    env = FlappyReward(env, reward)
    if seed is not None:
        env.reset(seed=seed)
        env.action_space.seed(seed)
    return env
