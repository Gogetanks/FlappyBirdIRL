"""Random actions that flap rarely.

DQN explores by sampling the action space, which normally flaps half of the time. In Flappy Bird
that pushes the bird to the ceiling and it never reaches a pipe (0 pipes in 100 test games).
Flapping about 10% of the time gets some birds through a first pipe, so there is something to learn.
"""

import numpy as np
from gymnasium.spaces import Discrete


class FlapDiscrete(Discrete):
    """Actions {0, 1} where a random sample is 1 (flap) with probability flap_chance."""

    def __init__(self, flap_chance, seed=None):
        super().__init__(2, seed=seed)
        self.flap_chance = float(flap_chance)

    def sample(self, mask=None, probability=None):
        if mask is not None or probability is not None:
            return super().sample(mask=mask, probability=probability)
        return np.int64(self.np_random.random() < self.flap_chance)


def use_rare_flaps(env, flap_chance):
    env.action_space = FlapDiscrete(flap_chance)
    return env
