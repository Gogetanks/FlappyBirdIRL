# FlappyBirdIRL

DQN (value-based) against PPO (actor-critic) on Flappy Bird.
Introduction to Reinforcement Learning, 2026Z. Mevin Biju (DQN) and Joel Carreira (PPO).

## Environment

[flappy-bird-gymnasium](https://github.com/markub3327/flappy-bird-gymnasium) 0.4.0, always created with
`make_env()` from `envs/flappy_env.py`. A game stops after 5,000 frames (about 132 pipes).

**Actions:** 0 = do nothing, 1 = flap

**State:** option 2 of the package, 12 numbers per step

1. the last pipe's horizontal position
2. the last top pipe's vertical position
3. the last bottom pipe's vertical position
4. the next pipe's horizontal position
5. the next top pipe's vertical position
6. the next bottom pipe's vertical position
7. the next next pipe's horizontal position
8. the next next top pipe's vertical position
9. the next next bottom pipe's vertical position
10. player's vertical position
11. player's vertical velocity
12. player's rotation

## Rewards

| Name | Reward |
|---|---|
| `default` | +0.1 per frame, +1 per pipe, -0.5 above the screen, -1 for dying |
| `pipes` | +1 per pipe, -1 for dying |
| `guided` | `default` plus 0.1 x max(0, 1 - distance to gap centre / 128 pixels) per frame |

Whatever reward is used for training, models are compared on **pipes passed**.

## Evaluation

- **Test seeds** (`configs/flappy_eval_seeds.json`, 100 games): final results only.
- **Tuning seeds** (`configs/flappy_tuning_seeds.json`, 20 games): choosing settings and checkpoints.
- A seed fixes the pipes, so every model plays the same games.

Players that do not learn, on the 100 test games:

| Player | Mean pipes | Median |
|---|---|---|
| Random, 50% flaps | 0.00 | 0 |
| Random, 10% flaps | 0.05 | 0 |
| Rule: flap when low in the gap | **60.29** | 50.5 |

A model **solves** the game if its mean is above the rule's 60.29.

## Rules for a fair comparison

- Same environment, state, evaluation code and package versions
- Main comparison: `default` reward, 1,000,000 steps, training seeds 1, 2 and 3
- The checkpoint with the best tuning score is the one that plays the test games
- Shared files change only through a pull request that the other person approves

| Mevin | Joel | Shared |
|---|---|---|
| `models/train_dqn.py` | `models/train_ppo.py` | `envs/`, `evaluate.py`, `baselines.py` |
| `configs/dqn.yaml` | `configs/ppo.yaml` | `models/common.py`, `plots.py`, `record_video.py` |
| `notebooks/02_flappy_dqn.ipynb` | `notebooks/03_flappy_ppo.ipynb` | `configs/*_seeds.json`, `tests/` |

## Check your setup

```bash
pip install -r requirements.txt
python -m pytest -q           # all tests should pass
python baselines.py --check   # must say "OK: identical to the saved results"
```

## Train a model with the shared loop

`train_run()` handles evaluation, checkpoints and resuming. You only supply the model:

```python
from stable_baselines3 import PPO
from models.common import train_run

config = {"name": "ppo_trial", "reward": "default", "seed": 0, "total_steps": 100_000, "eval_freq": 25_000}
train_run(
    "results/runs/ppo_trial",
    config,
    make_model=lambda env, c: PPO("MlpPolicy", env, seed=c["seed"], device="cpu"),
    model_class=PPO,
)
```
