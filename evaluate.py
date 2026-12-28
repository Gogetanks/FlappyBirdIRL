"""Shared evaluation: plays fixed-seed games and scores PIPES PASSED.

Seeds decide the pipes, so every model faces exactly the same games.
    test seeds   (100): final results only
    tuning seeds  (20): choosing settings and the best checkpoint

Example:
    python evaluate.py --algo dqn --model path/to/best_model.zip --name dqn_final_seed1
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from envs.flappy_env import make_env

ROOT = Path(__file__).resolve().parent
SEED_FILES = {
    "test": ROOT / "configs" / "flappy_eval_seeds.json",
    "tuning": ROOT / "configs" / "flappy_tuning_seeds.json",
}


def load_seeds(which):
    return json.loads(SEED_FILES[which].read_text())["seeds"]


def play_games(policy, seeds, envs=None):
    """Play one game per seed. `policy` maps a batch of states (n, 12) to n actions.

    All games advance together, so a network is called once per frame, not once per game.
    Returns a table with one row per game: seed, pipes, frames, reached_cap.
    """
    own_envs = envs is None
    if own_envs:
        envs = [make_env() for _ in seeds]
    if len(envs) < len(seeds):
        raise ValueError("Need one environment per seed.")

    states = [envs[i].reset(seed=int(seed))[0] for i, seed in enumerate(seeds)]
    frames = [0] * len(seeds)
    rows = [None] * len(seeds)
    active = list(range(len(seeds)))
    while active:
        actions = policy(np.stack([states[i] for i in active]))
        still_active = []
        for i, action in zip(active, actions):
            states[i], _, terminated, truncated, info = envs[i].step(int(action))
            frames[i] += 1
            if terminated or truncated:
                rows[i] = {
                    "seed": int(seeds[i]),
                    "pipes": int(info["score"]),
                    "frames": frames[i],
                    "reached_cap": bool(truncated and not terminated),
                }
            else:
                still_active.append(i)
        active = still_active

    if own_envs:
        for env in envs:
            env.close()
    return pd.DataFrame(rows)


def summarise(games):
    return {
        "games": len(games),
        "mean_pipes": round(float(games["pipes"].mean()), 3),
        "median_pipes": float(games["pipes"].median()),
        "std_pipes": round(float(games["pipes"].std(ddof=0)), 3),
        "min_pipes": int(games["pipes"].min()),
        "max_pipes": int(games["pipes"].max()),
        "pct_reached_cap": round(100 * float(games["reached_cap"].mean()), 1),
        "mean_frames": round(float(games["frames"].mean()), 1),
    }


def model_policy(model):
    """Turn a Stable-Baselines3 model into a policy for play_games (no exploration)."""
    return lambda states: model.predict(states, deterministic=True)[0]


def load_model(algo, path):
    import stable_baselines3 as sb3

    return {"dqn": sb3.DQN, "ppo": sb3.PPO}[algo].load(path, device="cpu")


def save_result(name, games, out_dir, **details):
    """Write <name>.csv (one summary row) and <name>_games.csv (one row per game)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    row = {"name": name, **details, **summarise(games)}
    pd.DataFrame([row]).to_csv(out_dir / f"{name}.csv", index=False)
    games.to_csv(out_dir / f"{name}_games.csv", index=False)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--algo", choices=["dqn", "ppo"], required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--seeds", choices=list(SEED_FILES), default="test")
    parser.add_argument("--out", default=str(ROOT / "results" / "metrics"))
    args = parser.parse_args()

    games = play_games(model_policy(load_model(args.algo, args.model)), load_seeds(args.seeds))
    row = save_result(args.name, games, args.out, algo=args.algo, seeds=args.seeds)
    print(json.dumps(row, indent=2))


if __name__ == "__main__":
    main()
