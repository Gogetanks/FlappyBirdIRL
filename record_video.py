"""Record one game as an MP4.

    python record_video.py --player rule --out results/videos/rule.mp4
    python record_video.py --player dqn --model path/to/best_model.zip --out results/videos/dqn.mp4
"""

import argparse
from pathlib import Path

import imageio.v2 as imageio

from baselines import random_policy, rule_policy
from envs.flappy_env import make_env
from evaluate import load_model, model_policy

FPS = 30


def record(policy, path, seed=0, max_frames=1800):
    """Play one game and save it. Returns the pipes passed before the video ends."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    env = make_env(render_mode="rgb_array")
    state, info = env.reset(seed=seed)
    with imageio.get_writer(path, fps=FPS) as video:
        video.append_data(env.render())
        for _ in range(max_frames):
            state, _, terminated, truncated, info = env.step(int(policy(state[None])[0]))
            video.append_data(env.render())
            if terminated or truncated:
                break
    env.close()
    return info["score"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--player", choices=["random", "rule", "dqn", "ppo"], required=True)
    parser.add_argument("--model")
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=1800)
    args = parser.parse_args()

    if args.player == "random":
        policy = random_policy(0.5)
    elif args.player == "rule":
        policy = rule_policy
    else:
        if not args.model:
            parser.error("--model is needed for dqn and ppo")
        policy = model_policy(load_model(args.player, args.model))
    print(f"{args.out}: {record(policy, args.out, args.seed, args.max_frames)} pipes")


if __name__ == "__main__":
    main()
