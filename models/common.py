"""Training loop shared by DQN and PPO: evaluation, checkpoints and resuming.

Each run gets its own folder:
    config.json       settings of the run
    evals.csv         learning curve on the tuning seeds
    best_model.zip    best checkpoint on the tuning seeds (this one gets the final test)
    early_model.zip   first checkpoint, for the "before" video
    checkpoint.zip    latest state, used to resume (DQN also saves its replay buffer)
    state.json        steps and training time so far
"""

import json
import os
import time
from pathlib import Path

import pandas as pd
import torch
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv

from envs.flappy_env import make_env
from evaluate import load_seeds, model_policy, play_games, summarise


def _write_text(path, text):
    """Write through a temporary file, so a disconnect cannot leave half a file."""
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text)
    os.replace(temporary, path)


def _save_model(model, path):
    temporary = path.with_name("tmp_" + path.name)
    model.save(temporary)
    os.replace(temporary, path)


def _save_buffer(model, path):
    temporary = path.with_name("tmp_" + path.name)
    model.save_replay_buffer(temporary)
    os.replace(temporary, path)


def read_state(run_dir):
    path = Path(run_dir) / "state.json"
    return json.loads(path.read_text()) if path.exists() else {"steps": 0, "seconds": 0.0}


def read_evals(run_dir):
    return pd.read_csv(Path(run_dir) / "evals.csv")


class EvalAndCheckpoint(BaseCallback):
    def __init__(self, run_dir, config, seconds_before=0.0, rows=()):
        super().__init__()
        self.run_dir = Path(run_dir)
        self.config = config
        self.rows = list(rows)
        self.seconds_before = seconds_before
        self.started = time.time()
        self.seeds = load_seeds("tuning")
        self.eval_envs = [make_env() for _ in self.seeds]
        self.last_eval = self.rows[-1]["steps"] if self.rows else 0

    @property
    def seconds(self):
        return self.seconds_before + time.time() - self.started

    def _on_step(self):
        if self.num_timesteps // self.config["eval_freq"] > self.last_eval // self.config["eval_freq"]:
            self.evaluate_and_save()
        return True

    def evaluate_and_save(self):
        steps = self.model.num_timesteps
        result = summarise(play_games(model_policy(self.model), self.seeds, self.eval_envs))
        best_before = max((r["mean_pipes"] for r in self.rows), default=-1.0)
        self.rows.append({"steps": steps, "seconds": round(self.seconds, 1), **result})
        self.last_eval = steps

        if len(self.rows) == 1:
            _save_model(self.model, self.run_dir / "early_model.zip")
        if result["mean_pipes"] > best_before:
            _save_model(self.model, self.run_dir / "best_model.zip")
        _save_model(self.model, self.run_dir / "checkpoint.zip")
        if hasattr(self.model, "save_replay_buffer"):
            _save_buffer(self.model, self.run_dir / "replay_buffer.pkl")
        _write_text(self.run_dir / "evals.csv", pd.DataFrame(self.rows).to_csv(index=False))
        _write_text(self.run_dir / "state.json", json.dumps({"steps": steps, "seconds": self.seconds}))

        print(
            f"[{self.config['name']}] {steps:>9,} / {self.config['total_steps']:,} steps"
            f" | pipes {result['mean_pipes']:6.2f} | best {max(best_before, result['mean_pipes']):6.2f}"
            f" | {self.seconds / 60:5.1f} min",
            flush=True,
        )


def _check_config(run_dir, config):
    """Refuse to mix settings in one folder. Only total_steps may grow (to train longer)."""
    path = run_dir / "config.json"
    if path.exists():
        old = json.loads(path.read_text())
        changed = [k for k in sorted(set(old) | set(config)) if k != "total_steps" and old.get(k) != config.get(k)]
        if changed:
            raise RuntimeError(f"{run_dir} was started with other settings ({', '.join(changed)}). Delete or rename it.")
        if config["total_steps"] < old["total_steps"]:
            raise RuntimeError(f"{run_dir} already uses {old['total_steps']:,} steps, more than requested.")
    _write_text(path, json.dumps(config, indent=2))


def train_run(run_dir, config, make_model, model_class, wrap_env=None):
    """Train one model, or continue it if the folder already has a checkpoint.

    config needs: name, reward, seed, total_steps, eval_freq. Optional: n_envs, keep_buffer.
    make_model(env, config) builds a new model. model_class is DQN or PPO, used to resume.
    """
    torch.set_num_threads(1)  # the network is tiny; more threads only slow parallel runs down
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    config = json.loads(json.dumps(config))  # same types as when read back from disk
    _check_config(run_dir, config)

    state = read_state(run_dir)
    if state["steps"] >= config["total_steps"]:
        print(f"[{config['name']}] already finished, skipping", flush=True)
        return run_dir

    def build_env():
        env = make_env(reward=config["reward"])
        return wrap_env(env, config) if wrap_env else env

    env = DummyVecEnv([build_env for _ in range(config.get("n_envs", 1))])
    rows = []
    if state["steps"] > 0:
        model = model_class.load(run_dir / "checkpoint.zip", env=env, device="cpu")
        if hasattr(model, "load_replay_buffer"):
            model.load_replay_buffer(run_dir / "replay_buffer.pkl")
        # New random numbers, otherwise the first pipes would repeat after every resume.
        model.set_random_seed(config["seed"] + 1_000_000 + model.num_timesteps)
        rows = [r for r in read_evals(run_dir).to_dict("records") if r["steps"] <= model.num_timesteps]
        print(f"[{config['name']}] continuing from {model.num_timesteps:,} steps", flush=True)
    else:
        model = make_model(env, config)

    callback = EvalAndCheckpoint(run_dir, config, state["seconds"], rows)
    remaining = config["total_steps"] - model.num_timesteps
    if remaining > 0:
        model.learn(remaining, callback=callback, reset_num_timesteps=model.num_timesteps == 0)
    if callback.last_eval < model.num_timesteps:
        callback.evaluate_and_save()

    if not config.get("keep_buffer", False):
        (run_dir / "replay_buffer.pkl").unlink(missing_ok=True)
    env.close()
    return run_dir
