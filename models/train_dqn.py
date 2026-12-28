"""Train and test DQN on Flappy Bird, one stage at a time (run from the repo folder):

    python -m models.train_dqn trial    speed test and time estimate
    python -m models.train_dqn tune     random search, saves the best settings
    python -m models.train_dqn final    3 training seeds, then the 100 test games
    python -m models.train_dqn rewards  same settings with the 3 rewards
    python -m models.train_dqn report   tables, plots, videos and models in <out>/report

Every stage can be stopped and started again: finished runs are skipped, others continue.
"""

import argparse
import itertools
import json
import math
import multiprocessing
import random
import shutil
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import yaml

from evaluate import ROOT, load_model, load_seeds, model_policy, play_games, save_result

TUNED = ("learning_rate", "gamma", "net_arch", "exploration_fraction", "exploration_final_eps")
LAST_EVALS = 3  # tuning runs are ranked on the average of their last evaluations, not one lucky one


# ---------------------------------------------------------------- one run


def make_dqn(env, config):
    from stable_baselines3 import DQN

    params = dict(config["params"])
    net_arch = params.pop("net_arch")
    return DQN(
        "MlpPolicy", env, policy_kwargs={"net_arch": net_arch}, seed=config["seed"], device="cpu", **params
    )


def train_one(job):
    """Train one model. Runs in its own process, so imports happen here."""
    from stable_baselines3 import DQN

    from models.common import train_run
    from models.flap_exploration import use_rare_flaps

    run_dir, config = job
    train_run(run_dir, config, make_dqn, DQN, wrap_env=lambda env, c: use_rare_flaps(env, c["flap_chance"]))


def run_config(cfg, name, params, reward, seed, steps, keep_buffer=False):
    return {
        "name": name,
        "algo": "dqn",
        "reward": reward,
        "seed": seed,
        "total_steps": steps,
        "eval_freq": cfg["eval_freq"],
        "flap_chance": cfg["flap_chance"],
        "keep_buffer": keep_buffer,
        "params": {**cfg["fixed"], **params},
    }


def run_jobs(jobs, workers):
    """Run all jobs, `workers` at a time. A failed run is reported and does not stop the others."""
    failed = []

    def report(job, error):
        name = job[1]["name"]
        failed.append(name)
        print(f"\n[{name}] FAILED: {error!r}", flush=True)
        traceback.print_exception(type(error), error, error.__traceback__)

    if workers == 1:
        for job in jobs:
            try:
                train_one(job)
            except Exception as error:
                report(job, error)
    else:
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(workers, mp_context=context) as pool:
            futures = {pool.submit(train_one, job): job for job in jobs}
            for future in as_completed(futures):
                if future.exception():
                    report(futures[future], future.exception())
    if failed:
        print(f"\n{len(failed)} run(s) failed: {', '.join(failed)}. Run this stage again to retry them.")
    return failed


# ---------------------------------------------------------------- helpers


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=2))


def rule_score():
    table = pd.read_csv(ROOT / "results" / "metrics" / "baselines.csv").set_index("name")
    return float(table.loc["rule", "mean_pipes"])


def pick_workers(out, requested):
    if requested != "auto":
        return int(requested)
    trial = out / "trial.json"
    return read_json(trial)["workers"] if trial.exists() else 1


def sample_combos(tuning):
    """Draw different random combinations. The first ones stay the same if `combos` changes."""
    space = tuning["space"]
    everything = [dict(zip(space, values)) for values in itertools.product(*space.values())]
    random.Random(tuning["search_seed"]).shuffle(everything)
    return everything[: tuning["combos"]]


def best_settings(out):
    path = out / "best_params.json"
    if not path.exists():
        sys.exit("No best settings yet. Run the tuning stage first (and let it finish).")
    return read_json(path)["params"]


def test_run(out, run_dir, name):
    """Play the 100 test games with a run's best checkpoint and save the result."""
    config, state = read_json(run_dir / "config.json"), read_json(run_dir / "state.json")
    evals = pd.read_csv(run_dir / "evals.csv")
    best = evals.loc[evals["mean_pipes"].idxmax()]
    games = play_games(model_policy(load_model("dqn", run_dir / "best_model.zip")), load_seeds("test"))
    row = save_result(
        name, games, out / "metrics",
        model="dqn", env="FlappyBird-v0", reward_fn=config["reward"], train_seed=config["seed"],
        train_steps=int(state["steps"]), wall_clock_minutes=round(state["seconds"] / 60, 1),
        best_checkpoint_steps=int(best["steps"]), tuning_mean_pipes=float(best["mean_pipes"]),
    )
    print(f"{name}: {row['mean_pipes']:.2f} pipes on average, median {row['median_pipes']:.0f}, "
          f"max {row['max_pipes']}, {row['pct_reached_cap']:.0f}% reached the end")
    return row


# ---------------------------------------------------------------- stages


def stage_trial(cfg, out, workers=None):
    """Measure one run alone, then two at once, and estimate the time of the other stages."""
    params = sample_combos(cfg["tuning"])[0]
    steps = cfg["trial"]["steps"]
    folder = out / "runs" / "trial"
    shutil.rmtree(folder, ignore_errors=True)  # a resumed trial would give a wrong speed

    def job(name, n):
        return folder / name, run_config(cfg, name, params, "default", 0, n)

    def timed(jobs, n_workers):
        start = time.time()
        if run_jobs(jobs, n_workers):
            sys.exit("The trial failed. Fix the error above before going on.")
        return time.time() - start

    alone = steps / timed([job("trial_alone", steps)], 1)
    pair = (steps // 2) / timed([job("trial_pair_a", steps // 2), job("trial_pair_b", steps // 2)], 2)
    workers = 2 if 2 * pair > 1.2 * alone else 1
    speed = pair if workers == 2 else alone

    def hours(runs, n):
        return math.ceil(runs / workers) * n / speed / 3600

    stages = {
        "tuning": hours(cfg["tuning"]["combos"], cfg["tuning"]["steps"]),
        "final": hours(len(cfg["final"]["train_seeds"]), cfg["final"]["steps"]),
        "rewards": hours(len(cfg["reward_test"]["rewards"]), cfg["reward_test"]["steps"]),
    }
    total = sum(stages.values())
    write_json(out / "trial.json", {"alone": alone, "pair_each": pair, "workers": workers, "hours": stages})

    print(f"\nOne run alone: {alone:,.0f} steps/s. Two at once: {pair:,.0f} steps/s each.")
    print(f"Next stages will run {workers} at a time.")
    for name, value in stages.items():
        print(f"  {name:8s} about {value:.1f} h")
    print(f"  total    about {total:.1f} h (good birds play longer test games, so allow some extra)")
    if total > 6:
        print("That is more than 6 hours. Use this for the tuning cell: tune --combos 6 --steps 200000")


def stage_tune(cfg, out, workers):
    tuning = cfg["tuning"]
    combos = sample_combos(tuning)
    folder = out / "runs" / "tuning"
    jobs = [
        (folder / f"dqn_tune_{i:02d}",
         run_config(cfg, f"dqn_tune_{i:02d}", combo, tuning["reward"], tuning["train_seed"], tuning["steps"]))
        for i, combo in enumerate(combos)
    ]
    failed = run_jobs(jobs, workers)

    rows = []
    for run_dir, config in jobs:
        if config["name"] in failed:
            continue
        evals = pd.read_csv(run_dir / "evals.csv")
        last = evals.tail(LAST_EVALS)
        rows.append({
            "run": config["name"],
            **{key: config["params"][key] for key in TUNED},
            "last_pipes": round(last["mean_pipes"].mean(), 3),
            "last_frames": round(last["mean_frames"].mean(), 1),
            "best_pipes": evals["mean_pipes"].max(),
            "steps": int(evals["steps"].iloc[-1]),
            "minutes": round(evals["seconds"].iloc[-1] / 60, 1),
        })
    if not rows:
        sys.exit("All tuning runs failed.")
    # Survival time decides between runs with equal pipes (for example, all 0).
    table = pd.DataFrame(rows).sort_values(["last_pipes", "last_frames"], ascending=False)
    (out / "metrics").mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "metrics" / "dqn_tuning.csv", index=False)
    print("\nTuning results, best first (last_pipes = mean of the last 3 evaluations):")
    print(table.to_string(index=False))

    if failed:
        sys.exit("Best settings are not saved until every run has finished.")
    winner = table.iloc[0]["run"]
    params = next(c["params"] for _, c in jobs if c["name"] == winner)
    write_json(out / "best_params.json", {"run": winner, "params": {key: params[key] for key in TUNED}})
    print(f"\nBest settings: {winner}, saved to best_params.json")


def stage_final(cfg, out, workers):
    final, params = cfg["final"], best_settings(out)
    jobs = [
        (out / "runs" / "final" / f"dqn_final_seed{seed}",
         run_config(cfg, f"dqn_final_seed{seed}", params, final["reward"], seed, final["steps"], keep_buffer=True))
        for seed in final["train_seeds"]
    ]
    failed = run_jobs(jobs, workers)
    print("\n100 test games per training seed:")
    rows = [test_run(out, run_dir, c["name"]) for run_dir, c in jobs if c["name"] not in failed]
    if failed:
        sys.exit(1)

    table, target = pd.DataFrame(rows), rule_score()
    table.to_csv(out / "metrics" / "dqn_final_all_seeds.csv", index=False)
    mean = table["mean_pipes"].mean()
    print(f"\nDQN over {len(table)} seeds: {mean:.2f} pipes. Simple rule: {target:.2f}.")
    print("SOLVED: DQN beats the rule." if mean > target else
          f"Not solved yet. To train longer: final --steps {2 * final['steps']}")


def stage_rewards(cfg, out, workers):
    test, params = cfg["reward_test"], best_settings(out)
    jobs = [
        (out / "runs" / "rewards" / f"dqn_reward_{reward}",
         run_config(cfg, f"dqn_reward_{reward}", params, reward, test["train_seed"], test["steps"]))
        for reward in test["rewards"]
    ]
    failed = run_jobs(jobs, workers)
    print("\n100 test games per reward:")
    rows = [test_run(out, run_dir, c["name"]) for run_dir, c in jobs if c["name"] not in failed]
    if failed:
        sys.exit(1)
    pd.DataFrame(rows).to_csv(out / "metrics" / "dqn_rewards_all.csv", index=False)


def stage_report(cfg, out, workers=None):
    """Collect everything for the slides. Its folders match results/ in the repo."""
    import plots
    from record_video import record

    report, metrics = out / "report", out / "metrics"
    shutil.rmtree(report, ignore_errors=True)
    for folder in ("metrics", "plots", "videos", "models"):
        (report / folder).mkdir(parents=True)
    for file in metrics.glob("*.csv"):
        shutil.copy(file, report / "metrics" / file.name)
    for name in ("hardware.txt", "trial.json", "best_params.json"):
        if (out / name).exists():
            shutil.copy(out / name, report / "metrics" / f"dqn_{name}")

    def curves(stage):
        """Learning curves per run; also copied, so the DQN vs PPO plot can use them later."""
        files = sorted((out / "runs" / stage).glob("*/evals.csv"))
        for file in files:
            shutil.copy(file, report / "metrics" / f"{file.parent.name}_curve.csv")
        return files

    target = rule_score()
    tuning, final, rewards = curves("tuning"), curves("final"), curves("rewards")
    if tuning:
        plots.learning_curves({f.parent.name.removeprefix("dqn_"): [f] for f in tuning}, report / "plots" / "dqn_tuning.png",
                              "DQN tuning: 8 random combinations" if len(tuning) == 8 else "DQN tuning")
    if rewards:
        plots.learning_curves({f.parent.name.removeprefix("dqn_reward_"): [f] for f in rewards},
                              report / "plots" / "dqn_rewards.png", "DQN with three rewards", target)
    if final:
        plots.learning_curves({f"DQN ({len(final)} seeds)": final}, report / "plots" / "dqn_final.png",
                              "DQN final runs", target)

    if (metrics / "dqn_final_all_seeds.csv").exists():
        table = pd.read_csv(metrics / "dqn_final_all_seeds.csv")
        baselines = pd.read_csv(ROOT / "results" / "metrics" / "baselines.csv").set_index("name")["mean_pipes"]
        scores = {"random": baselines["random_50pct_flap"], "simple rule": target}
        scores.update({f"DQN seed {row.train_seed}": row.mean_pipes for row in table.itertuples()})
        plots.score_bars(scores, report / "plots" / "dqn_scores.png", "Pipes passed in the 100 test games")

        for name in table["name"]:
            shutil.copy(out / "runs" / "final" / name / "best_model.zip", report / "models" / f"{name}.zip")
        # Chosen on the tuning games, so the video is not picked by looking at test results.
        best = out / "runs" / "final" / table.loc[table["tuning_mean_pipes"].idxmax(), "name"]
        for label, file in (("early", "early_model.zip"), ("trained", "best_model.zip")):
            policy = model_policy(load_model("dqn", best / file))
            pipes = record(policy, report / "videos" / f"dqn_{label}.mp4", seed=load_seeds("test")[0])
            print(f"video dqn_{label}.mp4: {pipes} pipes (stops after 60 seconds)")

    missing = [n for n, files in (("tuning", tuning), ("final", final), ("rewards", rewards)) if not files]
    if missing:
        print(f"Not in this report yet: {', '.join(missing)}")
    print(f"Report saved in {report}")


STAGES = {"trial": stage_trial, "tune": stage_tune, "final": stage_final,
          "rewards": stage_rewards, "report": stage_report}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("stage", choices=list(STAGES))
    parser.add_argument("--out", default=str(ROOT / "results" / "runs" / "dqn"))
    parser.add_argument("--config", default=str(ROOT / "configs" / "dqn.yaml"))
    parser.add_argument("--workers", default="auto", help="runs at the same time (default: chosen by the trial)")
    parser.add_argument("--steps", type=int, help="steps per run in this stage, instead of the config value")
    parser.add_argument("--combos", type=int, help="number of tuning combinations")
    args = parser.parse_args(argv)

    cfg = yaml.safe_load(Path(args.config).read_text())
    section = {"trial": "trial", "tune": "tuning", "final": "final", "rewards": "reward_test"}.get(args.stage)
    if args.steps and section:
        cfg[section]["steps"] = args.steps
    if args.combos:
        cfg["tuning"]["combos"] = args.combos

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    STAGES[args.stage](cfg, out, pick_workers(out, args.workers))


if __name__ == "__main__":
    main()
