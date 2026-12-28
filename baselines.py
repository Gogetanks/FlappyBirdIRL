"""Players that do not learn. The rule's average is the score a model must beat.

    python baselines.py           measure and save results/metrics/baselines.csv
    python baselines.py --check   measure and compare with the saved file
"""

import argparse
import sys

import numpy as np
import pandas as pd

from envs.flappy_env import BIRD_HEIGHT, SCREEN_HEIGHT, next_gap
from evaluate import ROOT, load_seeds, play_games, summarise

RULE_MARGIN = 10  # pixels
RESULT_FILE = ROOT / "results" / "metrics" / "baselines.csv"


def random_policy(flap_chance, seed=0):
    rng = np.random.default_rng(seed)
    return lambda states: (rng.random(len(states)) < flap_chance).astype(int)


def rule_policy(states):
    """Flap when the bird's lower edge is less than RULE_MARGIN above the gap's lower edge."""
    _, gap_bottom = next_gap(states)
    bird_bottom = states[:, 9] * SCREEN_HEIGHT + BIRD_HEIGHT
    return (bird_bottom > gap_bottom - RULE_MARGIN).astype(int)


def run_baselines():
    players = {
        "random_50pct_flap": random_policy(0.5),
        "random_10pct_flap": random_policy(0.1),
        "rule": rule_policy,
    }
    seeds = load_seeds("test")
    return pd.DataFrame([{"name": n, **summarise(play_games(p, seeds))} for n, p in players.items()])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    table = run_baselines()
    print(table.to_string(index=False))
    if not args.check:
        RESULT_FILE.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(RESULT_FILE, index=False)
        return

    saved = pd.read_csv(RESULT_FILE)
    numbers = table.columns.drop("name")
    same = list(saved["name"]) == list(table["name"]) and np.allclose(saved[numbers], table[numbers])
    if not same:
        print("\nDIFFERENT from the saved results:\n" + saved.to_string(index=False))
        sys.exit("Stop and find out why before training: the setups do not match.")
    print("\nOK: identical to the saved results.")


if __name__ == "__main__":
    main()
