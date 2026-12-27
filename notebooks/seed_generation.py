import json
import random
from pathlib import Path

# Fix a master seed so the generation itself is reproducible if ever needed
MASTER_SEED = 42
NUM_SEEDS = 100

rng = random.Random(MASTER_SEED)
eval_seeds = rng.sample(range(0, 100_000), NUM_SEEDS)

output_path = Path("configs/flappy_eval_seeds.json")
output_path.parent.mkdir(parents=True, exist_ok=True)

with open(output_path, "w") as f:
    json.dump({"num_seeds": NUM_SEEDS, "seeds": eval_seeds}, f, indent=2)

print(f"Saved {len(eval_seeds)} seeds to {output_path}")
