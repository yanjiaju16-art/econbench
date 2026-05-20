#!/usr/bin/env python3
"""
construct_items.py
==================
Runs the three-stage anti-memorization item construction pipeline (Section 3.2).

Reads economist-provided seed scenarios from a JSONL file and produces
verified EconBench items.

Usage
-----
python scripts/construct_items.py \
    --seeds          data/seeds/economist_seeds.jsonl \
    --output-dir     data/items/ \
    --perturbation   combined \
    --n-per-seed     2 \
    --model          gpt-4o

Seed JSONL format (one per line):
{
  "seed_id": "MICRO_001",
  "source": "Varian Intermediate Microeconomics 9e, Ch.16",
  "original_question": "...",
  "original_answer": "...",
  "stratum": 3,
  "domain": "microeconomics",
  "causal_structure": "..."
}
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from openai import OpenAI
from econbench import SeedScenario, ItemConstructionPipeline, PERTURBATION_TYPES

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def load_seeds(path: Path) -> list[SeedScenario]:
    seeds = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            d = json.loads(line.strip())
            seeds.append(SeedScenario(**{
                k: v for k, v in d.items()
                if k in SeedScenario.__dataclass_fields__
            }))
    return seeds


def parse_args():
    parser = argparse.ArgumentParser(description="EconBench Item Construction Pipeline")
    parser.add_argument("--seeds", required=True, help="Path to seed JSONL file")
    parser.add_argument("--output-dir", default="data/items/")
    parser.add_argument("--perturbation", default="combined",
                        choices=list(PERTURBATION_TYPES.keys()))
    parser.add_argument("--n-per-seed", type=int, default=1)
    parser.add_argument("--model", default="gpt-4o")
    parser.add_argument("--skip-dolma-check", action="store_true")
    parser.add_argument("--sleep", type=float, default=0.5)
    return parser.parse_args()


def main():
    args = parse_args()
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    seeds = load_seeds(Path(args.seeds))
    logger.info("Loaded %d seed scenarios", len(seeds))

    pipeline = ItemConstructionPipeline(
        client=client,
        model=args.model,
        output_dir=args.output_dir,
        sleep_between=args.sleep,
    )

    items = pipeline.run(
        seeds=seeds,
        perturbation_type=args.perturbation,
        n_per_seed=args.n_per_seed,
        skip_dolma_check=args.skip_dolma_check,
    )

    # Save as consolidated JSONL
    out_path = Path(args.output_dir) / "constructed_items.jsonl"
    with open(out_path, "w", encoding="utf-8") as fh:
        for item in items:
            fh.write(json.dumps(item.to_dict()) + "\n")

    logger.info(
        "Done: %d items constructed from %d seeds → %s",
        len(items), len(seeds), out_path,
    )
    print(f"\nAcceptance rate: {len(items)}/{len(seeds) * args.n_per_seed} "
          f"({100 * len(items) / max(1, len(seeds) * args.n_per_seed):.1f}%)")


if __name__ == "__main__":
    main()
