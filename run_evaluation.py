#!/usr/bin/env python3
"""
run_evaluation.py
=================
Runs the full EconBench evaluation across all four conditions per model:
  (zero_shot × no_cot), (zero_shot × cot), (4_shot × no_cot), (4_shot × cot)

Usage
-----
python scripts/run_evaluation.py \
    --items      data/items/econbench_v1.jsonl \
    --output-dir results/ \
    --models     gpt-4o claude-3-5-sonnet-20241022 \
    --strata     1 2 3 4 5 \
    --max-items  50

Environment variables:
    OPENAI_API_KEY
    ANTHROPIC_API_KEY
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from openai import OpenAI
from econbench import (
    EconBenchDataset,
    EconBenchEvaluator,
    ModelResult,
    compute_stratum_accuracy,
    compute_overall_accuracy,
    save_responses,
    format_table1,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

ANTHROPIC_MODELS = {
    "claude-3-5-sonnet-20241022",
    "claude-3-opus-20240229",
    "claude-3-haiku-20240307",
}


def make_client(model_name: str) -> OpenAI:
    if model_name in ANTHROPIC_MODELS:
        return OpenAI(
            api_key=os.environ["ANTHROPIC_API_KEY"],
            base_url="https://api.anthropic.com/v1/",
        )
    return OpenAI(api_key=os.environ["OPENAI_API_KEY"])


def load_few_shot_examples(path: Path, n: int = 4) -> list[tuple[str, str]]:
    if not path.exists():
        logger.warning("Few-shot file not found: %s — using zero-shot only", path)
        return []
    examples = []
    with path.open() as fh:
        for line in fh:
            obj = json.loads(line.strip())
            examples.append((obj["prompt"], obj["response"]))
            if len(examples) >= n:
                break
    return examples


def parse_args():
    parser = argparse.ArgumentParser(description="EconBench Evaluation Runner")
    parser.add_argument("--items", required=True,
                        help="Path to EconBench JSONL item file")
    parser.add_argument("--output-dir", default="results/",
                        help="Directory for saving results")
    parser.add_argument("--models", nargs="+", default=["gpt-4o"],
                        help="Model names to evaluate")
    parser.add_argument("--strata", nargs="+", type=int, default=[1, 2, 3, 4, 5],
                        help="Strata to include (default: all)")
    parser.add_argument("--few-shot-file", default="data/few_shot_examples.jsonl")
    parser.add_argument("--max-items", type=int, default=None,
                        help="Truncate per-stratum for pilot runs")
    parser.add_argument("--sleep", type=float, default=0.3)
    parser.add_argument("--temperature", type=float, default=0.0)
    return parser.parse_args()


EVALUATION_CONDITIONS = [
    {"cot": False, "few_shot": False, "label": "zero_shot_no_cot"},
    {"cot": True,  "few_shot": False, "label": "zero_shot_cot"},
    {"cot": False, "few_shot": True,  "label": "4shot_no_cot"},
    {"cot": True,  "few_shot": True,  "label": "4shot_cot"},
]


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = EconBenchDataset.from_jsonl(args.items)
    dataset = dataset.filter(strata=args.strata, mcq_only=True)
    logger.info("Loaded %d items (strata: %s)", len(dataset), args.strata)

    few_shot_examples = load_few_shot_examples(
        Path(args.few_shot_file), n=4
    )

    all_model_results: list[ModelResult] = []

    for model_name in args.models:
        client = make_client(model_name)
        evaluator = EconBenchEvaluator(
            client=client,
            model=model_name,
            few_shot_examples=few_shot_examples,
            temperature=args.temperature,
        )

        for condition in EVALUATION_CONDITIONS:
            label = condition["label"]
            logger.info("=== %s | %s ===", model_name, label)

            items = list(dataset)
            if args.max_items:
                # Stratified truncation
                by_stratum = dataset.by_stratum()
                items = []
                for s, s_items in by_stratum.items():
                    items.extend(s_items[:args.max_items])

            responses = evaluator.evaluate_dataset(
                items=items,
                use_cot=condition["cot"],
                use_few_shot=condition["few_shot"],
                sleep_between=args.sleep,
            )

            # Save raw responses
            out_path = output_dir / f"{model_name.replace('/', '_')}_{label}.jsonl"
            save_responses(responses, out_path)

            # Compute metrics
            model_result = ModelResult(
                model_name=model_name,
                shot_mode="4_shot" if condition["few_shot"] else "zero_shot",
                cot=condition["cot"],
                stratum_accuracies=compute_stratum_accuracy(responses),
                overall_accuracy=compute_overall_accuracy(responses),
                n_responses=len(responses),
            )
            all_model_results.append(model_result)
            logger.info(
                "Overall accuracy: %.1f%% | Strata: %s",
                model_result.overall_accuracy, model_result.stratum_accuracies
            )

    # Save summary
    summary = [r.to_dict() for r in all_model_results]
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    # Human baselines (hardcoded from Table 1)
    human_baselines = [
        {"name": "Expert Economists",    "s1": 97.2, "s2": 93.4, "s3": 88.1, "s4": 86.3, "s5": 84.7, "overall": 89.9},
        {"name": "Advanced PhD Students","s1": 94.1, "s2": 87.6, "s3": 79.3, "s4": 71.2, "s5": 66.4, "overall": 79.7},
        {"name": "Senior Undergrads",    "s1": 82.3, "s2": 71.4, "s3": 54.2, "s4": 38.7, "s5": 29.1, "overall": 55.1},
    ]

    # Print Table 1 (CoT, 4-shot condition for each model)
    best_results = [
        r for r in all_model_results
        if r.cot and r.shot_mode == "4_shot"
    ]
    print("\n" + format_table1(best_results, human_baselines))
    print(f"\nFull results saved to {output_dir}")


if __name__ == "__main__":
    main()
