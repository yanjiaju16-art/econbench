#!/usr/bin/env python3
"""
analyze_cot_paradox.py
======================
Generates Table 2: CoT overconfidence paradox analysis (Section 5.2).

Requires pre-computed evaluation responses and economist RVR annotations.

Usage
-----
python scripts/analyze_cot_paradox.py \
    --responses-dir  results/ \
    --annotations    data/annotations/rvr_annotations.jsonl \
    --model          gpt-4o \
    --output         results/cot_paradox.json
"""

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from econbench import (
    ReasoningAnnotation,
    analyze_cot_paradox,
    load_responses,
    format_table2,
)

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def load_rvr_annotations(path: Path) -> list[ReasoningAnnotation]:
    annotations = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            d = json.loads(line.strip())
            ann = ReasoningAnnotation(**{
                k: v for k, v in d.items()
                if k in ReasoningAnnotation.__dataclass_fields__
            })
            errors = ann.validate()
            if errors:
                logger.warning("Invalid annotation: %s", errors)
                continue
            annotations.append(ann)
    logger.info("Loaded %d RVR annotations", len(annotations))
    return annotations


def parse_args():
    parser = argparse.ArgumentParser(description="CoT Paradox Analyzer")
    parser.add_argument("--responses-dir", required=True)
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--model", required=True, help="Model name to analyze")
    parser.add_argument("--output", default="results/cot_paradox.json")
    return parser.parse_args()


def main():
    args = parse_args()
    responses_dir = Path(args.responses_dir)
    model_slug = args.model.replace("/", "_")

    # Load responses for both CoT conditions
    no_cot_path = responses_dir / f"{model_slug}_zero_shot_no_cot.jsonl"
    cot_path    = responses_dir / f"{model_slug}_zero_shot_cot.jsonl"

    if not no_cot_path.exists() or not cot_path.exists():
        logger.error(
            "Response files not found. Expected:\n  %s\n  %s",
            no_cot_path, cot_path,
        )
        sys.exit(1)

    responses_no_cot = load_responses(no_cot_path)
    responses_cot    = load_responses(cot_path)
    logger.info(
        "Loaded %d no-CoT and %d CoT responses",
        len(responses_no_cot), len(responses_cot),
    )

    annotations = load_rvr_annotations(Path(args.annotations))
    annotations_no_cot = [a for a in annotations if not a.cot]
    annotations_cot    = [a for a in annotations if a.cot]

    paradox_results = analyze_cot_paradox(
        responses_no_cot=responses_no_cot,
        responses_cot=responses_cot,
        annotations_no_cot=annotations_no_cot,
        annotations_cot=annotations_cot,
    )

    print("\n" + format_table2(paradox_results, args.model))

    # Check for Stratum 5 paradox
    s5 = next((r for r in paradox_results if r.stratum == 5), None)
    if s5 and s5.paradox_detected:
        print(
            f"\n⚠  CoT overconfidence paradox confirmed at S5: "
            f"Accuracy {s5.delta_accuracy:+.1f}pp, RVR {s5.delta_rvr:+.1f}pp"
        )

    # Save
    output_data = [
        {
            "stratum": r.stratum,
            "accuracy_no_cot": r.accuracy_no_cot,
            "accuracy_cot": r.accuracy_cot,
            "delta_accuracy": r.delta_accuracy,
            "rvr_no_cot": r.rvr_no_cot,
            "rvr_cot": r.rvr_cot,
            "delta_rvr": r.delta_rvr,
            "paradox_detected": r.paradox_detected,
        }
        for r in paradox_results
    ]
    Path(args.output).write_text(json.dumps(output_data, indent=2), encoding="utf-8")
    logger.info("Saved paradox analysis to %s", args.output)


if __name__ == "__main__":
    main()
