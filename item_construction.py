"""
Anti-Memorization Item Construction
=====================================
Implements the three-stage anti-memorization protocol from Section 3.2:

  Stage 1: Seed scenario selection with Dolma web corpus filtering
  Stage 2: Structural preservation with surface perturbation
  Stage 3: Answer-displacement verification

Also provides the item validation pipeline used before benchmark release.
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from openai import OpenAI

from .taxonomy import EconBenchItem, Stratum, ECONOMIC_DOMAINS

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Perturbation types (Section 3.2, Stage 2)
# ---------------------------------------------------------------------------

PERTURBATION_TYPES = {
    "actor":        "Change market actors (e.g., firms → households, country A → country B)",
    "good":         "Change the good/service (e.g., wheat → semiconductors, labor → capital)",
    "parameter":    "Change numerical parameters while preserving causal structure",
    "institutional":"Change the institutional setting (e.g., competitive → regulated market)",
    "temporal":     "Change time period or policy context",
    "combined":     "Multiple perturbation types applied simultaneously",
}


# ---------------------------------------------------------------------------
# Seed scenario
# ---------------------------------------------------------------------------

@dataclass
class SeedScenario:
    """
    A raw seed scenario drawn from textbook or course material.
    Used as input to Stage 2 perturbation.
    """
    seed_id: str
    source: str               # Textbook title / course
    original_question: str
    original_answer: str
    stratum: int
    domain: str
    causal_structure: str     # Economist's description of the underlying mechanism
    dolma_filtered: bool = False   # True if confirmed absent from Dolma corpus
    notes: str = ""


@dataclass
class PerturbedItem:
    """
    Output of Stage 2: a perturbed item ready for Stage 3 verification.
    """
    seed_id: str
    perturbed_question: str
    perturbed_answer: str
    perturbation_type: str
    perturbation_notes: str
    answer_displaced: Optional[bool] = None  # Set in Stage 3
    final_item: Optional[EconBenchItem] = None


# ---------------------------------------------------------------------------
# Stage 1: Dolma corpus filtering (proxy via LLM recognition check)
# ---------------------------------------------------------------------------

DOLMA_FILTER_PROMPT = """You are assessing whether the following economics question is
likely verbatim or near-verbatim from a standard textbook that would appear in a large
web corpus.

Question:
{question}

Answer YES if this question:
1. Uses standard textbook phrasing or well-known textbook examples, OR
2. Is from a well-known problem set or exam that is publicly available online.

Answer NO if the question uses novel scenario framing that is unlikely to appear
verbatim in a web corpus.

Respond with only YES or NO, followed by a brief reason.
"""


def check_dolma_presence(
    question: str,
    client: OpenAI,
    model: str = "gpt-4o",
) -> tuple[bool, str]:
    """
    Heuristic proxy for Stage 1 Dolma filtering.

    Uses an LLM to assess whether a question is likely verbatim from
    publicly available textbook content. This is a lightweight proxy;
    full filtering requires access to the Dolma corpus index.

    Returns
    -------
    (is_likely_in_dolma, reason)
    """
    prompt = DOLMA_FILTER_PROMPT.format(question=question)
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=100,
    )
    text = response.choices[0].message.content.strip()
    is_present = text.upper().startswith("YES")
    reason = text[3:].strip() if len(text) > 3 else ""
    return is_present, reason


# ---------------------------------------------------------------------------
# Stage 2: LLM-assisted perturbation (economist review required)
# ---------------------------------------------------------------------------

PERTURBATION_PROMPT = """You are an expert economist constructing anti-memorization
variants of economics benchmark items.

Given the following seed economics question, produce a perturbed version that:
1. PRESERVES the underlying causal mechanism or equilibrium structure exactly
2. CHANGES the surface features: market actors, goods/services, numerical parameters,
   and/or institutional setting (use perturbation type: {perturbation_type})
3. Maintains the same reasoning stratum (cognitive demand level)
4. Produces a different correct answer than the original IF possible
   (answer displacement is required for the item to pass Stage 3)

ORIGINAL QUESTION:
{question}

ORIGINAL ANSWER:
{answer}

CAUSAL STRUCTURE TO PRESERVE:
{causal_structure}

PERTURBATION TYPE: {perturbation_type} — {perturbation_description}

Produce:
<perturbed_question>...</perturbed_question>
<perturbed_answer>...</perturbed_answer>
<perturbation_notes>Brief description of what was changed and why</perturbation_notes>
"""

DISTRACTOR_PROMPT = """You are an expert economist constructing plausible but incorrect
reasoning chains for an economics benchmark item. These distractors will be used to
assess whether models can identify and reject common economic reasoning errors.

QUESTION:
{question}

CORRECT ANSWER AND REASONING:
{correct_answer}

Produce {n_distractors} plausible but economically invalid reasoning chains that:
1. Are internally coherent and fluent
2. Apply a real economic principle but misapply it to this context
3. Arrive at an incorrect conclusion through a specific reasoning error

For each distractor, label it <distractor_N>...</distractor_N> and include
the reasoning error type in brackets (e.g., [wrong_comparative_static]).
"""


def generate_perturbation(
    seed: SeedScenario,
    perturbation_type: str,
    client: OpenAI,
    model: str = "gpt-4o",
) -> PerturbedItem:
    """
    Stage 2: Generate a perturbed item from a seed scenario using an LLM.

    Note: Output requires economist review before Stage 3 verification.
    """
    prompt = PERTURBATION_PROMPT.format(
        question=seed.original_question,
        answer=seed.original_answer,
        causal_structure=seed.causal_structure,
        perturbation_type=perturbation_type,
        perturbation_description=PERTURBATION_TYPES.get(perturbation_type, ""),
    )
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7,   # Some creativity for surface variation
        max_tokens=800,
    )
    text = response.choices[0].message.content

    def extract_tag(tag: str) -> str:
        match = re.search(rf"<{tag}>(.*?)</{tag}>", text, re.DOTALL)
        return match.group(1).strip() if match else ""

    return PerturbedItem(
        seed_id=seed.seed_id,
        perturbed_question=extract_tag("perturbed_question"),
        perturbed_answer=extract_tag("perturbed_answer"),
        perturbation_type=perturbation_type,
        perturbation_notes=extract_tag("perturbation_notes"),
    )


def generate_distractors(
    item: EconBenchItem,
    client: OpenAI,
    n_distractors: int = 3,
    model: str = "gpt-4o",
) -> list[str]:
    """
    Generate plausible-but-incorrect distractor reasoning chains (Section 3.2).
    """
    prompt = DISTRACTOR_PROMPT.format(
        question=item.question,
        correct_answer=item.correct_answer,
        n_distractors=n_distractors,
    )
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.5,
        max_tokens=1000,
    )
    text = response.choices[0].message.content
    distractors = []
    for i in range(1, n_distractors + 1):
        match = re.search(rf"<distractor_{i}>(.*?)</distractor_{i}>", text, re.DOTALL)
        if match:
            distractors.append(match.group(1).strip())
    return distractors


# ---------------------------------------------------------------------------
# Stage 3: Answer-displacement verification
# ---------------------------------------------------------------------------

DISPLACEMENT_PROMPT = """An economist has produced a perturbed version of an economics
benchmark item. Your task is to determine whether the correct answer to the perturbed
item differs from the correct answer to the original item.

ORIGINAL QUESTION:
{original_question}

ORIGINAL CORRECT ANSWER:
{original_answer}

PERTURBED QUESTION:
{perturbed_question}

PERTURBED CORRECT ANSWER:
{perturbed_answer}

Question: Is the correct answer to the perturbed item DIFFERENT from the correct answer
to the original item in a meaningful way (i.e., would a student who memorized the
original answer give the WRONG answer to the perturbed item)?

Respond YES or NO, with a brief explanation.
"""


def verify_answer_displacement(
    seed: SeedScenario,
    perturbed: PerturbedItem,
    client: OpenAI,
    model: str = "gpt-4o",
) -> bool:
    """
    Stage 3: Verify that the perturbed item displaces the original answer.

    Items that fail (answer NOT displaced) are excluded from the benchmark.
    This is the final gate in the anti-memorization protocol.
    """
    prompt = DISPLACEMENT_PROMPT.format(
        original_question=seed.original_question,
        original_answer=seed.original_answer,
        perturbed_question=perturbed.perturbed_question,
        perturbed_answer=perturbed.perturbed_answer,
    )
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=150,
    )
    text = response.choices[0].message.content.strip()
    displaced = text.upper().startswith("YES")
    perturbed.answer_displaced = displaced
    logger.debug(
        "Seed %s | perturbation=%s | displaced=%s",
        seed.seed_id, perturbed.perturbation_type, displaced,
    )
    return displaced


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------

class ItemConstructionPipeline:
    """
    Orchestrates the three-stage anti-memorization construction protocol.

    Usage
    -----
    pipeline = ItemConstructionPipeline(client, output_dir="data/items")
    items = pipeline.run(seeds, perturbation_type="actor", n_per_seed=2)
    """

    def __init__(
        self,
        client: OpenAI,
        model: str = "gpt-4o",
        output_dir: str | Path = "data/items",
        sleep_between: float = 0.5,
    ) -> None:
        self.client = client
        self.model = model
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.sleep = sleep_between

    def run(
        self,
        seeds: list[SeedScenario],
        perturbation_type: str = "combined",
        n_per_seed: int = 1,
        skip_dolma_check: bool = False,
    ) -> list[EconBenchItem]:
        """
        Run the full three-stage pipeline and return approved EconBench items.
        """
        approved_items = []
        item_counter = 0

        for seed in seeds:
            # Stage 1: Dolma filtering
            if not skip_dolma_check:
                in_dolma, reason = check_dolma_presence(
                    seed.original_question, self.client, self.model
                )
                if in_dolma:
                    logger.info("Seed %s filtered (likely in Dolma): %s", seed.seed_id, reason)
                    continue
                time.sleep(self.sleep)

            for _ in range(n_per_seed):
                # Stage 2: Perturbation
                try:
                    perturbed = generate_perturbation(
                        seed, perturbation_type, self.client, self.model
                    )
                    time.sleep(self.sleep)
                except Exception as exc:
                    logger.warning("Perturbation failed for %s: %s", seed.seed_id, exc)
                    continue

                # Stage 3: Displacement verification
                try:
                    displaced = verify_answer_displacement(
                        seed, perturbed, self.client, self.model
                    )
                    time.sleep(self.sleep)
                except Exception as exc:
                    logger.warning("Displacement check failed for %s: %s", seed.seed_id, exc)
                    continue

                if not displaced:
                    logger.info("Item rejected (no answer displacement): %s", seed.seed_id)
                    continue

                # Build final EconBenchItem
                item_counter += 1
                item_id = f"S{seed.stratum}_{seed.domain.upper()[:5]}_{item_counter:04d}"
                item = EconBenchItem(
                    item_id=item_id,
                    stratum=seed.stratum,
                    domain=seed.domain,
                    question=perturbed.perturbed_question,
                    answer_choices={},          # To be added by economist
                    correct_answer=perturbed.perturbed_answer,
                    seed_source=seed.source,
                    perturbation_type=perturbation_type,
                    metadata={
                        "seed_id": seed.seed_id,
                        "perturbation_notes": perturbed.perturbation_notes,
                        "answer_displaced": displaced,
                    },
                )

                # Generate distractors
                try:
                    item.distractor_chains = generate_distractors(
                        item, self.client, n_distractors=3, model=self.model
                    )
                    time.sleep(self.sleep)
                except Exception as exc:
                    logger.warning("Distractor generation failed: %s", exc)

                approved_items.append(item)

                # Save incrementally
                out_path = self.output_dir / f"{item_id}.json"
                out_path.write_text(json.dumps(item.to_dict(), indent=2), encoding="utf-8")

        logger.info(
            "Pipeline complete: %d seeds → %d approved items",
            len(seeds), len(approved_items),
        )
        return approved_items
