"""
EconBench: Hierarchical Evaluation Framework for Economic Reasoning in LLMs
============================================================================
Implements the EconBench taxonomy and item structures from:
  "EconBench: Rethinking Evaluation for Economic Reasoning in
   Large Language Models Beyond Benchmark Saturation"

Five reasoning strata (Section 3.1):
  S1 — Definitional Recall
  S2 — Conceptual Application
  S3 — Multi-Step Causal Inference
  S4 — Equilibrium Analysis Under Uncertainty
  S5 — Institutional-Context-Dependent Reasoning
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, asdict
from enum import IntEnum
from pathlib import Path
from typing import Optional


# ---------------------------------------------------------------------------
# Taxonomy
# ---------------------------------------------------------------------------

class Stratum(IntEnum):
    """
    Five reasoning strata ordered by cognitive demand (Section 3.1).
    Grounded in Bloom's taxonomy as adapted for quantitative social science
    (Anderson et al., 2001; Siegfried & Walstad, 1998).
    """
    S1_DEFINITIONAL_RECALL = 1
    S2_CONCEPTUAL_APPLICATION = 2
    S3_MULTI_STEP_CAUSAL = 3
    S4_EQUILIBRIUM_UNDER_UNCERTAINTY = 4
    S5_INSTITUTIONAL_CONTEXT = 5

    @property
    def label(self) -> str:
        return {
            1: "Definitional Recall",
            2: "Conceptual Application",
            3: "Multi-Step Causal Inference",
            4: "Equilibrium Analysis Under Uncertainty",
            5: "Institutional-Context-Dependent Reasoning",
        }[self.value]

    @property
    def description(self) -> str:
        return {
            1: (
                "Items test whether models can correctly identify the definition, "
                "properties, or classification of economic concepts. Susceptible to "
                "memorization; serves as a baseline competence check."
            ),
            2: (
                "Items present a scenario and ask models to apply a single economic "
                "principle to predict or explain an outcome. Requires application of "
                "a known principle but not multi-step causal inference."
            ),
            3: (
                "Items require models to trace a causal chain through two or more "
                "economic mechanisms. Cannot be solved by single-principle application; "
                "requires sequential mechanistic reasoning."
            ),
            4: (
                "Items require identifying equilibrium conditions under parametric "
                "uncertainty, analyzing comparative statics, or reasoning about "
                "multiple equilibria. Requires formal equilibrium reasoning."
            ),
            5: (
                "Items where the correct application of general principles depends "
                "critically on institutional context: property rights regimes, "
                "regulatory structures, cultural norms, or historical path dependencies."
            ),
        }[self.value]

    @property
    def memorization_risk(self) -> str:
        return {1: "high", 2: "moderate", 3: "low", 4: "very_low", 5: "very_low"}[self.value]


ECONOMIC_DOMAINS = [
    "microeconomics",
    "macroeconomics",
    "game_theory",
    "international_economics",
    "public_economics",
    "labor_economics",
    "industrial_organization",
    "monetary_economics",
    "development_economics",
    "environmental_economics",
    "behavioral_economics",
    "financial_economics",
]


# ---------------------------------------------------------------------------
# Item schema
# ---------------------------------------------------------------------------

@dataclass
class EconBenchItem:
    """
    A single EconBench evaluation item.

    Attributes
    ----------
    item_id:          Unique identifier (e.g., "S3_MACRO_0042").
    stratum:          Reasoning stratum (1–5).
    domain:           Economic sub-domain.
    question:         Full question text (novel scenario framing).
    answer_choices:   For MCQ items: dict mapping label → text (e.g., {"A": "...", "B": "..."}).
                      Empty dict for open-ended items.
    correct_answer:   Correct answer label (MCQ) or model answer text (open-ended).
    distractor_chains: List of plausible-but-incorrect reasoning chains (Section 3.2).
    seed_source:      Textbook/course source of the seed scenario (not exposed to models).
    perturbation_type: Anti-memorization perturbation applied (actor/good/parameter/institutional).
    economist_reasoning: Canonical economist reasoning chain for RVR annotation.
    equilibrium_conditions: For S4–S5: list of formal equilibrium conditions (for ECS).
    metadata:         Additional fields (difficulty rating, annotation round, etc.).
    """
    item_id: str
    stratum: int
    domain: str
    question: str
    answer_choices: dict[str, str]
    correct_answer: str
    distractor_chains: list[str] = field(default_factory=list)
    seed_source: str = ""
    perturbation_type: str = ""
    economist_reasoning: str = ""
    equilibrium_conditions: list[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.stratum not in range(1, 6):
            raise ValueError(f"stratum must be 1–5, got {self.stratum}")
        if self.domain not in ECONOMIC_DOMAINS:
            raise ValueError(f"Unknown domain: {self.domain}. Valid: {ECONOMIC_DOMAINS}")

    @property
    def is_mcq(self) -> bool:
        return bool(self.answer_choices)

    @property
    def stratum_enum(self) -> Stratum:
        return Stratum(self.stratum)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "EconBenchItem":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    def format_prompt(self, include_choices: bool = True) -> str:
        """Format as a clean prompt string for model evaluation."""
        lines = [self.question]
        if self.is_mcq and include_choices:
            lines.append("")
            for label, text in self.answer_choices.items():
                lines.append(f"{label}. {text}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Dataset loader
# ---------------------------------------------------------------------------

class EconBenchDataset:
    """
    Container for EconBench items with filtering and stratified sampling.

    Items are stored in JSONL format: one JSON object per line.
    """

    def __init__(self, items: list[EconBenchItem] | None = None) -> None:
        self._items: list[EconBenchItem] = items or []

    @classmethod
    def from_jsonl(cls, path: str | Path) -> "EconBenchDataset":
        items = []
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    items.append(EconBenchItem.from_dict(json.loads(line)))
        return cls(items)

    @classmethod
    def from_directory(cls, directory: str | Path) -> "EconBenchDataset":
        """Load all .jsonl files from a directory."""
        items = []
        for path in sorted(Path(directory).glob("*.jsonl")):
            dataset = cls.from_jsonl(path)
            items.extend(dataset._items)
        return cls(items)

    def save_jsonl(self, path: str | Path) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            for item in self._items:
                fh.write(json.dumps(item.to_dict()) + "\n")

    def filter(
        self,
        strata: list[int] | None = None,
        domains: list[str] | None = None,
        mcq_only: bool = False,
    ) -> "EconBenchDataset":
        items = self._items
        if strata:
            items = [i for i in items if i.stratum in strata]
        if domains:
            items = [i for i in items if i.domain in domains]
        if mcq_only:
            items = [i for i in items if i.is_mcq]
        return EconBenchDataset(items)

    def by_stratum(self) -> dict[int, list[EconBenchItem]]:
        result: dict[int, list[EconBenchItem]] = {s: [] for s in range(1, 6)}
        for item in self._items:
            result[item.stratum].append(item)
        return result

    def stratum_counts(self) -> dict[int, int]:
        return {s: len(items) for s, items in self.by_stratum().items()}

    def __len__(self) -> int:
        return len(self._items)

    def __iter__(self):
        return iter(self._items)

    def __getitem__(self, idx):
        return self._items[idx]
