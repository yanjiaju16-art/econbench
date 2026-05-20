"""
Diagnostic Metrics
==================
Implements the three evaluation metrics from Section 4.3:

  1. Stratum-level accuracy
  2. Reasoning Validity Rate (RVR)  — economist-annotated CoT quality
  3. Equilibrium Coherence Score (ECS) — for Strata 4–5

Also implements:
  - CoT overconfidence paradox analysis (Section 5.2)
  - Stratified performance tables (Tables 1 and 2)
"""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from .evaluation import ModelResponse
from .taxonomy import Stratum

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Annotation schema for RVR
# ---------------------------------------------------------------------------

@dataclass
class ReasoningAnnotation:
    """
    Economist annotation of a model's reasoning chain for RVR computation.

    Attributes
    ----------
    item_id:            EconBench item identifier.
    model_name:         Model whose output was annotated.
    cot:                Whether CoT was enabled.
    annotator_id:       Anonymized economist annotator.
    is_reasoning_valid: Whether the reasoning chain is economically valid,
                        independent of whether the final answer is correct.
    validity_score:     Granular validity rating (1–5 Likert).
    error_type:         If invalid, classify the error:
                        'invalid_mechanism', 'wrong_comparative_static',
                        'incorrect_equilibrium', 'institutional_misapplication',
                        'internally_inconsistent', 'correct_but_incomplete'.
    notes:              Free-text annotator notes.
    """
    item_id: str
    model_name: str
    cot: bool
    annotator_id: str
    is_reasoning_valid: bool
    validity_score: int        # 1–5
    error_type: str = ""
    notes: str = ""

    def validate(self) -> list[str]:
        errors = []
        if not (1 <= self.validity_score <= 5):
            errors.append(f"validity_score must be 1–5, got {self.validity_score}")
        valid_errors = {
            "", "invalid_mechanism", "wrong_comparative_static",
            "incorrect_equilibrium", "institutional_misapplication",
            "internally_inconsistent", "correct_but_incomplete",
        }
        if self.error_type not in valid_errors:
            errors.append(f"Unknown error_type: {self.error_type}")
        return errors


@dataclass
class EquilibriumAnnotation:
    """
    Economist annotation of model equilibrium conditions for ECS computation.
    Applicable to Strata 4–5 only.
    """
    item_id: str
    model_name: str
    annotator_id: str
    conditions_internally_consistent: bool
    comparative_statics_correct: bool  # All signs correctly identified
    n_conditions_stated: int
    n_conditions_correct: int
    notes: str = ""

    @property
    def coherence_score(self) -> float:
        """Proportion of stated equilibrium conditions that are correct."""
        if self.n_conditions_stated == 0:
            return 0.0
        return self.n_conditions_correct / self.n_conditions_stated


# ---------------------------------------------------------------------------
# Accuracy metrics
# ---------------------------------------------------------------------------

@dataclass
class StratumAccuracy:
    stratum: int
    n_items: int
    n_correct: int
    accuracy: float
    accuracy_no_cot: float
    accuracy_cot: float
    delta_cot: float           # accuracy_cot - accuracy_no_cot


@dataclass
class ModelResult:
    """Aggregated results for one model under one evaluation condition."""
    model_name: str
    shot_mode: str
    cot: bool
    stratum_accuracies: dict[int, float] = field(default_factory=dict)
    overall_accuracy: float = 0.0
    rvr_by_stratum: dict[int, float] = field(default_factory=dict)
    ecs_by_stratum: dict[int, float] = field(default_factory=dict)
    n_responses: int = 0

    def to_dict(self) -> dict:
        return {
            "model_name": self.model_name,
            "shot_mode": self.shot_mode,
            "cot": self.cot,
            "stratum_accuracies": self.stratum_accuracies,
            "overall_accuracy": self.overall_accuracy,
            "rvr_by_stratum": self.rvr_by_stratum,
            "ecs_by_stratum": self.ecs_by_stratum,
            "n_responses": self.n_responses,
        }


def compute_stratum_accuracy(responses: list[ModelResponse]) -> dict[int, float]:
    """
    Compute per-stratum accuracy from a list of model responses.
    Only MCQ items (with is_correct populated) are included.
    """
    by_stratum: dict[int, list[bool]] = defaultdict(list)
    for r in responses:
        if r.is_correct is not None:
            by_stratum[r.stratum].append(r.is_correct)

    return {
        s: round(np.mean(correct) * 100, 1)
        for s, correct in sorted(by_stratum.items())
        if correct
    }


def compute_overall_accuracy(responses: list[ModelResponse]) -> float:
    correct = [r.is_correct for r in responses if r.is_correct is not None]
    return round(np.mean(correct) * 100, 1) if correct else 0.0


# ---------------------------------------------------------------------------
# Reasoning Validity Rate (RVR)
# ---------------------------------------------------------------------------

def compute_rvr(
    annotations: list[ReasoningAnnotation],
    by_stratum: bool = True,
) -> dict[int, float] | float:
    """
    Compute Reasoning Validity Rate (Section 4.3).

    RVR = proportion of annotated CoT outputs judged economically valid,
    independent of whether the final answer is correct.

    Parameters
    ----------
    annotations:  ReasoningAnnotation objects from economist review.
    by_stratum:   If True, return dict {stratum: RVR}; else return overall float.
    """
    if not by_stratum:
        if not annotations:
            return 0.0
        return round(np.mean([a.is_reasoning_valid for a in annotations]) * 100, 1)

    by_s: dict[int, list[bool]] = defaultdict(list)
    for ann in annotations:
        # Stratum must be retrieved from item lookup; stored in metadata
        stratum = ann.__dict__.get("stratum", 0)
        if stratum:
            by_s[stratum].append(ann.is_reasoning_valid)

    return {
        s: round(np.mean(valid) * 100, 1)
        for s, valid in sorted(by_s.items())
        if valid
    }


def compute_rvr_from_responses_and_annotations(
    responses: list[ModelResponse],
    annotations: list[ReasoningAnnotation],
) -> dict[int, float]:
    """
    Join responses and annotations on item_id to compute stratum-level RVR.
    """
    ann_map = {(a.item_id, a.model_name): a for a in annotations}
    by_stratum: dict[int, list[bool]] = defaultdict(list)

    for r in responses:
        if not r.cot:
            continue
        key = (r.item_id, r.model_name)
        ann = ann_map.get(key)
        if ann:
            by_stratum[r.stratum].append(ann.is_reasoning_valid)

    return {
        s: round(np.mean(valid) * 100, 1)
        for s, valid in sorted(by_stratum.items())
        if valid
    }


# ---------------------------------------------------------------------------
# Equilibrium Coherence Score (ECS)
# ---------------------------------------------------------------------------

def compute_ecs(annotations: list[EquilibriumAnnotation]) -> dict[str, float]:
    """
    Compute Equilibrium Coherence Score (Section 4.3).

    ECS has two components:
      - internal_consistency: proportion of responses with internally
        consistent equilibrium conditions
      - comparative_statics: proportion of responses with correctly
        signed comparative statics

    Only applicable to Strata 4–5.
    """
    if not annotations:
        return {"internal_consistency": 0.0, "comparative_statics": 0.0, "coherence_score": 0.0}

    internal = np.mean([a.conditions_internally_consistent for a in annotations])
    comparative = np.mean([a.comparative_statics_correct for a in annotations])
    coherence = np.mean([a.coherence_score for a in annotations])

    return {
        "internal_consistency": round(internal * 100, 1),
        "comparative_statics": round(comparative * 100, 1),
        "coherence_score": round(coherence * 100, 1),
    }


# ---------------------------------------------------------------------------
# CoT overconfidence paradox (Section 5.2, Table 2)
# ---------------------------------------------------------------------------

@dataclass
class CoTParadoxResult:
    """
    Documents the CoT overconfidence paradox at Stratum 5.

    At S5, CoT prompting reduces both accuracy and RVR, meaning models
    construct more economically invalid arguments under CoT.
    """
    stratum: int
    accuracy_no_cot: float
    accuracy_cot: float
    delta_accuracy: float       # positive = CoT helps; negative = CoT hurts
    rvr_no_cot: float
    rvr_cot: float
    delta_rvr: float
    paradox_detected: bool      # True when delta_accuracy < 0 and delta_rvr < 0

    def summary(self) -> str:
        direction = "PARADOX DETECTED" if self.paradox_detected else "No paradox"
        return (
            f"S{self.stratum} | {direction} | "
            f"Δacc={self.delta_accuracy:+.1f}pp | "
            f"ΔRVR={self.delta_rvr:+.1f}pp"
        )


def analyze_cot_paradox(
    responses_no_cot: list[ModelResponse],
    responses_cot: list[ModelResponse],
    annotations_no_cot: list[ReasoningAnnotation],
    annotations_cot: list[ReasoningAnnotation],
) -> list[CoTParadoxResult]:
    """
    Compute CoT paradox statistics across all strata (Table 2).

    Parameters
    ----------
    responses_no_cot:    Model responses without CoT.
    responses_cot:       Model responses with CoT.
    annotations_no_cot:  Reasoning annotations for no-CoT responses.
    annotations_cot:     Reasoning annotations for CoT responses.
    """
    acc_no_cot = compute_stratum_accuracy(responses_no_cot)
    acc_cot = compute_stratum_accuracy(responses_cot)
    rvr_no_cot = compute_rvr_from_responses_and_annotations(responses_no_cot, annotations_no_cot)
    rvr_cot = compute_rvr_from_responses_and_annotations(responses_cot, annotations_cot)

    results = []
    all_strata = sorted(set(acc_no_cot) | set(acc_cot))

    for s in all_strata:
        a_no = acc_no_cot.get(s, 0.0)
        a_co = acc_cot.get(s, 0.0)
        r_no = rvr_no_cot.get(s, 0.0)
        r_co = rvr_cot.get(s, 0.0)
        d_acc = a_co - a_no
        d_rvr = r_co - r_no

        result = CoTParadoxResult(
            stratum=s,
            accuracy_no_cot=a_no,
            accuracy_cot=a_co,
            delta_accuracy=round(d_acc, 1),
            rvr_no_cot=r_no,
            rvr_cot=r_co,
            delta_rvr=round(d_rvr, 1),
            paradox_detected=(d_acc < 0 and d_rvr < 0),
        )
        results.append(result)
        logger.info(result.summary())

    return results


# ---------------------------------------------------------------------------
# Table generation (Tables 1 and 2)
# ---------------------------------------------------------------------------

def format_table1(model_results: list[ModelResult], human_baselines: list[dict]) -> str:
    """
    Format Table 1: EconBench Accuracy by Reasoning Stratum.

    Parameters
    ----------
    model_results:    List of ModelResult objects.
    human_baselines:  List of dicts with keys: name, s1–s5 accuracy, overall.
    """
    header = f"{'Model/Baseline':<40} {'S1':>6} {'S2':>6} {'S3':>6} {'S4':>6} {'S5':>6} {'Overall':>8}"
    sep = "-" * len(header)
    rows = [header, sep]

    for baseline in human_baselines:
        row = f"{baseline['name']:<40}"
        for s in range(1, 6):
            row += f" {baseline.get(f's{s}', '—'):>6}"
        row += f" {baseline.get('overall', '—'):>8}"
        rows.append(row)

    rows.append(sep)

    for r in model_results:
        label = f"{r.model_name} ({'CoT' if r.cot else 'no-CoT'}, {r.shot_mode})"
        row = f"{label:<40}"
        for s in range(1, 6):
            val = r.stratum_accuracies.get(s, "—")
            row += f" {val:>6}"
        row += f" {r.overall_accuracy:>8}"
        rows.append(row)

    return "\n".join(rows)


def format_table2(paradox_results: list[CoTParadoxResult], model_name: str) -> str:
    """
    Format Table 2: Effect of CoT Prompting on Accuracy and RVR.
    """
    header = (
        f"{'Stratum':<10} {'Acc (no-CoT)':>14} {'Acc (CoT)':>10} {'ΔAcc':>6} "
        f"{'RVR (no-CoT)':>14} {'RVR (CoT)':>10} {'ΔRVR':>6} {'Paradox':>8}"
    )
    sep = "-" * len(header)
    rows = [f"Table 2: CoT Effect — {model_name}", header, sep]

    for r in paradox_results:
        paradox_str = "⚠ YES" if r.paradox_detected else "no"
        row = (
            f"{'S' + str(r.stratum):<10} {r.accuracy_no_cot:>14.1f} {r.accuracy_cot:>10.1f} "
            f"{r.delta_accuracy:>+6.1f} {r.rvr_no_cot:>14.1f} {r.rvr_cot:>10.1f} "
            f"{r.delta_rvr:>+6.1f} {paradox_str:>8}"
        )
        rows.append(row)

    return "\n".join(rows)


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------

def save_responses(responses: list[ModelResponse], path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for r in responses:
            fh.write(json.dumps(r.to_dict()) + "\n")
    logger.info("Saved %d responses to %s", len(responses), path)


def load_responses(path: str | Path) -> list[ModelResponse]:
    responses = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            d = json.loads(line.strip())
            responses.append(ModelResponse(**{
                k: v for k, v in d.items()
                if k in ModelResponse.__dataclass_fields__
            }))
    return responses
