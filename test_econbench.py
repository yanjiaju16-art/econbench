"""
EconBench Test Suite
====================
Run with: pytest tests/ -v
"""

import json
import math
import textwrap
from unittest.mock import MagicMock, patch

import pytest

from econbench.taxonomy import (
    Stratum,
    EconBenchItem,
    EconBenchDataset,
    ECONOMIC_DOMAINS,
)
from econbench.evaluation import (
    build_prompt,
    extract_answer,
    extract_reasoning,
    extract_equilibrium_conditions,
    ModelResponse,
    EconBenchEvaluator,
)
from econbench.metrics import (
    compute_stratum_accuracy,
    compute_overall_accuracy,
    analyze_cot_paradox,
    CoTParadoxResult,
    ReasoningAnnotation,
    format_table2,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def make_item(
    stratum: int = 2,
    domain: str = "microeconomics",
    is_mcq: bool = True,
) -> EconBenchItem:
    choices = {"A": "Price rises", "B": "Price falls", "C": "No change", "D": "Cannot determine"} if is_mcq else {}
    return EconBenchItem(
        item_id=f"S{stratum}_MICRO_0001",
        stratum=stratum,
        domain=domain,
        question="A price floor is set above the equilibrium price in the rental housing market. "
                 "What is the most likely direct effect on housing availability?",
        answer_choices=choices,
        correct_answer="B" if is_mcq else "Housing availability decreases due to excess demand.",
        economist_reasoning=(
            "A price floor above equilibrium creates a binding constraint. "
            "Quantity demanded exceeds quantity supplied at the floor price, "
            "resulting in a shortage — reduced housing availability."
        ),
    )


def make_response(
    item_id: str = "S2_MICRO_0001",
    stratum: int = 2,
    extracted_answer: str = "B",
    is_correct: bool = True,
    cot: bool = False,
    reasoning: str = "",
) -> ModelResponse:
    return ModelResponse(
        item_id=item_id,
        stratum=stratum,
        model_name="gpt-4o",
        shot_mode="zero_shot",
        cot=cot,
        raw_output=f"<answer>{extracted_answer}</answer>",
        extracted_answer=extracted_answer,
        reasoning_chain=reasoning,
        equilibrium_conditions=[],
        is_correct=is_correct,
    )


def make_annotation(
    item_id: str = "S2_MICRO_0001",
    cot: bool = True,
    is_valid: bool = True,
    stratum: int = 2,
) -> ReasoningAnnotation:
    ann = ReasoningAnnotation(
        item_id=item_id,
        model_name="gpt-4o",
        cot=cot,
        annotator_id="ECON_01",
        is_reasoning_valid=is_valid,
        validity_score=4 if is_valid else 2,
    )
    ann.__dict__["stratum"] = stratum
    return ann


# ---------------------------------------------------------------------------
# taxonomy.py tests
# ---------------------------------------------------------------------------

class TestStratum:

    def test_all_strata_have_labels(self):
        for s in Stratum:
            assert s.label
            assert s.description
            assert s.memorization_risk

    def test_stratum_ordering(self):
        assert Stratum.S1_DEFINITIONAL_RECALL < Stratum.S5_INSTITUTIONAL_CONTEXT

    def test_s1_high_memorization_risk(self):
        assert Stratum.S1_DEFINITIONAL_RECALL.memorization_risk == "high"

    def test_s5_low_memorization_risk(self):
        assert Stratum.S5_INSTITUTIONAL_CONTEXT.memorization_risk == "very_low"


class TestEconBenchItem:

    def test_valid_item_constructs(self):
        item = make_item()
        assert item.item_id == "S2_MICRO_0001"
        assert item.is_mcq is True

    def test_invalid_stratum_raises(self):
        with pytest.raises(ValueError, match="stratum must be 1–5"):
            EconBenchItem(
                item_id="X", stratum=6, domain="microeconomics",
                question="Q", answer_choices={}, correct_answer="A",
            )

    def test_invalid_domain_raises(self):
        with pytest.raises(ValueError, match="Unknown domain"):
            EconBenchItem(
                item_id="X", stratum=2, domain="not_a_real_domain",
                question="Q", answer_choices={}, correct_answer="A",
            )

    def test_open_ended_item_not_mcq(self):
        item = make_item(is_mcq=False)
        assert item.is_mcq is False

    def test_format_prompt_includes_choices(self):
        item = make_item()
        prompt = item.format_prompt()
        assert "A." in prompt
        assert "B." in prompt

    def test_format_prompt_no_choices(self):
        item = make_item(is_mcq=False)
        prompt = item.format_prompt()
        assert "A." not in prompt

    def test_round_trip_serialization(self):
        item = make_item()
        d = item.to_dict()
        item2 = EconBenchItem.from_dict(d)
        assert item2.item_id == item.item_id
        assert item2.stratum == item.stratum
        assert item2.correct_answer == item.correct_answer

    def test_stratum_enum_property(self):
        item = make_item(stratum=3)
        assert item.stratum_enum == Stratum.S3_MULTI_STEP_CAUSAL


class TestEconBenchDataset:

    def _make_dataset(self) -> EconBenchDataset:
        items = [make_item(stratum=s) for s in [1, 1, 2, 2, 3, 4, 5]]
        return EconBenchDataset(items)

    def test_len(self):
        ds = self._make_dataset()
        assert len(ds) == 7

    def test_filter_by_stratum(self):
        ds = self._make_dataset()
        filtered = ds.filter(strata=[1, 2])
        assert len(filtered) == 4

    def test_by_stratum_keys(self):
        ds = self._make_dataset()
        by_s = ds.by_stratum()
        assert set(by_s.keys()) == {1, 2, 3, 4, 5}

    def test_stratum_counts(self):
        ds = self._make_dataset()
        counts = ds.stratum_counts()
        assert counts[1] == 2
        assert counts[5] == 1

    def test_filter_mcq_only(self):
        items = [make_item(is_mcq=True), make_item(is_mcq=False)]
        ds = EconBenchDataset(items)
        filtered = ds.filter(mcq_only=True)
        assert len(filtered) == 1


# ---------------------------------------------------------------------------
# evaluation.py tests
# ---------------------------------------------------------------------------

class TestBuildPrompt:

    def test_cot_instruction_included(self):
        item = make_item()
        messages = build_prompt(item, use_cot=True)
        user_content = messages[-1]["content"]
        assert "step by step" in user_content.lower() or "reasoning" in user_content.lower()

    def test_no_cot_instruction_excluded(self):
        item = make_item()
        messages = build_prompt(item, use_cot=False)
        user_content = messages[-1]["content"]
        assert "step by step" not in user_content.lower()

    def test_few_shot_examples_prepended(self):
        item = make_item()
        examples = [("Question A?", "Answer A."), ("Question B?", "Answer B.")]
        messages = build_prompt(item, few_shot_examples=examples)
        # System + 2 user + 2 assistant + 1 target user = 6
        assert len(messages) == 6

    def test_equilibrium_instruction_for_s4_cot(self):
        item = make_item(stratum=4)
        messages = build_prompt(item, use_cot=True)
        user_content = messages[-1]["content"]
        assert "equilibrium" in user_content.lower()

    def test_institutional_instruction_for_s5_cot(self):
        item = make_item(stratum=5)
        messages = build_prompt(item, use_cot=True)
        user_content = messages[-1]["content"]
        assert "institutional" in user_content.lower()


class TestExtractAnswer:

    def test_tagged_mcq_extraction(self):
        item = make_item()
        text = "The correct answer is <answer>B</answer>."
        assert extract_answer(text, item) == "B"

    def test_standalone_letter_fallback(self):
        item = make_item()
        text = "After careful analysis, the answer is B."
        assert extract_answer(text, item) == "B"

    def test_reasoning_then_answer(self):
        item = make_item()
        text = "The price floor creates excess demand. <answer>B</answer>"
        assert extract_answer(text, item) == "B"

    def test_open_ended_returns_full_text(self):
        item = make_item(is_mcq=False)
        text = "<answer>Housing availability decreases due to excess demand.</answer>"
        assert "Housing availability" in extract_answer(text, item)


class TestExtractReasoning:

    def test_tagged_reasoning_extracted(self):
        text = "<reasoning>Price floor creates shortage.</reasoning><answer>B</answer>"
        assert extract_reasoning(text) == "Price floor creates shortage."

    def test_pre_answer_text_as_reasoning(self):
        text = "Price floor creates shortage.\n<answer>B</answer>"
        reasoning = extract_reasoning(text)
        assert "shortage" in reasoning

    def test_empty_when_no_reasoning(self):
        text = "B"
        assert extract_reasoning(text) == ""


class TestExtractEquilibriumConditions:

    def test_tagged_conditions_extracted(self):
        text = "<equilibrium>1. MC = MR\n2. P = AC in long run</equilibrium>"
        conditions = extract_equilibrium_conditions(text)
        assert len(conditions) >= 1

    def test_empty_when_no_tag(self):
        text = "The equilibrium is at MC = MR, generally."
        conditions = extract_equilibrium_conditions(text)
        assert conditions == []


class TestEconBenchEvaluator:

    def _make_evaluator(self, answer: str = "B") -> EconBenchEvaluator:
        mock_client = MagicMock()
        mock_completion = MagicMock()
        mock_completion.choices[0].message.content = f"<answer>{answer}</answer>"
        mock_completion.usage.total_tokens = 50
        mock_client.chat.completions.create.return_value = mock_completion
        return EconBenchEvaluator(client=mock_client, model="gpt-4o")

    def test_correct_answer_detected(self):
        evaluator = self._make_evaluator(answer="B")
        item = make_item()  # correct_answer = "B"
        response = evaluator.evaluate_item(item, use_cot=False)
        assert response.is_correct is True

    def test_incorrect_answer_detected(self):
        evaluator = self._make_evaluator(answer="A")
        item = make_item()
        response = evaluator.evaluate_item(item)
        assert response.is_correct is False

    def test_response_has_stratum(self):
        evaluator = self._make_evaluator()
        item = make_item(stratum=3)
        response = evaluator.evaluate_item(item)
        assert response.stratum == 3

    def test_model_name_stored(self):
        evaluator = self._make_evaluator()
        item = make_item()
        response = evaluator.evaluate_item(item)
        assert response.model_name == "gpt-4o"


# ---------------------------------------------------------------------------
# metrics.py tests
# ---------------------------------------------------------------------------

class TestComputeAccuracy:

    def _make_responses(self, results: list[tuple[int, bool]]) -> list[ModelResponse]:
        return [
            make_response(
                item_id=f"S{s}_ITEM_{i}",
                stratum=s,
                is_correct=correct,
            )
            for i, (s, correct) in enumerate(results)
        ]

    def test_full_accuracy(self):
        responses = self._make_responses([(2, True), (2, True), (3, True)])
        acc = compute_stratum_accuracy(responses)
        assert acc[2] == 100.0
        assert acc[3] == 100.0

    def test_partial_accuracy(self):
        responses = self._make_responses([(2, True), (2, False), (2, True), (2, False)])
        acc = compute_stratum_accuracy(responses)
        assert acc[2] == 50.0

    def test_overall_accuracy(self):
        responses = self._make_responses([(1, True), (2, False), (3, True)])
        overall = compute_overall_accuracy(responses)
        assert overall == pytest.approx(66.7, abs=0.1)

    def test_empty_responses(self):
        assert compute_overall_accuracy([]) == 0.0


class TestReasoningAnnotation:

    def test_valid_annotation(self):
        ann = make_annotation()
        assert ann.validate() == []

    def test_invalid_validity_score(self):
        ann = make_annotation()
        ann.validity_score = 6
        errors = ann.validate()
        assert any("validity_score" in e for e in errors)

    def test_invalid_error_type(self):
        ann = make_annotation()
        ann.error_type = "not_a_real_error"
        errors = ann.validate()
        assert any("error_type" in e for e in errors)


class TestCoTParadox:

    def _make_paradox_result(self, stratum: int, d_acc: float, d_rvr: float) -> CoTParadoxResult:
        return CoTParadoxResult(
            stratum=stratum,
            accuracy_no_cot=60.0,
            accuracy_cot=60.0 + d_acc,
            delta_accuracy=d_acc,
            rvr_no_cot=55.0,
            rvr_cot=55.0 + d_rvr,
            delta_rvr=d_rvr,
            paradox_detected=(d_acc < 0 and d_rvr < 0),
        )

    def test_paradox_detected_s5(self):
        result = self._make_paradox_result(stratum=5, d_acc=-2.5, d_rvr=-5.4)
        assert result.paradox_detected is True

    def test_no_paradox_s3(self):
        result = self._make_paradox_result(stratum=3, d_acc=+7.5, d_rvr=+13.4)
        assert result.paradox_detected is False

    def test_format_table2_runs(self):
        results = [
            self._make_paradox_result(s, d_acc, d_rvr)
            for s, d_acc, d_rvr in [(1, 1.1, 0), (2, 3.3, 7.1), (3, 7.5, 13.4),
                                      (4, 7.6, 12.6), (5, -2.5, -5.4)]
        ]
        table = format_table2(results, "gpt-4o")
        assert "gpt-4o" in table
        assert "S5" in table
        assert "YES" in table
