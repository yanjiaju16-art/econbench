"""
Evaluation Prompting
====================
Implements the four evaluation conditions from Section 4.1:
  1. Zero-shot, no CoT
  2. Zero-shot, CoT
  3. 4-shot, no CoT
  4. 4-shot, CoT

And the structured output schema for extracting:
  - Final answer
  - Reasoning chain (for RVR annotation)
  - Stated equilibrium conditions (for ECS, S4–S5)
  - Model confidence
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field, asdict
from typing import Optional

from openai import OpenAI

from .taxonomy import EconBenchItem, Stratum

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are an expert economist evaluating economic reasoning problems.
Answer each question carefully, applying appropriate economic principles.
Your responses should demonstrate precise economic reasoning, not surface-level recall."""

COT_INSTRUCTION = """
Before giving your final answer, reason step by step through the economic mechanisms
involved. Clearly identify:
1. The relevant economic principle(s) or framework(s)
2. The causal chain or equilibrium logic
3. Any institutional context that modifies how the principle applies
4. Your final answer

Label your reasoning with <reasoning>...</reasoning> and your answer with <answer>...</answer>.
"""

NO_COT_INSTRUCTION = """
Provide your final answer directly.
Label your answer with <answer>...</answer>.
"""

EQUILIBRIUM_INSTRUCTION = """
For this equilibrium analysis question, additionally state:
- The equilibrium condition(s) you identify, labeled <equilibrium>...</equilibrium>
- Whether the equilibrium is unique or multiple equilibria exist
- The sign of all comparative statics you compute
"""

INSTITUTIONAL_INSTRUCTION = """
For this institutional-context question, clearly distinguish:
- The general economic principle that applies
- How institutional features modify or constrain the principle's application
- Which institutional context most closely approximates the theoretical benchmark and why
"""


def build_prompt(
    item: EconBenchItem,
    use_cot: bool = False,
    few_shot_examples: list[tuple[str, str]] | None = None,
) -> list[dict]:
    """
    Build the messages list for a single EconBench item evaluation.

    Parameters
    ----------
    item:               EconBenchItem to evaluate.
    use_cot:            Whether to append chain-of-thought instruction.
    few_shot_examples:  List of (user_prompt, assistant_response) pairs.
                        Paper uses 4-shot configuration (Section 4.1).

    Returns
    -------
    List of message dicts for the chat completions API.
    """
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    # Build task-specific instruction
    instruction = COT_INSTRUCTION if use_cot else NO_COT_INSTRUCTION
    if item.stratum == Stratum.S4_EQUILIBRIUM_UNDER_UNCERTAINTY and use_cot:
        instruction += EQUILIBRIUM_INSTRUCTION
    elif item.stratum == Stratum.S5_INSTITUTIONAL_CONTEXT and use_cot:
        instruction += INSTITUTIONAL_INSTRUCTION

    # Few-shot examples
    for user_msg, assistant_msg in (few_shot_examples or []):
        messages.append({"role": "user", "content": user_msg})
        messages.append({"role": "assistant", "content": assistant_msg})

    # Target item
    user_content = f"{instruction.strip()}\n\n---\n\n{item.format_prompt()}"
    messages.append({"role": "user", "content": user_content})
    return messages


# ---------------------------------------------------------------------------
# Response parsing
# ---------------------------------------------------------------------------

def extract_answer(text: str, item: EconBenchItem) -> str:
    """
    Extract the model's final answer from its response.
    For MCQ: returns the letter label (A/B/C/D).
    For open-ended: returns the full answer text.
    """
    # Try tagged extraction first
    tag_match = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL | re.IGNORECASE)
    if tag_match:
        raw = tag_match.group(1).strip()
        if item.is_mcq:
            letter = re.search(r"\b([A-D])\b", raw)
            return letter.group(1) if letter else raw[:1].upper()
        return raw

    # MCQ fallback: find a standalone letter
    if item.is_mcq:
        choices = list(item.answer_choices.keys())
        pattern = r"\b(" + "|".join(choices) + r")\b"
        match = re.search(pattern, text)
        if match:
            return match.group(1)
        # Last resort: first letter of last non-empty line
        for line in reversed(text.strip().split("\n")):
            line = line.strip()
            if line and line[0] in choices:
                return line[0]

    return text.strip()


def extract_reasoning(text: str) -> str:
    """Extract the chain-of-thought reasoning block."""
    match = re.search(r"<reasoning>(.*?)</reasoning>", text, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    # If no tags, everything before <answer> is reasoning
    answer_idx = text.lower().find("<answer>")
    if answer_idx > 0:
        return text[:answer_idx].strip()
    return ""


def extract_equilibrium_conditions(text: str) -> list[str]:
    """Extract stated equilibrium conditions from S4/S5 responses."""
    match = re.search(r"<equilibrium>(.*?)</equilibrium>", text, re.DOTALL | re.IGNORECASE)
    if match:
        raw = match.group(1).strip()
        # Split on numbered list items or bullet points
        conditions = re.split(r"\n\s*[-•\d]+[\.\)]\s*", raw)
        return [c.strip() for c in conditions if c.strip()]
    return []


# ---------------------------------------------------------------------------
# Model response dataclass
# ---------------------------------------------------------------------------

@dataclass
class ModelResponse:
    item_id: str
    stratum: int
    model_name: str
    shot_mode: str        # "zero_shot" or "4_shot"
    cot: bool
    raw_output: str
    extracted_answer: str
    reasoning_chain: str
    equilibrium_conditions: list[str]
    is_correct: Optional[bool] = None
    latency_s: float = 0.0
    tokens_used: int = 0
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# Evaluator
# ---------------------------------------------------------------------------

class EconBenchEvaluator:
    """
    Runs EconBench evaluation across any OpenAI-compatible model.

    Implements the four evaluation conditions from Section 4.1:
      zero_shot/no_cot, zero_shot/cot, 4_shot/no_cot, 4_shot/cot

    Parameters
    ----------
    client:             openai.OpenAI (or compatible) client.
    model:              Model name string.
    few_shot_examples:  Pre-loaded 4-shot examples (user, assistant) pairs.
    temperature:        Sampling temperature (default 0 for determinism).
    max_tokens:         Maximum response tokens.
    """

    def __init__(
        self,
        client: OpenAI,
        model: str,
        few_shot_examples: list[tuple[str, str]] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> None:
        self.client = client
        self.model = model
        self.few_shot_examples = few_shot_examples or []
        self.temperature = temperature
        self.max_tokens = max_tokens

    def evaluate_item(
        self,
        item: EconBenchItem,
        use_cot: bool = False,
        use_few_shot: bool = False,
    ) -> ModelResponse:
        """
        Evaluate a single EconBench item under the specified condition.
        """
        examples = self.few_shot_examples if use_few_shot else []
        messages = build_prompt(item, use_cot=use_cot, few_shot_examples=examples)

        t0 = time.time()
        completion = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        latency = time.time() - t0

        raw = completion.choices[0].message.content or ""
        answer = extract_answer(raw, item)
        reasoning = extract_reasoning(raw) if use_cot else ""
        eq_conditions = (
            extract_equilibrium_conditions(raw)
            if item.stratum >= 4 and use_cot else []
        )

        is_correct = None
        if item.is_mcq and item.correct_answer:
            is_correct = answer.upper() == item.correct_answer.upper()

        return ModelResponse(
            item_id=item.item_id,
            stratum=item.stratum,
            model_name=self.model,
            shot_mode="4_shot" if use_few_shot else "zero_shot",
            cot=use_cot,
            raw_output=raw,
            extracted_answer=answer,
            reasoning_chain=reasoning,
            equilibrium_conditions=eq_conditions,
            is_correct=is_correct,
            latency_s=round(latency, 3),
            tokens_used=completion.usage.total_tokens if completion.usage else 0,
        )

    def evaluate_dataset(
        self,
        items: list[EconBenchItem],
        use_cot: bool = False,
        use_few_shot: bool = False,
        sleep_between: float = 0.3,
        max_items: int | None = None,
    ) -> list[ModelResponse]:
        """
        Evaluate a full list of EconBench items.

        Parameters
        ----------
        items:          Items to evaluate.
        use_cot:        Enable chain-of-thought prompting.
        use_few_shot:   Use 4-shot examples.
        sleep_between:  API rate-limiting pause.
        max_items:      Truncate for pilot runs.
        """
        items_to_eval = items[:max_items] if max_items else items
        responses = []

        for i, item in enumerate(items_to_eval):
            try:
                response = self.evaluate_item(item, use_cot=use_cot, use_few_shot=use_few_shot)
                responses.append(response)
                logger.debug(
                    "[%d/%d] %s | S%d | correct=%s",
                    i + 1, len(items_to_eval), item.item_id, item.stratum, response.is_correct,
                )
            except Exception as exc:
                logger.warning("Failed on item %s: %s", item.item_id, exc)
            time.sleep(sleep_between)

        return responses
