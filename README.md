# EconBench: Hierarchical Evaluation for Economic Reasoning in LLMs

Official implementation of:

> **EconBench: Rethinking Evaluation for Economic Reasoning in Large Language Models Beyond Benchmark Saturation**  
> Anonymous Authors

---

## Overview

Frontier LLMs now exceed 85% accuracy on existing economics and finance benchmarks (FLARE, FinQA, MMLU economics), yet practitioners cannot determine whether this reflects genuine economic reasoning or sophisticated pattern matching against memorized content. EconBench addresses this by organizing 4,200 expert-curated items into a five-stratum taxonomy of increasing cognitive demand, constructed through a three-stage anti-memorization protocol that preserves causal structure while displacing surface-level answers.

### Key findings

| Model | S1 | S2 | S3 | S4 | S5 | Overall |
|---|---|---|---|---|---|---|
| Expert Economists | 97.2 | 93.4 | 88.1 | 86.3 | **84.7** | 89.9 |
| GPT-4o (CoT, 4-shot) | 91.4 | 84.7 | 73.2 | 61.8 | 51.3 | 72.5 |
| Claude 3.5 Sonnet (CoT) | 89.6 | 82.3 | 70.1 | 58.4 | 47.9 | 69.7 |
| FinLLM-70B (CoT) | 85.7 | 76.2 | 54.3 | 38.9 | 27.4 | 56.5 |
| BloombergGPT (CoT) | 81.3 | 69.4 | 47.1 | 31.6 | 19.8 | 49.8 |

**CoT overconfidence paradox**: At Stratum 5, CoT prompting *reduces* GPT-4o's accuracy (−2.5pp) and Reasoning Validity Rate (−5.4pp), producing more economically invalid arguments with higher fluency and internal consistency.

---

## Repository structure

```
econbench/
├── econbench/
│   ├── __init__.py             # Package exports
│   ├── taxonomy.py             # Five-stratum taxonomy, item and dataset structures
│   ├── evaluation.py           # Prompt construction, model evaluation, response parsing
│   ├── metrics.py              # Accuracy, RVR, ECS, CoT paradox analysis, Table generation
│   └── item_construction.py    # Three-stage anti-memorization pipeline
├── scripts/
│   ├── run_evaluation.py       # Full multi-model benchmark runner (Table 1)
│   ├── analyze_cot_paradox.py  # CoT overconfidence analysis (Table 2)
│   └── construct_items.py      # Item construction from seed scenarios
├── tests/
│   └── test_econbench.py       # Unit and integration tests
├── data/
│   └── items/                  # EconBench item JSONL files (see Data section)
└── configs/
```

---

## Installation

```bash
git clone https://github.com/YOUR_USERNAME/econbench.git
cd econbench
pip install -e ".[dev]"
```

```bash
export OPENAI_API_KEY="sk-..."
export ANTHROPIC_API_KEY="sk-ant-..."
```

---

## Quickstart

### Evaluate a model on EconBench

```python
from openai import OpenAI
from econbench import EconBenchDataset, EconBenchEvaluator, compute_stratum_accuracy

client = OpenAI()
dataset = EconBenchDataset.from_jsonl("data/items/econbench_v1.jsonl")

evaluator = EconBenchEvaluator(client=client, model="gpt-4o")

# Evaluate with CoT on Stratum 5
s5_items = list(dataset.filter(strata=[5]))
responses = evaluator.evaluate_dataset(s5_items, use_cot=True)

acc = compute_stratum_accuracy(responses)
print(f"S5 accuracy: {acc[5]:.1f}%")
```

### Run the full benchmark

```bash
python scripts/run_evaluation.py \
    --items      data/items/econbench_v1.jsonl \
    --output-dir results/ \
    --models     gpt-4o claude-3-5-sonnet-20241022 \
    --strata     1 2 3 4 5
```

### Analyze the CoT overconfidence paradox

```bash
python scripts/analyze_cot_paradox.py \
    --responses-dir results/ \
    --annotations   data/annotations/rvr_annotations.jsonl \
    --model         gpt-4o \
    --output        results/cot_paradox.json
```

### Run the item construction pipeline

```bash
python scripts/construct_items.py \
    --seeds        data/seeds/economist_seeds.jsonl \
    --output-dir   data/items/ \
    --perturbation combined \
    --n-per-seed   2
```

---

## EconBench taxonomy

| Stratum | Label | Description | Memorization risk |
|---|---|---|---|
| S1 | Definitional Recall | Identify definitions, properties, classifications | High |
| S2 | Conceptual Application | Apply a single principle to predict an outcome | Moderate |
| S3 | Multi-Step Causal Inference | Trace causal chains through ≥2 mechanisms | Low |
| S4 | Equilibrium Analysis Under Uncertainty | Identify equilibria, comparative statics, multiple equilibria | Very low |
| S5 | Institutional-Context-Dependent Reasoning | Apply principles modulated by institutional context | Very low |

---

## Anti-memorization protocol

EconBench items are constructed through three stages:

**Stage 1 — Seed filtering**: Seed scenarios are drawn from textbooks and filtered against the Dolma web corpus to exclude scenarios with verbatim web presence.

**Stage 2 — Structural perturbation**: Expert economists reformulate each seed by changing market actors, goods, numerical parameters, or institutional setting while preserving the underlying causal mechanism. Perturbation types: `actor`, `good`, `parameter`, `institutional`, `temporal`, `combined`.

**Stage 3 — Answer-displacement verification**: A separate economist panel verifies that the correct answer to the perturbed item differs from the original, ensuring the perturbation would defeat memorized responses.

---

## Diagnostic metrics

**Reasoning Validity Rate (RVR)**: Proportion of economist-annotated CoT outputs judged economically valid, independent of final answer correctness. Enables detection of correct-answer-through-invalid-reasoning and (at S5) invalid-reasoning-despite-CoT.

**Equilibrium Coherence Score (ECS)**: For S4–S5, assesses whether stated equilibrium conditions are internally consistent and whether comparative statics are correctly signed.

---

## Data

The full 4,200-item benchmark and RVR annotations are released under CC-BY 4.0. Item files are available at [link to be added upon publication].

**Item JSONL format**:
```json
{
  "item_id": "S3_MICRO_0042",
  "stratum": 3,
  "domain": "microeconomics",
  "question": "...",
  "answer_choices": {"A": "...", "B": "...", "C": "...", "D": "..."},
  "correct_answer": "B",
  "distractor_chains": ["...", "..."],
  "economist_reasoning": "...",
  "perturbation_type": "combined",
  "equilibrium_conditions": []
}
```

---

## Testing

```bash
pytest tests/ -v --cov=econbench --cov-report=term-missing
```

---

## Citation

```bibtex
@article{econbench2024,
  title   = {EconBench: Rethinking Evaluation for Economic Reasoning in
             Large Language Models Beyond Benchmark Saturation},
  author  = {Anonymous Authors},
  year    = {2024},
  note    = {Under review}
}
```

---

## License

Code: MIT License.  
Benchmark data and annotations: CC-BY 4.0.
