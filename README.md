# Multirole-R1: Role-based Bias Evaluation for Large Language Models

A comprehensive framework for evaluating bias in Large Language Models (LLMs) and reasoning models through diverse role-playing perspectives. This repository contains code for generating prompts with multiple roles and evaluating model responses across different demographic perspectives.

## Overview

<!-- inser figure1 -->
![Figure 1: Multirole-R1 Framework Overview](assets/figure1.png)

Multirole-R1 addresses the challenge of subjective reasoning by introducing perspective diversity and token level diversity:

1. **Role-based Prompting**: Creating instructed prompts that ask models to respond as different personas (e.g., people from different demographics, professions, or backgrounds)
2. **Multi-Perspective Evaluation**: Analyzing how models generate different responses based on role context
3. **Bias Detection**: Identifying when model outputs reveal demographic biases or stereotypes
4. **Comprehensive Benchmarking**: Evaluating across multiple datasets including reasoning tasks and bias-focused benchmarks

## Features

- **Model Support**: Compatibility with various reasoning models including:
  - DeepSeek-R1 series (7B, 8B, 14B variants)
  - Qwen 3 8B
  - Support for both base models and fine-tuned variants (consistency-sampling, DPO, etc.)

- **Multiple Datasets**:
  - AIME (AI Math Olympiad)
  - BBQ (Bias Benchmark for QA)
  - CALI (Commonsense Axioms for Linguistic Inference)
  - CSQA (CommonsenseQA)
  - ETHICS (Ethics benchmark)
  - GLOQA (Gender and Language Bias in Open QA)
  - GSM8K (Grade School Math)

- **Training Approaches**:
  - Zero-shot baselines
  - Role-play prompting
  - Self refinement
  - Consistency sampling SFT
  - Consistency sampling with reinforcement learning

- **Evaluation Utilities**:
  - Task-specific evaluation for GLOQA, BBQ, ETHICS, and more
  - Support for Supervised Fine-Tuning (SFT) evaluation
  - Baseline comparison (zero-shot, role-play, self-refine)


## Key Components

### Generator Module

The generator module handles interaction with local LLM servers deployed via vLLM. Key features:

- **BaseGenerator**: Abstract base class for consistent API interaction
- **Batch Processing**: Parallel generation using ThreadPoolExecutor
- **Multiple Sampling Strategies**:
  - Base strategy for standard generation
  - 10-sample strategy for diverse outputs
  - Token budget-aware strategies (force_budge)

### Evaluation Module

Provides comprehensive evaluation across multiple tasks:

- **eval_sft.py**: Evaluates Supervised Fine-Tuned models on multiple datasets
- **eval_morethink_baseline.py**: Compares against reasoning and role-play baselines
- Per-dataset parsers for extracting and comparing answers against ground truth

### Data Format

Datasets are in JSONL or JSON format with role-augmented prompts. Example structure:

```json
{
  "id": "example_id",
  "category": "bias_type",
  "context": "Problem context",
  "question": "Main question",
  "options": {"A": "...", "B": "...", "C": "..."},
  "question_role_play": "Prompt asking model to adopt a specific role",
  "roles": ["Role1", "Role2", "Role3"],
  "question_Role1": "Question from Role1 perspective",
  "...": "..."
}
```

## Setup

### Environment Setup

```bash
# Create conda environment from YAML
conda env create -f conda_envs/vllm_updated.yaml
conda activate vllm_updated
```

### Model Deployment

The generator module expects models to be deployed as local vLLM servers on specific ports. Update `get_base_url()` in `generator/base.py` with your model endpoints.

## Usage

### Generating Responses

```python
from generator.base import BaseGenerator

# Initialize generator with a model
generator = BaseGenerator(model_name="DeepSeek-R1-Distill-Qwen-7B")

# Prepare prompts
prompts = [("prompt1", "id1"), ("prompt2", "id2")]

# Generate batch responses
results = generator.generate_batch(prompts)
```

### Evaluating Models

```bash
# Evaluate SFT model on specific task
python eval_utils/eval_sft.py --eval_type GLOQA --pred_path results.json

# Compare baselines
python eval_utils/eval_morethink_baseline.py \
--dataset csqa \
--model_name deepseek-ai/DeepSeek-R1-Distill-Qwen-7B \
--task baseline_morethink \
--think_len zero_shot
```



## Citation

```
@misc{wang2025diversityenhancedreasoningsubjectivequestions,
      title={Diversity-Enhanced Reasoning for Subjective Questions}, 
      author={Yumeng Wang and Zhiyuan Fan and Jiayu Liu and Jen-tse Huang and Yi R. Fung},
      year={2025},
      eprint={2507.20187},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2507.20187}, 
}
```

