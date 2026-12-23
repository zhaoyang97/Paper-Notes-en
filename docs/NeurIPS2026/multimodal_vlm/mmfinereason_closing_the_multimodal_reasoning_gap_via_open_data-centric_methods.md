---
date: 2026-10-30
content_hash: 68af49ebaa95b3ac
description: '[NeurIPS 2026][Multimodal VLM][multimodal reasoning] This paper introduces
  MMFineReason, a large-scale open-source multimodal reasoning dataset (1.77M samples
  with 5.15B CoT tokens) distilled from Qwen3-VL-235B across a structured 3-stage
  pipeline; fine-tuning Qwen3-VL-Instruct yields the MMFineReason-2B/4B/8B model family
  that outperforms significantly larger reasoning models, uncovering a "less is more"
  phenomenon where a 7% difficulty-filtered subset matches full-corpus tr…'
tags:
- NeurIPS 2026
- Multimodal VLM
- multimodal reasoning
- data-centric methods
- chain-of-thought distillation
- difficulty-aware filtering
- vision-language models
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/mmfinereason_closing_the_multimodal_reasoning_gap_via_open_data-centric_methods/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/mmfinereason_closing_the_multimodal_reasoning_gap_via_open_data-centric_methods/) for clean math rendering, diagrams, and cross-venue search.

# MMFineReason: Closing the Multimodal Reasoning Gap via Open Data-Centric Methods

> **English edition / 英文版**  
> **Web**: [https://en.papernotes.org/NeurIPS2026/multimodal_vlm/mmfinereason_closing_the_multimodal_reasoning_gap_via_open_data-centric_methods/](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/mmfinereason_closing_the_multimodal_reasoning_gap_via_open_data-centric_methods/)  
> Editorial workflow: standardized glossary alignment → structural review → empirical audit.

**Conference**: NeurIPS 2026  
**arXiv**: [2601.21821](https://arxiv.org/abs/2601.21821)  
**OpenReview**: [https://openreview.net/forum?id=Z3ctdgrbBf](https://openreview.net/forum?id=Z3ctdgrbBf)  
**Code**: [https://github.com/OpenDataLab/MMFineReason](https://github.com/OpenDataLab/MMFineReason)  
**Area**: Multimodal VLM  
**Keywords**: multimodal reasoning, data-centric methods, chain-of-thought distillation, difficulty-aware filtering, vision-language models

## TL;DR
This paper introduces MMFineReason, a large-scale open-source multimodal reasoning dataset (1.77M samples with 5.15B CoT tokens) distilled from Qwen3-VL-235B across a structured 3-stage pipeline; fine-tuning Qwen3-VL-Instruct yields the MMFineReason-2B/4B/8B model family that outperforms significantly larger reasoning models, uncovering a "less is more" phenomenon where a 7% difficulty-filtered subset matches full-corpus training.

## Background & Motivation
Recent advancements in vision-language models (VLMs) have propelled major progress in visual perception and multimodal dialogue. Nonetheless, an enormous capability gap persists between leading open-source models and proprietary frontier systems (such as GPT-5 and Gemini 3) on complex multimodal analytical reasoning, particularly across advanced STEM diagrams, mathematical proofs, and visual logic puzzles. In the text-only domain, the data-centric paradigm popularized by DeepSeek-R1 and its distilled variants has clearly demonstrated that distilling high-quality, long-form chain-of-thought (CoT) trajectories from capable teacher models under rigorous verification provides the primary lever for closing the proprietary performance gap.

However, translating this success into the vision-language domain encounters severe structural bottlenecks. The first issue is severe domain imbalance: existing multimodal corpora are heavily skewed toward everyday natural images and document OCR, leaving challenging STEM diagrams and abstract logic puzzles exceedingly scarce due to intrinsic collection rarity and prohibitive human annotation costs. The second limitation is the pervasive heterogeneity and superficiality of multimodal reasoning supervision: existing open datasets lack unified, long-form, visually grounded reasoning traces, and their rationales remain fragmented and brief, failing to elicit System-2 deliberative thinking in downstream student models.

To eliminate this multimodal data gap without reliance on closed-source commercial APIs, the **core idea of this paper is to establish an open, reproducible three-stage data curation pipeline (standardized collection, four-phase CoT distillation via Qwen3-VL-235B, and multi-tier quality verification) that yields the 1.8M/5.1B-token MMFineReason dataset, and to exploit difficulty-aware proxy filtering to isolate an elite 7% subset (123K) that achieves full-dataset performance with extreme parameter and training efficiency**.

## Method

### Overall Architecture
The MMFineReason data engineering and model training pipeline is fully open and decoupled into three operational stages: data curation and standardization, structured reasoning distillation, and multi-stage quality verification coupled with two-stage model optimization. At the data foundation, raw multimodal datasets spanning mathematics, science, puzzles, and general visual perception are unified into a canonical schema with normalized English prompts and explicit thinking triggers. Next, the state-of-the-art open teacher model Qwen3-VL-235B-A22B-Thinking generates step-by-step reasoning rationales wrapped in `<think>...</think>` tags alongside conclusive `<answer>...</answer>` tags under a mandatory four-phase problem-solving framework. Subsequent filtering prunes formatting anomalies, repetitive n-grams, and hallucinated rationales that disagree with ground-truth labels, consolidating 1,770,926 verified instances. Finally, difficulty scoring with a lightweight proxy model extracts compact, high-yield subsets for supervised fine-tuning (SFT) and reinforcement learning (RL).

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Raw Multimodal Data Sources<br/>FineVision / MMR1 / BMMR / GameQA"] --> B["Data Cleaning & Schema Standardization<br/>Filter unrelated tasks / refine prompts / canonical schema"]
    B --> C["Four-Phase CoT Knowledge Distillation<br/>Qwen3-VL-235B generates grounded rationales and captions"]
    C --> D["Tri-Tier Quality Verification & Hallucination Removal<br/>Template and length check / n-gram deduplication / ground-truth check"]
    D --> E["Difficulty-Aware Filtering & Data Composition<br/>Compute pass rate via 4B proxy to isolate high-yield hard subsets"]
    E --> F["Two-Stage Model Post-Training Pipeline<br/>Packed-sequence SFT for reasoning / GSPO RL for generalization"]
```

### Key Designs

**1. Multimodal Data Sanitization and Canonical Schema Standardization**
To resolve dataset fragmentation and linguistic inconsistencies across open-source repositories, the framework executes systematic preprocessing. Non-English queries from sources like BMMR and Euclid30K are translated into English, while web links, problem index numbers, and corrupted formatting residues are scrubbed. Crucially, instructions that solicit shallow answers (e.g., "directly give the answer") are rewritten into explicit analytical directives (e.g., "provide your answer after careful reasoning") to guarantee that downstream distillation generates exhaustive derivations. All records are unified into an explicit canonical schema encompassing Metadata (`source`, `id`), Raw Data (`original_question`, `original_answer`), Training Input/Output triplets (`image`, `question`, `answer`), Augmented Annotations (dense image captions and teacher CoT responses), and Quality Metrics (`qwen3vl_4b_pass_rate`, consistency flags, and verification analyses).

**2. Four-Phase Visually Grounded Long Chain-of-Thought Distillation**
To prevent student models from treating visual elements as superficial background context, the distillation prompt forces Qwen3-VL-235B-A22B-Thinking into a structured four-phase cognitive protocol: Comprehensive Information Extraction (identifying all visual elements, geometric structures, and question constraints), Strategic Problem Setup (formulating algebraic equations and logical relations), Rigorous Solution Execution (step-by-step derivations explicitly referencing visual cues), and Solution Validation (sanity checking intermediate steps, units, and boundary conditions). Reasoning traces are enforced inside `<think>...</think>` blocks, followed by concise solutions in `<answer>...</answer>` tags. Concurrently, Qwen3-VL-235B-A22B-Instruct generates dense visual captions (averaging 609 tokens with 100% full-corpus coverage), establishing a rich grounding substrate.

**3. Tri-Tier Quality Verification and Hallucination Filtering Pipeline**
To eliminate unverified, malformed, or hallucinated teacher generations, MMFineReason deploys three sequential verification filters:
- *Template and Length Validation*: Discards traces violating the mandatory `<think>`/`<answer>` tags or containing fewer than 100 words, removing 1.2% of malformed outputs.
- *N-gram Deduplication*: Detects repetitive generation loops by flagging any 50-gram repeated 3 or more times ($n=50, f=3$), which are either discarded or regenerated with an alternate seed.
- *Correctness Verification*: For tasks equipped with objective ground truths, the parsed `<answer>` prediction is strictly evaluated against the standardized reference label, eliminating roughly 20% of candidate instances contaminated by reasoning flaws or factual hallucinations. This distills the initial 2.3M pool into 1,770,926 verified samples totaling 5.15B solution tokens (mean length of 2,910 tokens).

**4. Difficulty-Aware Proxy Filtering and the "Less is More" Regime**
Training on the massive 1.8M corpus induces computational inefficiencies due to pervasive simple or redundant samples that provide negligible gradient signal. MMFineReason introduces an empirical difficulty proxy using Qwen3-VL-4B-Thinking: the model performs 4 independent rollouts per question to measure its empirical Pass Rate (PR). Two compact, high-efficiency subsets are carved out: MMFineReason-123K (retaining only persistently failed questions where $\text{PR} = 0$, representing ~7% of the dataset) and MMFineReason-586K (retaining non-trivial questions where $\text{PR} \neq 1$). By shedding trivial instances that moderate models have already mastered, optimization focuses exclusively on boundary-pushing reasoning cases, dramatically accelerating training convergence while matching full-corpus performance.

### Loss & Training
Model training follows a complementary two-stage post-training recipe:
- **Supervised Fine-Tuning (SFT)**: Conducted on Qwen3-VL-Instruct (2B/4B/8B) via LLaMA-Factory using the AdamW optimizer with an initial learning rate of $1\times 10^{-5}$ and cosine decay, zero weight decay, and a 3% warmup ratio. Training leverages liger kernel acceleration and sequence packing up to 32,768 tokens. Images are standardized to $768\times 768$ resolution to optimize throughput against spatial feature fidelity. Models are trained for 3 epochs with a global batch size of 32.
- **Reinforcement Learning (RL)**: Applied to a uniformly sampled 40k subset of verifiable problems via VeRL, employing Group Sequence Policy Optimization (GSPO) with a constant learning rate of $1\times 10^{-6}$. For each prompt, $G=16$ rollouts are generated to estimate group-dependent baselines and mitigate gradient variance. The RL phase executes 300 optimization steps with a batch size of 256 to foster out-of-distribution generalization.

## Key Experimental Results

### Main Results
Evaluated on 13 multimodal benchmarks across STEM, visual puzzles, document charts, and general perception using VLMEvalKit under greedy decoding, MMFineReason models (MFR) outperform same-scale open-source reasoners and surpass larger thinking models.

| Model | Parameter Scale | MMMU_val | MathVista_mini | MathVision_test | MathVerse_mini | DynaMath_test | LogicVista_test | 13-Benchmark Average |
|---|---|---|---|---|---|---|---|---|
| Gemini-2.5-Flash (Proprietary) | - | 77.7 | 79.4 | 64.3 | 77.7 | 75.9 | 67.3 | 75.0 |
| GPT-5-mini High (Proprietary) | - | 79.0 | 79.1 | 71.9 | 78.8 | 81.4 | 71.4 | 76.5 |
| Qwen3-VL-8B-Thinking | 8B | 74.1 | 81.4 | 62.7 | 77.7 | 73.2 | 65.1 | 72.5 |
| Qwen3-VL-30B-A3B-Thinking | 30B (A3B) | 76.0 | 81.9 | 65.7 | 79.6 | 80.1 | 65.8 | 74.5 |
| Qwen3-VL-32B-Thinking | 32B | 78.1 | 85.9 | 70.2 | 82.6 | 82.0 | 70.9 | 77.9 |
| MMR1-8B (Open Baseline) | 8B | 62.8 | 75.3 | 48.4 | 67.3 | 73.6 | 54.6 | 67.4 |
| HoneyBee-8B (Open Baseline) | 8B | 63.1 | 71.9 | 37.4 | 60.9 | 69.4 | 47.8 | 65.1 |
| OMR-7B (Open Baseline) | 7B | 57.8 | 79.5 | 43.6 | 63.8 | 69.1 | 50.0 | 65.3 |
| **MFR-2B (Ours)** | 2B | 54.8 | 74.6 | 45.3 | 69.2 | 71.4 | 53.8 | 65.3 |
| **MFR-4B (Ours)** | 4B | 69.6 | 82.2 | 61.3 | 78.7 | 80.6 | 67.6 | **73.9** |
| **MFR-8B (Ours)** | 8B | 71.3 | 81.7 | 67.1 | 81.5 | 83.4 | 68.5 | **75.7** |

### Ablation Study
The ablation investigations dissect the individual contributions of training stages (SFT vs. RL), difficulty-filtered data subsets, caption augmentation, and input image resolution.

**1. Progressive Impacts of SFT and RL across Model Scales**

| Scale & Stage | MathVision (%) | MathVerse (%) | DynaMath (%) | LogicVista (%) | CharXiv_reas (%) | Overall Average (%) |
|---|---|---|---|---|---|---|
| 2B Qwen3-VL-Instruct | 31.6 | 52.1 | 54.2 | 35.8 | 26.8 | 53.9 |
| 2B MFR-SFT | 40.9 (+9.3) | 70.4 (+18.3) | 68.7 (+14.5) | 52.8 (+17.0) | 39.0 (+12.2) | 63.1 (+9.2) |
| 2B MFR-RL | 45.3 (+4.4) | 69.2 (-1.2) | 71.4 (+2.7) | 53.8 (+1.0) | 45.4 (+6.4) | 65.3 (+2.2) |
| 4B Qwen3-VL-Instruct | 51.6 | 46.8 | 65.3 | 53.2 | 39.7 | 63.5 |
| 4B MFR-SFT | 62.4 (+10.8) | 78.4 (+31.6) | 79.9 (+14.6) | 66.7 (+13.5) | 55.9 (+16.2) | 73.2 (+9.7) |
| 4B MFR-RL | 61.3 (-1.1) | 78.7 (+0.3) | 80.6 (+0.7) | 67.6 (+0.9) | 58.1 (+2.2) | 73.9 (+0.7) |
| 8B Qwen3-VL-Instruct | 53.9 | 62.1 | 67.7 | 55.3 | 46.4 | 67.6 |
| 8B MFR-SFT | 67.6 (+13.7) | 82.2 (+20.1) | 82.6 (+14.9) | 68.7 (+13.4) | 58.4 (+12.0) | 75.0 (+7.4) |
| 8B MFR-RL | 67.1 (-0.5) | 81.5 (-0.7) | 83.4 (+0.8) | 68.5 (-0.2) | 60.0 (+1.6) | 75.7 (+0.7) |

**2. Data Volume and Difficulty-Aware Filtering Efficiency (8B Model)**

| Training Subset | Sample Count | Ratio of Corpus (%) | Average Benchmark Score (%) | Characterization |
|---|---|---|---|---|
| HoneyBee-2.5M (Baseline) | 2,481,229 | - | 65.1 | Large-scale coarse rationale dataset |
| MMR1-1.6M (Baseline) | 1,524,033 | - | 67.4 | Predominantly mathematical reasoning dataset |
| MMFineReason-123K (Hard Subset) | 123,000 | 7.0% | **73.3** | Outperforms multi-million baselines with 7% data |
| MMFineReason-586K (Pruned Subset) | 586,000 | 33.1% | 74.8 | Balances computational budget and near-peak accuracy |
| MMFineReason-1.8M (Full Corpus) | 1,770,926 | 100.0% | **75.7** | Establishes top open-source performance frontier |

### Key Findings
- **The "Less is More" Difficulty Pareto Frontier**: Training on MMFineReason-123K (just 7% of the dataset) yields an average score of 73.3, comfortably beating models trained on the full 2.5M HoneyBee (65.1) and 1.6M MMR1 (67.4). Unchallenging questions provide negligible optimization signal, whereas distilled reasoning on genuine hard negatives eliminates training redundancy and accelerates convergence.
- **Distinct Division of Labor between SFT and RL**: SFT acts as the primary driver for mastering rigorous symbolic deductions and geometric concepts, delivering massive gains of +10% to +31% on MathVision, MathVerse, and DynaMath. In contrast, RL acts as a generalization amplifier across visual documents and charts (boosting AI2D from 78.5% to 82.5% on 2B, and CharXivreas from 39.0% to 45.4%), but exhibits plateauing variance on pure mathematical benchmarks.
- **Diminishing Returns of Ultra-High Resolution**: Scaling image resolution up to $2048\times 2048$ fails to improve performance over $768\times 768$ on diagrammatic benchmarks (MathVista, CharXiv), occasionally even degrading accuracy. Benchmark diagrams rely on topological structures rather than minute pixels; inflated resolution creates excessively long visual token sequences that dilute multi-head attention. A notable exception is RealWorldQA, where $2048\times 2048$ helps resolve tiny, dense real-world objects.
- **Redundancy of Explicit Caption Augmentation**: Prepending `<caption>...</caption>` blocks yields a marginal boost on logic reasoning (LogicVista +1.1%) by enforcing spatial parsing, but provides neutral-to-negative impact on STEM benchmarks. The extensive visual derivations inside long-form CoT traces already subsume visual grounding requirements.

## Highlights & Insights
- **Synergistic Generalization from Reasoning-Oriented Mixtures**: Despite 97.8% of the training data focusing strictly on math, science, and logic puzzles (with only 2.2% general VQA from LLaVA-CoT acting as a regularizer), the resulting models exhibit strong generalization to unseen real-world environments (RealWorldQA 75.6%) and academic charts (CharXiv 90.8%), demonstrating that rigorous reasoning serves as a general capability multiplier.
- **High-Density Instructions as Capability Catalysts**: Ablating individual subsets reveals that WeMath2.0-SFT (comprising merely 814 samples, or 0.05% of the data) attains a standalone accuracy of 70.98%, approaching the 73.60% score of MMR1 which is three orders of magnitude larger. Highly structured reasoning syntax acts as an inductive catalyst, activating latent capabilities already encoded in pre-trained parameters.
- **Fully Open-Source Data Engineering Blueprint**: The entire pipeline relies exclusively on locally hosted open models from the Qwen3-VL series (235B teacher, 4B difficulty proxy, and 2B/4B/8B student models), providing a completely reproducible and transparent methodology free from proprietary API dependencies.

## Limitations & Future Work
- **Exploration Variance in Multimodal RL**: The authors observe slight performance regression on certain mathematical benchmarks (e.g., MathVision) following the RL stage, indicating that once SFT saturates rule assimilation, further policy exploration requires richer, reward-diverse multimodal environments.
- **Domain Transfer Gap for Abstract Logic Games**: Models trained exclusively on puzzle and game corpora (such as GameQA-140K and Raven) achieve lower downstream benchmark transfer (67.67%). Game puzzles heavily resemble state-machine execution traces, which fail to generalize effectively unless target architectures are explicitly designed to internalize algorithmic state updates.
- **Exclusion of Interleaved Multi-Image and Video Domains**: The initial dataset curation protocol intentionally filtered out multi-image and long video inputs to focus on single-image reasoning depth, leaving the expansion toward multi-frame temporal reasoning to future work.

## Related Work & Insights
- **vs MMR1 / HoneyBee**: Prior multimodal reasoning datasets either emphasize raw volume with shorter rationales (<1,000 tokens) or lack systematic difficulty-aware filtering. MMFineReason provides average CoT traces of 2,910 tokens, outperforming HoneyBee-8B by 10.6 points overall and beating full-scale datasets with only 7% filtered samples.
- **vs DeepSeek-R1 / OpenR1**: While text-based reasoning distillation and open reproduction recipes have matured rapidly, multimodal equivalents have remained fragmented. MMFineReason successfully transplants the data-centric long-CoT distillation paradigm to vision-language models with specialized multimodal schemas and proxy verification.

## Rating
- Novelty: ⭐⭐⭐⭐ [Pioneering open-source distillation recipe producing 5.1B tokens of structured multimodal CoT with difficulty-aware filtering]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Extensive evaluations across 13 diverse benchmarks, 3 model parameter sizes, two post-training stages, and comprehensive data ablations]
- Writing Quality: ⭐⭐⭐⭐⭐ [Clear problem formulation, meticulous data accounting, transparent visual analytics, and compelling empirical narratives]
- Value: ⭐⭐⭐⭐⭐ [Completely open-sources data, code, and model weights, providing the open research community with a high-efficiency multimodal reasoning recipe]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Closing the Modality Gap Aligns Group-Wise Semantics](../../ICLR2026/multimodal_vlm/closing_the_modality_gap_aligns_group-wise_semantics.md)
- [\[NeurIPS 2025\] HermesFlow: Seamlessly Closing the Gap in Multimodal Understanding and Generation](../../NeurIPS2025/multimodal_vlm/hermesflow_seamlessly_closing_the_gap_in_multimodal_understanding_and_generation.md)
- [\[NeurIPS 2026\] FineVision: Open Data Is All You Need](finevision_open_data_is_all_you_need.md)
- [\[AAAI 2026\] O3SLM: Open Weight, Open Data, and Open Vocabulary Sketch-Language Model](../../AAAI2026/multimodal_vlm/o3slm_open_weight_open_data_and_open_vocabulary_sketch-language_model.md)
- [\[NeurIPS 2026\] SLVR: Structured Latent Visual Reasoning via Human-like Reasoning Flows](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/slvr_structured_latent_visual_reasoning_via_human_like_reasoning_flows/)

</div>

<!-- RELATED:END -->
