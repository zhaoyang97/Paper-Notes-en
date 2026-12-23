---
title: 'Training with Harnesses: On-Policy Harness Self-Distillation for Complex Reasoning'
date: '2026-05-09'
conference: NeurIPS 2026
arxiv: '2605.08741'
categories:
- NeurIPS2026
- model_compression
tags:
- on-policy distillation
- self-distillation
- inference-time harness
- complex reasoning
- model compression
description: '[NeurIPS 2026][Model Compression][on-policy distillation] Introduces
  On-Policy Harness Self-Distillation (OPHSD), internalizing the procedural reasoning
  and verification signals of external inference harnesses into model weights via
  reverse-KL distillation, eliminating the need for complex runtime scaffolds while
  achieving superior standalone reasoning performance.'
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/model_compression/training_with_harnesses_on-policy_harness_self-distilla/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/model_compression/training_with_harnesses_on-policy_harness_self-distilla/) for clean math rendering, diagrams, and cross-venue search.

# Training with Harnesses: On-Policy Harness Self-Distillation for Complex Reasoning

**Conference**: NeurIPS 2026  
**arXiv**: [2605.08741](https://arxiv.org/abs/2605.08741)  
**Code**: [https://github.com/zzy1127/OPHSD-On-Policy-Harness-Self-Distillation](https://github.com/zzy1127/OPHSD-On-Policy-Harness-Self-Distillation)  
**Area**: Model Compression  
**Keywords**: on-policy distillation, self-distillation, inference-time harness, complex reasoning, knowledge distillation  
**Web**: [https://en.papernotes.org/NeurIPS2026/model_compression/training_with_harnesses_on-policy_harness_self-distilla/](https://en.papernotes.org/NeurIPS2026/model_compression/training_with_harnesses_on-policy_harness_self-distilla/)  

## TL;DR
Introduces On-Policy Harness Self-Distillation (OPHSD), internalizing the procedural reasoning and verification signals of external inference harnesses into model weights via reverse-KL distillation, eliminating the need for complex runtime scaffolds while achieving superior standalone reasoning performance.

## Background & Motivation
In complex multi-step reasoning, domain-specific classification, and competition-level mathematics, large language models (LLMs) evaluated without inference-time scaffolds remain fragile—often prone to compounding early missteps, ignoring long-horizon context, or failing to revise flawed intermediate derivations. To address these vulnerabilities, contemporary agentic systems commonly wrap base models in task-specific inference-time harnesses, such as draft–verify pipelines or plan–solve orchestrations. While these external harnesses substantially bolster system-level reliability through multi-step state management and dynamic verification gates, the resulting improvements stem entirely from external execution loops rather than from intrinsic enhancements to the model's parametric capabilities. Once the harness is removed, the base model remains brittle.

This bifurcation between model parameters and external orchestration introduces severe practical and scientific bottlenecks. In deployment, inference-time harnesses incur substantial token overhead, latency penalties, and engineering fragility. Scientifically, current post-training paradigms fail to bridge this divide. Supervised fine-tuning (SFT) passively imitates static demonstrations without imparting procedural problem-solving heuristics; reinforcement learning (e.g., GRPO) relies on sparse terminal task rewards that struggle with credit assignment along lengthy reasoning paths; and standard on-policy self-distillation methods (such as OPSD and SDFT) merely append verified ground-truth solutions or static prompt templates as privileged context. While static context provides informational advantage (showing *what* the final target is), it fails to convey procedural scaffolding (demonstrating *how* to decompose and verify intermediate hypotheses).

This paper approaches the problem from a fresh perspective: inference-time harnesses should not be treated as permanent crutches, but rather as temporary training scaffolds whose procedural benefits can be internalized into model parameters. **Core idea: introduce On-Policy Harness Self-Distillation (OPHSD), where a student model interacts with a programmatic reasoning harness to construct structured terminal contexts, which then guide a frozen base-model teacher to provide dense token-level reverse-KL supervision over the student's unassisted rollouts, permanently internalizing procedural reasoning capabilities into the model's weights and rendering inference-time harnesses unnecessary.**

## Method

### Overall Architecture
OPHSD expands the Learning Using Privileged Information (LUPI) paradigm from static inputs to programmatic workflows. During training, for each input instance, the student model generates an unassisted rollout. Concurrently, the student interacts with a deterministic harness that consumes both the query and training-only privileged inputs (such as an online memory bank or an oracle reference solution) to synthesize a structured terminal context. A frozen copy of the base model then evaluates this terminal context to supply token-level teacher distributions. The unassisted student is updated by minimizing the reverse KL divergence against this harness-conditioned teacher distribution. At inference time, the entire harness is stripped away, allowing the standalone model to execute robust procedural reasoning without external scaffolding.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Query x & Privileged Info z(x)"] --> B["Dynamic Harness Context Construction<br/>Student interacts with harness to build terminal context"]
    A --> C["Student Unassisted Rollout<br/>Sample standalone trajectory y^ ~ p_θ(·|x)"]
    B --> D["Teacher Conditional Logits Evaluation<br/>Evaluate target distributions under terminal context"]
    C --> E["Decoupled On-Policy Reverse-KL Optimization<br/>Token-level reverse KL distillation updates student θ"]
    D --> E
    E --> F["Harness-Free Standalone Inference<br/>Deploy student independently without runtime scaffold"]
```

### Key Designs

**1. Dynamic Harness Context Construction: Upgrading Static Privileged Variables to Programmatic Workflows**

Conventional on-policy self-distillation restricts privileged information to static text (e.g., gold answers, static prompts, or raw environment traces), preventing the teacher from demonstrating structured decomposition. OPHSD formalizes the harness as a deterministic, stateful program $H_\theta$ parameterized by student policy $\theta$. Given internal state $s_t$, the harness issues queries to the model $c_t \sim p_\theta(\cdot \mid s_{t-1}, x)$ and transitions state via $\tau(s_t \mid s_{t-1}, c_t)$. Over $T$ steps, it transforms the query $x$ and privileged information $z(x)$ into an enriched terminal context $\mathcal{C}[H_\theta(x, z(x))]$, capturing the entire orchestrated reasoning lineage rather than a bare factual label.

**2. Decoupled On-Policy Reverse-KL Optimization: Balancing Adaptive Trajectories with Stable Anchors**

Directly optimizing an evolving interactive system often induces catastrophic optimization instability. OPHSD resolves this through a dual-decoupling scheme: while the interactive harness generation is actively driven by current student parameters $\theta$ (ensuring that supervisory trajectories evolve alongside the student's growing reasoning capability), the token-level target logits are anchored by a frozen initialization model $\tilde{\theta}$ conditioned on the stop-gradient terminal context. The student's unassisted rollout $\hat{y} \sim p_\theta(\cdot \mid x)$ is supervised via dense token-level reverse KL divergence:
$$\mathcal{L}_{\mathrm{OPHSD}}(\theta) = \mathbb{E}_{x\sim\mathcal{S}}\;\mathbb{E}_{\hat{y}\sim p_\theta(\cdot\mid x)}\frac{1}{|\hat{y}|}\sum_{n=1}^{|\hat{y}|}\mathrm{KL}\Big(p_{\tilde{\theta}}\big(\cdot\mid\mathcal{C}[H_\theta(x,z(x))],\,\hat{y}_{<n}\big)\;\Big\|\;p_\theta\big(\cdot\mid x,\,\hat{y}_{<n}\big)\Big)$$
This formulation provides dense, low-variance supervisory feedback on states that the student actually visits, avoiding the reward variance of RL while preventing dynamic teacher drift.

**3. Task-Specific Harness Instantiations: Tailoring Cognitive Priors for Classification and Deduction**

The framework is instantiated across two distinct cognitive domains using off-the-shelf harnesses:
- **Draft–Verify Harness for Online Text Classification**: Designed for fine-grained legal charge prediction and chemical classification where distinguishing subtle category boundaries requires comparative reasoning. The privileged input is an online memory bank $z(x) = \mathcal{M}_{<x}$ of precedents. The harness first retrieves $k_d=5$ semantic neighbors to yield a draft prediction $\hat{y}_d \sim p_\theta(\cdot \mid x, \mathcal{N}_d(x))$. In the verification phase, $\hat{y}_d$ guides retrieval of $k_+=5$ confirmers and $k_-=5$ challengers from the memory bank, forming the terminal context $\mathcal{C} = (x, \hat{y}_d, \mathcal{N}_+(x), \mathcal{N}_-(x))$. This forces the student to internalize bidirectional comparative deliberation.
- **Plan–Solve Harness for Mathematical Reasoning**: Designed for multi-step algebraic derivation. Using the oracle solution as privileged input ($z(x) = y^\star$), the harness orchestrates a planner-solver collaborative workflow. Acting as the planner, the model distills $(x, y^\star)$ into a high-level strategic sketch $s \sim p_\theta(\cdot \mid x, y^\star)$ without carrying out detailed arithmetic. Next, the solver executes the complete calculation conditioned on $(x, s)$. The terminal context is $\mathcal{C} = (x, s)$. Unlike OPSD, which blindly provides the verbatim answer $y^\star$ and causes reasoning shortcut collapse, OPHSD routes the answer through a mediating planner, compelling the student to internalize structural decomposition and boundary analysis prior to calculating.

### Loss & Training
The framework is built on the verl training library, utilizing Qwen3-8B as the base model across all runs. Models are optimized using AdamW with a learning rate of $1 \times 10^{-6}$, effective batch size of 64, and sequence cutoff length of 8192 tokens on 8×H100 GPUs. Text classification models are trained for 300 steps (evaluated every 15 steps), while mathematical reasoning models are trained for 150 steps (evaluated every 10 steps). For the plan–solve harness, planning utilizes temperature $T=0.3$ for structural stability, whereas solving adopts $T=0.6$ for generation diversity.

## Key Experimental Results

### Main Results
Evaluation was conducted on online text classification (LawBench for criminal charge prediction across 215 categories, and USPTO for 10-class chemical reaction prediction) and four competition-level mathematical benchmarks (AIME 2024, AIME 2025, OlympiadBench, and HMMT 2025).

| Benchmark / Dataset | Metric | Qwen3-8B Base | GRPO | OPSD | OPHSD (Ours) | Relative Gain over OPSD |
|---|---|---|---|---|---|---|
| LawBench (Legal Charge) | F1 Score (%) | 55.29 | 62.44 | 64.25 | **69.51** | +5.26% |
| USPTO (Reaction Type) | Accuracy (%) | 30.07 | 90.01 | 88.01 | **90.81** | +2.80% |
| AIME 2024 (Math) | pass@8 (%) | 23.33* | 83.33 | 80.00 | 79.17 | -0.83% |
| AIME 2025 (Math) | pass@8 (%) | 16.67* | 60.00 | 63.33 | 61.67 | -1.66% |
| OlympiadBench (Math) | pass@8 (%) | 55.88* | 77.94 | 80.88 | **83.82** | +2.94% |
| HMMT 2025 (Math) | pass@8 (%) | 6.67* | 45.00 | 42.50 | **53.33** | **+10.83%** |
| Math 4-Benchmark Average | pass@8 (%) | 25.64* | 66.57 | 66.68 | **69.50** | **+2.82%** |

*(Note: Base model math scores represent standalone pass@1 baselines; when equipped with the plan-solve harness at inference, the base model achieves 43.47% average pass@1).*

### Ablation Study: Effect of Reattaching Harness at Inference
To assess whether the procedural abilities are truly internalized into model weights, the authors compared the standalone OPHSD model against an inference variant where the external harness was reattached at test time.

| Configuration | LawBench (F1) | USPTO (Acc) | Math Average (pass@8) | HMMT 2025 (pass@8) |
|---|---|---|---|---|
| OPHSD (Standalone, No Harness) | **69.51%** | **90.81%** | **69.50%** | **53.33%** |
| OPHSD + Harness (Reattached) | 68.41% | 83.62% | 69.13% | 53.33% |
| Delta from Reattaching Harness | -1.10% | -7.19% | -0.37% | 0.00% |

### Key Findings
- **Harness Interference at Inference**: Re-attaching external harnesses to an OPHSD-distilled model yielded zero benefit and even degraded accuracy (-7.19% on USPTO, -1.10% on LawBench). Qualitative analysis revealed that the distilled student inherently conducts an internal bidirectional "recall-and-compare" deliberation; reintroducing external retrieval forces a unidirectional nearest-neighbor stream that floods the context with surface-level false distractors.
- **Internalizing Reasoning Shape vs. Memorization**: Using GPT-4o as an LLM judge, the paper found that OPHSD's standalone chain-of-thought spontaneously cites past precedent formats and contrasts alternatives in 90%–97.5% of late-stage checkpoints (up from 7.5% at initialization), whereas GRPO and OPSD plateau below 10%. The model internalizes the deductive structure of case-based reasoning rather than verbatim memory bank entries.
- **Mitigating Reasoning Chain Collapse**: In standard OPSD where verified answers are given verbatim, student generation length collapsed abruptly after step 40, degrading downstream test accuracy. In contrast, OPHSD's mediated plan supervision maintained a stable, disciplined reasoning length while pruning redundant computation.
- **Concentrated Gains on Hard Instances**: Difficulty stratification revealed that while all post-training methods perform similarly near the ceiling on easy questions, OPHSD's gains heavily concentrate on the hardest problems (+22.9% on Hard Math, +33.8% on Hard LawBench, +90.4% on Hard USPTO over base).

## Highlights & Insights
- **Reconceptualizing Harnesses as Temporary Scaffolding**: Establishes that complex inference-time workflows need not be permanent fixtures of deployment; they can act as training-time scaffolding whose benefits are transferred losslessly into parametric weights.
- **Mediating Planner Resolves Distillation Collapse**: Uncovers why naive ground-truth prefix distillation (like OPSD) fails on complex reasoning—verbatim solutions encourage surface imitation without structural decomposition. Inserting a mediating planner acts as an architectural damper that forces explicit planning habits into the student.
- **Formal Taxonomy of Distillability**: Systematically delineates what can and cannot be distilled: procedural reasoning priors over input $x$ are fully distillable; dynamic precedent-retrieval patterns are partially distillable into parametric analogies; but real-time external oracle interactions (e.g., live web search, interactive interpreters) are non-distillable.

## Limitations & Future Work
- **Non-Distillable Tool Execution**: The framework cannot internalize capabilities that strictly require external real-time oracle grounding (such as dynamic execution of Python interpreters or live web queries), as the student lacks real-time interactive feedback channels.
- **Scope of Investigated Harnesses**: Empirical validation was scoped to two representative serial architectures (Draft–Verify and Plan–Solve); scaling OPHSD to dynamic graph workflows, adaptive stopping policies, and multi-agent debate remains open for future research.

## Related Work & Insights
- **vs OPSD / SDFT (Standard On-Policy Distillation)**: OPSD appends raw reference solutions as static teacher prefixes, frequently leading to reasoning length collapse and shortcut learning; OPHSD routes oracle signals through a dynamic harness planner, teaching structured derivation instead of verbatim answer matching.
- **vs Meta-Harness / NLAHs (Inference Harness Optimization)**: Meta-Harness focuses on searching and optimizing persistent external code wrappers that remain active during deployment; OPHSD uses the harness to produce training supervision, discarding the runtime harness entirely at test time to cut latency and deployment complexity.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Reimagines external agentic harnesses as training-time scaffolds, bridging on-policy distillation and harness engineering.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous validation across legal, chemical, and mathematical domains, complemented by LLM-judge cite-rate analysis and difficulty stratification.
- Writing Quality: ⭐⭐⭐⭐⭐ Precise conceptual framing, clear delineation of theoretical distillability boundaries, and transparent analysis of harness interference.
- Value: ⭐⭐⭐⭐⭐ High industrial relevance for deploying fast, standalone, and cost-effective reasoning models without complex multi-agent middleware.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Learning from the Self-future: On-policy Self-distillation for dLLMs](learning_from_the_self_future_on_policy_self_distillation_for_dllms.md)
- [\[NeurIPS 2026\] Rethinking On-Policy Self-Distillation for Thinking Models](rethinking_on-policy_self-distillation_for_thinking_models.md)
- [\[NeurIPS 2026\] The Many Faces of On-Policy Distillation: Pitfalls, Mechanisms, and Fixes](the_many_faces_of_on-policy_distillation_pitfalls_mechanisms_and_fixes.md)
- [\[NeurIPS 2026\] KL for a KL: On-Policy Distillation with Control Variate Baseline](kl_for_a_kl_on_policy_distillation_with_control_variate_baseline.md)
- [\[NeurIPS 2026\] SEAD: Competence-Aware On-Policy Distillation via Entropy-Guided Supervision](sead_competence-aware_on-policy_distillation_via_entropy-guided_supervision.md)

</div>

<!-- RELATED:END -->
