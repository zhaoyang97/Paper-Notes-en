---
title: >-
  [Paper Note] TTCS: Test-Time Curriculum Synthesis for Self-Evolving
description: >-
  [NeurIPS 2026][Others][Test-Time Training] TTCS couples a capability-aware synthesizer with an online solver to construct structured test-time curricula for stable self-evolving reasoning.
tags:
  - NeurIPS 2026
  - Others
  - Test-Time Training
  - Self-Evolving
  - Curriculum Learning
date: 2026-10-31
content_hash: 7d60925e01c9b68a
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_reasoning/ttcs_test-time_curriculum_synthesis_for_self-evolving/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_reasoning/ttcs_test-time_curriculum_synthesis_for_self-evolving/) for clean math rendering, diagrams, and cross-venue search.

# TTCS: Test-Time Curriculum Synthesis for Self-Evolving

**Conference**: NeurIPS 2026  
**arXiv**: [2601.22628](https://arxiv.org/abs/2601.22628)  
**Code**: [https://github.com/XMUDeepLIT/TTCS](https://github.com/XMUDeepLIT/TTCS)  
**Area**: Others  
**Keywords**: Test-Time Training, Self-Evolving, Curriculum Learning Synthesis, Group Relative Policy Optimization, Complex Reasoning  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_reasoning/ttcs_test-time_curriculum_synthesis_for_self-evolving/](https://en.papernotes.org/NeurIPS2026/llm_reasoning/ttcs_test-time_curriculum_synthesis_for_self-evolving/)  

## TL;DR
Addressing unreliable pseudo-labels and the lack of learnable samples in test-time reinforcement learning, TTCS introduces a co-evolving framework where a synthesizer dynamically generates capability-aligned curriculum variants to guide an online solver toward stable self-evolution.

## Background & Motivation
Large language models have progressively transitioned from passive text generators into autonomous reasoning agents capable of planning and solving intricate multi-step tasks. In mathematical and scientific reasoning, this leap has been heavily propelled by reinforcement learning with verifiable rewards (RLVR). Nevertheless, standard RLVR remains bottlenecked by its heavy dependence on extensive, high-quality human annotations and ground-truth verifiers. To escape this limitation, self-evolving paradigms and test-time training (TTT) have emerged, aiming to adapt parameters directly on unlabeled test instances. Specifically, test-time reinforcement learning (TTRL) leverages majority voting across sampled candidate rollouts to build pseudo-labels and update model parameters on the fly.

However, when confronted with complex reasoning problems such as competition-level mathematics from AIME or AMC, existing test-time reinforcement learning suffers from catastrophic failures. On problems far beyond the model's current capability frontier, the majority of candidate responses are flawed, leading majority voting to converge on an erroneous consensus. This generates systematically corrupted pseudo-labels and noisy reward signals that derail policy updates. Furthermore, because test benchmarks comprise a very limited set of extremely difficult queries without intermediate learning steps, the optimization landscape becomes steep and unlearnable, often triggering catastrophic collapse. Conventional test-time compute scaling merely spends additional budget sampling the exact same intractable questions without lowering their learning barrier.

To address these core tensions, this work reimagines the test query not as a static question to be repeatedly sampled, but as an anchor for synthesizing a problem-centered local training distribution during inference. **Core idea: establish a co-evolving test-time training loop coupling a capability-aware synthesizer with an online solver, where the synthesizer constructs tractable curriculum variants near the solver's capability frontier, and the solver self-updates on mixed data via self-consistency rewards while feeding capability signals back to guide question synthesis.**

## Method

### Overall Architecture
TTCS initializes two distinct policies from the exact same pretrained base model: a question synthesizer $\pi_\phi$ and a reasoning solver $\pi_\theta$. During inference, the two policies co-evolve iteratively. Conditioned on an unlabeled test question, the synthesizer generates problem variants that preserve the core mathematical reasoning logic while transforming surface descriptions and constraints. The solver then samples multiple reasoning trajectories on these synthetic questions, using the variance of response agreement to quantify question difficulty. This capability feedback guides the synthesizer to propose problems positioned squarely at the solver's learning frontier (neither trivially mastered nor hopelessly failed). In turn, the solver updates its parameters online on a mixture of synthetic variants and original test questions using self-consistency rewards and online boundary filtering. Both policies are optimized online via Group Relative Policy Optimization (GRPO).

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}%%
flowchart TD
    In["Input Test Questions Set"] --> SynRollout["Variant Generation: Structure Preservation and Surface Variation"]
    SynRollout --> CapReward["Capability-Adaptive Reward: Variance-Driven Frontier Alignment"]
    CapReward --> SynUpdate["Synthesizer GRPO Policy Update"]
    SynUpdate --> MixBatch["Training Batch Construction: Test and Synthetic Data Mixing"]
    MixBatch --> SolverFilter["Self-Consistency Pseudo-Labeling and Boundary Filtering"]
    SolverFilter --> SolverUpdate["Solver GRPO Online Adaptation"]
    SolverUpdate --> FinalAns["Reliable Final Reasoning on Hard Test Questions"]
```

### Key Designs

**1. Variant Generation: Structure Preservation and Surface Variation**
Raw test questions are often too difficult and scarce to provide stable gradient signals on their own. The synthesizer must expand the local problem space while maintaining task relevance. At iteration $t$, conditioned on a test question $x_{\text{test}}$, the synthesizer $\pi_\phi^t$ rolls out $M$ auxiliary question variants $\{x'_i\}_{i=1}^M$. These synthetic questions deliberately preserve the foundational reasoning steps and structural constraints of $x_{\text{test}}$, while altering surface realizations such as numerical quantities, contextual domains, problem objects, or constraint settings. This ensures the synthetic questions remain closely aligned with the test distribution while offering accessible learning stepping stones.

**2. Capability-Adaptive Reward: Variance-Driven Frontier Alignment**
Synthesized questions that are trivial yield no meaningful learning signal, whereas overly difficult questions reproduce the flawed majority-voting failure mode. To locate the optimal curriculum zone, the current solver $\pi_\theta^t$ samples $K$ reasoning trajectories for each candidate variant $x'_i$ and computes the self-consistency score $s(x'_i)=\frac{1}{K}\sum_{k=1}^K \mathbb{I}[y_{i,k}=\hat{y}_i]$. Theoretically, under a Bernoulli reward model, the outcome variance peaks when $p \approx 0.5$, which maximizes the variance of group advantages $A_i$ and produces the strongest stochastic gradient updates. TTCS operationalizes this insight through a bell-shaped capability-adaptive reward:
$$
\mathcal{R}_{\text{cap}}(x'_i) = \big(4\,s(x'_i)(1-s(x'_i))\big)^\gamma
$$
where the constant 4 normalizes the maximum reward to 1, and $\gamma$ modulates curvature to focus tightly around the capability boundary. To avoid degenerative copying of reference questions or intra-group repetition, the framework incorporates reference similarity penalties $\mathcal{R}_{\text{ref}}$ and cluster-based group redundancy penalties $\mathcal{R}_{\text{group}}$. The combined reward $\mathcal{R}(x'_i) = \mathbb{I}_{\text{valid}}(x'_i) \cdot \max(0, \mathcal{R}_{\text{cap}}(x'_i) - \mathcal{R}_{\text{sim}}(x'_i))$ steers the synthesizer toward informative, diverse problems.

**3. Training Batch Construction: Test and Synthetic Data Mixing**
Training recursively only on model-generated synthetic questions inevitably triggers distribution drift and model collapse. To anchor adaptation securely to the target task, the solver is trained on a hybrid batch: $\mathcal{B}_{\text{train}}^t = \mathcal{B}_{\text{test}}^t \cup \mathcal{B}_{\text{syn}}^t$. Given the small size of the test benchmark $\mathcal{D}_{\text{test}}$, test questions are sampled with replacement across iterations. This maintains a controlled ratio between original reference questions and auxiliary curriculum questions, preventing self-generated data from dominating the training distribution.

**4. Self-Consistency Pseudo-Labeling and Boundary Filtering**
For each problem $x \in \mathcal{B}_{\text{train}}^t$, the solver samples $G$ reasoning responses $\{y_i\}_{i=1}^G$ under elevated temperature and derives a consensus answer $\hat{y}^*$ via majority voting to act as a pseudo-label. Outcome rewards are assigned based on response agreement: $r_i = \mathbb{I}[y_i = \hat{y}^*]$. To filter out uninformative low-gradient or highly noisy samples, TTCS computes the sample consistency mean $s(x) = \frac{1}{G}\sum_{i=1}^G r_i$ and enforces an online data filter retaining only samples satisfying $|s(x)-0.5| \le \delta$. This guarantees that GRPO updates are executed exclusively on high-value samples situated at the model's active learning frontier.

### Loss & Training
Both the synthesizer and the solver are updated via GRPO in an alternating sequence:
- The synthesizer undergoes a brief optimization phase (default 5 steps) with learning rate $\eta_\phi = 1\times 10^{-6}$, maximizing the advantage of $\mathcal{R}(x'_i)$ regularized by a KL divergence penalty to avoid drifting from the initial base policy;
- The solver is optimized on the filtered mixed batches (default 15 steps) with learning rate $\eta_\theta = 1\times 10^{-6}$, KL coefficient $\beta = 0.01$, and clipping parameters $\epsilon = 0.2$. For challenging competition datasets (AIME24/25, AMC23), the batch size and solver rollout group size are adjusted to 16 to ensure exploration stability.

## Key Experimental Results

### Main Results
TTCS was evaluated across competition-level benchmarks (AIME 2024, AIME 2025, AMC23) and foundational mathematical benchmarks (MATH-500, Minerva, OlympiadBench) across three model backbones: Qwen2.5-Math-1.5B/7B and Qwen3-4B-Base. AIME results report mean@32, while other datasets report greedy decoding pass@1.

| Model | Method | AIME 2024 | AIME 2025 | AMC23 | MATH-500 | Minerva | Olympiad | Average |
|-------|--------|-----------|-----------|-------|----------|---------|----------|---------|
| Qwen2.5-Math-1.5B | Pretrained | 7.10 | 4.20 | 27.50 | 33.20 | 9.60 | 22.20 | 17.30 |
| Qwen2.5-Math-1.5B | Self-Consistency | 13.30 | 10.00 | 50.00 | 49.80 | 10.70 | 31.90 | 27.62 |
| Qwen2.5-Math-1.5B | R-Zero | 10.00 | 4.58 | 47.50 | 66.20 | 30.88 | 31.01 | 31.70 |
| Qwen2.5-Math-1.5B | TTRL | 13.23 | 9.38 | 55.00 | 71.20 | 34.93 | 35.61 | 36.56 |
| Qwen2.5-Math-1.5B | **TTCS (Ours)** | **19.79** | **13.33** | **62.50** | **76.80** | **40.44** | **36.05** | **41.49** |
| Qwen2.5-Math-7B | Pretrained | 12.90 | 7.90 | 45.00 | 52.80 | 18.80 | 18.70 | 26.02 |
| Qwen2.5-Math-7B | Self-Consistency | 20.00 | 13.30 | 52.50 | 62.20 | 22.10 | 22.80 | 32.15 |
| Qwen2.5-Math-7B | R-Zero | 18.13 | 7.81 | 65.00 | 78.60 | 43.38 | 39.47 | 42.07 |
| Qwen2.5-Math-7B | TTRL | 35.52 | 14.06 | 67.50 | 83.40 | 49.26 | 40.80 | 48.42 |
| Qwen2.5-Math-7B | **TTCS (Ours)** | **37.19** | **19.90** | **75.00** | **84.60** | **53.31** | **45.25** | **52.54** |
| Qwen3-4B-Base | Pretrained | 12.10 | 5.40 | 45.00 | 72.40 | 32.70 | 39.90 | 34.58 |
| Qwen3-4B-Base | Self-Consistency | 20.00 | 10.00 | 57.50 | 79.60 | 41.20 | 44.10 | 42.07 |
| Qwen3-4B-Base | R-Zero | 11.35 | 8.65 | 55.00 | 76.20 | 45.96 | 42.73 | 39.98 |
| Qwen3-4B-Base | TTRL | 16.67 | 17.81 | 57.50 | 80.40 | 45.96 | 43.18 | 43.59 |
| Qwen3-4B-Base | **TTCS (Ours)** | **25.00** | **19.58** | **60.00** | **81.80** | **52.21** | **44.66** | **47.21** |

### Ablation Study
Ablations on Qwen2.5-Math-1.5B isolate the impact of synthesizer co-adaptation, online data filtering, and diversity penalties.

| Config | AMC23 Score | AMC23 $\Delta$ | Olympiad Score | Olympiad $\Delta$ | Minerva Score | Minerva $\Delta$ |
|--------|-------------|----------------|----------------|-------------------|---------------|------------------|
| TTCS (Full) | 62.50 | — | 36.05 | — | 40.44 | — |
| w/o Synthesizer Training (frozen base) | 55.00 | $\downarrow 7.50$ | 32.79 | $\downarrow 3.26$ | 37.50 | $\downarrow 2.94$ |
| w/o Online Data Filter (all samples) | 60.00 | $\downarrow 2.50$ | 33.68 | $\downarrow 2.37$ | 38.60 | $\downarrow 1.84$ |
| w/o Diversity Penalty (no similarity terms) | 55.00 | $\downarrow 7.50$ | 35.31 | $\downarrow 0.74$ | 39.34 | $\downarrow 1.10$ |

### Key Findings
- **Online synthesizer adaptation is vital**: Freezing the question synthesizer causes a steep drop of 7.50 points on AMC23, proving that static question generators cannot keep pace with the solver's moving capability boundary.
- **Dynamic co-evolution beats a frozen stronger teacher**: Replacing the co-evolving 1.5B synthesizer with a frozen Qwen2.5-14B-Instruct model yields only a +2.66 average gain, whereas the self-evolving 1.5B TTCS achieves a +5.34 gain, confirming that curriculum adaptability matters more than static teacher power.
- **High data efficiency under scarce test samples**: On AIME24 with only 10% test data (3 questions), TTCS improves accuracy to 13.33%, outperforming TTRL's 9.48% and demonstrating robust supervision amplification.
- **Positive cross-domain generalization**: Adapting on AIME25 transfers directly to broader benchmarks like MMLU-Pro and SuperGPQA, consistently outpacing R-Zero and TTRL and demonstrating that the model learns general reasoning capabilities rather than memorizing dataset artifacts.

## Highlights & Insights
- **Conceptual shift in test-time compute**: Instead of spending compute repeatedly sampling identical intractable prompts, TTCS anchors on the test question to dynamically build an adaptive local training curriculum.
- **Variance-optimal capability reward**: Rooted in Bernoulli variance principles, targeting self-consistency $s \approx 0.5$ mathematically maximizes policy gradient updates, concentrating training precisely where learning potential is highest.
- **Fully autonomous co-evolution**: Eliminates reliance on external verifiers, expensive proprietary models, or formal theorem engines, establishing a self-contained learning loop from a single open base model.

## Limitations & Future Work
- **Inference latency and compute overhead**: Alternating question generation, multi-sample rollouts, and parameter backward passes during test time significantly increases computational requirements compared to standard forward decoding.
- **Extension to open-ended tasks**: The current majority voting self-consistency reward relies on answer verifiability, which limits immediate applicability to open-ended generation tasks lacking definitive discrete outcomes.
- **Long-term stability and catastrophic forgetting**: While KL regularization mitigates policy collapse, mitigating potential catastrophic forgetting during extended multi-iteration test-time adaptation warrants deeper exploration.

## Related Work & Insights
- **vs TTRL (Zuo et al., 2025)**: TTRL optimizes exclusively on raw test questions, suffering from incorrect majority voting consensus on hard queries; TTCS synthesizes intermediate variants to provide reliable gradient signals.
- **vs R-Zero (Huang et al., 2025)**: R-Zero generates synthetic challenges completely unanchored from test tasks, making it vulnerable to task drift; TTCS conditions generation directly on test questions to maintain grounded relevance.
- **vs AlphaProof (Hubert et al., 2025)**: AlphaProof leverages stronger teacher LLMs and formal proof environments; TTCS operates in natural language without teacher models or formal checkers.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Reimagines test-time compute scaling by treating test questions as curriculum synthesis anchors.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Thoroughly evaluated across multiple model families, competition datasets, ablations, and cross-domain transfers.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorously structured with clear mathematical derivations and illustrative qualitative progression cases.
- Value: ⭐⭐⭐⭐⭐ Demonstrates a practical, teacher-free avenue for continuous autonomous self-evolution in foundation models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Compute-Aligned Training: Optimizing for Test-Time Inference](https://en.papernotes.org/NeurIPS2026/llm_reasoning/compute_aligned_training_optimizing_for_test_time_inference/)
- [\[NeurIPS 2026\] Confidence-Calibrated Inference Expansion for Evaluator-Guided Test-Time Reasoning](https://en.papernotes.org/NeurIPS2026/llm_reasoning/confidence_calibrated_inference_expansion_for_evaluator_guided_test_time_reasoni/)
- [\[NeurIPS 2026\] Learning Robust Reasoning through Guided Adversarial Self-Play](learning_robust_reasoning_through_guided_adversarial_self_play.md)
- [\[NeurIPS 2026\] Beyond What Seems Necessary: Hidden Gains from Scaling Training-Time Reasoning Length](https://en.papernotes.org/NeurIPS2026/llm_reasoning/beyond_what_seems_necessary_hidden_gains_from_scaling_training_time_reasoning_le/)
- [\[NeurIPS 2026\] Seirênes: Adversarial Self-Play with Evolving Distractions for LLM Reasoning](https://en.papernotes.org/NeurIPS2026/llm_reasoning/seir%C3%AAnes_adversarial_self_play_with_evolving_distractions_for_llm_reasoning/)

</div>

<!-- RELATED:END -->
