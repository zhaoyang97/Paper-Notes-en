---
title: >-
  [Paper Note] Gradients Know What Outcomes Don’t: Unlocking Reinforcement Learning for LLM Reasoning with Gradient-Aligned Rewards
distinctions: [Oral]
description: >-
  [EMNLP 2026][LLM Reasoning][Reinforcement Learning] Proposes Gradient-Aligned Reward (GAR) to unlock dense process supervision for RLVR by computing cosine similarity between truncated output-layer gradients of rollouts and expert-anchor CoTs, boosting competition math accuracy with under 9% overhead.
tags:
  - EMNLP 2026
  - LLM Reasoning
  - Reinforcement Learning
  - Process Supervision
  - RLVR
date: 2026-11-09
content_hash: cd57fb99ab882f99
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/llm_reasoning/gradients_know_what_outcomes_dont_unlocking_reinforcement_learning_for_llm_reaso/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/llm_reasoning/gradients_know_what_outcomes_dont_unlocking_reinforcement_learning_for_llm_reaso/) for clean math rendering, diagrams, and cross-venue search.

# Gradients Know What Outcomes Don’t: Unlocking Reinforcement Learning for LLM Reasoning with Gradient-Aligned Rewards

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.594/)  
**Code**: [https://github.com/LQgdwind/GAR](https://github.com/LQgdwind/GAR)  
**Area**: LLM Reasoning  
**Keywords**: Reinforcement Learning, Gradient-Aligned Rewards, Process Supervision, RLVR, LLM Reasoning  
**Web**: [https://en.papernotes.org/EMNLP2026/llm_reasoning/gradients_know_what_outcomes_dont_unlocking_reinforcement_learning_for_llm_reaso/](https://en.papernotes.org/EMNLP2026/llm_reasoning/gradients_know_what_outcomes_dont_unlocking_reinforcement_learning_for_llm_reaso/)  

## TL;DR
Addressing the flat-reward pathology in reinforcement learning from verifiable rewards (RLVR) where correct reasoning paths are indistinguishable, this paper proposes Gradient-Aligned Reward (GAR), an online process reward mechanism that measures cosine similarity between truncated output-layer gradient-activation vectors of policy rollouts and expert chain-of-thought anchors, delivering consistent gains on competition-level math benchmarks with under 9% wall-clock overhead.

## Background & Motivation
Reinforcement learning from verifiable rewards (RLVR, exemplified by DeepSeek-R1-Zero) has established itself as a transformative paradigm for eliciting long-horizon chain-of-thought (CoT) reasoning in large language models without prior supervised fine-tuning. By relying exclusively on a binary verifier that checks final-answer correctness, models autonomously discover self-correction, verification, and structured search behaviors. However, this absolute dependence on sparse binary outcome signals introduces a severe credit assignment pathology: once multiple sampled rollouts for a given prompt produce the correct answer, the verifier assigns an identical reward of 1 to every single one of them. Under group-relative policy optimization (GRPO), the relative advantage among these correct trajectories collapses to zero, depriving the policy gradient of any informative signal to preferentially reinforce higher-quality, structurally rigorous reasoning traces.

Existing attempts to provide denser process-level supervision suffer from acute bottlenecks across multiple dimensions. Rule-based heuristic reward shaping (such as length penalties or strict structural constraints) operates exclusively on superficial formatting proxies, failing to evaluate whether the underlying reasoning logic genuinely engages the necessary mathematical concepts while frequently inviting reward-hacking behaviors. Conversely, process reward models (PRMs) provide step-level guidance but require tens of thousands of human or automated step-by-step annotations, and their offline-trained discriminative distributions inexorably drift from the actively shifting distribution of the online policy. Paradoxically, widely used reasoning corpora like NuminaMath-CoT already provide reference expert solutions for each problem, yet standard RLVR pipelines completely discard these solutions because no scalable mechanism exists to convert them into dense, process-level training signals.

Recognizing that surface texts can vary widely while the underlying mathematical logic remains structurally constrained, the authors observe that if two correct trajectories implement equivalent reasoning logic, their induced gradient directions through the policy's parameter space must remain closely aligned, whereas semantically incompatible reasoning pathways activate largely disjoint computational circuits. **Core idea: convert existing dataset-provided expert chain-of-thought solutions into gradient-space reference vectors via truncated backpropagation through only the output projection layer, scoring correct rollouts by their cosine similarity with this anchor to provide dense, non-degrading process rewards within standard RLVR.**

## Method

### Overall Architecture
The GAR framework operates as a lightweight, online reward hook seamlessly embedded within standard group-relative policy optimization steps. The workflow comprises four principal stages: First, the policy samples $K$ rollouts for a given prompt, and a binary outcome verifier acts as a hard filter, immediately discarding incorrect or structurally malformed trajectories. Second, for each verified-correct rollout and its paired expert-anchor solution, a forward pre-hook intercepts the final hidden states before the language model head, performing truncated backpropagation through only the output projection layer. Third, the resulting token-level gradients are element-wise multiplied with hidden states and averaged into an $L_2$-normalized gradient-activation vector to evaluate cosine alignment against the expert anchor. Fourth, the alignment bonuses are group-centered across the correct subset, clipped to be non-negative, and combined with the base correctness reward to produce the final enriched reward for policy gradient updates.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Prompt x and Expert Anchor a"] --> B["Stage 1: Outcome Verifier Gate<br/>Sample K rollouts and filter out incorrect responses"]
    B -->|Failed Verification| C["Assign format penalty p and skip gradient computation"]
    B -->|Correct Subset P(x)| D["Stage 2: Truncated Output-Layer Backprop<br/>Capture hidden states and backprop through LM Head only"]
    A -->|Cached per prompt in batch| E["Expert Anchor Gradient Cache<br/>Compute once per prompt group to achieve O(1) cost"]
    D --> F["Stage 3: Gradient-Activation Alignment<br/>Element-wise product, L2 normalize, and cosine score"]
    E --> F
    F --> G["Stage 4: Group-Normalized Safe Reward Shaping<br/>Mean-center over correct subset and apply max(0, .) clip"]
    G --> H["Output enriched reward r_GAR for GRPO policy updates"]
```

### Key Designs

**1. Outcome Verifier Gate: Preventing Spurious Reward Inflation and Eliminating Wasted Compute**

To counter the critical risk that optimizing for gradient alignment alone might reward incorrect rollouts that superficially mimic expert parameter dynamics without solving the problem, GAR enforces the outcome verifier as an uncompromising hard gate. For any rollout response $y_i$, gradient extraction and alignment scoring are triggered if and only if its raw binary correctness reward satisfies $r_{\text{raw}}(x, y_i) > 0$ and all structural tags (`<think>...</think>`) are strictly valid; any incorrect or malformed response is immediately assigned a non-positive penalty $r_{\text{GAR}}(x, y_i) = p(y_i) \le 0$. Beyond theoretically precluding the policy from exploiting spurious gradient directions to inflate rewards on incorrect answers, this gating mechanism confines the computational overhead of truncated backward passes strictly to the verifier-passing fraction of rollouts—automatically pruning 40% to 70% of redundant backward passes during early training phases when model accuracy is low.

**2. Truncated Output-Layer Backpropagation: Compact Surrogate Preserving NTK Geometry**

To resolve the computational intractability of backpropagating full-parameter gradients $\nabla_\theta \mathcal{L} \in \mathbb{R}^{|\theta|}$ for every sampled trajectory across large rollout batches, GAR introduces a truncated gradient surrogate restricted entirely to the output projection layer (LM Head). For a prompt-response sequence of length $n = |x| + |y|$, a forward pre-hook intercepts the final hidden representation $H \in \mathbb{R}^{n \times d}$ directly before the output layer and detaches it from the computational graph, freezing the entire Transformer backbone. The cross-entropy loss is evaluated exclusively over the response token span $T_y$:

$$\mathcal{L} = \frac{1}{|T_y|} \sum_{t \in T_y} \ell(W_o \tilde{h}_t + b_o, y_{t+1})$$

The backward pass computes gradients exclusively with respect to the detached hidden vectors $\tilde{h}_t$, producing compact gradient vectors $G_t = \partial \mathcal{L}/\partial \tilde{h}_t \in \mathbb{R}^d$. Because the vocabulary projection matrix $W_o \in \mathbb{R}^{|V| \times d}$ is treated as a frozen constant during the backward pass, no parameter gradients are accumulated in $W_o$ itself. Theoretical analysis establishes that the cosine similarity of these truncated vectors is bi-Lipschitz equivalent to the normalized empirical Neural Tangent Kernel (NTK) similarity computed over the entire output layer, thereby preserving the relative functional ordering of candidate reasoning trajectories under mild regularity conditions.

**3. Gradient-Activation Alignment: Multiplicative Factorization for Deep Reasoning Verification**

To prevent gradient vectors from degenerating under superficial phrasing variations and lexical substitutions, GAR forms an element-wise Hadamard product between the gradient $G_t$ and the corresponding hidden state $\tilde{h}_t$:

$$S_t = G_t \odot \tilde{h}_t, \quad \bar{s} = \frac{1}{|T_y|} \sum_{t \in T_y} S_t, \quad v = \frac{\bar{s}}{\|\bar{s}\|_2}$$

This formulation admits a first-order interpretation as the linearized, per-dimension sensitivity contribution to the model's sequence log-likelihood. Theorem 2 formally proves that when evaluating the inner product between candidate vector $v_i$ and expert vector $v_a$, the underlying NTK similarity decomposes multiplicatively into two dominant axes:

$$\langle g_o(x, y), g_o(x, a) \rangle \approx (\bar{\delta}_y^\top \bar{\delta}_a) \cdot (\bar{h}_y^\top \bar{h}_a)$$

The first term reflects alignment in token-level prediction-error profiles ($\bar{\delta}$), while the second reflects shared internal feature representation usage ($\bar{h}$). This multiplicative structure requires candidate rollouts to agree with the expert anchor in both derivation residual flow and activation subspace utilization; if an alternative trajectory arrives at the correct answer through a radically different computational pathway that relies on disjoint latent features, its cosine score drops close to zero, ensuring robust discrimination between derivation strategies.

**4. Group-Normalized Safe Reward Shaping: Unbiased Centering and Monotonic Alignment Guarantees**

To eliminate global baseline shifts caused by variable problem difficulty and protect the primary objective of answer correctness, GAR centers the cosine bonus within the correct subset and applies a non-negative clipping threshold. For each prompt, the intra-group mean bonus $\bar{b}(x) = \frac{1}{|\mathcal{P}(x)|}\sum_{y \in \mathcal{P}(x)} b(y)$ is computed exclusively over the verified-correct subset $\mathcal{P}(x)$, yielding the centered bonus $\hat{b}(y_i) = b(y_i) - \bar{b}(x)$. The composite reward function is formulated as:

$$r_{\text{GAR}}(x, y_i) = \begin{cases} r_{\text{base}} + \beta \cdot \max(0, \hat{b}(y_i)) + p(y_i), & \text{if } r_{\text{raw}} > 0, \\ p(y_i), & \text{otherwise} \end{cases}$$

Group centering guarantees unbiasedness ($\mathbb{E}_{y \in \mathcal{P}(x)}[\hat{b}(y)] = 0$), preventing easily aligned problems from artificially dominating the policy gradient while ensuring intra-correct advantage variance is strictly non-zero whenever rollout alignments vary. Furthermore, the $\max(0, \cdot)$ operator guarantees that any correct response receives at least $r_{\text{base}}$ (default 1.0), strictly preserving non-degradation and strict incentive separation ($r_{\text{GAR}}(x, y_{\text{correct}}) - p \ge r_{\text{base}} > 0 \ge r_{\text{GAR}}(x, y_{\text{incorrect}})$). This formulation guarantees that single-step GRPO updates monotonically non-decrease expected rollout alignment with the expert reference ($\bar{C}_{t+1} \ge \bar{C}_t$).

### Loss & Training
- **Training Setup**: Built upon the SLIME / Megatron training infrastructure, conducting full-parameter policy optimization directly from Qwen3-4B-Base and Qwen3-8B-Base checkpoints without SFT warmup.
- **Hyperparameter Specifications**: Training spans 400 steps with global batch size 128 prompts and $K = 16$ rollouts per prompt (2,048 candidate trajectories per optimization step). Base reward $r_{\text{base}} = 1.0$, bonus scaling coefficient $\beta = 0.5$, format penalty $p(y_i) = -0.6$, and maximum GAR computation span $L = 768$ tokens.
- **Anchor Caching**: For each prompt group, the expert chain-of-thought anchor is processed once and cached by `(tokenized_prompt, anchor_text)` across the rollout batch, amortizing the anchor calculation cost from $O(K)$ down to $O(1)$.
- **Optimization Objective**: Standard clipped surrogate objective of GRPO with KL regularization:

$$\mathcal{L}_{\text{GRPO}}(\theta) = \mathbb{E}\left[ \min\left( \rho_i A_i, \text{clip}(\rho_i, 1-\epsilon_c, 1+\epsilon_c) A_i \right) \right] - \beta_{\text{KL}} \mathbb{D}_{\text{KL}}(\pi_\theta \parallel \pi_{\text{ref}})$$

where group-relative advantage $A_i$ is computed from the enriched $r_{\text{GAR}}$ reward distribution.

## Key Experimental Results

### Main Results
All models are evaluated on four competition-level mathematics benchmarks (IMO-AnswerBench, HMMT February 2026, HMMT February 2025, and AIME 2026) across 10 independently seeded runs, reporting pass@$k$ metrics.

| Model | Method | IMO-Ans P@1 | IMO-Ans P@16 | HMMT'26 P@1 | HMMT'26 P@16 | HMMT'25 P@1 | HMMT'25 P@16 | AIME'26 P@1 | AIME'26 P@16 |
|---|---|---|---|---|---|---|---|---|---|
| **Qwen3-4B** | Base (no RL) | 3.05 | 21.91 | 0.61 | 5.76 | 0.17 | 4.34 | 1.17 | 13.00 |
| | + GRPO | 7.96 | 31.72 | 2.42 | 15.30 | 3.83 | 13.51 | 6.83 | 27.67 |
| | + REINFORCE++ | 6.86 | 29.76 | 3.33 | 18.03 | 3.17 | 15.33 | 7.67 | 29.34 |
| | + MASPO | 7.01 | 30.32 | 2.73 | 15.76 | 3.67 | 16.49 | 7.83 | 30.33 |
| | + Grad2Reward | 7.76 | 31.46 | 2.58 | 15.60 | 3.33 | 13.17 | 6.50 | 30.50 |
| | + G2RL | 8.10 | 32.59 | 2.88 | 16.06 | 3.50 | 13.50 | 7.33 | 30.67 |
| | **+ GAR-REINFORCE++** | 7.05 | 30.88 | **4.39** | **19.24** | 4.83 | **17.00** | 8.00 | **31.50** |
| | *Relative Gain (vs R++)* | *+2.8%* | *+3.8%* | *+31.8%* | *+6.7%* | *+52.4%* | *+10.9%* | *+4.3%* | *+7.4%* |
| | **+ GAR-GRPO** | **8.76** | **33.76** | 3.18 | 16.52 | **5.00** | 15.50 | **8.50** | 29.66 |
| | *Relative Gain (vs GRPO)* | *+10.1%* | *+6.4%* | *+31.4%* | *+8.0%* | *+30.5%* | *+14.7%* | *+24.5%* | *+7.2%* |
| **Qwen3-8B** | Base (no RL) | 3.54 | 23.79 | 0.91 | 7.57 | 0.67 | 6.49 | 2.00 | 12.16 |
| | + GRPO | 6.99 | 31.05 | 4.24 | 15.46 | 4.50 | 18.00 | 8.00 | 33.83 |
| | + REINFORCE++ | 6.83 | 29.74 | 4.09 | 14.85 | 4.33 | 19.84 | 8.17 | 33.00 |
| | + MASPO | 6.60 | 30.89 | 4.70 | 15.00 | 4.50 | 19.67 | 8.50 | 34.17 |
| | + Grad2Reward | 6.24 | 29.76 | 4.09 | 13.94 | 3.67 | 17.84 | 7.17 | 34.66 |
| | + G2RL | 7.53 | 31.93 | 4.39 | 16.21 | 4.83 | 18.83 | 8.33 | 35.00 |
| | **+ GAR-REINFORCE++** | 7.76 | 32.38 | 4.85 | **17.88** | 5.83 | **21.84** | 8.67 | 35.50 |
| | *Relative Gain (vs R++)* | *+13.6%* | *+8.9%* | *+18.6%* | *+20.4%* | *+34.6%* | *+10.1%* | *+6.1%* | *+7.6%* |
| | **+ GAR-GRPO** | **8.14** | **33.73** | **5.15** | 17.73 | **6.00** | 19.83 | **9.17** | **36.49** |
| | *Relative Gain (vs GRPO)* | *+16.5%* | *+8.6%* | *+21.5%* | *+14.7%* | *+33.3%* | *+10.2%* | *+14.6%* | *+7.9%* |

### Ablation Study
Ablation experiments on Qwen3-8B-Base on AIME 2026 isolate the impact of removing individual components from both GRPO and REINFORCE++ optimization backbones.

| Configuration | Optimizer | AIME'26 Pass@1 (%) | AIME'26 Pass@4 (%) | AIME'26 Pass@16 (%) | Note |
|---|---|---|---|---|---|
| **GAR (Full)** | GRPO | **9.53** | **19.14** | **36.83** | Complete proposed model |
| Raw-Gradient (w/o activation weighting) | GRPO | 9.26 | 17.81 | 34.50 | Unweighted gradients suffer from surface phrasing noise |
| Outcome-Only | GRPO | 8.42 | 15.63 | 33.17 | Degrades to standard binary GRPO baseline |
| GAR-Only (w/o verifier gate) | GRPO | 4.18 | 6.98 | 16.50 | Catastrophic failure; exploits spurious gradient alignment |
| **GAR (Full)** | REINFORCE++ | **8.77** | **18.17** | **35.50** | Complete proposed model on REINFORCE++ |
| Raw-Gradient (w/o activation weighting) | REINFORCE++ | 7.98 | 14.18 | 25.83 | Unweighted gradient instability harms REINFORCE++ severely |
| Outcome-Only | REINFORCE++ | 7.23 | 14.56 | 29.83 | Standard REINFORCE++ binary baseline |
| GAR-Only (w/o verifier gate) | REINFORCE++ | 3.86 | 7.40 | 15.55 | Severe policy collapse in absence of correctness gate |

Additionally, analyzing gradient cosine similarity across six training problems with distinct known solution paths reveals that rollouts following the same derivation strategy as the expert anchor yield mean alignment $\bar{b}_{\text{same}} = 0.45$, whereas alternative valid derivation paths yield $\bar{b}_{\text{diff}} = 0.13$—a statistically significant **3.5× ratio** confirming that gradient alignment evaluates reasoning logic rather than lexical formatting.

### Key Findings
- **Pass@1 Concentrates Substantial Relative Gains**: Relative improvements over base optimizers are most pronounced at $k=1$, reaching up to +52.4% on HMMT 2025 for 4B and +21.5% on HMMT 2026 for 8B. This proves that GAR actively steers the policy toward high-likelihood, high-conviction expert solutions rather than relying on diffuse sampling.
- **Outcome Verifier Gate is Indispensable**: Disabling the verifier gate (GAR-Only) causes Pass@1 on AIME 2026 to plunge to 4.18% (GRPO) and 3.86% (REINFORCE++). Gradient alignment operates effectively strictly as a process-level refinement of correctness, not as a replacement for outcome verification.
- **Robust Out-of-Domain Reasoning Transfer**: Models trained purely on math transfer zero-shot to GPQA Diamond and MMLU-Pro. At 4B scale, GAR-GRPO outperforms GRPO by +2.57 Pass@1 on GPQA and +2.41 Pass@1 on MMLU-Pro; at 8B scale, it achieves 34.85% (+2.02) and 54.72% (+2.28) respectively, proving that the learned gradient alignment encodes generalizable logical structures.
- **Minimal Wall-Clock Overhead (<9%)**: On 4×A100 GPUs with Qwen3-8B ($K=16$), step time increases from 185s (GRPO) to 200s (GAR-GRPO), incurring only **8.3%** overhead. In contrast, multi-layer gradient methods like G2RL require 254s (+37.1%) and LLM-judge-based Grad2Reward takes 266s (+43.7%).

## Highlights & Insights
- **Free Process Supervision from Dormant Training Annotations**: Standard training corpora like NuminaMath-CoT already pair problems with verified CoTs. GAR ingeniously repurposes these passive texts into dynamic gradient references, eliminating the massive annotation cost of external PRMs.
- **Hadamard Weighting Bypasses Textual Paraphrasing**: Raw gradients can be volatile and vulnerable to surface stylistic variations. Multiplying token gradients element-wise with detached hidden activations ($G_t \odot \tilde{h}_t$) isolates parameter sensitivities where representation activations actually concentrate.
- **Multiplicative Decomposition Separates Logic from Syntax**: Theoretical analysis shows the alignment score factorizes into a prediction-error term and an activation-pattern term, rigorously explaining why candidate trajectories relying on fundamentally different mathematical paradigms (e.g. complex rotation vs. coordinate distance formulas) exhibit orthogonal gradient projections.

## Limitations & Future Work
- **Single-Anchor Bias and Suppression of Novel Strategies**: Because each prompt relies on a single canonical expert solution from NuminaMath-CoT, equally valid or more creative alternative derivations that activate disjoint latent dimensions receive low alignment scores, potentially narrowing reasoning diversity over extended training horizons.
- **Unverified in Open-Ended and Interactive Environments**: Evaluation is currently focused on formal mathematical reasoning and multiple-choice benchmarks. Its efficacy in open-ended agentic execution, interactive tool use, or long-form code generation remains an open question.
- **Future Directions**: Constructing dynamic multi-anchor reference pools that encompass diverse proof strategies, and investigating multi-layer or intermediate attention-head truncated projections for complex reasoning domains.

## Related Work & Insights
- **vs GRPO / REINFORCE++**: Traditional critic-free RLVR assigns identical binary rewards to all correct rollouts, causing intra-group relative advantages to collapse to 0; GAR introduces non-zero process-level variance among correct trajectories while guaranteeing safe reward shaping.
- **vs Process Reward Models (PRMs, e.g., Math-Shepherd, Let's Verify Step by Step)**: PRMs demand dedicated external networks and expensive step-level human/synthetic labels, suffering from out-of-distribution drift; GAR requires zero auxiliary models, operates within the policy's own parameter space, and adapts dynamically alongside policy updates.
- **vs Grad2Reward / G2RL**: Grad2Reward incurs >43% wall-clock overhead due to full backward passes through external judges, while G2RL incurs >37% overhead from multi-layer computations; GAR restricts backpropagation strictly to the output projection layer and caches anchors, achieving superior performance with only 8.3% overhead.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant mathematical conceptualization of turning dormant reference answers into online gradient-space process rewards via truncated backpropagation.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive 10-run benchmarks across two model scales, four competition-grade math datasets, two transfer benchmarks, and complete ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptional clarity, rigorously bridging NTK theoretical proofs, modular pipeline design, and real-world system optimization.
- Value: ⭐⭐⭐⭐⭐ Highly actionable paradigm that dramatically boosts RL reasoning capabilities at negligible computational overhead, offering immediate utility for open-source reasoning models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[EMNLP 2026\] MENTOR: Reinforcement Learning via Flexible Teacher-Optimized Rewards for Tool-Use Distillation](mentor_reinforcement_learning_via_flexible_teacher-optimized_rewards_for_tool-us.md)

</div>

<!-- RELATED:END -->
