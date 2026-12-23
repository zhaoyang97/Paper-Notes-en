---
title: >-
  [Paper Note] Stabilizing Knowledge, Promoting Reasoning: Dual-Token Constraints for RLVR
description: >-
  [NeurIPS 2026][Reinforcement Learning][RLVR] To tackle the uniform constraint dilemma in conventional RLVR and the sequential credit assignment disruption caused by token isolation, Archer introduces an entropy-aware dual-anchor framework that preserves joint autoregressive optimization while dynamically modulating local proximal clipping boundaries and global reference-policy KL penalties based on intra-response entropy quantiles.
tags:
  - "NeurIPS 2026"
  - "Reinforcement Learning"
  - "RLVR"
  - "GRPO"
  - "entropy-aware optimization"
  - "dual-anchor trust region"
  - "knowledge preservation"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/stabilizing_knowledge_promoting_reasoning_dual-token_constraints_for_rlvr/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/stabilizing_knowledge_promoting_reasoning_dual-token_constraints_for_rlvr/) for clean math rendering, diagrams, and cross-venue search.

# Stabilizing Knowledge, Promoting Reasoning: Dual-Token Constraints for RLVR

**Conference**: NeurIPS 2026  
**arXiv**: [2507.15778](https://arxiv.org/abs/2507.15778)  
**Area**: reinforcement_learning  
**Keywords**: RLVR, GRPO, entropy-aware optimization, dual-anchor trust region, knowledge preservation  
**Web**: [https://en.papernotes.org/NeurIPS2026/reinforcement_learning/stabilizing_knowledge_promoting_reasoning_dual-token_constraints_for_rlvr/](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/stabilizing_knowledge_promoting_reasoning_dual-token_constraints_for_rlvr/)  

## TL;DR
To tackle the uniform constraint dilemma in conventional RLVR and the sequential credit assignment disruption caused by token isolation, Archer introduces an entropy-aware dual-anchor framework that preserves joint autoregressive optimization while dynamically modulating local proximal clipping boundaries and global reference-policy KL penalties based on intra-response entropy quantiles.

## Background & Motivation
Reinforcement Learning with Verifiable Rewards (RLVR) has emerged as a cornerstone for unlocking post-training reasoning capabilities in large language models, as evidenced by breakthroughs in DeepSeek-R1 and OpenAI's "o" series. However, dominant RLVR paradigms such as GRPO uniformly apply identical optimization constraints and reward signals across every generated token within a response. Cognitive and empirical investigations demonstrate that reinforcement learning improves model reasoning primarily by orchestrating existing capabilities—activating reflective, planning, and backtracking behaviors—rather than introducing novel factual memory or primitive arithmetic skills. High-entropy tokens naturally cluster at crucial reasoning forks and logical transitions, making them highly sensitive to exploratory policy updates. Conversely, low-entropy tokens predominantly govern factual retrieval, standard grammar, and word suffixes, functioning as stable anchors of the model's foundational knowledge.

Recognizing this token heterogeneity, recent approaches attempt to differentiate token updates by either masking low-entropy tokens or scheduling asynchronous updates across token subsets. Yet, these isolation techniques run directly counter to the autoregressive nature of language modeling. Autoregressive token generation inherently chains subsequent predictions to prior context; completely severing gradients or isolating tokens ruptures credit assignment across the reasoning trajectory. This disruption severely destabilizes training dynamics, accelerates n-gram repetition, and precipitates premature policy collapse.

The fundamental optimization challenge is thus how to allocate policy movement budgets adaptively without fracturing sequential autoregressive dependencies. Within each policy step, the model requires larger trust regions on uncertain reasoning junctures to explore promising alternative transitions, while contracting trust regions around factual tokens to protect reliable priors. Over long-horizon training, reasoning-critical tokens should be permitted to drift further toward reward-maximizing behaviors, whereas factual tokens must remain tightly anchored to the base pretrained distribution. **Core idea: preserve end-to-end joint optimization across the entire sequence while utilizing zero-shot intra-response entropy quantiles to dynamically coordinate a local proximal clipping anchor and a global reference-policy KL regularization anchor.**

## Method

### Overall Architecture
Archer reconstructs the trust region geometry for fine-grained token-conditioned RLVR training. Given a batch of prompts, the policy model samples rollout responses autoregressively, and a verifier scores solutions to derive group relative advantages. When computing policy gradient objectives, Archer first calculates token entropy distributions within each response to extract an adaptive quantile threshold, partitioning tokens into reasoning-sensitive (high-entropy) and knowledge-stable (low-entropy) categories. Archer then dynamically assigns differentiated local clipping ranges and global KL divergence penalties to each token position, executing joint backward propagation across all tokens without masking.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Batch Prompt Rollout Sampling"] --> B["Intra-Response Entropy Quantile Gating<br/>Zero-shot thresholding & token classification"]
    B --> C["Dual-Anchor Trust Region Allocation<br/>Adaptive local clipping & global KL weighting"]
    C --> D["Joint Autoregressive Policy Optimization<br/>Differentiated GRPO loss backward update"]
    D --> E["Updated Policy Model with Emergent Reasoning"]
```

### Key Designs

**1. Intra-Response Entropy Quantile Gating: mitigating batch-level skew and tail misclassification**
Prior critical token identification typically relies on batch-wide fixed entropy thresholds or covariance statistics. However, average entropy fluctuates substantially across distinct prompts due to task complexity, and even across independent rollouts of the exact same prompt. Under a uniform batch threshold, prompts yielding lower overall entropy suffer severe under-representation—only 4.34% of tokens might be identified as high-entropy at the 80th percentile—thereby suppressing vital reasoning inflection points. Conversely, naturally verbose or high-entropy prompts exhibit artificially inflated high-entropy ratios. Archer computes entropy quantiles independently within each response $o^i$. Given token entropy $e_t^i$ at position $t$, the response-level quantile threshold $\tau_{\rho}^i$ is defined as:
$$\tau_{\rho}^i = \operatorname{Quantile}\left(\{e_t^i\}_{t=1}^{|o^i|}, \rho\right)$$
The gating variable $\omega_t^i = \mathbb{I}(e_t^i \ge \tau_{\rho}^i) \in \{0, 1\}$ provides zero-shot, calibrated separation of the top $1-\rho$ reasoning forks in every response, effectively neutralizing cross-prompt entropy bias.

**2. Local Proximal Anchor: differentiated clipping ranges for balanced exploration and stability**
Standard GRPO enforces a static clipping threshold $\varepsilon$ (e.g., 0.2) on the importance sampling ratio $r_t^i(\theta) = \frac{\pi_\theta(o_t^i \mid q, o_{<t}^i)}{\pi_{\theta_{\text{old}}}(o_t^i \mid q, o_{<t}^i)}$ to prevent destructive single-step updates. Masking low-entropy tokens outright severs autoregressive context propagation, whereas granting them broad clipping boundaries risks catastrophic drift from noisy rollout rewards. Archer establishes a token-conditioned proximal boundary:
$$\varepsilon(e_t^i) = \omega_t^i \varepsilon^{\text{r}} + (1 - \omega_t^i) \varepsilon^{\text{k}}$$
where a relaxed threshold $\varepsilon^{\text{r}} = 0.5$ is assigned to reasoning tokens and a tight threshold $\varepsilon^{\text{k}} = 0.2$ protects factual tokens. When advantage $\hat{A}_t^i > 0$, reasoning tokens access expanded positive update zones; when $\hat{A}_t^i < 0$, unpromising reasoning paths encounter more decisive penalty contraction, while factual predictions stay shielded within safe proximal boundaries.

**3. Global Reference-Policy Anchor: adaptive KL penalties guarding against long-horizon policy collapse**
Recent RLVR literature frequently advocates discarding the reference policy KL penalty $\mathbb{D}_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})$. Nevertheless, empirical analysis shows that complete removal of KL constraints on models without extensive prior SFT causes sharp entropy collapse, surging n-gram repetition, and degraded performance over prolonged training. Conversely, enforcing rigid, uniform KL penalties across all positions throttles policy exploration at crucial decision forks. Archer decouples the global anchor into token-differentiated regularizers:
$$\beta(e_t^i) = \omega_t^i \beta^{\text{r}} + (1 - \omega_t^i) \beta^{\text{k}}$$
By setting $\beta^{\text{r}} = 0.0$, reasoning tokens explore novel reward-aligned logical pathways with unrestricted flexibility, while configuring $\beta^{\text{k}} = 0.001$ firmly anchors knowledge tokens to the base distribution, successfully reconciling aggressive reasoning discovery with foundational model stability.

### Loss & Training
Synthesizing the local proximal anchor and global reference-policy anchor yields Archer's unified optimization objective:
$$\mathcal{J}_{\text{Archer}}(\theta) = \mathbb{E}_{(q,a)\sim\mathcal{D}, \{o^i\}_{i=1}^G \sim \pi_{\theta_{\text{old}}}(\cdot\mid q)} \left[ \frac{1}{\sum_{i=1}^G |o^i|} \sum_{i=1}^G \sum_{t=1}^{|o^i|} \left( \min\left(r_t^i(\theta)\hat{A}_t^i, \operatorname{clip}\left(r_t^i(\theta), 1-\varepsilon(e_t^i), 1+\varepsilon(e_t^i)\right)\hat{A}_t^i\right) - \beta(e_t^i)\mathbb{D}_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}}) \right) \right]$$
In practice, training is implemented in the verl framework across 2 compute nodes equipped with 16 NVIDIA H800 (80GB) GPUs. Each prompt generates $G=16$ rollouts with temperature 1.0, learning rate $1\times 10^{-6}$, and batch size 64. Default hyperparameters set $\rho = 0.8$, clipping thresholds $\varepsilon^{\text{r}} = 0.5$ and $\varepsilon^{\text{k}} = 0.2$, and KL penalty coefficients $\beta^{\text{r}} = 0.0$ and $\beta^{\text{k}} = 0.001$.

## Key Experimental Results

### Main Results
Evaluation spans 6 mathematical reasoning benchmarks (AIME24, AIME25, AMC23, MATH-500, Minerva Math, OlympiadBench) and 2 competitive coding benchmarks (LiveCodeBench v5 and v6). Base architectures include DeepSeek-R1-Distill-Qwen-1.5B and Qwen3 series (4B, 8B, 30B-A3B in non-thinking mode).

| Benchmark / Scale | Metric | Base Model | GRPO Baseline | SOTA Baselines (DeepScaleR / Nemotron) | Archer (Ours) | Relative Gain |
|---|---|---|---|---|---|---|
| **Math Benchmarks Avg. (1.5B)** | avg@K | 46.8 | 53.5 | 53.5 (DeepScaleR) / 58.7 (Nemotron) | **59.1** | +5.6 vs GRPO |
| - AIME24 (1.5B) | avg@64 / pass@64 | 30.6 / 80.0 | 42.1 / 80.0 | 42.0 / 83.3 / 48.0 / 76.7 | **48.7** / **83.3** | +6.6 / +3.3 |
| - AIME25 (1.5B) | avg@64 / pass@64 | 23.5 / 63.3 | 28.6 / 56.7 | 29.0 / 63.3 / 33.1 / 60.0 | **33.8** / **70.0** | +5.2 / +13.3 |
| - MATH-500 (1.5B) | avg@4 / pass@4 | 83.6 / 92.4 | 87.6 / 94.6 | 87.7 / 93.6 / 90.6 / 93.6 | **90.8** / **94.4** | +3.2 / -0.2 |
| **Math Benchmarks Avg. (4B)** | avg@K | 48.3 | 61.6 | 65.0 (80/20) / 64.8 (AR-Lopti) | **67.1** | +5.5 vs GRPO |
| **Math Benchmarks Avg. (8B)** | avg@K | 49.7 | 63.3 | 65.3 (80/20) / 64.8 (AR-Lopti) | **67.9** | +4.6 vs GRPO |
| **Math Benchmarks Avg. (30B-A3B)**| avg@K | 53.3 | 68.8 | — | **74.6** | +5.8 vs GRPO |
| **Code Benchmarks Avg. (1.5B)** | avg@K | 17.0 | 26.8 | 23.0 (DeepCoder) / 27.8 (Nemotron) | **29.8** | +3.0 vs GRPO |
| - LCB v5 (1.5B) | avg@8 / pass@8 | 16.7 / 29.0 | 26.0 / 40.5 | 23.3 / 39.1 / 26.1 / 35.5 | **29.4** / **43.7** | +3.4 / +3.2 |
| - LCB v6 (1.5B) | avg@16 / pass@16 | 17.2 / 34.4 | 27.6 / 43.5 | 22.6 / 42.0 / 29.5 / 42.8 | **30.2** / **45.8** | +2.6 / +2.3 |
| **Code Benchmarks Avg. (4B)** | avg@K | 23.9 | 38.7 | — | **39.8** | +1.1 vs GRPO |

Regarding training efficiency, Archer-Math-1.5B attains superior performance with a single stage of 520 steps (1,900 H800 GPU hours), dramatically outperforming Nemotron-1.5B (8 stages, 2,500 steps, 16,000 H100 GPU hours) and DeepScaleR-1.5B (3 stages, 1,750 steps, 3,800 A100 GPU hours).

### Ablation Study
Ablation experiments thoroughly inspect the quantile threshold $\rho$, the low-entropy KL weight $\beta^{\text{k}}$, and the pair of clipping boundaries $(\varepsilon^{\text{k}}, \varepsilon^{\text{r}})$.

| Configuration Dimension | Parameter Choice | Benchmark & Metric | Empirical Observation |
|---|---|---|---|
| **Quantile Threshold $\rho$** | $\rho = 0.7$ | Math Avg. avg@K: 66.9 | Overly broad high-entropy allocation dilutes critical focus |
| | $\rho = 0.8$ (Default) | Math Avg. avg@K: **67.1** | Optimal trade-off; AIME24 reaches 51.4 and AIME25 reaches 43.1 |
| | $\rho = 0.9$ | Math Avg. avg@K: 65.8 | Overly conservative threshold restricts vital exploration (-1.3%) |
| **Low-Entropy KL Weight $\beta^{\text{k}}$**| $\beta^{\text{k}} = 0.0$ | LiveCodeBench v5 (avg@8): 26.6 | Full KL omission causes rapid entropy drop and high repetition (-2.8%) |
| | $\beta^{\text{k}} = 0.001$ (Default) | LiveCodeBench v5 (avg@8): **29.4** | Sustains base policy grounding while enabling steady reasoning evolution |
| | $\beta^{\text{k}} = 0.005$ | LiveCodeBench v5 (avg@8): 26.2 | Excessive regularization impedes policy updates and slows learning (-3.2%) |
| **Low-Entropy Clip $\varepsilon^{\text{k}}$ ($\varepsilon^{\text{r}}=0.4$)**| $\varepsilon^{\text{k}} = 0.1$ | LiveCodeBench v5 (avg@8): 24.6 | Overly rigid clipping severely suppresses necessary token updates |
| | $\varepsilon^{\text{k}} = 0.2$ | LiveCodeBench v5 (avg@8): **28.7** | Best balance between exploration rate and stability |
| | $\varepsilon^{\text{k}} = 0.3$ | LiveCodeBench v5 (avg@8): 26.0 | Excessive low-entropy movement triggers overfitting and repetition |
| **High-Entropy Clip $\varepsilon^{\text{r}}$ ($\varepsilon^{\text{k}}=0.2$)**| $\varepsilon^{\text{r}} = 0.2$ (Standard GRPO)| LiveCodeBench v5 (avg@8): 27.7 | Constrained updates restrict exploration at reasoning decision points |
| | $\varepsilon^{\text{r}} = 0.5$ (Default) | LiveCodeBench v5 (avg@8): **29.4** | Generates sufficient gradient signals to explore diverse logical paths |
| | $\varepsilon^{\text{r}} = 0.6$ | LiveCodeBench v5 (avg@8): 26.0 | Excessively large clipping boundary injects destabilizing policy variance |

### Key Findings
- **Intra-response normalization is essential**: Global batch statistics severely mischaracterize rollouts with high inherent entropy variance. In contrast, response-level quantiles reliably ensure that exactly the top 20% of logical inflection points receive relaxed exploration budgets across all chains.
- **Sensitivity asymmetry across token types**: Adjusting low-entropy constraints (both clipping and KL) strongly governs training stability and repetition rates, whereas high-entropy clipping primarily yields performance dividends during the middle-to-late training phases.
- **Cross-domain synergy between math and code RL**: Math RL and code RL models demonstrate notable out-of-domain transfer to each other's benchmarks. Error and trajectory analysis reveals that the gains stem from enhanced structural organization, sharper boundary condition handling, and heightened contextual consistency rather than injection of new external domain knowledge.

## Highlights & Insights
- **Dual-anchor trust region synergy**: Decoupling optimization boundaries into local step-wise proximal clipping and long-horizon reference KL regularization creates an elegant, complementary framework that encourages reasoning discovery while securing factual stability.
- **Debunking complete KL removal**: Rigorous empirical comparisons refute the claim that KL penalties should be universally abandoned in RLVR, demonstrating that targeted KL grounding on low-entropy factual tokens is critical to preventing policy collapse.
- **Dramatically condensed compute footprint**: Archer outperforms multi-stage pipelines like Nemotron-1.5B within a single 520-step stage, using under 12% of the compute budget and underscoring the efficiency multiplier of principled algorithmic constraints.

## Limitations & Future Work
- **Heuristic discrete token partitioning**: The binary categorization based on a fixed quantile ($\rho=0.8$) treats token roles as discrete states rather than a continuous spectrum; future work could investigate smooth, continuous constraint formulations.
- **Hyperparameter search overhead**: Tuning the combination of clipping thresholds and KL multipliers involves discrete hyperparameter configurations across disparate model families.
- **Semantic role granularity**: Entropy acts as an information-theoretic proxy; combining entropy with attention head dynamics or gradient covariance could capture deeper reasoning primitives such as reflection, planning, and verification.

## Related Work & Insights
- **vs GRPO (DeepSeekMath)**: GRPO applies uniform token advantages and symmetric clipping; Archer introduces response-level dynamic quantiles and asymmetric trust regions, attaining higher pass@1 and pass@K performance at identical step budgets.
- **vs 80/20 Rule & AR-Lopti**: 80/20 masks low-entropy gradients and AR-Lopti trains token groups asynchronously, both breaking autoregressive sequence dependencies. Archer maintains joint synchronized updates while dynamically adjusting regularization strength.
- **vs Nemotron-1.5B & DeepScaleR**: These methods rely on multi-stage curriculum scheduling and context expansions; Archer achieves higher reasoning accuracy within a single-stage setting using a fraction of the GPU hours.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Moves beyond token isolation/masking paradigms by introducing dual-anchor trust region constraints in joint autoregressive RL.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluations across 4 model scales, 8 mathematical and coding benchmarks, and detailed ablation of training dynamics.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous conceptual motivation, clear theoretical formulations, and consistent empirical evidence.
- Value: ⭐⭐⭐⭐⭐ Highly practical, drop-in algorithmic enhancement for RLVR post-training with immediate relevance to open-source reasoning models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Generalization of RLVR Using Causal Reasoning as a Testbed](../../ICLR2026/reinforcement_learning/generalization_of_rlvr_using_causal_reasoning_as_a_testbed.md)
- [\[NeurIPS 2026\] Not Every Rubric Teaches Equally: Policy-Aware Rubric Rewards for RLVR](not_every_rubric_teaches_equally_policy_aware_rubric_rewards_for_rlvr.md)
- [\[NeurIPS 2026\] Stabilizing Policy Optimization via Logits Convexity](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/stabilizing_policy_optimization_via_logits_convexity/)
- [\[NeurIPS 2026\] Advancing Entropy-Level Credit Assignment in RLVR via Proximal Entropy Policy Optimization](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/advancing_entropy-level_credit_assignment_in_rlvr_via_proximal_entropy_policy_op/)
- [\[ICLR 2026\] Sparse but Critical: A Token-Level Analysis of Distributional Shifts in RLVR Fine-Tuning of LLMs](../../ICLR2026/reinforcement_learning/sparse_but_critical_a_token-level_analysis_of_distributional_shifts_in_rlvr_fine.md)

</div>

<!-- RELATED:END -->
