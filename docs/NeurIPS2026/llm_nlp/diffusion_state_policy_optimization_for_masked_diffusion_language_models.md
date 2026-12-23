---
title: >-
  [Paper Note] Diffusion-State Policy Optimization for Masked Diffusion Language Models
description: >-
  [NeurIPS 2026][LLM (Other)][Masked Diffusion LM] DiSPO branches from intermediate masked states using cached logits to directly optimize filling actions without extra rollouts, substantially improving reasoning and planning.
tags:
  - NeurIPS 2026
  - LLM (Other)
  - Masked Diffusion LM
  - Policy Optimization
  - Fine-grained Credit Assignment
date: 2026-10-29
content_hash: 3c95efb7f9b0d772
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_nlp/diffusion_state_policy_optimization_for_masked_diffusion_language_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_nlp/diffusion_state_policy_optimization_for_masked_diffusion_language_models/) for clean math rendering, diagrams, and cross-venue search.

# Diffusion-State Policy Optimization for Masked Diffusion Language Models

**Conference**: NeurIPS 2026  
**arXiv**: [2602.06462](https://arxiv.org/abs/2602.06462)  
**Code**: [https://github.com/dllm-reasoning/d1](https://github.com/dllm-reasoning/d1)  
**Area**: LLM (Other)  
**Keywords**: Masked Diffusion Language Models, Diffusion-State Policy Optimization, Fine-grained Credit Assignment, Reinforcement Learning, Policy Gradient  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_nlp/diffusion_state_policy_optimization_for_masked_diffusion_language_models/](https://en.papernotes.org/NeurIPS2026/llm_nlp/diffusion_state_policy_optimization_for_masked_diffusion_language_models/)  

## TL;DR
Addressing the coarse credit-assignment issue of terminal-only rewards in masked diffusion language models, this paper proposes DiSPO, a plug-in layer that branches from intermediate masked states using rollout-cached logits and updates only newly filled tokens, substantially boosting mathematical reasoning and planning without additional multi-step diffusion rollouts or optimizer steps.

## Background & Motivation
Masked diffusion language models (MDLMs) generate text by iteratively unmasking tokens across multiple denoising steps, offering an anytime completion interface and arbitrary-order generation capabilities. However, when adapting standard reinforcement learning and policy optimization algorithms (such as diffu-GRPO or SPG) to MDLMs, existing frameworks inherit the terminal-feedback paradigm of autoregressive models: a scalar reward is evaluated exclusively on the final completion, and that sequence-level outcome is uniformly attributed across all intermediate decoding decisions along the denoising trajectory.

This bandit-style collapse causes severe credit-assignment degradation in diffusion text generation. During rollout, each intermediate denoising step already produces full token-level distributions and logits over the masked positions, but a single final completion reward cannot determine which specific token fillings at an intermediate step were pivotal discoveries or fatal mistakes. Prior attempts to densify training signals either introduce step-aware reward shaping (such as SAPO) or perform trajectory-level comparisons (such as MDPO). Yet, these approaches either incur prohibitive computational overhead by launching multi-step continuation diffusion rollouts from intermediate states, or fail to treat the state-conditioned mask-filling action itself as the direct unit of optimization.

The key insight of this paper is to leverage the intrinsic anytime completion interface of MDLMs: any intermediate masked sequence naturally serves as a Markovian decision state, and the simultaneous filling of currently masked positions constitutes the corresponding action. Because rollout forward passes already compute and can cache logits at every visited state, alternative filling decisions can be counterfactually sampled without executing any additional multi-step diffusion rollouts. **Core idea: formalize intermediate masked sequences as decision states, sample counterfactual completions from rollout-cached logits to evaluate group-relative advantages with the unchanged terminal reward, and compute policy-gradient updates exclusively on newly filled tokens, establishing a zero-additional-rollout credit-assignment plug-in (DiSPO).**

## Method

### Overall Architecture
DiSPO serves as an agnostic credit-assignment layer that seamlessly stacks onto any terminal-feedback base optimizer (such as diffu-GRPO or SPG). The overall execution pipeline consists of three sequential, coordinated stages: first, standard multi-step diffusion rollouts are generated while caching all intermediate masked sequences and position-wise logits, along with the scalar terminal rewards on final completions; next, at a subset of strategically sampled intermediate steps, counterfactual filling actions are branched from the cached logits to form alternative completions scored by the same terminal reward verifier; finally, token-local surrogate log-probabilities are calculated strictly over the newly filled positions, propagating variance-reduced policy gradients and blending with the terminal base loss into a joint objective.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Prompt Input & Multi-step Rollout<br/>Cache Intermediate States & Logits"] --> B["Diffusion State-Action Formulation<br/>Freeze Masked State & Define Action Space"]
    B --> C["Cached-Logit Branch Sampling<br/>Counterfactual Completions with Zero Rollout"]
    C --> D["Within-State Group Advantage<br/>Base Terminal Scoring & Group Mean Baseline"]
    D --> E["Token-Local Surrogate Gradient Update<br/>Update Action Tokens Only with Variance Reduction"]
    E --> F["Joint Objective Optimization<br/>Blend Terminal Base Loss with Step-wise Loss"]
```

### Key Designs

**1. Diffusion State-Action Formulation: Decoupling Masked Sequences into Markov Decision States**

To resolve the inability of terminal scalar rewards to assign fine-grained credit, DiSPO formalizes intermediate MDLM decoding steps as explicit decision points. For a prompt $q$ and behavior policy parameters $\theta_{\text{old}}$, rollout sampling yields a sequence of partially masked representations $x_{k,1}, x_{k,2}, \dots, x_{k,T}$. The diffusion state at step $t$ is designated as $s_{k,t} = (q, x_{k,t})$, where $M_{k,t} = \{i: x_{k,t,i} = \texttt{[MASK]}\}$ denotes the unrevealed masked indices and $U_{k,t} = [L] \setminus M_{k,t}$ denotes the fixed context. The action $a_{k,t}$ is formally defined as the joint filling of all currently masked tokens $a_{k,t} = \{a_{k,t,i}\}_{i \in M_{k,t}}$, which factorizes conditionally across positions:

$$\pi_{\theta}(a_{k,t} \mid s_{k,t}) = \prod_{i \in M_{k,t}} \pi_{\theta}(a_{k,t,i} \mid s_{k,t}, i)$$

A deterministic completion operator $o = \textsc{Fill}(x_{k,t}, a_{k,t})$ substitutes the action tokens into $M_{k,t}$ while preserving $U_{k,t}$. Because each action instantly yields a valid textual output, it can be evaluated directly by the black-box task reward function $R(q, o)$ without requiring ad-hoc heuristic reward proxies.

**2. Cached-Logit Branch Sampling and Within-State Advantage: Capturing Local Action Preferences at Zero Rollout Cost**

To create comparative supervision without adding expensive multi-step diffusion passes, DiSPO reuses computation already executed during rollout. The model caches intermediate masked sequences and position-wise logits along each trajectory. For selected state indices $(k,t) \in \mathcal{S}$, the algorithm resamples $Z$ independent candidate actions $a_{k,t,1}, \dots, a_{k,t,Z} \sim \pi_{\theta_{\text{old}}}(\cdot \mid s_{k,t})$ directly from the cached logits, producing branched completions $o_{k,t,z} = \textsc{Fill}(x_{k,t}, a_{k,t,z})$. Because all branches share the exact same prompt and history $s_{k,t}$, prompt-level difficulty variance is completely cancelled out. Evaluating each branch with the base reward $R_{k,t,z} = R(q, o_{k,t,z})$, DiSPO defines a within-state mean baseline and group-relative advantage:

$$\bar{R}_{k,t} = \frac{1}{Z}\sum_{z=1}^{Z} R_{k,t,z}, \quad A_{k,t,z} = R_{k,t,z} - \bar{R}_{k,t}$$

This advantage directly reflects how much better a specific counterfactual filling is compared to alternative decisions under the identical context state.

**3. Token-Local Surrogate Log-Probabilities: Variance Reduction via Action-Only Credit Assignment**

When optimizing intermediate actions, propagating gradient signals to non-actionable, already revealed tokens ($U_{k,t}$) injects significant gradient noise. DiSPO adapts the one-step masked-token surrogate log-probability $\tilde{\pi}_{\theta}$ by restricting the summation strictly to actionable positions $M_{k,t}$:

$$\log \tilde{\pi}_{\theta}(a_{k,t,z} \mid s_{k,t}) := \mathbb{E}_{m}\left[\sum_{i \in M_{k,t}} \log \tilde{\pi}_{\theta}(a_{k,t,z,i} \mid s_{k,t}^{(m)}, i)\right]$$

The step-wise objective across the $Z$ branches is formulated as an importance-weighted policy-gradient loss:

$$\mathcal{L}_{\text{step}}^{(k,t)}(\theta) = -\frac{1}{Z}\sum_{z=1}^{Z} \exp\left(\log \tilde{\pi}_{\theta}(a_{k,t,z} \mid s_{k,t}) - \log \tilde{\pi}_{\theta_{\text{old}}}(a_{k,t,z} \mid s_{k,t})\right) A_{k,t,z}$$

Theoretical analysis confirms that updating only newly filled tokens bounds gradient variance by a factor of $|M|/L$ relative to full-sequence updates (Proposition A.3), while averaging across $Z$ branches delivers standard $O(1/Z)$ variance reduction (Proposition A.4).

**4. Joint Mixed Objective and Late-Biased Timestep Scheduling: Focusing Updates on High-Discrimination States**

In the early stages of diffusion denoising, heavy masking produces noisy single-step completions with minimal reward discriminability; empirical measurements indicate that fewer than 5% of states in the first 30% of denoising yield reward differences across branches. In contrast, intermediate states in the later 70% of denoising exhibit over 18%–20% reward-distinguishable branches. Consequently, DiSPO applies a late-biased polynomial timestep distribution $\omega(t) \propto (t/T)^4$ to concentrate sampling on critical decision boundaries. The total loss combines the step-wise loss with any terminal-feedback base objective $\mathcal{L}_{\text{base}}$:

$$\mathcal{L}(\theta) = \alpha_{\text{base}} \mathcal{L}_{\text{base}}(\theta) + \alpha_{\text{step}} \sum_{(k,t) \in \mathcal{S}} \mathcal{L}_{\text{step}}^{(k,t)}(\theta)$$

Theorem A.2 proves that the expected gradient of this combined loss matches the gradient of a well-defined mixed expected-return objective.

### Loss & Training
Optimization uses LoRA (rank 128, scaling factor $\alpha=64$) and AdamW with learning rates of $3\times 10^{-6}$ or $5\times 10^{-6}$ and gradient clipping at 0.2. Branch size is set to a minimal $Z=2$, and only one timestep is sampled per trajectory ($|T_{\text{sub}}|=1$). The base objective weight is fixed at $\alpha_{\text{base}}=1.0$, while the step weight $\alpha_{\text{step}}$ is chosen from $\{0.1, 0.5, 0.9\}$ (defaulting to 0.5). Crucially, the multi-step diffusion rollout budget, sequence-level group size, and RL update steps match the baseline exactly.

## Key Experimental Results

### Main Results
On LLaDA-8B-Instruct, under matched multi-step diffusion rollout compute and optimizer update steps, DiSPO consistently improves both diffu-GRPO and SPG baselines across symbolic planning (Sudoku, Countdown) and mathematical reasoning (GSM8K, MATH500). Evaluation reports exact-match accuracy (%) averaged across generation lengths $N_{\text{gen}} \in \{128, 256, 512\}$:

| Base Optimizer | Method | Sudoku (Avg) | Countdown (Avg) | GSM8K (Avg) | MATH500 (Avg) |
|---|---|---|---|---|---|
| Unaligned Base | LLaDA-8B-Instruct (Zero-shot) | 8.0 | 18.7 | 74.5 | 31.5 |
| diffu-GRPO Baseline | diffu-GRPO [Zhao et al., 2025] | 14.1 | 33.9 | 78.1 | 36.5 |
| diffu-GRPO Augmented | **DiSPO (diffu-GRPO)** | **31.4 (+17.3)** | **53.9 (+20.0)** | **79.9 (+1.8)** | **37.8 (+1.3)** |
| SPG Baseline | SPG [Wang et al., 2026] | 26.2 | 67.2 | 79.9 | 37.4 |
| SPG Augmented | **DiSPO (SPG)** | **43.5 (+17.3)** | **68.5 (+1.3)** | **80.8 (+0.9)** | **38.5 (+1.1)** |
| Non-matched Reference | SAPO (Step-aware Shaping w/ Rollouts) | 19.6 | 53.3 | 79.2 | 36.8 |

When evaluated on the supervised fine-tuned variant LLaDA-SFT, even under a conservative step weight of $\alpha_{\text{step}}=0.1$, DiSPO improves upon SFT & diffu-GRPO across all benchmarks (Sudoku: 16.1% $\to$ 21.0%, Countdown: 36.3% $\to$ 36.8%, GSM8K: 78.8% $\to$ 80.2%, MATH500: 37.5% $\to$ 38.1%).

### Ablation Study
Ablations on $4\times 4$ Sudoku analyze both step-wise estimator design and optimization choices (exact-match accuracy %):

| Perspective | Configuration | $N_{\text{gen}}=128$ | $N_{\text{gen}}=256$ | $N_{\text{gen}}=512$ | Average (Avg) | Note |
|---|---|---|---|---|---|---|
| Gradient Scope | All tokens | 22.7 | 21.4 | 20.6 | 21.6 | Non-actionable token gradients increase variance |
| Gradient Scope | **Action only** | **26.6** | **23.3** | **20.0** | **23.3** | Supports theoretical token-local variance reduction |
| Draft Size $Z$ | $Z=2$ (default) | 26.6 | 23.3 | 20.0 | 23.3 | Highly effective at minimal memory and FLOP cost |
| Draft Size $Z$ | $Z=3$ | 25.1 | 22.8 | 21.0 | 23.0 | Diminishing returns without monotonic gain |
| Draft Size $Z$ | $Z=4$ | 26.6 | 22.1 | 19.6 | 22.8 | Confirms $Z=2$ is sufficient |
| Timestep Sampling | Uniform | 25.1 | 23.0 | 17.5 | 21.9 | Early states dilute learning signals |
| Timestep Sampling | Early-focused | 24.2 | 18.1 | 16.0 | 19.4 | Heavy early masking yields non-discriminative reward |
| Timestep Sampling | **Late-focused ($k=4$)** | **26.6** | **23.3** | **20.0** | **23.3** | Concentrates budget on decisive intermediate states |
| Loss Formulation | $\mathcal{L}_{\text{base}}$ only | 18.4 | 12.9 | 11.0 | 14.1 | Coarse terminal attribution bottleneck |
| Loss Formulation | $\mathcal{L}_{\text{step}}$ only | 24.9 | 18.4 | 17.7 | 20.3 | Strong local guidance but lacks global sequence anchoring |
| Loss Formulation | **Both ($\mathcal{L}_{\text{base}} + \mathcal{L}_{\text{step}}$)** | **26.6** | **23.3** | **20.0** | **23.3** | Demonstrates clear complementary synergy |

### Key Findings
- **Mitigating Premature Commitment Errors**: Analysis of constraint violation steps on Sudoku reveals that diffu-GRPO frequently commits to invalid token assignments during early denoising steps, permanently derailing the search. In contrast, DiSPO postpones first constraint violations to significantly later steps, indicating that intermediate policy optimization teaches the model to preserve valid partial assignments.
- **Outsized Gains on Symbolic Planning**: The performance improvements of DiSPO are dramatically higher on structured planning tasks (+17.3% on Sudoku and up to +20.0% on Countdown) than on math word problems (+1.3%–1.8%), confirming that step-wise state credit assignment is especially vital for multi-step constraint satisfaction problems.
- **Efficiency Dominance over Rollout Shaping**: Compared to methods like SAPO that rely on multi-step continuation rollouts to estimate reward shaping, DiSPO requires exactly zero additional diffusion forward passes, achieving higher accuracy under matched dominant compute budgets.

## Highlights & Insights
- **Reusing Rollout Cache for Zero-Rollout Branching**: DiSPO brilliantly exploits the fact that MDLMs already output full masked-position logits at every denoising step; reading these cached logits allows instantaneous counterfactual branching without running costly diffusion trajectories.
- **Theoretically Grounded Mixed Policy Gradient**: The authors provide formal proofs showing that the step-wise loss under a within-group mean baseline is strictly aligned with the true fixed-state policy gradient (scaled by $(Z-1)/Z$), and that combining it with terminal policy gradient optimizes a single coherent expected-return objective.
- **Agnostic Plug-in Compatibility**: DiSPO defines only the intermediate state-conditioned objective and is completely decoupled from the base optimizer, functioning seamlessly alongside diffu-GRPO, SPG, or future MDLM alignment objectives.

## Limitations & Future Work
- **Implementation Wall-Clock Overhead**: Although algorithmic rollout and parameter update steps remain identical to baselines, current unoptimized implementations incur wall-clock latency overhead (throughput $\sim 0.4\times$) due to repeated unbatched surrogate forward calls and reward evaluations; operator fusion, batching branches over $Z$, and caching state activations will resolve this.
- **Direct One-Step Completion Assumption**: Using $\textsc{Fill}(x_t, a_t)$ to evaluate intermediate actions deterministically replaces all masks in one step. While highly effective in later stages, evaluating actions at very early diffusion steps with sparse context could benefit from multi-step continuation rollouts.

## Related Work & Insights
- **vs diffu-GRPO [Zhao et al., 2025]**: diffu-GRPO operates exclusively on terminal completions, leaving intermediate denoising decisions unguided; DiSPO directly plugs into diffu-GRPO to optimize intermediate mask fillings, raising Sudoku accuracy from 14.1% to 31.4%.
- **vs SAPO [Xie et al., 2025]**: SAPO performs intermediate reward shaping by launching expensive continuation rollouts from intermediate states; DiSPO optimizes filling actions directly at the fixed state with zero extra diffusion rollout passes, outperforming SAPO with substantially lower rollout compute.
- **vs MDPO [He et al., 2025]**: MDPO compares distinct realization trajectories over time, whereas DiSPO fixes the intermediate state and compares alternative token fillings, providing complementary state-conditioned local credit assignment.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant utilization of MDLM anytime logits caching to define fine-grained Markov decision states without extra rollout forward passes.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous matched-compute baselines, variance trace covariance measurements, premature commitment diagnostics, and extensive ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Cohesive narrative, sound theoretical proofs, and transparent disclosure of wall-clock engineering overheads.
- Value: ⭐⭐⭐⭐⭐ Sets a new standard design pattern for fine-grained reinforcement learning post-training in discrete diffusion models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Re-evaluating Confidence Remasking in Masked Diffusion Language Models](https://en.papernotes.org/NeurIPS2026/llm_nlp/re-evaluating_confidence_remasking_in_masked_diffusion_language_models/)
- [\[NeurIPS 2026\] Self-Rewarding Sequential Monte Carlo for Masked Diffusion Language Models](self-rewarding_sequential_monte_carlo_for_masked_diffusion_language_models.md)
- [\[NeurIPS 2026\] Reconsidering Positional Supervision in Masked Diffusion Language Model Training](https://en.papernotes.org/NeurIPS2026/llm_nlp/reconsidering_positional_supervision_in_masked_diffusion_language_model_training/)
- [\[NeurIPS 2026\] Training Optimal Large Diffusion Language Models](training_optimal_large_diffusion_language_models.md)
- [\[NeurIPS 2026\] Continuous Diffusion Scales Competitively with Discrete Diffusion for Language](continuous_diffusion_scales_competitively_with_discrete_diffusion_for_language.md)

</div>

<!-- RELATED:END -->
