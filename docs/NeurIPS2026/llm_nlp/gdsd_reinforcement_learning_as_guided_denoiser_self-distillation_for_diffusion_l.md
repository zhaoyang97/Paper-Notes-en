---
title: >-
  [Paper Note] GDSD: Reinforcement Learning as Guided Denoiser Self-Distillation for Diffusion Language Models
description: >-
  [NeurIPS 2026][LLM (Other)][Diffusion Language Models] Guided Denoiser Self-Distillation (GDSD) reformulates reinforcement learning for diffusion large language models as likelihood-free denoiser self-distillation from an advantage-guided teacher, eliminating training-inference mismatch bias and partition functions via token-level logit centralization.
tags:
  - "NeurIPS 2026"
  - "LLM (Other)"
  - "Diffusion Language Models"
  - "Reinforcement Learning"
  - "Denoiser Self-Distillation"
  - "Likelihood-Free Optimization"
  - "Training-Inference Mismatch"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_nlp/gdsd_reinforcement_learning_as_guided_denoiser_self-distillation_for_diffusion_l/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_nlp/gdsd_reinforcement_learning_as_guided_denoiser_self-distillation_for_diffusion_l/) for clean math rendering, diagrams, and cross-venue search.

# GDSD: Reinforcement Learning as Guided Denoiser Self-Distillation for Diffusion Language Models

**Conference**: NeurIPS 2026  
**arXiv**: [2605.29398](https://arxiv.org/abs/2605.29398)  
**OpenReview**: [https://openreview.net/forum?id=WxO85pTOHz](https://openreview.net/forum?id=WxO85pTOHz)  
**Code**: [https://github.com/GaryBall/GDSD](https://github.com/GaryBall/GDSD)  
**Area**: LLM (Other)  
**Keywords**: Diffusion Language Models, Reinforcement Learning, Denoiser Self-Distillation, Likelihood-Free Optimization, Training-Inference Mismatch  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_nlp/gdsd_reinforcement_learning_as_guided_denoiser_self-distillation_for_diffusion_l/](https://en.papernotes.org/NeurIPS2026/llm_nlp/gdsd_reinforcement_learning_as_guided_denoiser_self-distillation_for_diffusion_l/)  

## TL;DR
Guided Denoiser Self-Distillation (GDSD) reformulates reinforcement learning for diffusion large language models as likelihood-free denoiser self-distillation from an advantage-guided teacher, eliminating training-inference mismatch bias and partition functions via token-level logit centralization.

## Background & Motivation
Diffusion Large Language Models (dLLMs), such as LLaDA and Dream, have emerged as promising non-autoregressive alternatives to conventional autoregressive models (ARMs). By performing multi-token parallel decoding and capturing bidirectional context beyond the strict left-to-right generation order, dLLMs exhibit massive generation speedups (up to $3\times$ to $10\times$) in recent 7B to 100B-scale checkpoints. Nevertheless, their generation quality and step-by-step reasoning accuracy still lag behind state-of-the-art ARMs, underscoring the urgent need for effective post-training alignment through reinforcement learning (RL).

The central obstacle to performing RL on dLLMs is the intractability of policy marginal likelihoods across iterative discrete reverse diffusion paths. Prevailing methods tackle this by using the evidence lower bound (ELBO) estimated over randomly masked sequences as a likelihood surrogate inside policy gradient or PPO-style importance-sampling ratios. However, this introduces substantial Training-Inference Mismatch (TIM) bias. First, the gap and high estimation variance between the ELBO surrogate and true marginal likelihood distort the importance ratio, inducing optimization instability or catastrophic collapse. Second, practical dLLM decoding relies on iterative re-masking and block-wise confidence filtering, which induces an inference sampling distribution distinct from the training-time forward masking policy. Consequently, standard importance-sampling ratio corrections fail fundamentally in this regime.

To bypass TIM bias entirely, this work shifts from importance-sampling RL with flawed likelihood surrogates to direct, likelihood-free denoiser self-distillation. **The core idea is to cast reverse-KL regularized RL into an advantage-guided teacher denoiser and eliminate intractable partition functions via token-level logit centralization, distilling the dLLM denoiser via squared-logit regression without computing likelihoods or importance ratios.**

## Method

### Overall Architecture
GDSD eliminates likelihood-ratio estimation by training the parametrized denoiser $p_\theta$ to match an energy-guided self-teacher denoiser $p^*$. In each iteration, rollouts are produced by the old policy via iterative re-masking decoding and assigned scalar rewards. The reverse-KL regularized optimal sequence distribution is translated into a guided denoising distribution at intermediate diffusion timesteps. Token-Level Logit Centralization removes the intractable partition function by leveraging the translation invariance of the Softmax operator. Finally, a squared-logit distillation objective directly updates the student denoiser parameters via a single batched forward pass.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Iterative Re-Masking Rollout<br/>Generate candidate completions from old policy"] --> B["Advantage-Guided Teacher Derivation<br/>Reverse-KL regularized closed-form energy guidance"]
    B --> C["Token-Level Logit Centralization<br/>Softmax translation invariance cancels partition function"]
    C --> D["Squared-Logit Distillation Loss<br/>Likelihood-free regression with decoupled reference regularizer"]
    D --> E["Single-Forward Parameter Update<br/>Periodic update of old policy snapshot"]
```

### Key Designs

**1. Advantage-Guided Teacher Derivation: Converting Reverse-KL RL into Guided Denoising**
Unlike autoregressive policies whose exact sequence likelihoods permit standard PPO clipping, dLLMs require regularized objectives that guarantee monotonic policy improvement without explicit marginal probabilities. Considering the reverse-KL regularized objective:
$$\max_{\pi} \mathbb{E}_{x_0 \sim \pi} \left[ \psi A(x_0) - D_{\text{KL}}(\pi \parallel \pi_{\text{old}}) - \beta D_{\text{KL}}(\pi \parallel \pi_{\text{ref}}) \right]$$
where $\psi$ denotes guidance strength, $\beta$ is the reference regularization coefficient, and $\pi_{\text{ref}}$ is a frozen anchor. Applying Lagrange multipliers yields the closed-form optimal policy $\pi^*(x_0) \propto \pi_{\text{old}}(x_0)^{1-\beta} \pi_{\text{ref}}(x_0)^\beta \exp(\psi A(x_0))$. Under a consistent forward masking process across all models, this optimal sequence distribution induces an exact energy-guided teacher denoiser at any diffusion step $t$:
$$p^*(x_0|x_t) = p_{\text{old}}^{\text{ref}}(x_0|x_t) \cdot \exp\big(\psi A(x_0) - A_t(x_t)\big)$$
where $p_{\text{old}}^{\text{ref}}(x_0|x_t) \propto p_{\text{old}}(x_0|x_t)^{1-\beta} p_{\text{ref}}(x_0|x_t)^\beta$ is the geometric mixture base policy, $- \mathcal{E}(x_0) = \psi A(x_0)$ is the advantage-driven negative energy, and $A_t(x_t) = \log \mathbb{E}_{x_0 \sim p_{\text{old}}^{\text{ref}}(\cdot|x_t)}[\exp(\psi A(x_0))]$ is the log-partition constant. This converts discrete dLLM policy optimization into directly distilling the guided denoiser $p^*$, naturally increasing denoising probabilities for positive-advantage completions while suppressing negative ones without heuristic penalties.

**2. Token-Level Logit Centralization (TLC): Normalization-Free Elimination of Partition Functions**
Optimizing against the teacher denoiser $p^*(x_0|x_t)$ faces the computational bottleneck of evaluating the partition function $Z_t(x_t) = \sum_{x_0 \in \mathcal{X}} p_{\text{old}}(x_0|x_t)^{1-\beta} p_{\text{ref}}(x_0|x_t)^\beta \exp(\psi A(x_0))$, which requires summing over exponential sequence completions. Leveraging the fundamental translation invariance of the Softmax operator ($\operatorname{Softmax}(\mathbf{y}) = \operatorname{Softmax}(\mathbf{y} + c)$ for any constant offset $c$), the authors introduce Token-Level Logit Centralization for any discrete denoiser $p$:
$$\log \bar{p}(x_0|x_t) \overset{\text{def}}{=} \sum_{n=1}^N \log p(x_0^{(n)}|x_t) - \sum_{n=1}^N \frac{1}{|\mathcal{V}|} \sum_{v \in \mathcal{V}} \log p(v|x_t)$$
Because the sequence-level denoising distribution factorizes position-wise across tokens, subtracting the per-position vocabulary mean is mathematically equivalent to subtracting the sequence-level average over the entire completion space $\mathcal{X} = \mathcal{V}^N$. Crucially, since the log-partition term $\log Z_t(x_t)$ is invariant to the choice of $x_0$, subtracting the mean cancels $\log Z_t(x_t)$ exactly. The centralized teacher logits become strictly normalization-free:
$$\log \bar{p}^*(x_0|x_t) = (1-\beta) \log \bar{p}_{\text{old}}(x_0|x_t) + \beta \log \bar{p}_{\text{ref}}(x_0|x_t) + \psi A(x_0) - b$$
where $b = \frac{1}{|\mathcal{X}|}\sum_{x_0} A(x_0)$ is a global scalar constant across all tokens, inputs, and diffusion timesteps, which can be safely omitted without changing the induced Softmax distribution. Furthermore, because logits are centralized and the advantage satisfies $\mathbb{E}_{\pi_{\text{old}}}[A(x_0)] = 0$, logit scales are strictly prevented from drifting during iterative gradient updates.

**3. Squared-Logit Distillation Loss and Pipeline Decoupling**
With partition terms eliminated, GDSD trains the student model $p_\theta$ via squared $L_2$ regression between centralized student and teacher logits. To provide cleaner hyperparameter control over exploratory reward maximization versus reference model anchoring, the reference constraint is decoupled into an explicit external regularization term using a $k_2$ KL divergence approximation:
$$\nabla_\theta \bar{\mathcal{L}}_{\text{GDSD}} \propto \nabla_\theta \mathbb{E}_{t, x_0, x_t} \left[ \left( \log \frac{\bar{p}_\theta(x_0|x_t)}{\bar{p}_{\text{old}}(x_0|x_t)} - \psi A(x_0) \right)^2 + \frac{\beta}{1-\beta} \left( \log \bar{p}_\theta(x_0|x_t) - \log \bar{p}_{\text{ref}}(x_0|x_t) \right)^2 \right]$$
This formulation treats both positive and negative advantage signals symmetrically: positive advantage values shift denoising logits upward, whereas negative advantage values push them downward. This avoids the data inefficiency of exponential weighting schemes where negative examples contribute negligible gradients. At the implementation level, masked states $x_t$ across all sampled timesteps are processed in a single forward pass, coupled with complementary mask pairs and a $1/t$ timestep schedule to suppress variance near clean targets.

### Loss & Training
Training operates iteratively with rollout generation and policy updates. At each iteration, $G$ completions per prompt are sampled via confidence-based iterative re-masking from $\pi_{\text{old}}$, scored, and group-normalized. For each sequence, $K \in \{2, 4\}$ timesteps are sampled to compute centralized logits across $\pi_\theta$, $\pi_{\text{old}}$, and $\pi_{\text{ref}}$. Parameters are optimized using AdamW with learning rates between $3\times 10^{-6}$ and $1\times 10^{-5}$ and constant-with-warmup scheduling, while $\pi_{\text{old}}$ is refreshed every $\mu = 8$ gradient iterations.

## Key Experimental Results

### Main Results
Experiments evaluate GDSD against state-of-the-art ELBO-based methods across two open-source diffusion models: Dream-7B (pure discrete diffusion) and LLaDA-8B-Instruct (block-wise discrete diffusion), evaluated on logical planning (Sudoku, Countdown), mathematical reasoning (GSM8K, MATH500), and code generation (HumanEval, MBPP).

On the pure diffusion model Dream-7B, zero-shot test accuracies across generation lengths (128, 256, 512) are summarized below:

| Model / Method | Sudoku (128) | Sudoku (256) | Sudoku (512) | Sudoku Avg. | Countdown (128) | Countdown (256) | Countdown (512) | Countdown Avg. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Dream-7B Base | 9.3% | 2.1% | 14.0% | 8.5% | 8.5% | 7.8% | 17.4% | 11.2% |
| + diffu-GRPO (d1) | 64.4% | 69.7% | 51.1% | 61.7% | 27.3% | 27.7% | 37.5% | 30.8% |
| + wd1 | 29.5% | 39.2% | 30.3% | 33.0% | 28.9% | 37.9% | 42.2% | 36.3% |
| + ESPO | 71.7% | 72.3% | 71.3% | 71.8% | 68.8% | 66.8% | 64.8% | 66.8% |
| + GDSD (Direct Matching) | 82.3% | 82.2% | 79.3% | 81.3% | 70.3% | 68.4% | 63.7% | 67.5% |
| **+ GDSD w/ TLC (Ours)** | **91.1%** | **91.3%** | **91.7%** | **91.4%** | **83.2%** | **82.4%** | **84.8%** | **83.5%** |

On the block diffusion model LLaDA-8B-Instruct, test accuracies across all reasoning, planning, and coding domains are detailed below:

| Benchmark / Metric | LLaDA-8B Base | diffu-GRPO (d1) | wd1 | SPG | ESPO | GDSD (Direct) | GDSD w/ TLC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Sudoku (0-shot) Avg.** | 15.7% | 22.2% | 53.9% | 82.4% | 86.0% | 89.4% | **91.0%** |
| **Countdown Avg.** | 18.7% | 33.9% | 48.3% | 69.9% | 81.0% | **83.1%** | 80.4% |
| **GSM8K (0-shot) Avg.** | 75.9% | 78.0% | 80.1% | 84.2% | 82.4% | **85.4%** | 84.0% |
| **MATH500 (0-shot) Avg.** | 37.0% | 37.7% | 36.9% | 38.4% | 39.5% | **40.6%** | 40.1% |
| **HumanEval-Plus (0-shot) Avg.** | 31.7% | 29.7% | 30.9% | 35.0% | 34.6% | 38.6% | **39.2%** |
| **MBPP (3-shot) Avg.** | 38.8% | 36.5% | 36.5% | 40.5% | 42.7% | 42.0% | **43.3%** |

### Ablation Study
The ablation investigates the roles of Token-Level Logit Centralization (TLC) and the energy-guidance coefficient $\psi$:

| Configuration / Variant | Training Dynamics | GSM8K Avg. Accuracy | Sudoku Avg. Accuracy | Mechanism Analysis |
| :--- | :---: | :---: | :---: | :---: |
| GDSD (Direct Matching, w/o TLC) | Moderate oscillations | **85.4%** | 89.4% | Omitting partition constant exhibits strong generalization robustness |
| GDSD w/ TLC (Full Centralization) | Highly stable plateau | 84.0% | **91.0%** | Strictly cancels partition bias; facilitates escaping suboptimal local basins |
| Guidance Strength $\psi = 5.0$ | Slower reward growth | 82.8% | 86.5% | Insufficient energy tilt towards high-advantage completions |
| Guidance Strength $\psi = 10.0$ (Default) | Rapid, stable convergence | 85.4% | 89.4% | Optimal balance between energy guidance and baseline stabilization |
| Guidance Strength $\psi = 20.0$ | Late-stage over-concentration | 83.9% | 88.1% | Aggressive energy amplification risks overfitting to training-specific format rewards |

### Key Findings
- **Denoiser Self-Distillation Outperforms ELBO Surrogates**: GDSD establishes consistent gains across both model families, yielding up to a $+19.6\%$ absolute accuracy boost on Dream-7B and $+1\%$ to $+5\%$ gains on LLaDA-8B, confirming that bypassing TIM bias directly resolves the optimization ceiling of previous methods.
- **TLC Escapes Suboptimal Basins**: On Sudoku, training without TLC plateaus near $50\%$ accuracy before stabilizing at $80\%$; by contrast, TLC triggers a sharp reward jump around step 4k, climbing past $90\%$, demonstrating that centralization stabilizes the loss landscape.
- **Divergence Unification Insights**: Connecting RL objectives through self-distillation reveals that forward-KL distillation recovers exponentially-weighted ELBOs (such as wd1 and DMPO, which suffer from negative-sample data inefficiency), whereas reverse-KL distillation recovers policy gradient objectives (such as SPG and ESPO, which suffer from severe TIM bias). The squared-logit regression in GDSD overcomes both limitations simultaneously.

## Highlights & Insights
- **Likelihood-Free RL Paradigm**: Proves that reinforcement learning for discrete diffusion language models does not require intractable likelihood estimation or importance sampling, and can instead be formulated as direct logit regression toward an energy-shifted teacher.
- **Analytic Partition Cancellation**: Demonstrates that Softmax translation invariance, combined with the positional factorization of discrete diffusion, allows token-level centering to cancel the exponential sequence-level partition function analytically.
- **Drop-In Pipeline Compatibility**: Requires minimal modifications to existing RL training loops, preserving pre-training forward masking alignment while updating multiple diffusion timesteps efficiently in a single forward pass.

## Limitations & Future Work
- **Training Stability vs. Test Generalization Gap**: While TLC offers superior mathematical rigor and stable training convergence, direct matching slightly outperforms TLC on certain reasoning benchmarks (e.g., GSM8K), indicating that extreme logit centralization may slightly amplify sensitivity to task-specific training reward artifacts.
- **Monte Carlo Time-Step Sampling Variance**: Estimating trajectory distillation across continuous time using only $K \in \{2, 4\}$ sampled steps introduces variance, even with coupled antithetic masks.
- **Fixed Generation Horizon**: Experimental evaluations fix diffusion steps to either half or full sequence lengths; dynamic early-stopping and adaptive re-masking strategies remain to be explored.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] DACA-GRPO: Denoising-Aware Credit Assignment for Reinforcement Learning in Diffusion Language Models](https://en.papernotes.org/NeurIPS2026/llm_nlp/daca-grpo_denoising-aware_credit_assignment_for_reinforcement_learning_in_diffus/)
- [\[NeurIPS 2026\] Dependency-Guided Parallel Decoding in Discrete Diffusion Language Models](dependency_guided_parallel_decoding_in_discrete_diffusion_language_models.md)
- [\[NeurIPS 2026\] Training Optimal Large Diffusion Language Models](training_optimal_large_diffusion_language_models.md)
- [\[NeurIPS 2026\] Confidence-Based Decoding is Provably Efficient for Diffusion Language Models](confidence_based_decoding_is_provably_efficient_for_diffusion_language_models.md)
- [\[NeurIPS 2026\] Self-Rewarding Sequential Monte Carlo for Masked Diffusion Language Models](self-rewarding_sequential_monte_carlo_for_masked_diffusion_language_models.md)

</div>

<!-- RELATED:END -->
