---
title: >-
  [Paper Note] Dynamic Minimax Regret Optimization for Robust LLM Post-Training
description: >-
  [ICLR 2027][Alignment & RLHF][Dynamic Minimax Regret] Proposes DUCB-OGD, a replay-free sampler-optimizer algorithm achieving optimal O~(K^{1/4}T^{3/4}) dynamic minimax regret and stronger worst-source robustness across SFT, DPO, and GRPO with negligible overhead.
tags:
  - ICLR 2027
  - Alignment & RLHF
  - LLM Post-Training
  - Group DRO
  - Dynamic Minimax Regret
date: 2026-12-19
content_hash: c641084b3d667817
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_alignment/dynamic_minimax_regret_optimization_for_robust_llm_post-training/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_alignment/dynamic_minimax_regret_optimization_for_robust_llm_post-training/) for clean math rendering, diagrams, and cross-venue search.

# Dynamic Minimax Regret Optimization for Robust LLM Post-Training

**Conference**: ICLR 2027  
**arXiv**: [2610.06329](https://arxiv.org/abs/2610.06329)  
**OpenReview**: [https://openreview.net/forum?id=7T9SUoz1TF](https://openreview.net/forum?id=7T9SUoz1TF)  
**Area**: LLM Alignment  
**Keywords**: LLM Post-Training, Group DRO, Dynamic Minimax Regret, Discounted UCB, Adaptive Data Sampling  
**Web**: [https://en.papernotes.org/ICLR2027/llm_alignment/dynamic_minimax_regret_optimization_for_robust_llm_post-training/](https://en.papernotes.org/ICLR2027/llm_alignment/dynamic_minimax_regret_optimization_for_robust_llm_post-training/)  

## TL;DR
To address the shifting worst-performing data source during multi-source LLM post-training, this paper proposes DUCB-OGD, a replay-free algorithm using only instantaneous mini-batch feedback that achieves the optimal $\tilde{O}(K^{1/4}T^{3/4})$ undiscounted dynamic minimax regret and improves worst-source accuracy across SFT, DPO, and GRPO with negligible overhead.

## Background & Motivation
Modern large language model (LLM) post-training relies heavily on heterogeneous data mixtures: supervised fine-tuning (SFT) blends instruction-following, math, coding, and safety corpora; direct preference optimization (DPO) aggregates preferences across diverse domains or annotator groups; and reinforcement learning (such as GRPO) trains on prompt pools of varying difficulty. Optimizing average loss alone often yields strong gains on large or easy sources while leaving smaller, harder, or temporarily under-trained groups behind. Group-distributionally robust optimization (GDRO) formalizes worst-source robustness, yet classical GDRO analyses rely on static pseudo-regret—comparing against a single fixed worst source chosen in hindsight—which misses the non-stationary reality of LLM post-training where the worst source switches frequently (empirically 20 to 41 switches per 1,000 steps across SFT, DPO, and GRPO).

On the systems side, existing adaptive mixing and GDRO methods for LLMs often impose prohibitive feedback or engineering overhead. AutoMixAlign requires pretraining $K$ source-specific specialist models to compute excess-loss signals; DynamixSFT-style probing requires virtual parameter updates and resets to estimate anticipated loss drops; and prior dynamic worst-source tracking by Zang et al. (2025), while achieving $\tilde{O}(K^{1/2}T^{1/2})$ dynamic regret, must repeatedly re-evaluate the current model on a linearly growing replay buffer. Such intrusive or costly mechanisms conflict with the throughput and memory constraints of distributed post-training libraries like TRL and veRL.

This paper observes that modern LLM training naturally decomposes into a two-player loop—a sampler picking data sources and an optimizer updating parameters—and that small learning rates, gradient clipping, and KL regularization keep source losses slowly varying rather than arbitrarily adversarial. Consequently, the sampler can drop historical replay and auxiliary model evaluations altogether, tracking the evolving worst source from stale mini-batch losses with only $O(K)$ scalar state. **Core idea: formulate multi-source LLM post-training as dynamic minimax regret optimization under instantaneous mini-batch-only bandit feedback, coupling a Discounted UCB (DUCB) sampler with Online Gradient Descent (OGD) and jointly tuning the learning rate and discount factor to balance optimization speed against endogenous non-stationarity.**

## Method

### Overall Architecture
DUCB-OGD decouples multi-source post-training into two lightweight components in a closed loop: the sampler maintains an exponential moving average (EMA) loss and discounted effective sample size for each data source to construct optimistic upper confidence bounds and sampling weights, while the optimizer performs standard gradient updates on the sampled mini-batch and feeds the already-computed per-source empirical losses back to the sampler with zero extra forward passes or historical re-evaluations.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: K heterogeneous sources & initial θ₁"] --> B["Discounted UCB Sampler<br/>O(K) EMA loss & confidence radius"]
    B --> C["Stochastic Batch Sampling & Stabilizers<br/>Double-EMA + Enforced Exploration + Gaussian Sampling"]
    C -->|mixed mini-batch Bₜ| D["OGD Update & Joint Regret Tuning<br/>update θₜ₊₁ with coupled step size η"]
    D -->|instantaneous mini-batch loss| B
    D -->|after T steps| E["Output: worst-source robust model θ_{T+1}"]
```

### Key Designs

**1. Discounted UCB Sampler: replay-free tracking of slowly varying worst sources**

Under mini-batch-only feedback without replay, the sampler observes only the stochastic loss of the queried source at each step, while historical estimates for unselected sources become increasingly stale as model parameters drift. Uniformly averaging past losses (as in stationary UCB) reacts too slowly to worst-source shifts, whereas relying on a single mini-batch is overly noisy. DUCB resolves this by applying an exponential discount factor $\beta \in [0,1)$ to form a discounted effective sample size and normalized EMA loss estimate for each source $k$:

$$\hat{\mu}_{t}^{k} := \frac{1}{N_{t}^{k}(\beta)}\sum_{\tau=1}^{t}\mathbbm{1}\{k_{\tau}=k\}\cdot\beta^{t-\tau}\hat{\mu}^{k}(\theta_{\tau};\mathcal{B}_{\tau}), \qquad N_{t}^{k}(\beta) := \sum_{\tau=1}^{t}\mathbbm{1}\{k_{\tau}=k\}\cdot\beta^{t-\tau}$$

After querying each source once during the first $K$ steps, DUCB selects the source maximizing the sum of its EMA loss estimate and an optimistic confidence radius $r_{t-1}^{k} := 2C\sqrt{2\alpha\ln H(\beta)/N_{t-1}^{k}(\beta)}$, where $H(\beta)=1/(1-\beta)$ is the effective horizon. Because $N_t^k(\beta) = \beta N_{t-1}^k(\beta) + \mathbbm{1}\{k_t=k\}$, any unselected source sees its effective sample size decay by $\beta$ every step, inflating its confidence radius and automatically triggering re-exploration to check whether its loss has degraded. Compared with Exp3, which accumulates full-trajectory history, DUCB forgets stale statistics over the effective horizon and adapts rapidly once source difficulty rankings invert.

**2. Stochastic Batch Sampling & Stabilizers: preventing single-source collapse and early-stage noise**

Deterministic DUCB picks a single source per step, which in large-batch LLM post-training risks catastrophic forgetting or mode collapse when an entire batch comes from one source. For practical deployment, the authors introduce Sampling DUCB: each source's EMA loss is perturbed by an independent Gaussian variable $\phi_{t-1}^k \sim \mathcal{N}(2r_{t-1}^k, C^2/(2N_{t-1}^k(\beta)))$ before taking the argmax. This induces a non-degenerate categorical distribution $p_t$ over the $K$ sources so every mini-batch mixes multiple sources proportionally. Because $p_t$ has no closed form, it is approximated via Gauss-Hermite quadrature, and Appendix C.6 proves that Sampling DUCB degrades the bandit regret by only a constant factor.

To further stabilize online tracking, the implementation adds two lightweight mechanisms: Double-EMA ($\mathrm{DEMA}(x) = 2\cdot\mathrm{EMA}(x) - \mathrm{EMA}(\mathrm{EMA}(x))$) replaces standard EMA to reduce lag while preserving denoising, and enforced exploration blends uniform probability into the sampling weights via $p_t^k \leftarrow (1-\beta^t)p_t^k + \beta^t/K$. This smooths noisy early-stage fluctuations while adding at most $O(H(\beta))$ regret, which is dominated by the main DUCB regret bound.

**3. OGD Update & Joint Regret Tuning: balancing optimization speed against endogenous non-stationarity**

A central theoretical insight is that the optimizer's learning rate $\eta$ directly governs the non-stationarity seen by the sampler: under Lipschitz losses, larger steps accelerate optimization but induce a larger total variation budget $V = O(\eta T)$ across source losses. Decomposing the normalized $(\rho,\gamma)$-discounted dynamic minimax regret into an optimization component and a dynamic bandit component, the authors show that OGD incurs $O(\eta^{-1}) + O(\eta T)$ optimization regret while DUCB with $\beta = 1 - \eta^{2/3}K^{-1/3}$ incurs $\tilde{O}(\eta^{1/3}K^{1/3}T)$ bandit regret, yielding the combined bound:

$$\mathbb{E}\bigl[R^{\rho,\gamma}(\operatorname{DUCB-OGD}_{T})\bigr] \leq O\bigl(\eta^{-1}\bigr) + O\bigl(\eta T\bigr) + \tilde{O}\bigl(\eta^{\frac{1}{3}}K^{\frac{1}{3}}T\bigr)$$

Using the standard OGD step size $\eta = O(T^{-1/2})$ would inflate bandit regret to $\tilde{O}(K^{1/3}T^{5/6})$. Jointly minimizing all three terms yields $\eta = K^{-1/4}T^{-3/4}$ and $\beta = 1 - K^{-1/2}T^{-1/2}$, achieving $\tilde{O}(K^{1/4}T^{3/4})$ dynamic minimax regret for both undiscounted ($\rho=\gamma=1$) and discounted ($\rho,\gamma \in [1-T^{-1},1]$) regimes, and an $\tilde{O}(K^{1/4}T^{-1/4})$ worst-source optimality gap at the EMA-weighted iterate $\tilde{\theta}_T^\gamma$. A matching lower bound of $\tilde{\Omega}(K^{1/4}T^{3/4})$ proves that this rate is optimal up to logarithmic factors for the undiscounted objective under instantaneous mini-batch-only feedback.

### Loss & Training
The framework unifies three major LLM post-training objectives by instantiating the per-source loss $\ell(\theta, \cdot)$ as negative log-likelihood for SFT, negative Bradley-Terry preference log-probability for DPO, and negative reward for GRPO. To align with the source-wise i.i.d. assumption, all experiments use fixed single-epoch, non-repetitive sample budgets (32k for SFT, 16k for DPO, 10k for GRPO-Reasoning, and 6.4k for GRPO-CommonsenseQA) trained with AdamW, 8-bit LoRA, and bfloat16 mixed precision in TRL and veRL at maximum learning rates of $1\times 10^{-5}$ to $2\times 10^{-5}$ on one 80GB or two 40GB NVIDIA A100 GPUs.

## Key Experimental Results

### Main Results
Main experiments span SFT (Tulu-v2 Math + Orca, evaluated on GSM8k and IFEval), DPO (HelpSteer3 Code, Multilingual, and Stem), and GRPO (Reasoning across Arc, Countdown, and Zebra; CommonsenseQA across 4 splits), reporting minimum source-wise accuracy (Min) as the primary metric and unweighted average accuracy (Avg) as reference:

| Objective | Dataset | Model | Sampler | Min Acc (%) | Avg Acc (%) |
|-----------|---------|-------|---------|-------------|-------------|
| SFT | Tulu-v2 -> GSM8k + IFEval | Qwen2.5-7B (Base) | Uniform | 27.15 | 39.36 |
| SFT | Tulu-v2 -> GSM8k + IFEval | Qwen2.5-7B (Base) | Exp3-style (DynamixSFT proxy) | 27.73 | 40.72 |
| SFT | Tulu-v2 -> GSM8k + IFEval | Qwen2.5-7B (Base) | DUCB (Ours) | **28.52** | 37.89 |
| SFT | Tulu-v2 -> GSM8k + IFEval | Llama3.1-8B (Base) | Uniform | 22.07 | 25.98 |
| SFT | Tulu-v2 -> GSM8k + IFEval | Llama3.1-8B (Base) | Exp3-style (DynamixSFT proxy) | 21.48 | 27.93 |
| SFT | Tulu-v2 -> GSM8k + IFEval | Llama3.1-8B (Base) | DUCB (Ours) | **24.22** | 25.29 |
| DPO | HelpSteer3 (3 sources) | Qwen2.5-3B (Instruct) | Uniform | 76.76 | 80.53 |
| DPO | HelpSteer3 (3 sources) | Qwen2.5-3B (Instruct) | AMA-R (needs K specialists) | 78.19 | 79.45 |
| DPO | HelpSteer3 (3 sources) | Qwen2.5-3B (Instruct) | AMA-S (needs K specialists) | **80.25** | 82.35 |
| DPO | HelpSteer3 (3 sources) | Qwen2.5-3B (Instruct) | DUCB (Ours) | 79.33 | 81.59 |
| DPO | HelpSteer3 (3 sources) | Llama3.2-3B (Instruct) | Uniform | 73.79 | 81.06 |
| DPO | HelpSteer3 (3 sources) | Llama3.2-3B (Instruct) | AMA-R (needs K specialists) | 74.22 | 78.00 |
| DPO | HelpSteer3 (3 sources) | Llama3.2-3B (Instruct) | AMA-S (needs K specialists) | 77.37 | 80.48 |
| DPO | HelpSteer3 (3 sources) | Llama3.2-3B (Instruct) | DUCB (Ours) | **77.42** | 81.88 |
| GRPO | Reasoning (3 sources) | Qwen2.5-1.5B (Instruct) | Uniform | 18.89 | 28.98 |
| GRPO | Reasoning (3 sources) | Qwen2.5-1.5B (Instruct) | Exp3-style (MT-GRPO proxy) | 20.91 | 28.78 |
| GRPO | Reasoning (3 sources) | Qwen2.5-1.5B (Instruct) | DUMP (SWUCB) | 19.45 | 29.70 |
| GRPO | Reasoning (3 sources) | Qwen2.5-1.5B (Instruct) | DUCB (Ours) | **21.81** | 28.74 |
| GRPO | CommonsenseQA (4 sources) | GLM4-9B (Instruct) | Uniform | 77.91 | 84.08 |
| GRPO | CommonsenseQA (4 sources) | GLM4-9B (Instruct) | Exp3-style (MT-GRPO proxy) | 82.56 | 85.55 |
| GRPO | CommonsenseQA (4 sources) | GLM4-9B (Instruct) | DUMP (SWUCB) | 81.40 | 85.55 |
| GRPO | CommonsenseQA (4 sources) | GLM4-9B (Instruct) | DUCB (Ours) | **84.88** | 87.74 |

### Ablation Study
The appendix analyzes runtime overhead, multi-seed variance on HelpSteer3 (Qwen2.5-3B-Instruct, matched A100 GPU, 3 seeds), and sampling-signal choices on GRPO-Reasoning (Llama3.2-1B-Instruct):

| Analysis Axis | Config / Method | Key Metric | Note |
|---------------|-----------------|------------|------|
| Overhead (DPO) | Uniform | 21.90 ± 1.29 s/step | no extra cost |
| Overhead (DPO) | AMA-R / AMA-S | 21.47 / 21.72 s/step | excludes training K specialist models |
| Overhead (DPO) | Zang et al. (2025) | 21 + 0.36 × BufSize_t s/step | analytical estimate; O(t) replay evals |
| Overhead (DPO) | DUCB (Ours) | 21.94 ± 1.14 s/step | O(K) scalar state; matches Uniform |
| Multi-Seed (DPO) | Uniform (3 seeds) | Min 76.76 ± 1.65% / Avg 80.53 ± 0.70% | higher seed variance |
| Multi-Seed (DPO) | DUCB (3 seeds) | Min 79.33 ± 0.62% / Avg 81.59 ± 0.40% | +2.57 ± 1.04% paired Min gain, lower variance |
| Signal (GRPO) | Exp3 (Reward) | Min 11.13% / Avg 22.70% | cumulative reward lags on switches |
| Signal (GRPO) | Exp3 (Reward + Diff) | Min 11.01% / Avg 18.19% | adding reward diff hurts worst source |
| Signal (GRPO) | SWUCB / DUMP (Advantage) | Min 11.58% / Avg 23.88% | advantage signal underperforms reward |
| Signal (GRPO) | DUCB (Reward, Ours) | Min **15.40%** / Avg **25.07%** | direct reward signal gives largest gain |

### Key Findings
- **Consistent worst-source gains across objectives and families**: DUCB achieves the highest Min Acc in 5 of 6 main settings and leads or ties across nearly all 12 model-task combinations in the appendix (Qwen2.5, Qwen3, Llama3, GLM4 from 0.5B to 9B), without degrading auxiliary metrics such as SFT mean token accuracy or DPO reward margin.
- **Larger gains on smaller models and fragility of static mixtures**: In GRPO, smaller models (0.5B–3B) exhibit greater vulnerability to source imbalance and benefit more from DUCB. In DPO, a static Fixed-Weight mixture performs strongly on Llama3.2-3B (80.24% Min) but falls below Uniform on Qwen2.5-3B (75.00% vs. 76.76%), underscoring the need for online adaptation.
- **Sampling signals must align with worst-source robustness**: Difference-based signals (loss difference, reward difference) and advantage-based signals (DUMP) can occasionally boost average accuracy but fail to reliably improve minimum source accuracy; feeding raw source-level loss or reward directly into DUCB aligns best with minimax robustness.
- **Faster response to worst-source crossovers than pseudo-regret samplers**: On the Arc vs. Countdown GRPO trajectory (Fig. 1), DUCB shifts sampling probability toward Arc shortly after Arc overtakes Countdown as the harder source, whereas Exp3 continues favoring Countdown until new observations outweigh its accumulated history.

## Highlights & Insights
- **Endogenous non-stationarity through optimizer coupling**: Modeling the optimizer's learning rate as the variation budget $V = O(\eta T)$ of a slowly varying bandit turns two separate online learning components into a single tight minimax regret analysis with jointly optimal $(\eta, \beta)$ scaling.
- **Zero-overhead drop-in engineering**: Sampling DUCB converts deterministic single-arm selection into mixed mini-batch sampling via Gaussian perturbation and Gauss-Hermite quadrature, requiring only $O(K)$ scalar state and matching Uniform's per-step wall-clock time inside TRL and veRL.
- **Broad transferability**: Any multi-source training pipeline with observable scalar losses or rewards and gradually shifting group difficulty—such as multilingual instruction tuning, multi-language code generation, or multi-tool agent RL—can adopt DUCB-OGD as a lightweight sampler replacement.

## Limitations & Future Work
- **Convexity gap in theory**: The regret theorems assume convex source-wise expected losses $\mu^k(\theta)$; while Appendix D.5 verifies slow trajectory-level signal variation empirically, the optimization guarantees do not formally cover non-convex transformer landscapes.
- **Worst-source vs. average trade-off**: In SFT, improving worst-source accuracy comes with slightly lower unweighted average accuracy than Uniform or the DynamixSFT proxy, making pure minimax optimization less suitable when average performance is the sole priority.
- **Limited scale and source count**: Experiments are restricted to 0.5B–9B unimodal models, single-epoch budgets, and $K=2\text{--}4$ sources; scaling to larger models, multimodal mixtures, or dozens of fine-grained sources remains to be tested.
- **No component-level stabilizer ablation**: Sampling DUCB, Double-EMA, and enforced exploration are introduced together without individual ablation rows quantifying each stabilizer's separate contribution.

## Related Work & Insights
- **vs Zang et al. (2025)**: Both target dynamic minimax regret for evolving worst sources, but Zang et al. achieve $\tilde{O}(K^{1/2}T^{1/2})$ by re-evaluating the current model on a growing replay buffer at every step; DUCB-OGD drops replay entirely, trading rate for the optimal replay-free $\tilde{O}(K^{1/4}T^{3/4})$ bound and zero auxiliary forward passes.
- **vs Zhang et al. (2023) / Soma et al. (2025)**: These stochastic GDRO methods analyze static pseudo-regret against a fixed hindsight worst source and bound uniform time-averaged iterates; DUCB-OGD tracks the instantaneous worst source at every step and provides guarantees for EMA-weighted iterates that better reflect late-stage checkpointing.
- **vs AutoMixAlign (Corrado et al., 2025) / DynamixSFT (Shin et al., 2025) / DUMP (Wang et al., 2025b)**: AutoMixAlign requires pretraining $K$ specialist models for excess loss, DynamixSFT requires virtual parameter updates, and DUMP uses sliding-window UCB over advantages; DUCB-OGD reuses existing training losses or rewards directly with no specialist training or virtual updates.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Cleanly unifies replay-free instantaneous bandit feedback with dynamic minimax regret for LLM post-training, backed by matching upper and lower bounds.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers SFT, DPO, and GRPO across four model families with runtime and multi-seed checks, though component ablations for the stabilizers and larger-$K$ tests are missing.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear formulation, transparent proof structure, and honest discussion of assumptions, proxies, and limitations.
- Value: ⭐⭐⭐⭐☆ Minimalist, zero-overhead sampler that plugs directly into TRL and veRL to strengthen worst-group robustness in multi-source post-training.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Post-Training Leaves Behavioral Shadows on Unrelated Decisions](post-training_leaves_behavioral_shadows_on_unrelated_decisions.md)
- [\[ICLR 2027\] Post-Training at the Edge of Detectability: A Game-Theoretic Approach to Fine-Tuning](post-training_at_the_edge_of_detectability_a_game-theoretic_approach_to_fine-tun.md)
- [\[ACL 2025\] Robust Preference Optimization via Dynamic Target Margins](../../ACL2025/llm_alignment/robust_preference_optimization_via_dynamic_target_margins.md)
- [\[ICLR 2027\] Weak-to-Strong On-Policy Distillation](weak-to-strong_on-policy_distillation.md)
- [\[ICLR 2027\] HarnessRL: Co-Evolving Policies with a Just-in-Time Training Harness for Open-Ended RL](harnessrl_co-evolving_policies_with_a_just-in-time_training_harness_for_open-end.md)

</div>

<!-- RELATED:END -->
