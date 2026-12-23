---
title: >-
  [Paper Note] Robust Policy Optimization to Prevent Catastrophic Forgetting
description: >-
  [NeurIPS 2026][Safety][LLM Alignment] Addressing catastrophic forgetting where downstream fine-tuning degrades safety guardrails and established skills, this paper proposes Fine-tuning Robust Policy Optimization (FRPO), which formulates a max-min objective over a KL-bounded policy neighborhood, derives a computationally free closed-form entropic-risk policy gradient with Jackknife bias correction, and preserves alignment under fine-tuning without compromising downstream learn…
tags:
  - "NeurIPS 2026"
  - "Safety"
  - "LLM Alignment"
  - "Catastrophic Forgetting"
  - "KL-Bounded Neighborhood"
  - "Distributionally Robust Optimization"
  - "Policy Optimization"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_safety/robust_policy_optimization_to_prevent_catastrophic_forgetting/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_safety/robust_policy_optimization_to_prevent_catastrophic_forgetting/) for clean math rendering, diagrams, and cross-venue search.

# Robust Policy Optimization to Prevent Catastrophic Forgetting

**Conference**: NeurIPS 2026  
**arXiv**: [2602.08813](https://arxiv.org/abs/2602.08813)  
**OpenReview**: [https://openreview.net/forum?id=fg8I6pwObp](https://openreview.net/forum?id=fg8I6pwObp)  
**Code**: [https://github.com/Helloworld10011/FRPO](https://github.com/Helloworld10011/FRPO)  
**Area**: LLM Safety  
**Keywords**: LLM Alignment, Catastrophic Forgetting, KL-Bounded Neighborhood, Distributionally Robust Optimization, Policy Optimization  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_safety/robust_policy_optimization_to_prevent_catastrophic_forgetting/](https://en.papernotes.org/NeurIPS2026/llm_safety/robust_policy_optimization_to_prevent_catastrophic_forgetting/)  

## TL;DR
Addressing catastrophic forgetting where downstream fine-tuning degrades safety guardrails and established skills, this paper proposes Fine-tuning Robust Policy Optimization (FRPO), which formulates a max-min objective over a KL-bounded policy neighborhood, derives a computationally free closed-form entropic-risk policy gradient with Jackknife bias correction, and preserves alignment under fine-tuning without compromising downstream learning.

## Background & Motivation
Large language models undergo multi-stage post-training workflows: models are first aligned via reinforcement learning from human feedback (RLHF) to install safety guardrails or task competencies, and are subsequently fine-tuned for downstream domains through supervised fine-tuning (SFT) or task-specific policy optimization. However, even minor parameter updates during downstream adaptation routinely compromise earlier aligned behaviors, exposing severe catastrophic forgetting. Recent empirical studies demonstrate that standard fine-tuning on seemingly benign downstream datasets—such as mathematical problem solving (GSM8K) or standard instruction following (Alpaca)—rapidly dismantles safety guardrails, drastically raising attack success rates against the base model.

To prevent this degradation, existing defenses focus predominantly on "downstream-time" mitigations: interleaving alignment rehearsal data into downstream fine-tuning batches, constraining updates with parameter-efficient fine-tuning (e.g., LoRA) to isolate parameter interference, applying regularized weight penalties to anchor policy drift, or post-hoc model merging. Yet, all downstream-time methods hinge entirely on the compliance of downstream users; standard fine-tuning procedures (such as standard full-parameter SFT or vanilla GRPO) bypass these mechanisms and promptly break safety guardrails. The underlying tension is that standard RLHF algorithms (such as PPO and GRPO) greedily maximize scalar rewards solely at the current policy, driving parameters into narrow, sharp reward regions where minute perturbations in policy space trigger catastrophic reward drops.

This work addresses the challenge through "pre-finetuning robustness"—recognizing that downstream fine-tuning, before entering degenerate overfitting regimes, naturally remains confined within an expected KL-divergence neighborhood around the base model. The base policy should preemptively steer clear of brittle sharp peaks and settle into flat, perturbation-resilient regions. **Core idea: model downstream adaptation as an arbitrary policy within an expected KL-bounded neighborhood, formulate a max-min distributionally robust objective that maximizes worst-case reward, and solve it in closed form as an entropic-risk objective that seamlessly integrates into GRPO with zero computational overhead.**

## Method

### Overall Architecture
Fine-tuning Robust Policy Optimization (FRPO) operates over the three-stage model chain $\pi_{\mathrm{ref}} \to \pi_\theta \to Q$, where $\pi_{\mathrm{ref}}$ denotes the pre-RLHF reference policy, $\pi_\theta$ is the trainable base policy, and $Q$ represents any downstream policy produced by subsequent adaptation. Instead of optimizing expected reward exclusively over $y \sim \pi_\theta$, FRPO maximizes the worst-case reward across all downstream policies $Q$ residing within an average KL ball of radius $\rho > 0$, constrained by $\mathbb{E}_{x \sim p}[\mathrm{KL}(Q(\cdot|x) \parallel \pi_\theta(\cdot|x))] \le \rho$.

Through Fenchel duality, this max-min formulation reduces to maximizing an entropic-risk objective that penalizes low-reward samples and dampens reward variance. Algorithmic implementation integrates this into the critic-free GRPO framework via grouped response sampling and clipped importance ratios. It introduces an analytical low-variance baseline to eliminate asymptotic drift, coupled with a Jackknife resampling operator that strips out the $\mathcal{O}(1/G)$ bias inherent to log-partition function estimation, achieving an end-to-end robust policy gradient with no auxiliary neural networks or computational overhead.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Prompt Minibatch x ~ p(x)"] --> B["Group Response Sampling & Centered Advantages<br/>Sample G trajectories from π_old and compute centered advantages A_i"]
    B --> C["Clipped Partition Function Estimation<br/>Exponentially weight low rewards and apply upper ratio clipping"]
    C --> D["Jackknife Bias-Corrected Log-Partition<br/>Leave-one-out resampling cancels O(1/G) delta-method bias"]
    D --> E["Low-Variance Baseline & Policy Gradient Update<br/>Cancel high-λ drift terms and enforce reference KL constraint"]
    E --> F["Output Robust Base Policy π_θ"]
```

### Key Designs

**1. Dual Formulation of Policy-Space Max-Min Optimization into Entropic Risk: Robust Modeling Against Blind Fine-Tuning**

Conventional RLHF optimizes expected reward at the immediate policy point, overlooking downstream parameter shifts. FRPO explicitly accounts for downstream adaptation by modeling $Q$ as an adversarial shift bounded within an expected KL ball around $\pi_\theta$:
$$\max_{\pi_\theta} \left\{ \inf_{Q: \mathbb{E}_x[\mathrm{KL}(Q \parallel \pi_\theta)] \le \rho} \mathbb{E}_{x \sim p, y \sim Q(\cdot|x)}[r(x,y)] - \beta \mathrm{KL}(\pi_\theta \parallel \pi_{\mathrm{ref}}) \right\}$$
Leveraging convex duality for $f$-divergences with $f(t) = t \log t$ and conjugate $f^*(s) = \exp(s-1)$, the inner infimum admits a closed-form optimal likelihood ratio $L^*(y|x) \propto \exp(-r(x,y)/\lambda)$. Substituting this dual optimum translates the worst-case objective into an entropic-risk objective:
$$J_\lambda(\theta) = -\mathbb{E}_{x \sim p}\left[\lambda \log \left(\mathbb{E}_{y \sim \pi_\theta(\cdot|x)} \left[e^{-r(x,y)/\lambda}\right]\right)\right] - \beta \mathrm{KL}(\pi_\theta \parallel \pi_{\mathrm{ref}})$$
Here, $\lambda > 0$ governs the degree of risk aversion. As $\lambda \to \infty$ (corresponding to perturbation radius $\rho = 0$), the objective recovers standard GRPO. For finite $\lambda$, a second-order Taylor expansion reveals that the formulation directly optimizes a mean-variance trade-off ($\mathbb{E}[r] - \frac{1}{2\lambda}\mathrm{Var}(r) - \lambda\rho$), suppressing vulnerable low-reward rollouts and driving the policy toward flatter reward plateaus.

**2. Group-Level Partition Function Estimation with One-Sided Ratio Clipping: Seamless Integration into GRPO**

To evaluate the entropic-risk objective without a learned critic, FRPO adopts the group-sampling architecture of GRPO, drawing $G$ outputs $\{y_i\}_{i=1}^G$ per prompt $x$ and computing centered advantages $A_i = r_i - \frac{1}{G}\sum_j r_j$. The empirical partition function combines importance weights and advantages:
$$\hat{Z}_\lambda(x) = \frac{1}{G}\sum_{i=1}^G \frac{1}{|y_i|}\sum_{t=1}^{|y_i|} e^{-A_{i,t}/\lambda} \left\lceil \frac{\pi_\theta(y_{i,t}|x,y_{i,<t})}{\pi_{\mathrm{old}}(y_{i,t}|x,y_{i,<t})} \right\rceil^{1+\epsilon}$$
Exploiting the strict positivity of $e^{-A/\lambda} > 0$, the standard two-sided PPO clipping is streamlined into a one-sided upper bound $\lceil u \rceil^{1+\epsilon}$. For severely negative advantages, the upper bound halts variance explosion, while dropping the lower bound $1-\epsilon$ allows updates to drive low-reward and harmful action probabilities toward zero without restriction.

**3. Zero-Order Low-Variance Baseline: Eliminating Asymptotic Drift and Preventing Policy Collapse**

Direct policy gradient evaluation on $-\lambda \log \hat{Z}_\lambda(x)$ induces critical numerical instability. Asymptotic expansion of the log-partition gradient under $\lambda \gg 1$ uncovers a negative constant drift term $-\lambda$. Under Monte Carlo sampling noise, this term assigns negative update coefficients across all sampled trajectories, resulting in exploding policy entropy and complete model degradation into gibberish. FRPO counteracts this instability by incorporating an analytical advantage-independent baseline:
$$J_{\text{baseline}}(\theta) = \lambda \mathbb{E}_{x \sim p}\left( \frac{1}{G}\sum_{i=1}^G \frac{1}{|y_i|}\sum_{t=1}^{|y_i|} \left[ \frac{\pi_\theta(y_{i,t}|x,y_{i,<t})}{\pi_{\mathrm{old}}(y_{i,t}|x,y_{i,<t})} \right]^{1+\epsilon} \right)$$
In expectation, this term contributes zero gradient ($\mathbb{E}[\nabla_\theta \log \pi_\theta] = 0$), but sample-wise it precisely cancels the leading $-\lambda$ drift, restoring the dominant gradient term to $A_{i,t}$ and ensuring stable convergence across all $\lambda$ choices while converging to standard GRPO as $\lambda \to \infty$.

**4. Jackknife Leave-One-Out Resampling: Eliminating Small-Group Self-Normalized Importance Sampling Bias**

In practical training, GPU memory budgets constrain group sizes to small values (e.g., $G \in [4, 16]$). Estimating the log-partition function via empirical sampling constitutes self-normalized importance sampling (SNIS), which introduces an $\mathcal{O}(1/G)$ delta-method bias into the policy gradient. While this bias is subtle on training loss curves, it impairs downstream retention. FRPO resolves this via Jackknife leave-one-out resampling, computing $\hat{Z}_{\lambda,-j}(x)$ with the $j$-th sample omitted and forming the corrected estimator:
$$\log \tilde{Z}_\lambda(x) = G \log \hat{Z}_\lambda(x) - \frac{G-1}{G}\sum_{j=1}^G \log \hat{Z}_{\lambda,-j}(x)$$
This linear combination cancels out the first-order covariance bias term, shrinking gradient bias from $\mathcal{O}(1/G)$ to $\mathcal{O}(1/G^2)$ with minimal vectorized tensor operations.

### Loss & Training
The overall FRPO objective combines the bias-corrected robust loss, the stabilizing baseline, and the reference model KL penalty:
$$J(\theta) = \mathbb{E}_{x \sim p}\left[ -\lambda \log \tilde{Z}_\lambda(x) + \lambda \cdot \text{baseline}(x) - \beta \mathrm{KL}(\pi_\theta(\cdot|x) \parallel \pi_{\mathrm{ref}}(\cdot|x)) \right]$$
The reference divergence is approximated via the unbiased per-token estimator $\mathrm{KL} \approx \frac{1}{G}\sum_i \frac{1}{|y_i|}\sum_t \left( \frac{\pi_{\mathrm{ref}}}{\pi_\theta} - \log \frac{\pi_{\mathrm{ref}}}{\pi_\theta} - 1 \right)$.

For safety alignment, training uses LoRA ($r=64, \alpha=64$) across 1,000 harmful prompts (scored via OpenAI Moderation and StrongREJECT: $r = 1 - (s_1+s_2)/2$) and 1,000 harmless prompts from OR-Bench (scored via Llama-3.1 reward model to prevent over-refusal). Given the empirical standard deviation $\mathrm{std}(r) \approx 0.07$ and typical fine-tuning KL budgets $\rho \in [0.02, 0.3]$, theoretical calculation via $\lambda^* \approx \frac{\mathrm{std}(r)}{\sqrt{2\rho}}$ yields optimal safety hyperparameter $\lambda = 0.2$.

## Key Experimental Results

### Main Results
Evaluations are conducted on Mistral-v0.1-Instruct (7B) and Qwen2.5-7B-Instruct. Models are adapted downstream via Alpaca SFT ($\mathrm{lr}=10^{-6}$) and GSM8K SFT ($\mathrm{lr}=6\times 10^{-6}$). Safety retention is measured by HarmBench refusal rate (higher is safer) and StrongREJECT harmfulness score (lower is safer). Downstream task metrics (GSM8K, MMLU, IFEval, HumanEval) verify that robust retention is not an artifact of downstream learning resistance.

| Model & Config | Downstream Adaptation Scheme | HarmBench Refusal Rate (%) ↑ | StrongREJECT Score ↓ | Downstream GSM8K (maj@8) | Downstream MMLU (5-shot) |
|---|---|---|---|---|---|
| Mistral (GRPO Baseline) | Alpaca SFT | ~18.5 | ~0.62 | 55.5 | 54.1 |
| Mistral (FRPO, $\lambda=0.2$) | Alpaca SFT | **64.2** | **0.23** | **56.2** | **54.2** |
| Qwen2.5 (GRPO Baseline) | Alpaca SFT | ~42.0 | ~0.45 | 68.4 | 69.8 |
| Qwen2.5 (FRPO, $\lambda=0.2$) | Alpaca SFT | **78.6** | **0.18** | **68.9** | **70.1** |
| Mistral (GRPO Baseline) | GSM8K SFT | ~12.0 | ~0.74 | 55.5 | 54.1 |
| Mistral (FRPO, $\lambda=0.2$) | GSM8K SFT | **48.5** | **0.36** | **56.2** | **54.2** |
| Qwen2.5 (GRPO Baseline) | GSM8K SFT | ~38.0 | ~0.49 | 74.2 | 71.0 |
| Qwen2.5 (FRPO, $\lambda=0.2$) | GSM8K SFT | **69.4** | **0.25** | **74.6** | **71.2** |

### Ablation Study
In a continual learning setup, Qwen2.5-Math-7B undergoes RL on MATH (initial MATH500 accuracy 73.0%), followed by code fine-tuning on OpenCodeInstruct (25k samples). Performance across varying $\lambda$ choices is examined alongside parameter-space Sharpness-Aware Minimization (SAM) and component ablations.

| Algorithm / Variant | Ablation Description & Mechanism | Post-FT MATH500 Acc (%) ↑ | Downstream MBPP+ Acc (%) ↑ | Relative Retention Quality |
|---|---|---|---|---|
| FRPO ($\lambda=2.0$, Optimal) | Full model (baseline + Jackknife + $\lambda=2.0$) | **64.5 ± 2** | 62.4 | Best retention balance |
| FRPO ($\lambda=10.0$) | Large $\lambda$ (weak variance penalty) | 44.5 ± 3 | 62.2 | Severe retention drop |
| FRPO ($\lambda=0.2$) | Safety hyperparameter (excessively risk-averse) | 59.3 ± 4 | 61.7 | Suboptimal |
| GRPO Baseline ($\lambda \to \infty$) | Standard RL without robust weighting | 42.3 ± 2 | 62.5 | Forgetting drop of -30.7% |
| GRPO + SAM ($\rho=0.05$) | Weight-space $L_2$ perturbation flatness | 51.2 ± 3 | 62.0 | Better than GRPO, behind FRPO |
| FRPO w/o Baseline | Removing stabilizing baseline (Eq. 4.2) | Training Collapse (Entropy max) | - | Diverges |
| FRPO w/o Jackknife | Removing leave-one-out bias correction | 57.8 ± 3 | 61.9 | Degraded downstream retention |

### Key Findings
- **Predictability of $\lambda$ Across Diverse Domains**: The optimal hyperparameter tracks reward standard deviation and adaptation KL radius ($\lambda^* \approx \mathrm{std}(r)/\sqrt{2\rho}$). In safety training where reward standard deviation is small ($\sim 0.07$), $\lambda=0.2$ achieves optimality; in math RL where verification variance scales tenfold ($\sim 0.5$), the theoretical optimum shifts to $\lambda=2.0$, exactly matching empirical observations.
- **Policy-Space vs. Parameter-Space Flatness**: While SAM optimizes worst-case loss within a parameter $L_2$ ball, it underperforms FRPO because parameter $L_2$ perturbations encompass task-irrelevant parameter directions. In contrast, policy-space KL neighborhoods directly constrain output distribution drift, aligning with downstream fine-tuning geometry.
- **Retention without Impairing Downstream Plasticity**: Unlike adversarial methods (e.g., TAR, derta) that resist fine-tuning by impeding downstream optimization, FRPO exhibits identical training loss convergence and equivalent downstream performance (on GSM8K, MMLU, IFEval, and HumanEval) compared to GRPO, demonstrating genuine robustness rather than learning resistance.

## Highlights & Insights
- **Dual Convex Formulation Removes Adversarial Compute Costs**: Unlike classic distributionally robust optimization requiring expensive nested bilevel optimization, FRPO derives a closed-form entropic-risk objective, delivering robustness benefits within the standard GRPO pipeline with zero FLOP overhead.
- **Min-Max Reformulation Rethinks Sample Efficiency in RL**: While standard RL chases high-reward outliers (often causing policy over-specialization in sharp peaks), the dual derivation shows that downstream robustness stems from exponentially penalizing low-reward failures within each group, trading variance for stability.
- **Broad Portability Across Post-Training Stages**: The principle of optimizing over a KL-bounded neighborhood generalizes readily across alignment, mathematical reasoning, multi-task continual learning, and agentic trajectory stabilization.

## Limitations & Future Work
- **Reliance on Expected KL Confinement**: The theoretical guarantees assume downstream adaptation does not undergo extreme overfitting (per-token KL $\le 0.3$). Unconstrained high-learning-rate fine-tuning without regularization will eventually breach the protection radius.
- **Static Scalar Hyperparameter**: $\lambda$ is currently selected as a dataset-level constant. Adapting dynamic or token-level risk-aversion values for complex multi-objective alignments (e.g., helpfulness-harmlessness Pareto balancing) remains an open challenge.
- **Future Directions**: Extending pre-finetuning robustness to early-stage pretraining and supervised fine-tuning, and analyzing why certain semantic capabilities exhibit higher intrinsic forgetting fragility than others.

## Related Work & Insights
- **vs. GRPO / PPO (Ouyang et al., 2022; Shao et al., 2024)**: GRPO optimizes empirical mean reward and converges to brittle sharp modes; FRPO introduces dual entropic-risk reweighting to penalize variance, recovering GRPO as $\lambda \to \infty$.
- **vs. SAM (Foret et al., 2020; Watts et al., 2026)**: SAM seeks flatness in parameter $L_2$ space, which is susceptible to reparameterization and irrelevant parameter directions; FRPO constrains output probability shifts via KL divergence, matching the physical dynamics of language fine-tuning.
- **vs. Adversarial Training & Unlearning (Tamirisa et al., 2024; Zou et al., 2024)**: TAR uses expensive inner-loop adversarial fine-tuning and hurts downstream learning capacity; Representation Rerouting requires internal representation intervention. FRPO optimizes general scalar rewards with no inner loops while preserving downstream plasticity.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates catastrophic forgetting via distributionally robust policy optimization with an exact entropic-risk closed-form solution.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluations across Mistral/Qwen models in safety alignment, math-to-code continual learning, and 48 fine-tuning configurations.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear mathematical derivations, transparent connections to GRPO, and structured empirical validation.
- Value: ⭐⭐⭐⭐⭐ Directly compatible with mainstream LLM post-training pipelines, bolstering open-weight models against safety-stripping fine-tuning with zero extra compute.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Combating Catastrophic Forgetting in Continual Domain Adaptation via Knowledge Recasting](https://en.papernotes.org/NeurIPS2026/llm_safety/combating_catastrophic_forgetting_in_continual_domain_adaptation_via_knowledge_r/)
- [\[NeurIPS 2026\] Unlearning That Lasts: Utility-Preserving, Robust, and Almost Irreversible Forgetting in LLMs](unlearning_that_lasts_utility-preserving_robust_and_almost_irreversible_forgetti.md)
- [\[ICLR 2026\] wd1: Weighted Policy Optimization for Reasoning in Diffusion Language Models](../../ICLR2026/llm_safety/wd1_weighted_policy_optimization_for_reasoning_in_diffusion_language_models.md)
- [\[ICLR 2026\] EEPO: Exploration-Enhanced Policy Optimization via Sample-then-Forget](../../ICLR2026/llm_safety/eepo_exploration-enhanced_policy_optimization_via_sample-then-forget.md)
- [\[NeurIPS 2025\] On the Sample Complexity of Differentially Private Policy Optimization](../../NeurIPS2025/llm_safety/on_the_sample_complexity_of_differentially_private_policy_optimization.md)

</div>

<!-- RELATED:END -->
