---
title: >-
  [Paper Note] KL for a KL: On-Policy Distillation with Control Variate Baseline
description: >-
  [NeurIPS 2026][Model Compression][On-Policy Distillation] vOPD stabilizes on-policy distillation via a closed-form reverse KL control variate baseline, matching full-vocabulary accuracy with unbiased lightweight gradients.
tags:
  - NeurIPS 2026
  - Model Compression
  - On-Policy Distillation
  - Control Variate Baseline
  - Policy Gradient
date: 2026-10-30
content_hash: 02864052d4836243
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/model_compression/kl_for_a_kl_on_policy_distillation_with_control_variate_baseline/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/model_compression/kl_for_a_kl_on_policy_distillation_with_control_variate_baseline/) for clean math rendering, diagrams, and cross-venue search.

# KL for a KL: On-Policy Distillation with Control Variate Baseline

**Conference**: NeurIPS 2026  
**arXiv**: [2605.07865](https://arxiv.org/abs/2605.07865)  
**Code**: [https://github.com/holi-lab/vOPD](https://github.com/holi-lab/vOPD)  
**Area**: Model Compression  
**Keywords**: on-policy distillation, control variate baseline, policy gradient, variance reduction, LLM reasoning  
**Web**: [https://en.papernotes.org/NeurIPS2026/model_compression/kl_for_a_kl_on_policy_distillation_with_control_variate_baseline/](https://en.papernotes.org/NeurIPS2026/model_compression/kl_for_a_kl_on_policy_distillation_with_control_variate_baseline/)  

## TL;DR
Addressing the severe training instability in On-Policy Distillation (OPD) caused by high gradient variance in single-sample Monte Carlo estimation, this paper casts OPD into policy-gradient RL, proves that its value function admits a closed form as the per-token negative reverse KL divergence, and introduces vOPD—an unbiased, critic-free control variate baseline with an efficient top-$k$ approximation that matches full-vocabulary performance while slashing computational overhead.

## Background & Motivation
The recent breakthrough of large language models in complex reasoning heavily relies on reinforcement learning post-training recipes. While Reinforcement Learning with Verifiable Rewards (RLVR) circumvents reward hacking and model hallucinations by directly optimizing against verifiable outcomes, it issues a single scalar reward only after generating thousands of intermediate reasoning tokens. This extreme sparsity creates an onerous credit assignment bottleneck across long chains of thought, demanding immense rollout exploration and leading to slow training convergence. When a capable teacher model is available, On-Policy Distillation (OPD) provides a compelling alternative by minimizing the reverse KL divergence over student-sampled rollouts, delivering dense per-token supervisory signals that achieve comparable reasoning proficiency at a fraction of the compute, as adopted in models such as Qwen3 and GLM-5.

Nevertheless, the optimization recipe for OPD remains notoriously brittle in practice. Mainstream implementations rely on a single-sample Monte Carlo estimator whose gradient variance is exceedingly high, frequently producing heavy-tailed negative rewards on high-mismatch tokens where the student and teacher disagree, which destabilizes training. Existing stabilization techniques face an unfavorable trade-off: full-vocabulary reverse KL ($\text{OPD}_{\text{full-V}}$) eliminates variance by computing distributions over the entire vocabulary (e.g., 150k tokens in Qwen3) during backward propagation, incurring prohibitive memory and wall-clock overhead; conversely, lightweight top-$k$ truncated KL ($\text{OPD}_{\text{top-}k}$) restricts the objective to the student's top-$k$ support, introducing objective bias and yielding marginal empirical gains despite the extra compute.

This paper revisits OPD through the foundational lens of policy-gradient reinforcement learning to control gradient variance without inducing bias or inflating backward computation. In policy gradient algorithms, the standard variance-reduction mechanism is the subtraction of an action-independent control variate baseline, typically the state-value function $V(s)$. **The core idea is to prove that the theoretical value function of OPD admits a closed-form equivalence to the per-token negative reverse KL divergence, directly leveraging the forward-pass distributions as an unbiased baseline without a learned critic (vOPD), and utilizing an action-independent top-$k$ truncated baseline to achieve critic-free, unbiased, and low-compute stabilized distillation.**

## Method

### Overall Architecture
vOPD reframes On-Policy Distillation as a standard policy-gradient reinforcement learning framework. At each autoregressive step with context $c_t = (x, y_{<t})$, the student policy samples a single action token $y_t \sim \pi_\theta(\cdot \mid c_t)$. Vanilla OPD assigns the per-token reward $r_t = \log \pi_T(y_t \mid c_t) - \log \pi_\theta(y_t \mid c_t)$, with backpropagation passing solely through the sampled token. vOPD derives the theoretical state-value function $V^{\pi_\theta}(c_t)$ as $-\mathbb{D}_{\mathrm{KL}}(\pi_\theta(\cdot \mid c_t) \parallel \pi_T(\cdot \mid c_t))$, constructing the advantage function $a_t = r_t - b_t(c_t) = r_t + \mathbb{D}_{\mathrm{KL}}$. Because this baseline is strictly independent of the sampled token $y_t$, the Score Function identity guarantees an unbiased gradient while naturally damping destabilizing negative rewards at high-mismatch tokens. Furthermore, the baseline readily supports a top-$k$ renormalized approximation, eliminating full-vocabulary computation overhead.

The end-to-end forward and backward execution pipeline is illustrated below:

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input prompt x and context sequence c_t"] --> B["Student rollout sampling and teacher forward pass<br/>Sample token y_t and retrieve token probability distributions"]
    B --> C["Closed-form value baseline derivation<br/>Compute per-token negative reverse KL divergence at c_t"]
    C --> D["Top-k support unbiased baseline approximation<br/>Renormalize Top-k token probabilities to estimate b_t"]
    D --> E["Advantage calculation and adaptive variance reduction<br/>Compute a_t = r_t - b_t to damp heavy-tailed rewards"]
    E --> F["Single-sampled token backward pass<br/>Backpropagate score function gradient for sampled token only"]
```

### Key Designs

**1. Closed-Form Value Baseline Derivation: Zero-Param Critic for Optimal Variance Reduction**

In policy-gradient theory, subtracting an action-independent baseline $b_t(c_t)$ preserves an unbiased gradient expectation because $\mathbb{E}_{y_t \sim \pi_\theta}[b_t(c_t) \nabla_\theta \log \pi_\theta(y_t \mid c_t)] = b_t(c_t) \nabla_\theta \sum_v \pi_\theta(v \mid c_t) = 0$. The variance-minimizing scalar baseline closely approximates the state-value function $V^{\pi_\theta}(c_t) = \mathbb{E}_{y_t \sim \pi_\theta}[r_t(c_t, y_t)]$. While RL typically trains a dedicated, compute-intensive Critic network to approximate this value, OPD's per-token log-probability reward yields a direct analytical solution under the student distribution:
$$V^{\pi_\theta}(c_t) = \sum_{v \in \mathcal{V}} \pi_\theta(v \mid c_t) \left( \log \pi_T(v \mid c_t) - \log \pi_\theta(v \mid c_t) \right) = -\mathbb{D}_{\mathrm{KL}}(\pi_\theta(\cdot \mid c_t) \parallel \pi_T(\cdot \mid c_t))$$
This demonstrates that the OPD value function is exactly the negative per-step reverse KL divergence between student and teacher. Consequently, vOPD obtains an exact, closed-form value baseline directly from the forward distributions already computed for student and teacher, requiring no auxiliary Critic model, no extra rollouts, and no additional backward passes.

**2. Top-k Support Unbiased Baseline Approximation: Preserving Unbiasedness via Baseline Detachment**

Although the full-vocabulary value baseline $v\text{OPD}_{\text{full-V}}$ restricts backward propagation to the single sampled token, its forward KL evaluation still entails an $O(|\mathcal{V}|)$ summation across the vocabulary. To further minimize compute, the authors approximate the baseline over the student's top-$k$ support set $S_t$ via renormalized distributions: $\hat{b}_t(c_t) = -\mathbb{D}_{\mathrm{KL}}(\bar{\pi}_\theta(\cdot \mid c_t) \parallel \bar{\pi}_T(\cdot \mid c_t))$, where $\bar{\pi}(v \mid c_t) = \frac{\pi(v \mid c_t)\mathbf{1}[v \in S_t]}{\sum_{u \in S_t}\pi(u \mid c_t)}$ with $k \ll |\mathcal{V}|$.

This design reveals a crucial conceptual distinction from prior $\text{OPD}_{\text{top-}k}$. In $\text{OPD}_{\text{top-}k}$, truncation is placed directly inside the loss objective, discarding out-of-support mass and biasing the expected gradient away from the true distillation target ($\nabla_\theta \mathcal{J}_{\text{OPD}_{\text{top-}k}} \neq \nabla_\theta \mathcal{J}_{\text{OPD}}$). In contrast, $v\text{OPD}_{\text{top-}k}$ employs the top-$k$ truncated KL strictly as a **detached baseline** subtracted from the reward. Because $\hat{b}_t(c_t)$ depends solely on the conditional distribution over support $S_t$ and is conditionally independent of the sampled action $y_t$, the resulting gradient remains strictly unbiased for any choice of $k$, slashing per-token computation to $O(k)$ while maintaining robust variance reduction.

**3. Adaptive High-Mismatch Reward Damping: Theoretical Elimination of Heavy-Tailed Gradients**

The primary source of gradient instability in vanilla OPD stems from high-mismatch tokens where the student assigns high probability to a token that the teacher deems improbable. At these positions, the reward $r_t = \log \pi_T - \log \pi_\theta$ drops to large negative values, generating heavy-tailed gradients that disrupt optimization. Under vOPD, the advantage function becomes:
$$a_t(c_t, y_t) = r_t(c_t, y_t) + \mathbb{D}_{\mathrm{KL}}(\pi_\theta(\cdot \mid c_t) \parallel \pi_T(\cdot \mid c_t))$$
When student and teacher disagree sharply, the reverse KL divergence $\mathbb{D}_{\mathrm{KL}}$ grows into a large positive magnitude, absorbing the negative reward spike and pulling the advantage back toward zero. The paper establishes that the per-step gradient variance reduction approximately satisfies:
$$\mathrm{tr}(\mathrm{Var}[g_{\text{OPD}}]) - \mathrm{tr}(\mathrm{Var}[g_{v\text{OPD}}]) \approx \mathbb{D}_{\mathrm{KL}}(\pi_\theta(\cdot \mid c_t) \parallel \pi_T(\cdot \mid c_t))^2 \cdot \mathbb{E}_{\pi_\theta}\left[\|\nabla_\theta \log \pi_\theta(y_t \mid c_t)\|^2\right]$$
This analytical bound proves that vOPD achieves the greatest variance reduction precisely at the highest-mismatch contexts where noisy updates destabilize learning, while leaving low-mismatch informative regions largely unaffected, effectively functioning as an adaptive, principled regularizer.

### Loss & Training
The empirical policy gradient optimized by vOPD is formulated as:
$$\nabla_\theta \mathcal{J}_{v\text{OPD}}(θ) = \mathbb{E}_{x \sim \mathcal{D}, y \sim \pi_\theta(\cdot \mid x)} \left[ \sum_{t=1}^{|y|} \left( \log \frac{\pi_T(y_t \mid c_t)}{\pi_\theta(y_t \mid c_t)} - \hat{b}_t(c_t) \right) \nabla_\theta \log \pi_\theta(y_t \mid c_t) \right]$$
where the baseline $\hat{b}_t(c_t)$ is detached from the autograd graph and backward gradients flow exclusively through the sampled token $\nabla_\theta \log \pi_\theta(y_t \mid c_t)$. All models are trained with LoRA (rank 64, $\alpha$ 128) using AdamW, with learning rates of $1\times 10^{-5}$ for Qwen3 and $2\times 10^{-5}$ for Olmo-3. Mathematical reasoning models are trained on the 14k English subset of DAPO-Math-17K for 1 epoch with rollout temperature 1.0 and maximum sequence length 2048; evaluation uses temperature 0.6, top-$p$ 0.9, and vLLM inference.

## Key Experimental Results

### Main Results
Experiments span multiple teacher-student configurations (Qwen3-1.7B $\rightarrow$ Qwen3-1.7B-Base, Qwen3-4B $\rightarrow$ Qwen3-4B-Base, Olmo-3-7B-Think $\rightarrow$ Olmo-3-7B-Base, and cross-size Qwen3-1.7B $\rightarrow$ Qwen3-0.6B-Base) across mathematical (MATH500, Minerva Math, AMC23, AIME24/25) and scientific reasoning benchmarks (SciKnowEval, GPQA-Diamond).

Primary mathematical reasoning evaluation:

| Setting & Architecture | Method | MATH500 (Avg@8) | Minerva (Avg@8) | AMC23 (Avg@32) | AIME24/25 (Avg@32) | Overall Avg. |
|---|---|---|---|---|---|---|
| **Qwen3-1.7B**<br>→ 1.7B-Base | Student (Base)<br>OPD<br>$\text{OPD}_{\text{top-}k}$ ($k=20$)<br>$\text{OPD}_{\text{full-V}}$<br>**$v\text{OPD}_{\text{top-}k}$ ($k=20$)**<br>**$v\text{OPD}_{\text{full-V}}$** | 42.3<br>58.7<br>58.0<br>64.6<br>**64.9**<br>64.0 | 13.8<br>22.2<br>23.4<br>25.0<br>25.2<br>**26.2** | 23.2<br>33.4<br>35.5<br>**36.5**<br>36.1<br>36.1 | 3.0<br>4.8<br>4.0<br>5.8<br>5.6<br>**6.2** | 20.6<br>29.8<br>30.2<br>33.0<br>**33.0**<br>**33.1** |
| **Qwen3-4B**<br>→ 4B-Base | Student (Base)<br>OPD<br>$\text{OPD}_{\text{top-}k}$<br>$\text{OPD}_{\text{full-V}}$<br>**$v\text{OPD}_{\text{top-}k}$**<br>**$v\text{OPD}_{\text{full-V}}$** | 51.1<br>75.2<br>75.0<br>78.6<br>**79.3**<br>78.9 | 15.9<br>35.3<br>35.3<br>36.3<br>**37.6**<br>37.2 | 38.7<br>50.5<br>50.7<br>51.0<br>51.2<br>**52.0** | 7.8<br>10.4<br>10.1<br>**14.3**<br>13.2<br>13.5 | 28.4<br>42.9<br>42.8<br>45.1<br>45.3<br>**45.4** |
| **Olmo-3-7B**<br>→ 7B-Base | Student (Base)<br>OPD<br>$\text{OPD}_{\text{top-}k}$<br>$\text{OPD}_{\text{full-V}}$<br>**$v\text{OPD}_{\text{top-}k}$**<br>**$v\text{OPD}_{\text{full-V}}$** | 43.1<br>61.2<br>58.8<br>62.8<br>64.0<br>**64.4** | 11.6<br>18.4<br>21.5<br>21.7<br>**23.9**<br>22.5 | 20.6<br>32.5<br>32.3<br>34.0<br>35.9<br>**36.8** | 5.4<br>7.4<br>5.5<br>**8.6**<br>8.4<br>7.9 | 20.2<br>29.9<br>29.5<br>31.8<br>**33.1**<br>32.9 |

### Ablation Study
The ablation investigates the sensitivity of $k \in \{5, 20, 50, 100\}$ on approximation error and downstream accuracy, as well as generalization across scientific domains.

Ablation on Top-$k$ sensitivity (Qwen3-1.7B $\rightarrow$ 1.7B-Base) and scientific reasoning:

| Experimental Variant | Benchmark / Metric | Performance | Note |
|---|---|---|---|
| **Vanilla OPD** ($k=0$, no baseline) | Math Overall Avg. | 29.8% | Baseline suffers from high variance instability |
| **$v\text{OPD}_{\text{top-}5}$** | Math Overall Avg. | 33.4% | Even coarsest baseline reduces variance and matches top accuracy |
| **$v\text{OPD}_{\text{top-}20}$** | Math Overall Avg. | 33.0% | Default setting balancing near-zero MSE and compute speed |
| **$v\text{OPD}_{\text{top-}50}$** | Math Overall Avg. | 32.6% | Consistent performance confirming hyperparameter robustness |
| **$v\text{OPD}_{\text{top-}100}$** | Math Overall Avg. | 32.9% | Matches full-vocabulary behavior |
| **$v\text{OPD}_{\text{full-V}}$** (Full Vocab) | Math Overall Avg. | 33.1% | Theoretical exact reverse-KL closed-form baseline |
| **SciKnowEval (Chemistry)** | Student / OPD / $\text{OPD}_{\text{full-V}}$ / **$v\text{OPD}_{\text{top-}k}$** | 26.1 / 29.3 / 35.1 / **33.2** | Outperforms vanilla OPD by +3.9% |
| **GPQA-Diamond** | Student / OPD / $\text{OPD}_{\text{full-V}}$ / **$v\text{OPD}_{\text{top-}k}$** | 20.4 / 24.7 / 28.7 / **28.6** | Matches expensive full-vocab variant (+3.9% over OPD) |

### Key Findings
- **Robustness Across $k$ Values**: Ablations reveal that downstream accuracy is remarkably insensitive to $k$. Even a coarse approximation of $k=5$ provides sufficient variance reduction to stabilize training, achieving 65.1% on MATH500 and 33.4% overall, demonstrating that capturing the approximate scale of the reverse KL is sufficient.
- **Gradient Norm Reduced by 1-2 Orders of Magnitude**: Tracking gradient norms during training indicates that vOPD maintains norms 1–2 orders of magnitude lower than vanilla OPD with smooth training dynamics, confirming that vanilla OPD's large gradients reflect destructive variance noise rather than constructive learning signals.
- **Up to 57.7% Wall-Clock Time Reduction**: On 4B models tested on an NVIDIA H200 GPU, $v\text{OPD}_{\text{top-}k}$ cuts per-step wall-clock time by up to 57.7% compared to $\text{OPD}_{\text{full-V}}$ while retaining single-token backward propagation, completely avoiding the scaling penalty seen in $\text{OPD}_{\text{top-}k}$.

## Highlights & Insights
- **Closed-Form Representation of Distillation Value Function**: Derives the mathematical equivalence $V(s) = -\mathbb{D}_{\mathrm{KL}}(\pi_\theta \parallel \pi_T)$, bypassing the fragile, memory-heavy learned Critic architectures of traditional RLHF.
- **Clarification of Truncation Mechanics (Loss vs. Baseline)**: Pinpoints that restricting support inside the objective function ($\text{OPD}_{\text{top-}k}$) biases the gradient, whereas placing it in a detached baseline ($v\text{OPD}_{\text{top-}k}$) preserves strict gradient unbiasedness while slashing compute.
- **Intrinsic Regularization via Negative Reward Damping**: The advantage structure $a_t = r_t + \mathbb{D}_{\mathrm{KL}}$ mathematically cancels large negative reward spikes at high-mismatch tokens, replacing ad-hoc gradient clipping with principled variance reduction.

## Limitations & Future Work
- **Exploration Limited to $\le$ 7B Parameters**: Experiments currently encompass 0.6B to 7B parameter models; scaling validation to 70B+ dense or mixture-of-experts architectures in ultra-long context regimes remains open.
- **Dependence on a Strong Teacher Model**: As an on-policy distillation paradigm, vOPD requires a teacher providing high-quality probability distributions; adapting this closed-form baseline to self-distillation settings warrants further exploration.
- **Token-Level vs. Sequence-Level Objectives**: Current derivations focus strictly on per-token reverse KL, without directly incorporating sequence-level outcome rewards or process-level verifiers into the baseline.

## Related Work & Insights
- **vs GKD / MiniLLM / Token-level OPD**: Early on-policy distillation mitigated exposure bias through self-sampling but suffered from high single-sample variance, forcing subsequent work to rely on heavy full-vocabulary gradients or biased top-$k$ objectives. vOPD resolves the variance bottleneck within a single-sample budget.
- **vs PPO / GRPO / RLOO**: PPO incurs high memory overhead from learned Critic networks, while GRPO and RLOO construct relative baselines via multiple sampled responses per prompt. vOPD establishes that in distillation, a closed-form baseline is directly accessible from a single forward pass without multi-rollout sampling.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Proves the closed-form equivalence of the OPD value function as negative reverse KL with profound clarity.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates across multiple model families, scale mismatches, and both mathematical and scientific benchmarks.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous theoretical derivation, intuitive variance analysis, and clean presentation.
- Value: ⭐⭐⭐⭐⭐ Delivers an unbiased, efficient, and plug-and-play stabilization recipe for industrial-scale LLM post-training.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Learning from the Self-future: On-policy Self-distillation for dLLMs](learning_from_the_self_future_on_policy_self_distillation_for_dllms.md)
- [\[NeurIPS 2026\] Cornerstones or Stumbling Blocks? Deciphering the Rock Tokens in On-Policy Distillation](cornerstones_or_stumbling_blocks_deciphering_the_rock_tokens_in_on_policy_distil.md)
- [\[NeurIPS 2026\] SEAD: Competence-Aware On-Policy Distillation via Entropy-Guided Supervision](sead_competence-aware_on-policy_distillation_via_entropy-guided_supervision.md)
- [\[NeurIPS 2026\] Your Teacher Can’t Help You Here: Combating Supervision Fidelity Decay in On-Policy Distillation](your_teacher_cant_help_you_here_combating_supervision_fidelity_decay_in_on-polic.md)
- [\[NeurIPS 2026\] Co-Evolving Policy Distillation](co_evolving_policy_distillation.md)

</div>

<!-- RELATED:END -->
