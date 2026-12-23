---
title: >-
  [Paper Note] When to Stop Reusing: Dynamic Gradient Gating for Sample-Efficient RLVR
description: >-
  [ICLR 2027][Reinforcement Learning][RLVR] Identifies Disproportionate Weight Divergence at lm_head during RLVR sample reuse and introduces Dynamic Gradient Gating for up to 2.93x sample efficiency and 2.14x wall-clock speedup.
tags:
  - ICLR 2027
  - Reinforcement Learning
  - RLVR
  - Sample Reuse
  - Dynamic Gradient Gating
date: 2026-12-19
content_hash: fc1d05e528e5f87b
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/reinforcement_learning/when_to_stop_reusing_dynamic_gradient_gating_for_sample-efficient_rlvr/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/reinforcement_learning/when_to_stop_reusing_dynamic_gradient_gating_for_sample-efficient_rlvr/) for clean math rendering, diagrams, and cross-venue search.

# When to Stop Reusing: Dynamic Gradient Gating for Sample-Efficient RLVR

**Conference**: ICLR 2027  
**arXiv**: [2605.19425](https://arxiv.org/abs/2605.19425)  
**OpenReview**: [https://openreview.net/forum?id=KuoHhKvV9P](https://openreview.net/forum?id=KuoHhKvV9P)  
**Area**: Reinforcement Learning  
**Keywords**: RLVR, sample reuse, dynamic gradient gating, policy shift, GRPO  
**Web**: [https://en.papernotes.org/ICLR2027/reinforcement_learning/when_to_stop_reusing_dynamic_gradient_gating_for_sample-efficient_rlvr/](https://en.papernotes.org/ICLR2027/reinforcement_learning/when_to_stop_reusing_dynamic_gradient_gating_for_sample-efficient_rlvr/)  

## TL;DR
This paper identifies the Disproportionate Weight Divergence (DWD) phenomenon during sample reuse in RLVR, proves that the `lm_head` gradient norm lower-bounds policy divergence, and proposes lightweight Dynamic Gradient Gating (DGG) to intercept anomalous gradients pre-optimizer, achieving up to 2.93x sample efficiency and 2.14x wall-clock speedup across mathematical reasoning and agentic tasks.

## Background & Motivation
Reinforcement Learning with Verifiable Rewards (RLVR) has become the primary driver of advanced LLM reasoning and multi-turn agentic capabilities, yet rollout generation frequently consumes over 80% of post-training GPU hours. In classical policy-gradient RL such as PPO, reusing each rollout batch for multiple gradient updates is a standard way to improve sample efficiency. In LLM RLVR, however, naive sample reuse rapidly amplifies the policy shift between the updating policy $\pi_\theta$ and the behavior policy $\pi_{\text{old}}$, triggering severe training collapse. As a result, production pipelines overwhelmingly fall back to a strict single-use regime that discards every expensive rollout batch after a single gradient step.

The underlying tension comes from the vast vocabulary and long reasoning horizons of LLMs. The behavior policy assigns vanishingly small probabilities to many tail tokens, so repeated updates on the same batch compound modest policy drifts into orders-of-magnitude inflation of the importance ratio $r_i(\theta)$. Standard GRPO clipping fails to stop this because its protection is asymmetric: tokens with negative advantages and heavily inflated ratios ($r_i(\theta) > 1 + \epsilon_c$) remain unclipped, allowing sparse tail tokens to dominate the update. Existing sample-efficient RLVR methods focus on the rollout stage (e.g., experience replay, difficulty- or variance-based rollout allocation) while still performing only one update per batch, leaving open the question of how to detect impending collapse early enough to stop reuse safely.

Through layer-wise profiling across six Qwen and Llama models and four task domains, the authors uncover a sharp structural asymmetry termed **Disproportionate Weight Divergence (DWD)**: the onset of performance collapse under sample reuse is tightly synchronized with an abrupt, isolated surge in `lm_head` weight change, while all intermediate Attention and MLP layers remain stable. **Core idea: exploit the `lm_head` gradient energy—which is structurally localized by architecture and mathematically lower-bounds policy $\chi^2$ divergence—as a real-time collapse indicator in Dynamic Gradient Gating (DGG), discarding harmful gradients before the Adam optimizer steps and immediately terminating the reuse loop.**

## Method

### Overall Architecture
DGG operates as a lightweight, drop-in wrapper around the standard GRPO sample-reuse loop without altering the underlying objective or optimizer. At each training iteration, a rollout batch is generated under the behavior policy and reused for up to $K$ gradient updates. After each backward pass but before Adam updates the parameters, DGG computes the `lm_head` gradient energy and tests its step-wise increment via an online Z-score; if an anomalous surge is detected during a reuse step, DGG zeroes out all gradients and breaks out of the reuse loop to collect fresh rollouts, otherwise it steps Adam and updates the sliding-window statistics.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Generate Rollout Batch D<br/>under behavior policy pi_old"] --> B["Reuse Step k = 1..K<br/>Compute GRPO loss & backprop"]
    B --> C["lm_head Gradient Energy Monitoring<br/>Compute step increment Delta g_t"]
    C --> D["Online Z-Score Detection<br/>Compare against sliding-window stats"]
    D -->|k > 1 and z_t > tau| E["Pre-Optimizer Gradient Interception<br/>Zero gradients & terminate reuse"]
    D -->|normal step| F["Step Adam Optimizer<br/>Update running mean & std"]
    E --> A
    F -->|k < K| B
    F -->|k = K| A
```

### Key Designs

**1. `lm_head` Gradient Energy Monitoring: Localized Policy-Shift Probe Grounded in DWD Theory**

Rather than tracking global diagnostics such as KL divergence, clip ratio, or global gradient norm—which fail to show clear spikes at collapse onset—DGG monitors the squared Frobenius norm of the `lm_head` gradient, $g_t = \|G_t^{\text{lm}}\|_F^2$. Two theoretical results justify this choice. First, decomposing per-token GRPO gradients into rank-1 outer products reveals that `lm_head` absorbs the raw logit error vector $E_i$ directly, whereas every intermediate linear layer is attenuated by the transposed downstream Jacobian $J_i^\top$. Under Pre-Norm activation bounds and bounded logit sensitivity, the ratio of intermediate-layer to `lm_head` gradient energy satisfies:

$$
\frac{\|G_i^{\text{int}}\|_F^2}{\|G_i^{\text{lm}}\|_F^2} \le \mathcal{C}_{\text{struct}} \cdot \frac{1}{(1 - \pi_\theta(a_i))^2}, \quad \mathcal{C}_{\text{struct}} = \frac{4\beta_{\max}C}{\alpha_{\min}}
$$

Empirically, $\mathcal{C}_{\text{struct}}$ stays below $10^{-1}$ at the median (and below $0.5$ at the 95th percentile) across ten mainstream dense and MoE LLMs from 1.5B to 235B parameters, explaining why tail-token anomalies concentrate at `lm_head` while getting diluted in the global gradient norm. Second, the batch-level `lm_head` gradient energy directly lower-bounds the empirical Pearson $\chi^2$ divergence $\hat{\chi}^2 = \frac{1}{T}\sum_{i=1}^T (r_i^2 - 1)$ between the current and behavior policies:

$$
\hat{\chi}^2 \ge \frac{\|G^{\text{lm}}\|_F^2}{c_{\max}} - 1
$$

Hence, a surge in `lm_head` gradient energy mathematically certifies a large policy shift rather than merely correlating with collapse.

**2. Online Z-Score Detection: Adaptive Anomaly Test on Step-Wise Increments**

Because the raw scale of $\|G_t^{\text{lm}}\|_F^2$ varies widely across model sizes, tasks, and training stages, a static threshold cannot generalize reliably. Moreover, DWD appears as an abrupt spike rather than a slow upward drift. DGG therefore tracks the step-wise increment $\Delta g_t = g_t - g_{t-1}$ and standardizes it against the sample mean $\mu_t$ and standard deviation $\sigma_t$ computed over a sliding window of the most recent $W=20$ past increments (excluding the current step):

$$
z_t = \frac{\Delta g_t - \mu_t}{\sigma_t + \varepsilon}
$$

Gating activates only once the window is full ($t \ge W$) and the loop is on a reuse step ($k > 1$), flagging an anomaly whenever $z_t > \tau$. Restricting gating to $k > 1$ guarantees that every fresh batch always completes its initial on-policy update while isolating surges induced by repeated reuse.

**3. Pre-Optimizer Gradient Interception: Two-Stage Gradient Discard and Reuse Termination**

Once $z_t > \tau$ is triggered, allowing the step to reach Adam would corrupt its first- and second-moment estimates, causing residual instability that persists for many subsequent iterations even if weights were rolled back. DGG prevents harm at the source through two immediate actions: it first zeroes out all parameter gradients before `optimizer.step()` to keep both model weights and Adam states clean, and then breaks out of the reuse loop to draw a fresh rollout batch, severing the positive feedback loop of compounding importance-ratio inflation. The entire check requires only one Frobenius norm computation on `lm_head` per step, adding negligible overhead.

### Loss & Training
DGG preserves the standard clipped GRPO surrogate objective (Eq. 1) and Adam optimizer, using a learning rate of $1\times 10^{-6}$ and sampling temperature $0.7$ across all tasks. It introduces two hyperparameters: maximum reuse $K=4$ and anomaly threshold $\tau \in \{0.1, 0.5, 1.0\}$ (with sliding window $W=20$ and $\varepsilon=10^{-8}$). Mathematical reasoning runs on 32 NVIDIA H800 GPUs (group size 16, prompt batch size 512, KL coefficient 0), while ALFWorld, WebShop, and search-augmented QA run on 16 NVIDIA H800 GPUs (group size 8, KL coefficient 0.001).

## Key Experimental Results

### Main Results
DGG is evaluated on Qwen3-4B-Instruct-2507 and Qwen2.5-7B-Instruct across four domains spanning 10 benchmarks: math reasoning (MATH500, AIME25, Minerva Math, Olympiad Bench, evaluated by mean@16) and agentic tasks (ALFWorld, WebShop, and E5-retrieved search-augmented QA on HotpotQA, 2Wiki, MuSiQue, and Bamboogle). The table below reports rollout (sample efficiency) and wall-clock speedups to reach the converged performance of single-use GRPO (averaged over its last five checkpoints), with relative cost reduction in parentheses:

| Model | Math (avg.) Rollout / Time | ALFWorld Rollout / Time | WebShop Rollout / Time | Search-QA (avg.) Rollout / Time |
|-------|---------------------------|-------------------------|------------------------|---------------------------------|
| Qwen3-4B-Instruct | 2.64x (62.2%) / 1.45x (30.9%) | 2.50x (60.0%) / 2.14x (53.4%) | 2.00x (50.0%) / 1.31x (23.6%) | 2.24x (55.4%) / 1.82x (45.1%) |
| Qwen2.5-7B-Instruct | 2.93x (65.9%) / 1.37x (26.9%) | 2.17x (53.9%) / 1.90x (47.5%) | 2.88x (65.2%) / 1.81x (44.7%) | 2.19x (54.3%) / 1.64x (38.9%) |

Across all 16 model-benchmark curves, naive sample reuse ($K=4$) accelerates early progress but consistently collapses before or shortly after matching the single-use baseline. DGG eliminates collapse across every setting, matches or modestly exceeds single-use final accuracy, and exhibits tight variance bands across three random seeds on Math500.

### Ablation Study
To quantitatively ground Theorem 1, the paper measures the architectural constant $\mathcal{C}_{\text{struct}}$ across ten mainstream LLMs (1.5B–235B, dense and MoE), alongside ablations on monitoring signals, fixed vs. adaptive reuse, and hyperparameter sensitivity. Representative measurements of $\mathcal{C}_{\text{struct}}$ (median / 95th percentile) are summarized below:

| Model | $\beta_{\max}/\alpha_{\min}$ (Med. / 95%) | $C$ (Med. / 95%) | $\mathcal{C}_{\text{struct}}$ (Med. / 95%) | Note |
|-------|------------------------------------------|------------------|---------------------------------------------|------|
| Llama-3.2-3B-Inst. | $3.74\times 10^{-2}$ / $9.42\times 10^{-2}$ | $8.39\times 10^{-2}$ / $9.15\times 10^{-1}$ | $1.26\times 10^{-2}$ / $3.45\times 10^{-1}$ | Median well below $10^{-1}$ |
| Llama-3.1-8B-Inst. | $2.48\times 10^{-2}$ / $5.35\times 10^{-2}$ | $1.50\times 10^{-1}$ / $9.85\times 10^{-1}$ | $1.49\times 10^{-2}$ / $2.11\times 10^{-1}$ | Strong intermediate attenuation |
| Qwen2.5-7B-Inst. | $1.35\times 10^{-2}$ / $4.96\times 10^{-2}$ | $3.12\times 10^{-1}$ / $9.36\times 10^{-1}$ | $1.68\times 10^{-2}$ / $1.86\times 10^{-1}$ | Stable throughout RL training |
| Qwen3-4B-Inst-2507 | $1.63\times 10^{-2}$ / $1.53\times 10^{-1}$ | $7.56\times 10^{-2}$ / $3.84\times 10^{-1}$ | $4.93\times 10^{-3}$ / $2.35\times 10^{-1}$ | No surge even at collapse onset |
| Qwen3-32B | $1.99\times 10^{-2}$ / $1.53\times 10^{-1}$ | $7.61\times 10^{-1}$ / $2.85\times 10^{-1}$ | $6.06\times 10^{-2}$ / $1.74\times 10^{-1}$ | Holds at larger dense scale |
| Qwen3-235B-A22B | $1.63\times 10^{-2}$ / $5.51\times 10^{-2}$ | $2.83\times 10^{-5}$ / $1.58\times 10^{-3}$ | $1.85\times 10^{-6}$ / $3.48\times 10^{-4}$ | Even stronger MoE attenuation |

### Key Findings
- **Monitoring signal comparison**: On Qwen2.5-7B-Instruct (Math500), KL divergence, clip ratio, and global gradient norm all lack a distinct spike at collapse onset, whereas the `lm_head` gradient norm exhibits a sharp, well-scaled pulse aligned directly with performance degradation.
- **Adaptive gating vs. fixed reuse**: Fixed reuse counts $K \in \{1, 2, 3, 4\}$ expose an unavoidable stability-efficiency trade-off—small $K$ stays stable but limits speedup, while large $K$ accelerates early learning before collapsing. DGG outperforms every fixed setting by dynamically adjusting reuse per batch.
- **Asymmetric hyperparameter sensitivity**: On Qwen3-4B-Instruct (Math500), $\tau \in \{0.1, 0.5, 1.0\}$ all beat the single-use baseline, and mis-tuning $\tau$ is asymmetric: too small a $\tau$ merely forfeits a few reuse steps and remains faster than single-use, whereas too large a $\tau$ lets harmful gradients slip through. All $K \ge 2$ outperform single-use, with marginal differences across $K \in \{4, 6, 8\}$, making $K=4$ with a conservative $\tau$ a practical default.
- **Controlling for update count**: Profiling full training trajectories under single-use GRPO (matching total gradient updates without sample reuse) shows smooth `lm_head` weight dynamics with no spike, confirming that sample reuse itself—not update count—causes DWD.

## Highlights & Insights
- **Tight empirical-to-theoretical loop**: Moving from layer-wise profiling (DWD) to rank-1 gradient decomposition, Pre-Norm activation bounds, and a Pearson $\chi^2$ lower bound cleanly explains both why collapse localizes at `lm_head` and why its gradient energy reliably detects policy shift, backed by direct measurements up to 235B parameters.
- **Pre-optimizer intervention**: Catching anomalous gradients before `optimizer.step()` prevents Adam's moment buffers from storing poisoned statistics, which is far cleaner and more effective than post-hoc learning-rate decay or rollback.
- **Orthogonality and transferability**: Because DGG acts purely at the update stage, it composes directly with rollout-stage efficiency methods (experience replay, selective rollouts, difficulty scheduling). The broader principle—monitoring an unattenuated terminal head as a real-time stability probe—can also transfer to multimodal RL or actor-critic setups.

## Limitations & Future Work
- **Scope limited to GRPO**: As noted by the authors, the theoretical and empirical analysis focuses on critic-free GRPO; whether standard PPO exhibits an analogous structural divergence at `value_head` during value-network collapse remains open.
- **Training scale and baseline coverage**: End-to-end RL experiments with DGG are run only on 4B and 7B Qwen models (even though DWD profiling covers Llama and 1.5B–8B, and constant measurements reach 235B), and the paper does not directly benchmark DGG against recent off-policy stabilization objectives or combined replay pipelines. Absolute final benchmark scores are also shown primarily in learning curves rather than a tabular breakdown.
- **Concrete next steps**: Extend gating to dual-head monitoring (`policy_head` + `value_head`) in PPO, and study how DGG interacts with asynchronous/stale-rollout pipelines and token-level tail-ratio mitigation to push safe reuse even further.

## Related Work & Insights
- **vs Rollout-Stage Sample-Efficient RLVR (ExGRPO, EFRame, Knapsack RL, Selective Rollouts)**: Prior work improves efficiency by reshaping rollout selection via experience replay or difficulty/variance-aware allocation, while remaining strictly in the single-use update regime. DGG targets the orthogonal update stage to safely extract multiple gradient steps per batch, making the two lines directly complementary.
- **vs Off-Policy Stabilization & Clipping Variants (GSPO, ASPO, STAPO, DAPO)**: These methods modify the surrogate objective, clipping asymmetry, or low-probability token weighting to curb policy drift. DGG leaves the GRPO objective untouched and instead monitors `lm_head` gradient dynamics to halt reuse pre-optimizer, offering simpler integration across existing RLVR stacks.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pinpoints the DWD phenomenon in RLVR sample reuse and proves `lm_head` gradient energy as a $\chi^2$ divergence lower bound with remarkable clarity.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Validates up to 2.93x sample efficiency across 10 math and agentic benchmarks, ten-model constant measurements, and multi-seed runs, though end-to-end RL training is restricted to 4B/7B models and omits direct comparisons against modified off-policy objectives.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear narrative connecting empirical diagnostics, theory, and a minimal algorithm, with thorough proofs and implementation details in the appendices.
- Value: ⭐⭐⭐⭐⭐ Near-zero overhead and trivial to integrate into existing GRPO pipelines, delivering substantial practical savings for rollout-bound reasoning and agentic post-training.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] ISO: An RLVR-Native Optimization Stack](iso_an_rlvr-native_optimization_stack.md)
- [\[ICLR 2027\] Beyond Scripted Search: Sample-Efficient Reward Discovery via Agentic Black-box Optimization](beyond_scripted_search_sample-efficient_reward_discovery_via_agentic_black-box_o.md)
- [\[ICLR 2026\] Sample-efficient and Scalable Exploration in Continuous-Time RL](../../ICLR2026/reinforcement_learning/sample-efficient_and_scalable_exploration_in_continuous-time_rl.md)
- [\[ICLR 2026\] PROS: Towards Compute-Efficient RLVR via Rollout Prefix Reuse](../../ICLR2026/reinforcement_learning/pros_towards_compute-efficient_rlvr_via_rollout_prefix_reuse.md)
- [\[ICLR 2026\] Stop Unnecessary Reflection: Training LRMs for Efficient Reasoning with Adaptive Reflection and Length Coordinated Penalty](../../ICLR2026/reinforcement_learning/stop_unnecessary_reflection_training_lrms_for_efficient_reasoning_with_adaptive_.md)

</div>

<!-- RELATED:END -->
