---
title: '[Paper Note] Missing Old Logits in Asynchronous Agentic RL: Semantic Mismatch
  and Repair Methods for Off-Policy Correction'
description: '[NeurIPS 2026][LLM Agent][Asynchronous RL] Addressing the semantic failure
  mode of decoupled off-policy correction caused by missing historical training-side
  logits (Missing Old Logits) in heterogeneous asynchronous agentic RL, this work
  reveals the re-parameterization nature of interpolation-based proxies, benchmarks
  system trade-offs of three exact recovery strategies, and introduces a revised PPO-EWMA
  method equipped with staleness-aware decay and automatic reset.'
tags:
- NeurIPS 2026
- LLM Agent
- Asynchronous RL
- Agentic RL
- Off-Policy Correction
- PPO
- Training-Inference Discrepancy
- Policy Staleness
- PPO-EWMA
- Old Logits Mismatch
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/missing_old_logits_in_asynchronous_agentic_rl_semantic_mismatch_and_repair_metho/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/missing_old_logits_in_asynchronous_agentic_rl_semantic_mismatch_and_repair_metho/) for clean math rendering, diagrams, and cross-venue search.

# Missing Old Logits in Asynchronous Agentic RL: Semantic Mismatch and Repair Methods for Off-Policy Correction

**Conference**: NeurIPS 2026  
**arXiv**: [2605.12070](https://arxiv.org/abs/2605.12070)  
**Paper**: [https://arxiv.org/abs/2605.12070](https://arxiv.org/abs/2605.12070) [https://openreview.net/forum?id=xJMTeTnYj4](https://openreview.net/forum?id=xJMTeTnYj4)  
**Code**: To be confirmed  
**Area**: llm_agent  
**Keywords**: Asynchronous RL, Agentic RL, Off-Policy Correction, PPO, Training-Inference Discrepancy, Policy Staleness, PPO-EWMA, Old Logits Mismatch  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/missing_old_logits_in_asynchronous_agentic_rl_semantic_mismatch_and_repair_metho/](https://en.papernotes.org/NeurIPS2026/llm_agent/missing_old_logits_in_asynchronous_agentic_rl_semantic_mismatch_and_repair_metho/)  

---

## TL;DR
Addressing the semantic failure mode of decoupled off-policy correction caused by missing historical training-side logits (Missing Old Logits) in heterogeneous asynchronous agentic RL, this work reveals the re-parameterization nature of interpolation-based proxies, benchmarks system trade-offs of three exact recovery strategies, and introduces a revised PPO-EWMA method equipped with staleness-aware decay and automatic reset.

## Background & Motivation

In large-scale reinforcement learning for large language models (LLMs) and autonomous agents, Proximal Policy Optimization (PPO) and its derivatives (such as GRPO) serve as cornerstone algorithms. However, long-horizon interactive agentic tasks require frequent environment interactions, where synchronous training pipelines suffer from severe GPU under-utilization due to rollout-training synchronization barriers. To maximize system throughput, modern distributed agentic RL architectures (e.g., Verl, HybridFlow, ROLL, SLIME) decouple rollout generation from policy optimization: trajectory rollouts are generated using optimized inference engines (e.g., vLLM, SGLang), while policy gradient updates run on high-performance training engines (e.g., Megatron-LM, FSDP).

This heterogeneous, decoupled architecture gives rise to two entangled distribution shift phenomena:
1. **Training–Inference Discrepancy**: Even when inference and training nominally execute identical model parameter versions, numerical kernel implementations, precision scaling, quantization, tensor parallelism communication, and MoE routing implementations induce discrepancies between inference-side sampling probabilities and training-side forward probabilities;
2. **Policy Staleness**: Asynchronous rollout queues, partial trajectory rollouts spanning multiple update steps, and continuous actor parameter updates render the behavior rollout policy stale relative to the active training policy.

Under ideal conditions, the total importance sampling ratio must be decoupled into two semantically distinct factors:
$$r(\theta) = \frac{\pi_\theta(y|x)}{\mu_{\text{old}}(y|x)} = r_d \cdot r_s, \quad r_d = \frac{\pi_{\text{old}}(y|x)}{\mu_{\text{old}}(y|x)}, \quad r_s = \frac{\pi_\theta(y|x)}{\pi_{\text{old}}(y|x)}$$
where $r_d$ measures numerical training-inference consistency (which warrants strict, symmetric masking to filter out divergent tokens), while $r_s$ measures policy staleness (which requires advantage-sign-dependent asymmetric PPO clipping to constrain policy update magnitudes).

However, in realistic asynchronous agentic RL, pipelines encounter a fundamental structural obstacle: **Missing Old Logits**. Due to partial rollout buffering and asynchronous parameter advances, the training-side historical policy $\pi_{\text{old}}(y|x)$ corresponding to an earlier token generation has frequently already been evicted or overwritten in GPU memory. When these old logits are absent, existing decoupled correction pipelines resort to current policies or ad-hoc interpolation proxies, destroying the semantic independence of $r_d$ and $r_s$ and triggering catastrophic interference between clipping and masking thresholds.

**Core Idea**: Formulating off-policy correction in asynchronous agentic RL under a dual-constraint framework of numerical discrepancy filtering and staleness magnitude bounding; proving that interpolation-based proxy policies merely re-parameterize the clipping boundaries of the raw total ratio; systematically evaluating the system overhead of snapshot tracking, dedicated models, and rollout interruption; and proposing a revised PPO-EWMA reference policy featuring staleness-window center-of-mass decay alignment and automatic mask-collapse recovery reset.

## Method Details

### Overall Framework

The asynchronous agentic RL off-policy correction pipeline comprises the environment rollout stage, system scheduling / old-logit recovery stage, and the dual-constraint off-policy actor update stage. The end-to-end dataflow and algorithmic mechanics are illustrated below:

```mermaid
%%{init: {'theme': 'base', 'themeVariables': { 'fontSize': '13px' }, 'flowchart': { 'rankSpacing': 35, 'nodeSpacing': 25 }}}%%
flowchart TD
    subgraph RolloutStage ["Rollout Generation Stage (Inference Engine: vLLM / SGLang)"]
        A["Agent-Environment Interaction (Prompt x, Action/Token y)"] --> B["Compute Sampling Probability μ_old(y|x)"]
        B --> C["Partial Rollout Queue (Spanning Versions v)"]
    end

    subgraph MismatchProblem ["Core Obstacle: Missing Old Logits"]
        C --> D{"Actor Advanced to Version θ<br/>Is Training-Side π_old(y|x) Resident?"}
        D -- "Missing / Evicted" --> E["Semantic Mismatch: r_d and r_s Entangled, Masking Collides with Clipping"]
    end

    subgraph SolutionPathways ["Solution Pathways"]
        E --> F["Route 1: Exact Old-Logit Acquisition"]
        E --> G["Route 2: Low-Cost Approximation (Revised PPO-EWMA)"]
        
        F --> F1["Snapshot-Based Version Tracking (CPU Host Storage)"]
        F --> F2["Dedicated Old-Logit Model (Resource Partitioning)"]
        F --> F3["Partial Rollout Interruption (Synchronous Barrier)"]
        
        G --> G1["Staleness-Aware Decay β_prox ≈ W_stale / (W_stale + 2)"]
        G --> G2["Train-Infer Mask Monitoring (Auto-Reset if ρ_t < τ)"]
    end

    subgraph OptimizationStage ["Dual-Constraint Actor Optimization Stage"]
        F1 & F2 & F3 --> H["Exact Ratios: r_d = π_old / μ_old, r_s = π_θ / π_old"]
        G1 & G2 --> I["Approximate Ratios: r_d = π_prox / μ_old, r_s = π_θ / π_prox"]
        H & I --> J["Symmetric Discrepancy Mask M_[1/c, c](r_d) Filtering"]
        H & I --> K["Sign-Dependent Asymmetric PPO-Clip(r_s, 1-ε, 1+ε)"]
        H & I --> L["Masked Importance Sampling Update: MIS · r_t(θ) A_t ∇log π_θ"]
    end
```

### Key Designs

#### 1. Semantic Failure of Decoupled Objectives & Re-parameterization of Interpolation Proxies (Proposition 1)
Standard decoupled correction relies on Masked Importance Sampling (MIS):
$$\text{MIS} = M_{[1/c, c]}(r_d) \left( \mathbb{I}\{A_t \ge 0\} \mathbb{I}\{r_s \le 1+\epsilon\} + \mathbb{I}\{A_t < 0\} \mathbb{I}\{r_s \ge 1-\epsilon\} \right)$$
where $M_{[1/c, c]}(r) = \mathbb{I}\{1/c \le r \le c\}$ denotes symmetric discrepancy filtering.

When $\pi_{\text{old}}$ is missing, popular pipelines construct an interpolated proxy policy $\pi_{\text{prox}}$, such as arithmetic linear interpolation $\pi_{\text{prox}} = \alpha \mu_{\text{old}} + (1-\alpha) \pi_\theta$ or log-linear interpolation $\log \tilde{\pi}_{\text{prox}} = \alpha \log \mu_{\text{old}} + (1-\alpha) \log \pi_\theta$ (where $\alpha \in (0, 1)$).

The paper presents **Proposition 1**, proving that for the total ratio $r_\theta = \pi_\theta / \mu_{\text{old}}$, both arithmetic and log-linear interpolation **collapse into an algebraic re-parameterization of the effective clipping boundaries on the single raw ratio $r_\theta$**, failing to inject any independent historical distribution information:
- **Log-linear Interpolation**: Yields $r_d = r_\theta^{1-\alpha}$ and $r_s = r_\theta^\alpha$. The discrepancy condition $1-\epsilon_1 \le r_d \le 1+\epsilon_1$ maps directly to $(1-\epsilon_1)^{\frac{1}{1-\alpha}} \le r_\theta \le (1+\epsilon_1)^{\frac{1}{1-\alpha}}$. First-order Taylor expansions reveal effective thresholds $\epsilon_{1, \text{eff}} \approx \frac{\epsilon_1}{1-\alpha}$ and $\epsilon_{2, \text{eff}} \approx \frac{\epsilon_2}{\alpha}$.
- **Arithmetic Interpolation**: Produces $r_d = \alpha + (1-\alpha)r_\theta$ and $r_s = \frac{r_\theta}{\alpha + (1-\alpha)r_\theta}$, scaling the effective clipping radius by $(1-x)^{-1} \approx 1+x$ without restoring an independent reference.
Empirical validation demonstrates that directly clipping the raw ratio with re-parameterized thresholds produces training curves identical to interpolation-based proxies, debunking the assumption that interpolation recovers missing logits.

#### 2. Three Exact Old-Logit Acquisition Architectural Pathways
For mission-critical applications demanding exact off-policy correction, the paper evaluates three infrastructure architectures:
- **Snapshot-based Version Tracking**: Periodically buffers parameter checkpoints in CPU/host memory and reloads the respective generating version to run an extra forward pass when trajectories arrive at the actor. While mathematically pure, it incurs massive CPU memory footprints (up to 76.43 GB on MoE backbones) and severe switching/loading latency (adding 95s to 178s per training step).
- **Dedicated Old-Logit Model**: Deploys a dedicated model replica on separate GPU resources purely to compute forward passes on incoming rollouts, overlapping with actor gradient updates. With a 1:2 resource allocation ratio, actor stage time drops by 6.8%, but requires partitioning valuable GPU compute.
- **Synchronization via Partial Rollout Interruption**: Interrupts rollout workers right before the actor increments parameters from version $v$ to $v+1$; uses Ray scheduling to temporarily repurpose rollout workers into forward-pass computation nodes using resident version $v$ weights, and resumes rollout after logits are recorded. This eliminates checkpoint storage but introduces synchronization bubbles.

#### 3. Revised PPO-EWMA: Low-Cost Reference Policy with Staleness-Aware Decay and Auto-Reset
To preserve the advantages of decoupled correction without introducing heavy system overhead, the authors refine PPO-EWMA by maintaining an exponential moving average in parameter space:
$$\theta_{\text{prox}}^{(t)} = \frac{\sum_{k=0}^t \beta_{\text{prox}}^{t-k} \theta^{(k)}}{\sum_{k=0}^t \beta_{\text{prox}}^{t-k}}$$
Two essential structural enhancements are incorporated:
- **Staleness-Aware Decay Factor Selection**: Conventional EWMA uses static decays (e.g., $\beta=0.9$), causing the proxy to lag behind fast-evolving asynchronous rollout queues. By calculating the stationary center-of-mass (COM):
  $$\text{COM}_{\text{prox}} = \frac{\sum_{k=0}^\infty k \beta_{\text{prox}}^k}{\sum_{k=0}^\infty \beta_{\text{prox}}^k} = \frac{\beta_{\text{prox}}}{1-\beta_{\text{prox}}}$$
  and aligning it with the midpoint of the asynchronous version window $\frac{W_{\text{stale}}}{2}$, the optimal decay is derived as:
  $$\beta_{\text{prox}} \approx \frac{W_{\text{stale}}}{W_{\text{stale}} + 2}$$
  For typical asynchronous delays ($W_{\text{stale}} \in [3, 6]$), this yields $\beta \in [0.6, 0.75]$, ensuring the proxy tracks the center of active rollouts.
- **Auto-Reset Mechanism via Train-Infer Mask Monitoring**: As history accumulates, $\theta_{\text{prox}}$ can drift away from recent behavior policies, triggering severe rejection by the discrepancy mask. The system monitors active token retention $\rho_t$ (the fraction of active tokens surviving masking and clipping). When $\rho_t < \tau$ (default $\tau = 0.9$), it triggers:
  $$\theta_{\text{prox}}^{(t)} \leftarrow \theta^{(t)}$$
  Triggering only 2 to 3 times across training, this auto-reset eliminates late-stage mask collapse (restoring active tokens from <2% back to nominal levels).

### Loss Function / Training Strategy

The final policy optimization objective follows the Masked Importance Sampling surrogate formulation:
$$\ell_{\text{MIS}}(\theta) = \mathbb{E}_t \left[ \text{MIS} \cdot r_t(\theta) A_t \right]$$
with the corresponding gradient:
$$\mathbf{g} = \mathbb{E}_t \left[ \text{MIS} \cdot r_t(\theta) A_t \nabla_\theta \log \pi_\theta(y_t | x, y_{<t}) \right]$$
where the decoupled importance ratios are constructed via:
$$r_d = \frac{\pi_{\text{prox}}(y_t|x, y_{<t})}{\mu_{\text{old}}(y_t|x, y_{<t})}, \quad r_s = \frac{\pi_\theta(y_t|x, y_{<t})}{\pi_{\text{prox}}(y_t|x, y_{<t})}$$
and token eligibility is enforced by the joint constraint:
$$\text{MIS} = \mathbb{I}\left\{ \frac{1}{c} \le r_d \le c \right\} \cdot \left( \mathbb{I}\{A_t \ge 0\} \mathbb{I}\{r_s \le 1+\epsilon\} + \mathbb{I}\{A_t < 0\} \mathbb{I}\{r_s \ge 1-\epsilon\} \right)$$
Implemented on top of the ROLL framework, rollout staleness is capped at a maximum version gap of 3.

---

## Experimental Key Data

Evaluation is conducted across both dense (**Qwen3-4B**) and mixture-of-experts (**Qwen3-30B-A3B**) backbones over two challenging multi-turn agentic RL benchmark suites:
1. **$\tau^2$-Bench**: Covering Retail, Airline, and Telecom interactive environments;
2. **VitaBench**: Covering real-world In-store and Delivery complex task suites.

### 1. Main Benchmark Results

The following table summarizes the comparative performance across all domains against practical baselines and the idealized exact-logit oracle (Snapshot†):

| Model Backbone | Method | $\tau^2$-Bench Retail (avg@4 / pass@4) | $\tau^2$-Bench Airline (avg@4 / pass@4) | $\tau^2$-Bench Telecom (avg@2 / pass@2) | VitaBench In-store (avg@2 / pass@2) | VitaBench Delivery (avg@2 / pass@2) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Qwen3-4B** (Dense) | Decoupled PPO | 63.96 / 88.60 | 53.50 / 72.00 | 40.00 / 50.00 | 19.83 / 37.00 | 19.56 / 33.00 |
| | Linear_prox | 64.40 / 86.84 | 54.00 / 72.00 | 37.50 / 50.00 | 22.37 / 40.00 | 19.10 / 28.00 |
| | **PPO-EWMA (Ours)** | **65.72** / **90.35** | **54.00** / **74.00** | **42.50** / **52.50** | **25.00** / **50.00** | **25.88** / **39.00** |
| | *Snapshot† (Oracle)* | *66.23 / 89.47* | *56.00 / 76.00* | *42.50 / 52.50* | *28.89 / 47.00* | *27.33 / 42.00* |
| **Qwen3-30B-A3B** (MoE) | Decoupled PPO | 65.43 / 89.47 | 57.00 / 76.00 | 44.75 / 55.00 | 18.28 / 32.00 | 25.88 / 39.00 |
| | Linear_prox | 65.80 / 87.70 | 53.50 / 74.00 | 44.00 / 55.00 | 31.47 / 47.00 | 20.74 / 33.00 |
| | **PPO-EWMA (Ours)** | **67.82** / **92.10** | **60.00** / **82.00** | **45.00** / **57.50** | **33.41** / **48.00** | **28.49** / **43.00** |
| | *Snapshot† (Oracle)* | *69.70 / 92.10* | *59.00 / 80.00* | *45.00 / 57.50* | *34.62 / 50.00* | *30.74 / 45.00* |

**Key Findings**:
- PPO-EWMA consistently outperforms Decoupled PPO and Linear_prox across all five domains for both dense and MoE architectures.
- On VitaBench In-store, Qwen3-4B pass@2 improves from 37.00% to 50.00% (+13.00%), and Qwen3-30B-A3B pass@2 jumps from 32.00% to 48.00% (+16.00%).
- PPO-EWMA closely matches the performance of the exact old-logit oracle (Snapshot†), even exceeding it in select metrics (e.g., Qwen3-4B pass@4 on Retail: 90.35% vs 89.47%).

### 2. System Overhead Profiling and Ablation Analysis

The table below provides empirical profiling of physical memory footprints and per-step latency overhead:

| Overhead Dimension | Profiling Metric | Qwen3-4B | Qwen3-30B-A3B (MoE) |
| :--- | :--- | :---: | :---: |
| **Snapshot Physical Cost** | Single Snapshot Checkpoint Size | 8.04 GB | 15.29 GB |
| | Max Resident Host Storage (5 Snapshots) | 40.22 GB | **76.43 GB** |
| | Save / Load / Restore Time per Step | 3.95s / 7.11s / 3.01s | 6.07s / 14.22s / 5.66s |
| | Historical Version Forward Computation Time | 45.05s | **147.18s** |
| | **Total Extra Time per Step** | **95.20s** | **178.22s** |
| **Dedicated Model Partition** | 1:2 Resource Split (Old-logit 243s, Update 272s, Overlap 284s) | End-to-end time **-6.8%** | Requires GPU cluster partition |
| | 1:3 Resource Split (Old-logit 243s, Update 206s, Overlap 254s) | Bottleneck shifted **+7.17%** | Rollout worker starving |
| **PPO-EWMA System Cost** | Extra Host CPU RAM Footprint | **7.9 GB** | **15.2 GB** (single running EMA) |
| | Extra Time Overhead per Step | **8s** | **34s** (negligible) |

In ablation studies:
- **Decay Factor Sensitivity**: Large memory ($\beta=0.9$) causes severe proxy lag, dropping the Train-Infer Mask retention to 0% and stalling training; small memory ($\beta=0.5$) adapts quickly but provides weak proximal stabilization; the staleness-aware setting ($\beta=0.75$) achieves the steepest early performance climb.
- **Auto-Reset Impact**: Operating at $\beta=0.75$ without reset triggers late-stage mask collapse (<2% active tokens); introducing auto-reset with threshold $\tau=0.9$ activates only 3 times across training, sustaining active token retention above 90% and securing peak task success.

---

## Insights and Takeaways

1. **Orthogonal Duality of Off-Policy Correction**: The work clarifies why a monolithic PPO-Clip fails in asynchronous pipelines: discrepancy filtering (Training–Inference Discrepancy) requires a rigid, symmetric bounds centered at 1 to eliminate numerical artifacts, whereas staleness control (Policy Staleness) requires an asymmetric, sign-dependent directional bound. Conflating them into a shared ratio forces threshold compromises that degrade convergence.
2. **Exposing the "Interpolation Illusion" (Proposition 1)**: Widely used probability-space or log-linear interpolation proxies do not recover missing historical policy information. They simply scale and shift the effective clip boundaries of the raw total ratio $r_\theta$, proving that interpolation cannot resolve the underlying missing-old-logits failure mode.
3. **Architecture-Algorithm Co-Design Benchmark**: Provides the first comprehensive infrastructure trade-off study for distributed agentic RL, demonstrating that while exact snapshot tracking restores true logits, its catastrophic memory footprint and forward latency (adding ~178s per step on MoE models) make PPO-EWMA with staleness-aware decay and auto-reset the superior industrial solution.

---

## Limitations and Future Directions

1. **Validation on Ultra-Scale Foundation Models**: Experiments are conducted on 4B dense and 30B (3B active) MoE models. Further validation on 100B+ parameter models is desirable, where communication latencies and expert routing variance become significantly more pronounced.
2. **Extreme Non-Stationary Version Gaps**: PPO-EWMA remains an approximate parameter-space proximal surrogate rather than a true reconstruction of $\pi_{\text{old}}$. In training pipelines experiencing wild latency swings (e.g., version lags varying between 1 and 30 steps), static decay modeling may require dynamic step-wise window adjustments.
3. **Lossless Quantization and Gradient Snapshotting**: For exact snapshot recovery, future work could explore 4-bit/8-bit quantized snapshot caching or low-rank LoRA weight deltas to alleviate host-device bandwidth bottlenecks.

---

## Scores
- Novelty: 4.5 / 5.0
- Empirical Soundness: 4.5 / 5.0
- Writing Quality: 4.5 / 5.0
- Practical Impact: 4.5 / 5.0

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Missing Old Logits in Asynchronous Agentic RL: Semantic Mismatch and Repair](https://en.papernotes.org/NeurIPS2026/llm_agent/missing_old_logits_in_asynchronous_agentic_rl_semantic_mismatch_and_repair_/)
- [\[NeurIPS 2026\] Autoregressive Diffusion World Models for Off-Policy Evaluation of LLM Agents](https://en.papernotes.org/NeurIPS2026/llm_agent/autoregressive_diffusion_world_models_for_off_policy_evaluation_of_llm_agents/)
- [\[NeurIPS 2026\] Learning Agentic Policy from Action Guidance](https://en.papernotes.org/NeurIPS2026/llm_agent/learning_agentic_policy_from_action_guidance/)
- [\[NeurIPS 2026\] Closing the Reflection Gap: A Free Calibration Bonus for Agentic RL](https://en.papernotes.org/NeurIPS2026/llm_agent/closing_the_reflection_gap_a_free_calibration_bonus_for_agentic_rl/)
- [\[NeurIPS 2026\] Measuring Collapse and Correction in Homogeneous-Panel LLM Debate](https://en.papernotes.org/NeurIPS2026/llm_agent/measuring_collapse_and_correction_in_homogeneous_panel_llm_debate/)

</div>

<!-- RELATED:END -->
