---
title: >-
  [Paper Note] Anchoring What Matters: A Dual-Level Learning Framework for Visually-Grounded Multimodal Reasoning
description: >-
  [EMNLP 2026][VLM Reasoning][reinforcement learning] To alleviate trajectory discarding and uniform advantage dilution in multimodal reinforcement learning with verifiable rewards (RLVR), this paper introduces PIVOT, a dual-level framework that anchors policy optimization on high-quality historical experiences via self-calibration and modulates token-level advantages using local counterfactual visual support and entropy-gated future influence.
tags:
  - "EMNLP 2026"
  - "VLM Reasoning"
  - "reinforcement learning"
  - "multimodal reasoning"
  - "RLVR"
  - "experience replay"
  - "advantage allocation"
content_hash: 3d7a01e2012db82f
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/vlm_reasoning/anchoring_what_matters_a_dual_level_learning_framework_for_visually_grounded_mul/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/vlm_reasoning/anchoring_what_matters_a_dual_level_learning_framework_for_visually_grounded_mul/) for clean math rendering, diagrams, and cross-venue search.

# Anchoring What Matters: A Dual-Level Learning Framework for Visually-Grounded Multimodal Reasoning

**Conference**: EMNLP 2026  
**Paper**: [https://aclanthology.org/2026.emnlp-main.1051/](https://aclanthology.org/2026.emnlp-main.1051/)  
**Code**: [https://github.com/simon-sxx/PIVOT](https://github.com/simon-sxx/PIVOT)  
**Area**: VLM Reasoning  
**Keywords**: reinforcement learning; multimodal reasoning; RLVR; experience replay; advantage allocation  
**Web**: [https://en.papernotes.org/EMNLP2026/vlm_reasoning/anchoring_what_matters_a_dual_level_learning_framework_for_visually_grounded_mul/](https://en.papernotes.org/EMNLP2026/vlm_reasoning/anchoring_what_matters_a_dual_level_learning_framework_for_visually_grounded_mul/)  

## TL;DR
To alleviate trajectory discarding and uniform advantage dilution in multimodal reinforcement learning with verifiable rewards (RLVR), this paper introduces PIVOT, a dual-level framework that anchors policy optimization on high-quality historical experiences via self-calibration and modulates token-level advantages using local counterfactual visual support and entropy-gated future influence.

## Background & Motivation
Reinforcement learning with verifiable rewards (RLVR) has emerged as a premier post-training paradigm for scaling test-time reasoning in large language models. Naturally, recent research has extended RLVR to large vision-language models (LVLMs) to tackle complex multimodal challenges spanning geometry, diagram parsing, and chart reasoning. However, transferring standard on-policy RLVR algorithms directly to the vision-language domain reveals a severe optimization bottleneck: because the multimodal search space is combinatorial and high-dimensional, discovery of successful trajectories that rigorously ground visual evidence into deductive steps is exceedingly rare. Yet standard on-policy algorithms discard these valuable trajectories after a single parameter update, squandering sparse and precious optimization signals.

At the finer token level, an equally critical failure of credit assignment occurs. Conventional outcome-based RLVR algorithms (e.g., GRPO, DAPO) compute a scalar advantage from binary terminal rewards and broadcast it uniformly across every token in the generated response sequence. In reality, multimodal reasoning chains are deeply heterogeneous: a sparse minority of tokens corresponds to visual fact perception (reading diagram vertices, measuring line segments, extracting chart values) or key deductive branching, whereas the vast majority consists of template phrases, linguistic connectors, or text-prior deductions. Uniform advantage allocation dilutes informative perceptual signals across the entire sequence and inadvertently reinforces language-prior guesses or visual hallucinations.

Addressing both trajectory-level signal waste and token-level advantage dilution requires rethinking how successful experiences and visual evidence guide the policy. **The core idea of this paper is to treat high-quality, visually grounded historical trajectories as retrospective reference anchors for dynamic self-calibration, while modulating token-level advantages through zero-mean local counterfactual visual support and entropy-gated future reasoning influence.**

## Method

### Overall Architecture
PIVOT (Preserves and reinforces sparse but Informative learning signals for Visually-grOunded reasoning at both the trajectory and Token levels) equips standard multimodal RLVR with two synergistic modules operating at complementary granularities. At the trajectory level, an experience buffer dynamically tracks input success probabilities to sample problems at the model's capability frontier; stable, visually grounded historical responses are selected as frozen reference anchors to supervise new rollouts via a contrastive self-calibration margin loss. At the token level, an image counterfactual perturbation computes a zero-mean local visual support residual, which is aggregated with downstream visual influence gated by token entropy and detrended to modulate token-wise policy gradient advantages.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multimodal Input (Query q, Image I)"] --> B["On-policy Rollout Generation of G Candidates"]
    B --> C["Variance-Driven Experience Sampling & Quality Filtering"]
    C --> D["Self-Calibrated Experience Replay Loss L_exp"]
    B --> E["Counterfactual Image Perturbation & Local Visual Support"]
    E --> F["Entropy-Gated Future Visual Influence with Detrending"]
    F --> G["Sign-Protected Token Advantage Modulation"]
    D --> H["Dual-Level Joint Policy Gradient Update L_final"]
    G --> H
    H --> I["Updated LVLM Policy"]
```

### Key Designs

**1. Variance-driven experience sampling and dual quality filtering: targeting the learnability frontier with stable anchors**

Uniform random sampling from an experience pool often retrieves either trivial tasks the model has mastered or overly degenerate prompts. PIVOT tracks the running empirical success rate $\hat{p}(x^*) = k/G$ for each prompt in buffer $\mathcal{B}$ and assigns sampling probability proportional to the Bernoulli reward variance $\hat{p}(x^*)(1 - \hat{p}(x^*))$. This naturally establishes a curriculum prioritizing partially solved problems at the frontier of the model's current capability.

When selecting an anchor among multiple successful responses for a sampled prompt, PIVOT avoids random picks by conducting two-stage filtering. First, candidate trajectories in $Y^+$ are ranked by mean sequence entropy $H(y) = \frac{1}{T}\sum_{t=1}^T \mathcal{H}(\pi_\theta(\cdot \mid q, I, y_{<t}))$, retaining the lowest-entropy top $\alpha\%$ ($\alpha = 50\%$) subset $Y^*$ to ensure logical determinism. Second, among $Y^*$, the trajectory maximizing visual dependency under counterfactual perturbation $\widetilde{I}$ is designated as the historical anchor $y_{\text{exp}}$:
$$y_{\text{exp}} = \arg\max_{y \in Y^*} \frac{1}{T}\sum_{t=1}^T D_{\text{KL}}\left(\pi_\theta(\cdot \mid q, I, y_{<t}) \,\|\, \pi_\theta(\cdot \mid q, \widetilde{I}, y_{<t})\right)$$
This ensures the replay anchor embodies both high execution stability and strong visual grounding.

**2. Self-calibrated experience replay loss: dynamic soft-margin regulation against reference anchors**

Prior approaches that directly optimize historical data using off-policy policy gradients or supervised fine-tuning (SFT) tend to induce policy collapse and curtail exploration. Instead, PIVOT treats $y_{\text{exp}}$ strictly as a frozen retrospective anchor using the stop-gradient operator $\text{sg}[\cdot]$.

For newly rolled-out trajectories $y_i^{\text{cur}}$ on replayed prompts, the policy's relative preference is captured by the log-confidence gap:
$$\Delta \ell_i = \log \pi_\theta(y_i^{\text{cur}} \mid q, I) - \text{sg}\left[\log \pi_\theta(y_{\text{exp}} \mid q, I)\right]$$
The self-calibration contrastive objective is then formulated as:
$$\mathcal{L}_{\text{exp}} = |A_i| \cdot \text{softplus}\left(-s \cdot \Delta \ell_i\right)$$
where $s \in \{+1, -1\}$ indicates whether $y_i^{\text{cur}}$ is correct. When an exploration succeeds ($s = +1$), the loss encourages the policy's confidence to exceed the anchor, with the softplus gradient decaying once $\Delta \ell_i > 0$ to prevent over-fitting. When an exploration fails ($s = -1$), the anchor serves as an active barrier, heavily penalizing erroneous trajectories until their confidence drops well below the proven historical standard.

**3. Counterfactual visual support and zero-mean probability residual: unbiased perceptual attribution**

To evaluate whether an individual token relies on genuine visual perception, PIVOT compares token probability under the original image $I$ against a counterfactually corrupted image $\widetilde{I}$. While a standard log-likelihood ratio $\log p_t(y_t) - \log q_t(y_t)$ possesses a strictly non-negative expectation equal to KL divergence (which unintentionally rewards verbose responses), PIVOT designs a probability ratio residual:
$$c_t = 1 - \frac{\pi_\theta(y_t \mid q, \widetilde{I}, y_{<t})}{\pi_\theta(y_t \mid q, I, y_{<t})}$$
Crucially, $c_t$ has an expectation of zero under the original policy distribution: $\mathbb{E}_{y \sim p_t}[c_t(y)] = 0$. Tokens strongly supported by original visual evidence yield $c_t > 0$, tokens explainable purely by language priors yield $c_t \approx 0$, and tokens favored under corrupted imagery (hallucinations) yield $c_t < 0$. The resulting expected gradient term directly mirrors the signed probability mass difference $p_t(a) - q_t(a)$, redistributing gradient strength strictly toward visually grounded tokens without inflating baseline rewards.

**4. Entropy-gated future visual influence and detrended advantage modulation: linking perception to reasoning pivots**

Local perceptual attribution alone overlooks whether a grounded token genuinely serves downstream multi-step reasoning. PIVOT computes a future-discounted visual score over a finite horizon $W=32$: $F_t = \frac{\sum_{k>t} \gamma^{k-t-1} c_k}{\sum_{k>t} \gamma^{k-t-1}}$ with $\gamma=0.8$. To prevent indiscriminately leaking downstream visual credit into preceding trivial tokens, an entropy gate $u_t = 1 - \exp(-H_t / \bar{H})$ filters the signal, assigning higher weights exclusively to high-entropy branching points.

To eliminate positional length artifacts caused by finite-window horizon boundaries, an ordinary least squares (OLS) linear operator removes the response-specific linear trend: $\text{Detrending}(u_t F_t)$. The composite token visual utility is:
$$U_t = c_t + \lambda \cdot \text{Detrending}(u_t F_t)$$
Finally, the uniform trajectory advantage $\hat{A}_{i,t}$ is modulated via $\hat{A}'_{i,t} = \hat{A}_{i,t} + \beta |\hat{A}_{i,t}| U_t$, paired with a sign protection operator ($\max(\hat{A}', 0)$ for positive rewards and $\min(\hat{A}', 0)$ for negative rewards) to prevent advantage reversal.

### Loss & Training
The overall optimization objective incorporates the modulated token advantages into the clipped surrogate objective alongside the self-calibration loss:
$$\mathcal{L}_{\text{final}}(\theta) = \mathcal{L}_{\text{RLVR}}(\theta; \hat{A}_{i,t}^{\text{final}}) + \lambda_{\text{exp}} \mathcal{L}_{\text{exp}}(\theta)$$
Hyperparameters follow the DAPO training recipe: base learning rate is $1\times 10^{-6}$, rollout batch size is 384, and max sequence length is 2048. Rollout group size $n=5$ for 3B and $n=8$ for 7B models. Experience replay is activated once the task solve rate surpasses 0.45 or after maximum warmup steps, contributing 50% of prompts per batch ($N_{\text{off}}/N = 0.5$). Visual perturbation adopts ViT $14\times 14$ random patch masking (probability 0.6). Advantage scaling $\beta=0.01$, balance weight $\lambda_{\text{exp}}=0.1$, and future coefficient $\lambda=0.5$. All modulation operations are detached from the autograd graph, introducing zero backward overhead.

## Key Experimental Results

### Main Results
PIVOT was extensively evaluated across Qwen2.5-VL-3B and Qwen2.5-VL-7B backbones under Geometry3K and the large-scale ViRL39K datasets using an exact-match scoring protocol (Avg@8, temperature 1.0). The table below summarizes comparative performance on Geometry3K across mathematical and vision-dependent reasoning benchmarks:

| Model & Method | Geo3K (In-Domain) | MathVerse | MathVista | We-Math | MMK12 | LogicVista | Counting | MathVerse-V | Overall Avg. |
|---|---|---|---|---|---|---|---|---|---|
| **Qwen2.5-VL-3B** | 18.95 | 33.33 | 46.49 | 30.10 | 36.47 | 29.42 | 37.25 | 30.55 | 32.82 |
| + GRPO | 35.88 | 42.92 | 52.43 | 47.25 | 40.57 | 36.66 | 47.25 | 39.28 | 42.78 |
| + DAPO | 41.60 | 46.88 | 55.19 | 53.00 | 40.53 | 37.11 | 50.75 | 43.38 | 46.06 |
| + PAPO | 43.68 | 50.46 | 55.54 | 54.87 | 40.92 | 38.17 | 56.31 | 47.59 | 48.44 |
| + VPPO | 43.16 | 51.89 | 54.28 | 58.05 | 42.14 | 37.78 | 55.31 | 46.78 | 48.67 |
| **+ PIVOT (Ours)** | 43.07 | **53.90** | **56.25** | **60.07** | **43.05** | **38.20** | **65.63** | **49.83** | **51.25** |
| **Qwen2.5-VL-7B** | 35.73 | 39.02 | 63.50 | 45.80 | 43.11 | 42.84 | 66.75 | 34.58 | 46.42 |
| + GRPO | 47.40 | 47.84 | 66.46 | 56.61 | 45.52 | 43.82 | 72.69 | 43.56 | 52.99 |
| + DAPO | 51.73 | 43.77 | 65.56 | 49.73 | 43.74 | 46.09 | 80.50 | 37.41 | 52.32 |
| + PAPO | 51.66 | 48.70 | 65.96 | 54.27 | 44.73 | 45.69 | 84.56 | 43.14 | 54.84 |
| + VPPO | 52.06 | 51.03 | **68.94** | 55.78 | 47.11 | 44.97 | 80.13 | 44.24 | 55.53 |
| **+ PIVOT (Ours)** | **53.14** | **54.44** | 68.38 | **60.88** | **49.64** | **46.28** | 82.50 | **47.52** | **57.85** |

When scaled to the 38.8k-instance ViRL39K dataset with Qwen2.5-VL-3B, PIVOT achieves a benchmark average of 55.68 (a +24.29 point leap over base 31.39), surpassing DAPO (53.99), PAPO (55.23), and VPPO (53.83).

### Ablation Studies
Component-level ablations on Qwen2.5-VL-3B isolate the impact of trajectory-level replay vs. token-level advantage allocation:

| Variant Configuration | Geo3K | MathVerse | MathVista | We-Math | MMK12 | LogicVista | Counting | MathVerse-V | Avg. Score | Relative Gain $\Delta$ |
|---|---|---|---|---|---|---|---|---|---|---|
| DAPO (Baseline) | 41.60 | 46.88 | 55.19 | 53.00 | 40.53 | 37.11 | 50.75 | 43.38 | 46.06 | — |
| + SER only | 42.37 | 51.19 | 55.23 | 57.67 | 42.51 | 38.62 | 55.38 | 48.05 | 48.88 | +6.12% |
| + VAA only | 44.09 | 48.56 | 57.08 | 57.51 | 41.74 | 38.93 | 65.94 | 45.39 | 49.91 | +8.36% |
| Off-PG + VAA | 44.20 | 51.06 | 56.89 | 54.31 | 42.18 | 39.23 | 67.75 | 46.99 | 50.33 | +9.17% |
| Off-SFT + VAA | 44.03 | 51.26 | 55.88 | 55.94 | 41.91 | 38.95 | 61.50 | 46.78 | 49.53 | +7.10% |
| SER + $\text{VAA}_{\text{local}}$ (no future gate) | 44.57 | 49.76 | 55.68 | 57.52 | 42.43 | 38.42 | 59.38 | 45.60 | 49.17 | +6.75% |
| CalibRL (external expert) | 41.43 | 44.75 | 52.85 | 50.79 | 38.70 | 36.52 | 56.81 | 40.75 | 45.33 | -1.58% |
| CalibRL + VAA | 44.05 | 49.59 | 54.86 | 54.56 | 41.06 | 37.98 | 60.00 | 45.75 | 48.48 | +5.25% |
| **PIVOT (Full)** | 43.07 | **53.90** | 56.25 | **60.07** | **43.05** | 38.20 | 65.63 | **49.83** | **51.25** | **+11.27%** |

### Key Findings
- **Synergistic dual-level learning**: Adding SER alone improves performance by +6.12% and VAA alone by +8.36%, whereas their combination achieves +11.27% relative gain over DAPO. This proves trajectory replay and token credit assignment solve orthogonal bottlenecks.
- **Retrospective calibration beats direct off-policy updates**: Using historical responses as soft-calibration anchors (51.25) significantly outperforms Off-PG (50.33) and Off-SFT (49.53). Direct imitation of historical trajectories over-constrains policy exploration, whereas relative margin ranking retains exploratory flexibility.
- **Future visual credit is critical for complex derivation**: Removing entropy-gated future visual influence ($\text{SER} + \text{VAA}_{\text{local}}$) drops average accuracy from 51.25 to 49.17, with major degradation on counting (65.63 $\to$ 59.38) and MathVerse (53.90 $\to$ 49.76), proving that propagating visual credit to high-entropy branching points is vital for chained reasoning.
- **Zero-shot out-of-domain robustness & algorithmic generality**: Models trained solely on Geometry3K transfer effectively to ScienceQA (80.25 $\to$ 82.04), HallusionBench (56.02 $\to$ 57.64), and ChartQAPro (32.94 $\to$ 34.73). Furthermore, integrating PIVOT into standard GRPO lifts the average score from 42.78 to 45.16 (+37.60% relative to base), proving framework portability.

## Strengths & Insights
- **Zero-mean probability residual prevents length exploitation**: Unlike standard log-likelihood divergence whose expectation is strictly positive (rewarding verbose generation), the $1 - q_t/p_t$ residual has an analytical expectation of zero under on-policy sampling. It strictly redistributes probability mass toward visual evidence while suppressing hallucinated priors.
- **Anchor-based experience calibration balances stability and exploration**: Decoupling experience utilization from direct imitation prevents entropy collapse during reinforcement learning, providing a self-adjusting confidence benchmark.
- **Empirical validation via attention and utility visualizations**: Layer-wise attention analysis reveals PIVOT systematically directs higher attention mass toward image tokens in middle-to-late transformer layers (layers 15–25). Visualizations verify that perception terms ("interior", "70", "56") and deductive pivots ("Given", "Since", "divide") receive peak utility scores, whereas punctuation and syntax tokens are suppressed.

## Limitations & Future Work
- **Training latency overhead**: Performing counterfactual patch masking and forward evaluation increases per-step wall-clock time by 23.2% compared to DAPO (860.8s vs. 698.8s on 4 A100 GPUs). Future work could explore feature-level latent perturbations to reduce forward passes.
- **Scale validation limited to 7B parameters**: Due to academic resource constraints, empirical testing is restricted to 3B and 7B models; scaling behavior on 32B or larger models with dense chain-of-thought priors remains to be explored.
- **Heuristic proxy metrics for anchor selection**: Current trajectory filtering relies on proxy metrics (trajectory entropy and visual KL divergence). Integrating rubric-based semantic verifiers could provide more rigorous quality assessment for multi-step reasoning paths.

## Related Work
- **vs. VPPO / PAPO**: VPPO and PAPO rely on image corruption to compute trajectory-level KL regularization or auxiliary perception losses. In contrast, PIVOT operates directly at token resolution, altering the RL policy gradient advantage via zero-mean counterfactual residuals and entropy-gated future influence.
- **vs. ExGRPO / RLEP / CalibRL**: Existing experience replay methods target pure text reasoning or rely on external expert trajectories. PIVOT autonomously maintains an on-policy multimodal experience buffer, selecting self-generated anchors via variance curricula and visual dependence metrics.

## Rating
- Novelty: ⭐⭐⭐⭐ [Elegant formulation of zero-mean counterfactual token residuals combined with anchor-based experience calibration]
- Empirical Rigor: ⭐⭐⭐⭐⭐ [Thorough evaluations across 3B/7B scales, two training datasets, 9 in-domain benchmarks, 5 OOD suites, plus attention and overhead profiles]
- Clarity: ⭐⭐⭐⭐⭐ [Exceptionally clear problem formulation, mathematically substantiated design choices, and intuitive visual explanations]
- Practical Impact: ⭐⭐⭐⭐⭐ [Directly tackles visual hallucination and reward dilution in multimodal RLVR with strong plug-and-play potential]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICML 2026\] iVGR: Internalizing Visually Grounded Reasoning for MLLMs with Reinforcement Learning](../../ICML2026/vlm_reasoning/ivgr_internalizing_visually_grounded_reasoning_for_mllms_with_reinforcement_lear.md)
- [\[CVPR 2026\] Seeing What Matters: A Training-Free Self-Guided Framework for Multimodal Detail Perception and Reasoning](../../CVPR2026/vlm_reasoning/seeing_what_matters_a_training-free_self-guided_framework_for_multimodal_detail_.md)
- [\[CVPR 2026\] DeepScan: A Training-Free Framework for Visually Grounded Reasoning in Large Vision-Language Models](../../CVPR2026/vlm_reasoning/deepscan_a_training-free_framework_for_visually_grounded_reasoning_in_large_visi.md)

</div>

<!-- RELATED:END -->
