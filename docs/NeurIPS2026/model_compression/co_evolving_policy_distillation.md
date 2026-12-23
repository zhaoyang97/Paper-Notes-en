---
title: >-
  [Paper Note] Co-Evolving Policy Distillation
description: >-
  [NeurIPS 2026][Model Compression][Policy Distillation] Alternates branch-specific RLVR with bidirectional mutual on-policy distillation during training to maintain high behavioral overlap and consolidate multimodal capabilities.
tags:
  - NeurIPS 2026
  - Model Compression
  - Policy Distillation
  - RLVR
  - Multimodal Reasoning
date: 2026-10-29
content_hash: 7504a6a7eabd80f4
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/model_compression/co_evolving_policy_distillation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/model_compression/co_evolving_policy_distillation/) for clean math rendering, diagrams, and cross-venue search.

# Co-Evolving Policy Distillation

**Conference**: NeurIPS 2026  
**arXiv**: [2604.27083](https://arxiv.org/abs/2604.27083)  
**Area**: Model Compression  
**Keywords**: on-policy distillation, reinforcement learning, multi-expert co-evolution, behavioral pattern consistency, multimodal reasoning  
**Web**: [https://en.papernotes.org/NeurIPS2026/model_compression/co_evolving_policy_distillation/](https://en.papernotes.org/NeurIPS2026/model_compression/co_evolving_policy_distillation/)  

## TL;DR
Addressing gradient conflicts in mixed RLVR and low absorption efficiency caused by teacher-student behavioral drift in static multi-teacher distillation, this paper proposes Co-Evolving Policy Distillation (CoPD), which alternates branch-specific RLVR with cross-branch mutual on-policy distillation to keep behavioral overlap high throughout training, breaking the conventional ceiling where a unified student cannot surpass its domain-specific experts.

## Background & Motivation
Reinforcement learning with verifiable rewards (RLVR) and on-policy distillation (OPD) have emerged as dominant post-training paradigms for eliciting complex reasoning capabilities in large models. However, when consolidating diverse expert capabilities—such as text reasoning, visual reasoning, and video understanding—into a single unified policy model, existing paradigms suffer from structural capability loss. Training a single model directly on mixed-capability data with RLVR incurs severe capability divergence costs: distinct capabilities favor conflicting optimization directions in gradient space, resulting in a persistent seesaw effect where gains in one domain directly degrade another.

To circumvent gradient conflicts, the prevailing consensus has shifted toward a two-stage pipeline: separate copies of the base model are first trained via RLVR in isolation until convergence to obtain specialized experts, which are subsequently consolidated into a unified student model via static multi-teacher on-policy distillation (MOPD). However, this paper exposes a critical flaw in this pipeline: by the time isolated expert training completes, the experts have drifted substantially away from the base policy in behavioral space, driving symmetric KL up by an order of magnitude and severely reducing Top-$k$ token overlap along on-policy rollouts. A rigorous pilot study reveals that distillation gain correlates strongly with teacher-student behavioral overlap ($r=0.89, R^2=0.79$); when behavioral patterns diverge too sharply, the student struggles to absorb the teacher's dense supervisory signals.

This fundamental tension between mixed-data gradient interference and post-hoc distillation behavioral mismatch indicates that effective consolidation requires two coupled conditions: separating domain-specific exploration to eliminate gradient conflict, while dynamically maintaining moderate behavioral closeness between branches to preserve high distillation absorption efficiency throughout training. **The core idea of this paper is to unify capability exploration and consolidation into a single co-evolving process—Co-Evolving Policy Distillation (CoPD)—where parallel capability branches interleave branch-specific RLVR with cross-branch mutual on-policy distillation, utilizing single-domain RLVR to open up informative knowledge gaps and mutual distillation to restore behavioral proximity, achieving all-in-one capability consolidation.**

## Method

### Overall Architecture
CoPD establishes a parallel training framework supporting multi-expert co-evolution. Taking the two-branch setting (text and image reasoning) as an example, the framework initializes two parallel learning branches, $\pi_{\theta_j}$ and $\pi_{\theta_k}$, sharing the identical base model parameters $\theta_0$ and mapped to capability datasets $\mathcal{D}_j$ and $\mathcal{D}_k$. Training proceeds through $N$ alternating cycles, where each cycle consists of two tightly coupled phases: during the branch-specific RLVR phase (Phase I), each branch independently optimizes on its own capability data for $S_{\mathrm{RL}}$ steps to deepen domain expertise and open up behavioral divergence; during the mutual OPD phase (Phase II), the branches serve as mutual teachers and students, generating rollouts on the counterpart's prompts and providing token-level supervision for $S_{\mathrm{OPD}}$ steps to rapidly absorb new discoveries while restoring behavioral alignment. Upon completion, because the branches have remained tightly coupled within the same parameter basin, a unified model is obtained via simple parameter averaging across branches.

For multi-domain setups with $K > 2$ branches (such as text, image, and video), CoPD adopts a hub-and-spoke topology to avoid the $O(K^2)$ computational overhead of all-to-all distillation: the text reasoning branch acts as the central hub, exchanging mutual OPD with each spoke branch (image and video), leveraging the fact that multimodal reasoning capabilities are fundamentally grounded in the underlying language model.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Shared Base Model<br/>Parameter Initialization θ0"] --> B["Phase I: Branch-Specific RLVR<br/>Independent exploration on domain datasets"]
    B --> C["Phase II: Cross-Branch Mutual OPD<br/>Mutual teacher-student rollouts & token supervision"]
    C -->|Alternate for N cycles| B
    C --> D["Parameter Averaging Merge<br/>Direct linear merge into unified policy"]
```

### Key Designs

**1. Branch-Specific RLVR: Opening Informative Capability Frontiers**

During Phase I of each cycle, branch $k$ independently executes $S_{\mathrm{RL}}$ steps of GRPO (Group Relative Policy Optimization) on its capability dataset $\mathcal{D}_k$. For a sampled prompt $x \sim \mathcal{D}_k$, the branch samples a group of rollouts $\{y_i^{(k)}\}_{i=1}^G$ from policy $\pi_{\theta_k}$, evaluated by the verifiable reward function $r_k$. The optimization objective is formulated as:
$$\mathcal{L}_{\mathrm{RLVR}}^{(k)}(\theta_{k})=\mathbb{E}_{x\sim\mathcal{D}_{k}}\left[\frac{1}{G}\sum_{i=1}^{G}\frac{1}{|y_{i}|}\sum_{t=1}^{|y_{i}|}\min\!\left(\rho_{i,t}^{(k)}\hat{A}_{i}^{\mathrm{RL}},\;\mathrm{clip}\!\left(\rho_{i,t}^{(k)},1-\epsilon,1+\epsilon\right)\hat{A}_{i}^{\mathrm{RL}}\right)\right]$$
where $\rho_{i,t}^{(k)}$ is the importance sampling ratio and $\hat{A}_i^{\mathrm{RL}}$ is the group-normalized advantage. Physically isolating domain-specific gradient updates eliminates cross-domain gradient conflict $\Phi(\mathcal{D}_1, \mathcal{D}_2)$ entirely. More importantly, this phase periodically widens the knowledge frontier between branches, ensuring that subsequent distillation conveys substantive, informative new knowledge rather than redundant signals.

**2. Mutual On-Policy Distillation: Closed-Loop Cross-Branch Absorption**

During Phase II of each cycle, branches alternate between being teachers and students on cross-domain data to achieve knowledge transfer while actively closing behavioral distance. Branch $k$ samples prompts from the counterpart's dataset $x' \sim \mathcal{D}_j$ and generates rollouts $y^{(k)}$, while branch $j$ acts as the teacher providing token-level alignment supervision at each generation step $t$:
$$\delta_{i,t}^{(k\leftarrow j)}=\log\pi_{\theta_{j}}(y_{i,t}^{(k)}\mid x',y_{i,<t}^{(k)})-\log\pi_{\theta_{k}}(y_{i,t}^{(k)}\mid x',y_{i,<t}^{(k)})$$
The discrepancy acts as the token-level advantage $\hat{A}_{i,t}^{(k)}=\beta_k \delta_{i,t}^{(k\leftarrow j)}$ for policy optimization. Crucially, native RLVR training does not pause during mutual OPD; instead, native and cross-branch batches are interleaved to update the model. This bidirectional closed loop ensures that the teacher conveys freshly explored reasoning skills, while the student maintains Top-$k$ token overlap $\mathcal{O}_k$ consistently above 0.90, keeping supervision within the optimal absorption regime and bypassing the severe drift of static distillation.

**3. Training Cadence and Zero-Alignment Parameter Merging**

The optimization dynamics of CoPD are governed by the step ratio between exploration and distillation, $S_{\mathrm{RL}}:S_{\mathrm{OPD}}$. Empirical analysis identifies $S_{\mathrm{RL}}:S_{\mathrm{OPD}} = 1.5:1$ as the optimal trade-off: an excessively high ratio allows branches to drift beyond the easily absorbable window, whereas an overly small ratio prevents sufficient accumulation of specialized knowledge. Because continuous bidirectional distillation tethers the parameter trajectories to neighboring regions, the branches avoid orthogonal parameter divergence. Consequently, at the end of training, the framework requires no permutation matching or complex merging heuristics, obtaining the final unified policy via direct parameter averaging $\theta^* = \frac{1}{K}\sum_{k=0}^{K-1} \theta_k$.

### Loss & Training
The overall training workflow is structured as Algorithm 1. Experiments are built on Qwen3-VL-4B-Instruct using the EasyVideoR1 framework (based on verl and EasyR1). Text reasoning uses Polaris-Dataset-53K, image reasoning uses MMFineReason-123K, and video reasoning uses a 40K subset of moderate-difficulty instances filtered by Qwen3-8B-VL. The learning rate is fixed at $1\times 10^{-6}$, max sequence length is 16,384 tokens, rollout batch size is 256 with 8 rollouts per prompt at temperature 1.0, and GRPO clipping bounds are $\epsilon_{\mathrm{low}}=0.2, \epsilon_{\mathrm{high}}=0.28$. The total training steps of CoPD match the combined throughput of static OPD and mixed RLVR for strict fairness.

## Key Experimental Results

### Main Results
On 7 image understanding benchmarks and 5 competition-level mathematical reasoning benchmarks, CoPD outperforms the base model, domain-specific experts, mixed RLVR, and both directional static OPD baselines.

| Benchmark Group / Dataset | Base Model | Image-Expert | Text-Expert | Mixed RLVR | Static OPD (V→T) | Static OPD (T→V) | CoPD (Ours) |
|---|---|---|---|---|---|---|---|
| **Image Reasoning (7-dataset Avg.)** | 54.00 | 55.76 | 54.88 | 55.69 | 55.99 | 56.44 | **56.97** |
| MMMU | 65.06 | 65.28 | 65.72 | 66.39 | 65.94 | 67.50 | 66.94 |
| MMMU-Pro | 53.03 | 53.89 | 53.05 | 54.28 | 54.09 | 54.71 | **55.10** |
| MathVista | 73.20 | 75.10 | 73.90 | 75.10 | 74.20 | 76.05 | 75.75 |
| MathVision | 55.07 | 55.69 | 55.82 | 56.96 | 55.82 | 56.53 | **57.88** |
| ZeroBench (sub) | 21.41 | 21.41 | 22.01 | 21.86 | 21.41 | 21.71 | **24.40** |
| WeMath | 52.38 | 59.14 | 55.24 | 57.43 | 60.95 | 58.86 | 59.81 |
| MathVerse | 57.82 | 59.84 | 58.41 | 57.81 | 59.50 | 59.71 | 58.88 |
| **Text Reasoning (5-dataset Avg.)** | 55.78 | 55.51 | 57.89 | 55.48 | 56.23 | 56.09 | **58.76** |
| AIME 2025 | 46.88 | 47.50 | 48.33 | 44.58 | 43.54 | 45.42 | **49.58** |
| AIME 2024 | 58.96 | 55.83 | 60.21 | 57.92 | 59.79 | 58.33 | **60.42** |
| HMMT 2025 | 25.83 | 21.67 | 27.50 | 24.17 | 25.83 | 26.67 | **30.83** |
| MATH-500 | 92.80 | 93.90 | 93.65 | 93.55 | 93.45 | 93.40 | **94.50** |
| Minerva Math | 54.41 | 58.64 | 59.74 | 57.17 | 58.55 | 56.62 | 58.46 |
| **Overall Benchmark Average** | 54.74 | 55.65 | 56.13 | 55.60 | 56.09 | 56.29 | **57.71** |

In the extended three-branch setting incorporating video reasoning (evaluated on Video-Holmes, MVBench, MMVU, and VideoMathQA), CoPD achieves an overall benchmark average of 58.12%, outperforming multi-teacher OPD (MOPD, 56.99%) and the specialized Video-Expert (56.39%).

### Ablation Study
Ablation experiments on Qwen3-VL-4B investigate the role of directional distillation and parameter merging:

| Configuration | Vis. Avg. | Text Avg. | Overall Avg. | Note |
|---|---|---|---|---|
| **CoPD (full model)** | **56.97** | **58.76** | **57.71** | Bidirectional distillation + parameter merging |
| w/o I-OPD (remove image-to-text distillation) | 56.78 | 57.41 | 57.04 | Text reasoning drops sharply by 1.35% |
| w/o T-OPD (remove text-to-image distillation) | 56.48 | 57.78 | 57.02 | Visual reasoning degrades by 0.49% |
| Text-Branch Only (unmerged, text branch evaluated) | 56.26 | 58.61 | 57.24 | Preserves text capability; surpasses static OPD |
| Image-Branch Only (unmerged, image branch evaluated) | 56.78 | 57.17 | 56.94 | Preserves visual capability; surpasses static OPD |

### Key Findings
- **Bidirectional distillation is mandatory**: Removing OPD in either direction causes significant drops in the corresponding capability, proving that mutual cross-pollination is essential for joint progress.
- **Unmerged branches surpass static baselines**: Even without final parameter merging, each individual co-evolved branch (57.24% and 56.94%) already beats static multi-stage OPD (56.09% and 56.29%), proving that co-evolution natively transfers cross-domain proficiency into each individual policy.
- **Empirical confirmation of behavioral preservation**: In standard training, symmetric KL diverges monotonically, whereas CoPD's alternating schedule keeps Top-10 token overlap consistently above 0.90, verifying that mutual distillation successfully pulls the policies back into the high-absorption zone.

## Highlights & Insights
- **In-training distillation over post-hoc distillation**: Shifting distillation from after convergence to during RLVR updates resolves the behavioral divergence bottleneck inherent in multi-expert post-training.
- **Breaking the "student cannot beat expert" ceiling**: Instead of trailing behind specialized models, CoPD's unified model surpasses single-domain experts on competition-level benchmarks (e.g., AIME 2025: 49.58% vs. 48.33% Text-Expert), turning cross-domain trade-offs into synergistic gains.
- **Model parallel training as a scaling paradigm**: Decoupling capability training across branches via a hub-and-spoke topology avoids gradient conflict and offers a modular, communication-efficient architecture for scaling multimodal reasoning post-training.

## Limitations & Future Work
- **Parallel compute footprint**: CoPD requires concurrent rollout generation and forward-backward passes across parallel branches, resulting in higher peak memory and communication requirements compared to sequential pipelines.
- **Static cadence across heterogeneous domains**: The alternating step ratio ($S_{\mathrm{RL}}:S_{\mathrm{OPD}} = 1.5:1$) is currently fixed; adapting the cadence dynamically based on domain convergence rates warrants further exploration.
- **Broader domain expansion**: Validated across text, image, and video, future investigations are needed for wider modalities like code synthesis, interactive agent trajectories, and embodied control.

## Related Work & Insights
- **vs Mixed RLVR**: Mixing multi-domain data directly causes severe gradient interference ($\Phi > 0$) and capability regression; CoPD physically separates domain updates to eliminate conflict while consolidating capabilities via high-frequency mutual distillation.
- **vs Static Multi-Teacher Distillation (MOPD)**: Conventional MOPD distills fully converged static experts where behavioral drift is severe, yielding low absorption efficiency ($\eta(\mathcal{O}_{\mathrm{low}})$); CoPD maintains continuous bidirectional alignment, operating consistently in the high-absorption regime ($\eta(\mathcal{O}_{\mathrm{mod}})$).

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Replaces the conventional static multi-expert distillation pipeline with a novel behavioral-overlap-driven co-evolutionary framework.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 16 visual, text, and video benchmarks with detailed behavioral drift analysis.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous conceptual formulation, clear theoretical trade-off analysis, and well-grounded pilot experiments.
- Value: ⭐⭐⭐⭐⭐ Provides an effective methodology for post-training unified multimodal reasoning foundation models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Rethinking On-Policy Self-Distillation for Thinking Models](rethinking_on-policy_self-distillation_for_thinking_models.md)
- [\[NeurIPS 2026\] KL for a KL: On-Policy Distillation with Control Variate Baseline](kl_for_a_kl_on_policy_distillation_with_control_variate_baseline.md)
- [\[NeurIPS 2026\] Learning from the Self-future: On-policy Self-distillation for dLLMs](learning_from_the_self_future_on_policy_self_distillation_for_dllms.md)
- [\[NeurIPS 2026\] SEAD: Competence-Aware On-Policy Distillation via Entropy-Guided Supervision](sead_competence-aware_on-policy_distillation_via_entropy-guided_supervision.md)
- [\[NeurIPS 2026\] Cornerstones or Stumbling Blocks? Deciphering the Rock Tokens in On-Policy Distillation](cornerstones_or_stumbling_blocks_deciphering_the_rock_tokens_in_on_policy_distil.md)

</div>

<!-- RELATED:END -->
