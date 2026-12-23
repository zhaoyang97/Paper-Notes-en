---
title: >-
  [Paper Note] Self-Improving World Modelling with Latent Actions
description: >-
  [NeurIPS 2026][Reinforcement Learning][World Models] Proposes SWIRL, a dual self-improving RL framework where Forward World Models and Inverse Dynamics Models alternate as policy and reward via GRPO, enabling effective world modelling from action-unlabelled state sequences.
tags:
  - NeurIPS 2026
  - Reinforcement Learning
  - World Models
  - Latent Actions
  - Self-Improvement
date: 2026-10-30
content_hash: 4c89f53e2079148b
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/self-improving_world_modelling_with_latent_actions/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/self-improving_world_modelling_with_latent_actions/) for clean math rendering, diagrams, and cross-venue search.

# Self-Improving World Modelling with Latent Actions

**Conference**: NeurIPS 2026  
**arXiv**: [2602.06130](https://arxiv.org/abs/2602.06130)  
**OpenReview**: [https://openreview.net/forum?id=4ow6O2MFtV](https://openreview.net/forum?id=4ow6O2MFtV)  
**Code**: [https://github.com/yfqiu-nlp/swirl](https://github.com/yfqiu-nlp/swirl)  
**Area**: Reinforcement Learning  
**Keywords**: world models, reinforcement learning, latent actions, self-improvement, variational mutual information  
**Web**: [https://en.papernotes.org/NeurIPS2026/reinforcement_learning/self-improving_world_modelling_with_latent_actions/](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/self-improving_world_modelling_with_latent_actions/)  

## TL;DR
SWIRL introduces a self-improving world modelling framework that treats actions as latent variables and alternates between Forward World Modelling (FWM) and Inverse Dynamics Modelling (IDM) under GRPO, enabling LLMs and VLMs to master environment dynamics purely from action-unlabelled state sequences.

## Background & Motivation
Internal world modelling—predicting transitions between past states and future states conditioned on intervening actions—is a prerequisite for large language models (LLMs) and vision-language models (VLMs) to perform grounded counterfactual reasoning, complex task planning, and physical simulation without hallucination. However, existing methodologies rely predominantly on densely annotated execution logs and trajectories, which are readily available only in restricted programmatic domains such as code generation or tool calling. In open-world visual settings and in-the-wild interactions, collecting human action annotations for every continuous state transition is prohibitively labor-intensive and fundamentally unscalable. Moreover, inverse dynamics exhibit intrinsic ambiguity: an observed transition between two visual states can often be explained by multiple distinct verbal action descriptions, making conventional supervised fine-tuning (SFT) brittle and prone to overfitting surface verbalisation noise.

The core tension is that while vast quantities of unlabelled state sequences exist across internet videos and digital logs, the absence of action ground truth deprives forward dynamics of direct supervision. When prior approaches employ an inverse dynamics model to synthesize pseudo-labels for offline SFT, the rigid token-level imitation objective heavily penalizes alternative valid descriptions, causing training performance to plateau or even degenerate as data scales. Therefore, establishing a principled self-improvement mechanism that aligns latent actions with future state generation without requiring explicit human action labels is crucial for scaling world models.

To resolve this limitation, this paper formalises unobserved actions as latent variables and establishes a reciprocal reinforcement learning loop between forward state generation and retrospective action inference. **Core Idea: Decompose world modelling into dual forward and inverse dynamics optimization, alternating between variational conditional mutual information maximization and evidence lower bound (ELBO) coordinate ascent under GRPO, where the forward world model and the inverse dynamics model reciprocally act as policy and reward generator over unlabelled state-only sequences.**

## Method

### Overall Architecture
SWIRL (Self-improving World modelling with Iterative RL) conceptualizes world modelling through two reciprocal components: a Forward World Model (FWM) $P_\theta(y \mid x, z)$ that predicts the target observation $y$ given the source state $x$ and latent action $z$, and an Inverse Dynamics Model (IDM) $Q_\phi(z \mid x, y)$ that infers the intervening action $z$ from observed state pairs $(x, y)$.

During training, the framework operates strictly on state-only sequences $(x, y) \sim \mathcal{D}$ without action annotations. SWIRL executes coordinate ascent through two alternating phases: in Phase I, the IDM parameters are frozen and its retrospective log-likelihood of the latent action under generated rollouts serves as a reward to optimize the FWM policy via Group Relative Policy Optimization (GRPO); in Phase II, the updated FWM is frozen, and its forward likelihood of the ground-truth target state serves as a reward to refine the IDM policy under GRPO. This reciprocal training cycle continues iteratively until both models converge to a globally consistent world dynamics representation.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Unlabelled State Transitions (x, y)"] --> B["Phase I: FWM Variational InfoMax<br/>Sample latent action z from IDM to drive G FWM rollouts y^"]
    B --> C["Phase I Reciprocal Reward Optimization<br/>Reward FWM via frozen IDM log-posterior under GRPO"]
    C --> D["Phase II: IDM ELBO Coordinate Ascent<br/>Sample G candidate actions z^ from IDM evaluated by frozen FWM"]
    D --> E["Phase II Reciprocal Reward Optimization<br/>Reward IDM via ground-truth transition likelihood under GRPO"]
    E -->|Iterate reciprocally until convergence| F["Converged High-Fidelity FWM θ* and IDM ϕ*"]
```

### Key Designs

**1. Forward World Model Optimization: Ensuring Identifiability via Variational Mutual Information Maximization**  
Unsupervised forward state prediction risks collapsing into trivial, blurry predictions that ignore conditioning actions. This work theoretically proves that rewarding the FWM with the log-likelihood of the frozen IDM, $\log Q_\phi(z \mid x, \hat{y})$, is mathematically equivalent to maximizing a variational lower bound on the Conditional Mutual Information (CMI) $I(Z; \hat{Y} \mid X)$ over the model's empirical belief distribution. Since the entropy of the prior latent action distribution $H_{\tilde{P}}(Z \mid X)$ depends solely on the frozen IDM and static data, maximizing CMI reduces to minimizing the conditional entropy $H(Z \mid \hat{Y}, X)$. Using the variational posterior $Q_\phi$ as an approximation for the intractable true posterior, the optimization objective is formulated as:
$$
\mathcal{J}(\theta) = \mathbb{E}_{(x,y)\sim\mathcal{D}} \mathbb{E}_{z\sim Q_\phi(\cdot\mid x,y)} \mathbb{E}_{\hat{y}\sim P_\theta(\cdot\mid x,z)} \left[\log Q_\phi(z \mid x, \hat{y})\right]
$$
This design forces the FWM to produce future observations $\hat{y}$ that retain maximal identifiable signatures of the conditioning action $z$, compelling the model to synthesize distinct physical consequences for distinct actions.

**2. Inverse Dynamics Model Optimization: Anchoring Data Fidelity via ELBO Coordinate Ascent**  
Optimizing identifiability alone can allow FWM and IDM to degenerate into an arbitrary self-consistent code that diverges from physical reality. To anchor inferred actions to real-world transition dynamics, Phase II freezes the FWM and updates the IDM policy $Q_\phi(z \mid x, y)$ to maximize the marginal data log-likelihood $\log P_\theta(y \mid x)$. By introducing the variational posterior $Q_\phi$ and treating the reference policy at each iteration as a prior $\pi_{\text{ref}}(z \mid x)$, the Evidence Lower Bound (ELBO) is derived as:
$$
\log P_\theta(y \mid x) \ge \mathbb{E}_{z\sim Q_\phi(\cdot\mid x,y)} \left[\log P_\theta(y \mid x, z)\right] - D_{\mathrm{KL}}\left(Q_\phi(z \mid x, y) \,\parallel\, \pi_{\text{ref}}(z \mid x)\right)
$$
Setting the reinforcement learning reward to the forward model's log-likelihood $R = \log P_\theta(y \mid x, z)$ ensures that policy gradient optimization directly performs coordinate ascent on the ELBO. Inferred actions are thus constrained to remain linguistically natural while accurately reproducing observed ground-truth transitions.

**3. Dual Alternating GRPO with Architectural Decoupling**  
Conventional actor-critic reinforcement learning requires massive auxiliary value networks, which impose unsustainable VRAM overhead on multi-modal foundation models. SWIRL adopts Group Relative Policy Optimization (GRPO), estimating advantages across a sampled group of $G$ rollouts without training separate Critic models:
$$
\widehat{\nabla_\theta \mathcal{J}}_{\text{GRPO}}(\theta) = \frac{1}{G} \sum_{k=1}^G A_k^{\text{F}} \nabla_\theta \log P_\theta(\hat{y}_k \mid x, z)
$$
Furthermore, addressing the structural divergence between high-dimensional visual generation in FWM and discrete linguistic inference in IDM, the authors explore parameter allocation strategies. Systematic comparisons demonstrate that maintaining separate weights for FWM and IDM prevents cross-modal gradient interference, ensuring monotonic convergence and preserving the linguistic diversity of the latent action space against reward collapse.

### Loss & Training
Before initiating iterative RL, foundation models undergo a lightweight Supervised Fine-Tuning (SFT) warm-up stage (utilizing ~400K instruction pairs from Pico-banana-400K and Aurora for VLMs, and half of the domain interactions for LLMs) to establish basic interface formatting. During SWIRL iterations, FWM and IDM alternate role assignments as policy and reward across one-epoch cycles. For VLM training on 32 NVIDIA H200 GPUs with DeepSpeed, the learning rate is scheduled with cosine decay ($2 \times 10^{-7}$ for FWM, group size $G=8$, $\beta=0.1$, temperature 0.75, top-p 0.96). For LLM experiments on 8 GH100 GPUs, the learning rate is $5 \times 10^{-5}$ with a group size $G=64$, supporting up to 8126 prompt tokens on StableToolBench.

## Key Experimental Results

### Main Results
SWIRL is evaluated across 6 diverse benchmarks spanning single-turn visual dynamics (Aurora-Bench, ByteMorph), long-horizon visual rollouts (WorldPredictionBench), and grounded textual simulations (ScienceWorld, Mind2Web, StableToolBench). Visual experiments utilize the unified autoregressive Liquid-7B model, while textual experiments employ Qwen-2.5-3B-Instruct.

| Benchmark / Dataset | Primary Metric | Ours (SWIRL Iterative) | Direct SFT Baseline | Relative Gain / Comparison |
|---|---|---|---|---|
| Aurora-Bench (Average 5 Tasks) | GPT-4o Judge Score (0-10) | **5.06** | 4.36 (Liquid-SFT) | **+16.1%** (approaching BAGEL-14B at 6.44) |
| ByteMorph (Non-rigid Motion) | GPT-4o Judge Score (0-100) | **53.77** | 43.38 (Liquid-SFT) | **+23.9%** (outperforming BAGEL-14B at 44.48) |
| ByteMorph (Object Motion Split) | GPT-4o Judge Score (0-100) | **58.69** | 43.13 (Liquid-SFT) | **+36.1%** (strong fine-grained dynamics capture) |
| WorldPredictionBench (Turn 1) | GPT-4o Judge Score (0-5) | **3.23** | 3.09 (Liquid-SFT) | **+4.5%** (immediate transition accuracy) |
| WorldPredictionBench (Turn 6) | GPT-4o Judge Score (0-5) | **1.11** | 0.97 (Liquid-SFT) | **+14.4%** (mitigating compounding rollout error) |
| StableToolBench (ID-Low Split) | BLEU | **16.90** | 12.87 (Qwen-3B-SFT) | **+31.3%** (substantially outperforming 32B at 7.13) |
| StableToolBench (ID-Med Split) | BLEU | **21.20** | 17.51 (Qwen-3B-SFT) | **+21.1%** (robust generalization to complex tool calls) |

### Ablation Study
The ablation experiments on Aurora-Bench isolate the contributions of training paradigms, iterative scheduling, weight sharing, and inference-time search:

| Configuration / Variant | Aurora-Bench (Avg GPT-4o) | IDM Inference Score | Note |
|---|---|---|---|
| Full Model (SWIRL Iterative, Decoupled Iter 1) | **5.06** | **6.52** | Optimal balance between FWM generation & IDM verification |
| Non-iterative Variant (SWIRL IDM $\to$ FWM) | 4.83 | 6.38 | Frozen IDM reward only, lacking reciprocal refinement |
| Shared Weights Variant ($\theta = \phi$) | 5.00 | 6.57 | Memory-efficient but suffers gradient interference at Iter 3 |
| Test-time Verification Baseline ($N=8$) | 4.77 | — | 8x inference budget but lags behind self-improved weights |
| Pseudo-label Bootstrapping (Liquid-Bootstrap) | 4.11 | — | Offline SFT on IDM pseudo-labels causes verbalization overfitting |
| Supervised Initialization (Liquid-SFT) | 4.36 | 6.38 | Initial warm-up baseline without unlabelled video scaling |

### Key Findings
- **RL Outperforms Supervised Fine-Tuning on Scaled Unlabelled Data**: Direct SFT with IDM-generated pseudo-labels (both SFT-Continue and SFT-Merge) plateaus and degrades as dataset size scales (average score drops from 4.15 to 4.01). SFT enforces rigid token-level matching on ambiguous action verbalizations, penalizing valid semantic variations. In contrast, SWIRL's reinforcement learning rewards visual plausibility as verified by the IDM, achieving continuous scaling gains from 4.27 to 4.73 across 12.8K samples.
- **Architectural Decoupling Prevents Divergence**: While sharing parameters ($\theta = \phi$) saves memory, it induces destabilizing gradient conflicts across the heterogeneous objectives of visual token generation and textual action reasoning, causing a performance dip in Iteration 3 (IDM score falls from 6.57 to 6.52; long-horizon score drops from 1.74 to 1.68). Disjoint parameters maintain monotonic training progress.
- **Immunity to Latent Action Collapse**: Analysis of generated actions reveals high semantic uniqueness (>94%) throughout training. Action naturalness (measured by GPT-2 perplexity ratio) remains completely stable, and average action token length (16.8 tokens) consistently exceeds ground-truth annotations (7.2 tokens). Rather than collapsing into short adversarial ciphers, the IDM learns richer descriptive details to maximize state identifiability.

## Highlights & Insights
- **Theoretically Grounded Variational Framework**: Elegantly bridges mutual information maximization and ELBO coordinate ascent within a reciprocal reinforcement learning formulation, establishing rigorous learnability guarantees for self-improving world models.
- **Critic-Free Dual GRPO Optimization**: Bypasses expensive value model training by exploiting the inherent duality between forward and inverse dynamics models as mutually reinforcing reward evaluators, making large-scale iterative RL feasible on 7B multimodal architectures.
- **Unified Generality Across Modalities**: Seamlessly generalizes from fine-grained visual dynamics (pixel-level non-rigid motion and multi-step autoregressive rollouts) to discrete symbolic state changes (HTML DOM manipulation and software tool calling).

## Limitations & Future Work
- **Reliance on SFT Initialization**: SWIRL cannot train completely from scratch; it requires an initial SFT warm-up stage on ~400K instruction-following pairs to establish format compliance and basic generative capabilities.
- **Dataset Bias in Visual In-the-Wild Videos**: Unlabelled video collections (e.g., VidGen-1M) are heavily dominated by static camera angles, yielding minimal improvements in global camera motion (zoom and pan) while primarily benefiting local object and human dynamics.
- **Compounding Errors in Long Horizons**: Performance still decays substantially by Turn 6 on WorldPredictionBench, indicating that integrating test-time search (e.g., Monte Carlo Tree Search) is necessary for reliable extended horizon execution.

## Related Work & Insights
- **vs. Bootstrapping World Models (Qiu et al., 2025)**: Prior work performed one-way offline pseudo-labelling followed by supervised fine-tuning; SWIRL creates a dynamic, bidirectional reinforcement learning cycle that eliminates token-level imitation penalties and optimizes mutual information directly.
- **vs. Diffusion-Based Image Editing (GoT, SmartEdit, InstructPix2Pix)**: Diffusion editors lack natural autoregressive likelihood scoring and sequential reasoning mechanisms; SWIRL leverages an autoregressive unified VLM architecture (Liquid-7B), enabling native token-level log-probability rewards and straightforward multi-step rollouts.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes a reciprocal RL self-improvement paradigm between forward and inverse dynamics with variational information-theoretic proofs.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorously tested across 6 benchmarks spanning single/multi-turn visual tasks and 3 textual environments, supported by semantic collapse auditing and data efficiency curves.
- Writing Quality: ⭐⭐⭐⭐⭐ Clean mathematical formulations, insightful ablation analyses, and well-structured conceptual flow.
- Value: ⭐⭐⭐⭐⭐ Demonstrates a scalable, label-free pathway to advance intrinsic world modelling across foundation models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ACL 2026\] Controlling Multimodal Conversational Agents with Coverage-Enhanced Latent Actions](../../ACL2026/reinforcement_learning/controlling_multimodal_conversational_agents_with_coverage-enhanced_latent_actio.md)
- [\[NeurIPS 2026\] Inverting the Bellman Equation: From Q-Values to World Models](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/inverting_the_bellman_equation_from_q_values_to_world_models/)
- [\[NeurIPS 2026\] Modelling Opinion Dynamics at Scale with Deep MARL](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/modelling_opinion_dynamics_at_scale_with_deep_marl/)
- [\[NeurIPS 2026\] Joint Learning of Hierarchical Neural Options and Abstract World Model](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/joint_learning_of_hierarchical_neural_options_and_abstract_world_model/)
- [\[NeurIPS 2026\] Stable-WorldModel: A Platform for Reproducible World Modeling Research and Evaluation](stable-worldmodel_a_platform_for_reproducible_world_modeling_research_and_evalua.md)

</div>

<!-- RELATED:END -->
