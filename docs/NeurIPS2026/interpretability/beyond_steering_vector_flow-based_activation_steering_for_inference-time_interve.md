---
title: >-
  [Paper Note] Beyond Steering Vector: Flow-based Activation Steering for Inference-Time Intervention
description: >-
  [NeurIPS 2026][Interpretability][Activation Steering] By reformulating inference-time intervention from static position-invariant additions into continuous-time velocity field transport conditioned on natural language concepts, FLAS becomes the first learned steering method to consistently outperform in-context prompting on AxBench while uncovering the curved, multi-step, position-dependent geometry of activation space.
tags:
  - "NeurIPS 2026"
  - "Interpretability"
  - "Activation Steering"
  - "Flow Matching"
  - "Ordinary Differential Equations"
  - "Inference-Time Intervention"
  - "Representation Geometry"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/interpretability/beyond_steering_vector_flow-based_activation_steering_for_inference-time_interve/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/interpretability/beyond_steering_vector_flow-based_activation_steering_for_inference-time_interve/) for clean math rendering, diagrams, and cross-venue search.

# Beyond Steering Vector: Flow-based Activation Steering for Inference-Time Intervention

**Conference**: NeurIPS 2026  
**arXiv**: [2605.05892](https://arxiv.org/abs/2605.05892)  
**OpenReview**: [https://openreview.net/forum?id=4edRXBSyRO](https://openreview.net/forum?id=4edRXBSyRO)  
**Code**: [https://github.com/flas-ai/FLAS](https://github.com/flas-ai/FLAS)  
**Area**: Interpretability  
**Keywords**: Activation Steering, Flow Matching, Ordinary Differential Equations, Inference-Time Intervention, Representation Geometry  
**Web**: [https://en.papernotes.org/NeurIPS2026/interpretability/beyond_steering_vector_flow-based_activation_steering_for_inference-time_interve/](https://en.papernotes.org/NeurIPS2026/interpretability/beyond_steering_vector_flow-based_activation_steering_for_inference-time_interve/)  

## TL;DR
By reformulating inference-time intervention from static position-invariant additions into continuous-time velocity field transport conditioned on natural language concepts, FLAS becomes the first learned steering method to consistently outperform in-context prompting on AxBench while uncovering the curved, multi-step, position-dependent geometry of activation space.

## Background & Motivation
Large language models demonstrate remarkable capabilities across diverse domains, yet steering their internal behaviors at inference time in a lightweight, robust, and interpretable manner remains a persistent challenge. Activation steering has emerged as an attractive alternative to full fine-tuning and prompting by modifying intermediate hidden representations while keeping model parameters frozen. However, extensive evaluations on AxBench show that conventional steering methods consistently lag behind simple in-context prompting; furthermore, scaling up steering strength generally induces a severe degradation in instruction following and fluency, requiring expensive concept-specific strength tuning on validation sets.

This performance bottleneck stems from oversimplified geometric assumptions universally shared across prior steering formulations. Even though recent methods have relaxed the Linear Representation Hypothesis via adaptive transformations, interventions have remained confined to single-step, position-invariant additions trained on contrastive paired data. These constraints restrict the operator family to flat displacement trajectories that ignore the non-linear curvature of the activation manifold and the token-specific semantic shifts across sequence positions, forcing an unfavorable trade-off between concept induction and coherent text generation.

This paper tackles these limitations by lifting static intervention vectors into continuous dynamical systems over representation space. **Core idea: formulate activation steering as a concept-conditioned velocity field integrated via multi-step Euler transport, enabling zero-shot, position-varying, and curvature-aware inference-time intervention trained exclusively on positive examples without per-concept tuning.**

## Method

### Overall Architecture
FLAS inserts a lightweight FlowBlock at a designated intermediate layer of a frozen base language model. Given an unsteered activation and a natural-language concept description, the concept is first mapped into key-value features using a frozen concept encoder. At the target layer, the activations are combined with sinusoidal time embeddings and processed by the FlowBlock, which computes a time-dependent velocity field. The activations are updated via multi-step numerical Euler integration along continuous flow time, producing steered representations that substitute the original activations for all downstream layers.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Text & Target Concept Description"] --> B["Concept Feature Extraction<br/>Frozen base model layers produce cached K-V features"]
    B --> C["Continuous Velocity Field Modeling<br/>Integrate time embeddings with cross-attention queries"]
    C --> D["Multi-Step Euler Numerical Integration<br/>Transport activations incrementally along curved manifold"]
    D --> E["Steered Hidden Activation Output<br/>Substitute activations at layer 20 for downstream decoding"]
```

### Key Designs

**1. Concept-Conditioned Continuous-Time Velocity Field: Generalizing Static Displacements into Dynamical Flows**
Conventional steering applies a constant displacement $h' = h + \alpha \delta(c)$, which corresponds to a degenerate constant-velocity field. FLAS formulates a family of flow transformations $\{\varphi_t\}_{t \in [0, T]}$ governed by an ordinary differential equation:

$$\frac{d}{dt}\varphi_t(h) = v_\theta\bigl(\varphi_t(h),\, t,\, c\bigr), \quad \varphi_0(h) = h$$

The final steered activation is obtained by integrating this velocity field over the integration horizon $T$:

$$h' = \varphi_T(h) = h + \int_0^T v_\theta\bigl(\varphi_t(h),\, t,\, c\bigr)\, dt$$

Crucially, the instantaneous velocity $v_\theta$ depends on the current activation state $\varphi_t(h)$ at time $t$. As activations evolve, the velocity field continuously updates its orientation and magnitude, allowing trajectories to follow the natural curvature of the latent representation manifold rather than penetrating low-probability geometric regions.

**2. Single FlowBlock with Causal Position-Aware Modeling: Cross-Attention Conditioning and Inter-Token Coordination**
To support zero-shot steering across unseen concepts with minimal computational cost, the velocity field is instantiated using a single Transformer FlowBlock. The natural-language concept $c$ is encoded by reusing the base model's token embeddings and first two decoder layers, with key-value tensors cached once. At integration step $k$, activation $h_k$ receives a sinusoidal time embedding $t_k = kT/N$, which serves as queries to attend over the cached concept keys and values:

$$u_k = \text{CrossAttn}\bigl(Q = h_k + \text{TimeEmbed}(t_k),\, K = \phi(c),\, V = \phi(c)\bigr)$$

The cross-attention output passes through a causal self-attention layer and a gated feedforward network to produce the per-step velocity increment. Because the velocity field is evaluated per token position, displacements naturally adapt across the sequence. Empirical measurements show an average pairwise cosine similarity of only 0.294 between token displacements, preserving the distinct functional requirements of prompt versus continuation tokens.

**3. Continuous Integration Horizon and Diversity Regularization: Decoupling Steering Magnitude from Direction**
Numerical integration is approximated using an $N$-step forward Euler discretization:

$$h_{k+1} = h_k + \frac{T}{N} v_\theta\left(h_k,\, \frac{kT}{N},\, c\right), \quad k=0,\dots,N-1$$

During training, the flow horizon is randomized as $T \sim \text{Uniform}[T_{\min}, T_{\max}]$ (default $[0.5, 2.0]$), teaching the velocity field to remain accurate across variable time intervals. At inference, steering intensity is smoothly dialed by scaling $T$. To prevent the velocity field from collapsing to a single concept-agnostic direction during early training stages, a diversity penalty is imposed across mean-pooled final-step velocities within each minibatch:

$$\mathcal{L}_{\text{div}} = \frac{1}{|\{(i,j): c_i \neq c_j\}|} \sum_{i,j: c_i \neq c_j} \cos(\bar{v}_i, \bar{v}_j), \quad \bar{v}_i = \frac{1}{P} \sum_{p=1}^P v_i^{(p)}$$

The objective $\mathcal{L} = \mathcal{L}_{\text{LM}} + 0.1 \mathcal{L}_{\text{div}}$ optimizes the model end-to-end, enforcing orthogonal separation between concepts.

### Loss & Training
FLAS is trained strictly on concept-aligned positive triplets $(x, y, c) \in \mathcal{D}$ using standard cross-entropy loss over target continuation tokens, eliminating the need for contrastive negative pairs. The base language model remains frozen, and only the single FlowBlock (97.6M parameters on Gemma-2-2B, 255M on Gemma-2-9B) is updated. Weights are initialized from the corresponding layer of the base model, time projection layers are zero-initialized, and per-channel residual gates start at 0.1, ensuring an identity-near initialization. Training utilizes AdamW with a learning rate of $5 \times 10^{-5}$, cosine decay with 2,000 linear warmup steps, batch size 32, and early stopping on validation perplexity within an 80,000-step ceiling.

## Key Experimental Results

### Main Results
On the AxBench benchmark evaluated via GPT-4o-mini, models are scored on Concept incorporation (C), Instruction following (I), and Fluency (F), summarized by their Harmonic Mean (HMean $\in [0, 2]$). Evaluated under both seen (Held-in) and strictly zero-shot unseen concepts (Held-out) at fixed $T=2$ without per-concept strength optimization:

| Model | Category | Method | Held-in (HMean) | Held-out (HMean) | Tuning / Setup |
|---|---|---|---|---|---|
| Gemma-2-2B-IT | Prompting | In-Context Prompting | 0.731 | 0.762 | Per-concept prompt generation |
| Gemma-2-2B-IT | Fine-tuning | LoReFT | 0.722 | — | No zero-shot generalization |
| Gemma-2-2B-IT | Fine-tuning | SFT | 0.714 | — | No zero-shot generalization |
| Gemma-2-2B-IT | Steering | HyperSteer | 0.742 | 0.608 | Zero-shot (2.62B params) |
| Gemma-2-2B-IT | Steering | ReFT-r1 | 0.509 | — | Requires per-concept fine-tuning |
| Gemma-2-2B-IT | Steering | DiffMean | 0.178 | — | Requires contrastive pairs |
| Gemma-2-2B-IT | Steering | SAE Feature Clamp | 0.151 | — | Relies on sparse autoencoder |
| Gemma-2-2B-IT | Steering | **FLAS (Ours)** | **1.025** | **1.015** | **Zero-shot (97.6M params)** |
| Gemma-2-9B-IT | Prompting | In-Context Prompting | 1.075 | 1.091 | Per-concept prompt generation |
| Gemma-2-9B-IT | Steering | HyperSteer | 1.091 | 0.934 | Zero-shot (9.17B params) |
| Gemma-2-9B-IT | Steering | DiffMean | 0.322 | — | Requires contrastive pairs |
| Gemma-2-9B-IT | Steering | **FLAS (Ours)** | **1.185** | **1.113** | **Zero-shot (255M params)** |

### Ablation Study
Ablations on Concept16k held-out concepts using Gemma-2-2B-IT at $T=2$ (default base: $B=1, N=3$):

| Ablation Dimension | Configuration Variant | Held-out HMean | 95% Confidence Interval | Paired $t$-stat vs. Base |
|---|---|---|---|---|
| Default Base | Base ($B=1, N=3$) | 1.015 | [0.968, 1.060] | — |
| Architecture Depth | +1 FlowBlock ($B=2$) | 1.009 | [0.963, 1.051] | $-0.34$ (not significant) |
| Architecture Depth | +2 FlowBlocks ($B=3$) | 0.996 | [0.944, 1.044] | $-1.06$ (not significant) |
| Component Ablation | Disable Self-Attention | 0.969 | [0.922, 1.015] | $-2.19$ ($p < 0.05$) |
| Component Ablation | Disable MLP | 0.955 | [0.905, 1.003] | $-3.05$ ($p < 0.01$) |
| Component Ablation | Disable Cross-Attention | 0.109 | [0.078, 0.142] | $-37.82$ ($p < 0.001$) |
| Training Strategy | Xavier Initialization | 0.968 | [0.921, 1.012] | $-2.49$ ($p < 0.05$) |
| Training Strategy | Remove Diversity Loss $\mathcal{L}_{\text{div}}$ | 0.932 | [0.879, 0.982] | $-4.41$ ($p < 0.001$) |
| Target Layer | Layer 10 | 1.044 | [0.989, 1.096] | $+1.22$ (not significant) |
| Target Layer | Layer 15 | 0.946 | [0.884, 1.006] | $-2.93$ ($p < 0.01$) |
| Integration Steps | $N=1$ (Degenerate Single Step) | 0.837 | [0.790, 0.884] | $-9.56$ ($p < 0.001$) |
| Integration Steps | $N=2$ | 0.970 | [0.928, 1.010] | $-2.59$ ($p < 0.01$) |
| Integration Steps | $N=5$ | 1.011 | [0.962, 1.058] | $-0.23$ (not significant) |
| Integration Steps | $N=10$ | 1.020 | [0.974, 1.064] | $+0.26$ (not significant) |

### Key Findings
- Multi-step integration is essential for activation transport: setting $N=1$ causes performance to drop to 0.837. Adding a second step recovers HMean to 0.970, and $N=3$ reaches near-optimal performance. Geometric trajectory analysis reveals that flow paths leave the origin along a shared initial direction before executing a pronounced bend into concept-specific terminal regions (step cosine similarity $<0.25$ between early and late velocities), demonstrating that single-step linear assumptions violate internal representation geometry.
- Superior flow time robustness: baseline methods (ReFT, DiffMean, AcT) collapse rapidly as intervention strength increases, whereas FLAS exhibits steady concept gains while preserving high fluency and instruction following across $T \in [0.5, 4.0]$ without concept-specific tuning.
- Extreme parameter efficiency: compared with HyperSteer which duplicates backbone layers into a 2.6B-9.2B hypernetwork, FLAS requires only a single FlowBlock (under 1/26 the parameter overhead) and successfully transfers to Qwen3-4B-Instruct achieving 0.960 zero-shot HMean.

## Highlights & Insights
- Upgrades activation steering from static vector addition to continuous ordinary differential equation flow transport, formally subsuming traditional additive steering as a trivial constant-velocity special case.
- Establishes the first learned steering mechanism to decisively beat optimized in-context prompting on the AxBench benchmark in strict zero-shot evaluations.
- Serves as an analytical probe revealing the non-uniform, curved, and position-sensitive nature of LLM activation space, providing empirical evidence against simplistic linear representation assumptions.

## Limitations & Future Work
- Per-token generation latency overhead: running $N=3$ Euler integration steps on the FlowBlock introduces a 39% to 52% slowdown during token decoding, which can be mitigated via kernel fusion and KV-cache reuse.
- Single-layer intervention: current experiments validate steering at a single layer (layer 20), leaving cross-layer compositional flows and multi-concept simultaneous steering open for exploration.
- Concept representation relies on early base model features: while avoiding external text encoders, highly abstract or complex compositional concepts may benefit from deeper semantic embeddings.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Beyond Steering Vector: Flow-based Activation Steering for Inference-time Interventions in LLMs](https://en.papernotes.org/NeurIPS2026/interpretability/beyond_steering_vector_flow_based_activation_steering_for_inference_time_interve/)
- [\[NeurIPS 2026\] Kernelized Activation Steering](https://en.papernotes.org/NeurIPS2026/interpretability/kernelized_activation_steering/)
- [\[NeurIPS 2026\] Graph-Regularized Sparse Autoencoders for LLM Safety Steering](https://en.papernotes.org/NeurIPS2026/interpretability/graph-regularized_sparse_autoencoders_for_llm_safety_steering/)
- [\[NeurIPS 2026\] Beyond Linear Activation Steering: Invertible Latent Transformations for Controlling LLM Behavior](https://en.papernotes.org/NeurIPS2026/interpretability/beyond_linear_activation_steering_invertible_latent_transformations_for_controll/)
- [\[NeurIPS 2026\] Inverted Detection and Control in Steering Vectors](https://en.papernotes.org/NeurIPS2026/interpretability/inverted_detection_and_control_in_steering_vectors/)

</div>

<!-- RELATED:END -->
