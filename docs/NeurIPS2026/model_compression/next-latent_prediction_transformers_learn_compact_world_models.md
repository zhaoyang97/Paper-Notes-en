---
title: >-
  [Paper Note] Next-Latent Prediction Transformers Learn Compact World Models
description: >-
  [NeurIPS 2026][model_compression][Next-Latent Prediction] NextLat augments autoregressive transformers with next-latent prediction and self-distillation to learn compact belief-state world models, achieving up to 3.3x speedup via self-speculative decoding without architectural changes.
tags:
  - NeurIPS 2026
  - model_compression
  - Next-Latent Prediction
  - World Models
  - Speculative Decoding
date: 2026-10-26
content_hash: a8a5887b718683da
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/model_compression/next-latent_prediction_transformers_learn_compact_world_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/model_compression/next-latent_prediction_transformers_learn_compact_world_models/) for clean math rendering, diagrams, and cross-venue search.

# Next-Latent Prediction Transformers Learn Compact World Models

**Conference**: NeurIPS 2026  
**arXiv**: [2511.05963](https://arxiv.org/abs/2511.05963)  
**Code**: [https://github.com/JaydenTeoh/NextLat](https://github.com/JaydenTeoh/NextLat)  
**Area**: Model Compression  
**Keywords**: Next-Latent Prediction, World Models, Belief States, Self-Speculative Decoding, Latent Compression  
**Web**: [https://en.papernotes.org/NeurIPS2026/model_compression/next-latent_prediction_transformers_learn_compact_world_models/](https://en.papernotes.org/NeurIPS2026/model_compression/next-latent_prediction_transformers_learn_compact_world_models/)  

## TL;DR
NextLat trains autoregressive transformers to predict their own next hidden states via a lightweight latent dynamics model and stop-gradient self-distillation, provably inducing compact belief-state world models that yield up to 3.3× variable-length self-speculative decoding speedups with zero architectural alterations.

## Background & Motivation
Ptolemy's geocentric model accurately predicted planetary observations from Earth's perspective, yet its epicyclic structure was convoluted; Copernicus's heliocentric model superseded it with a more compact representation of solar dynamics that generalized effortlessly beyond Earth. Classical learning theory reinforces this intuition: simpler, more compact explanations of training observations provide tighter generalization bounds and resist overfitting. Modern autoregressive transformers, however, dispense with recurrent hidden-state bottlenecks in favor of attention mechanisms that scale linearly with context length. While this enables massive parallel training throughput and remarkable pattern fitting, it eliminates any intrinsic incentive to compress historical observations into compact, temporally consistent state transitions. Consequently, transformers frequently latch onto fragile, task-specific shortcuts and local n-gram correlations, leading to catastrophic incoherence in out-of-distribution (OOD) planning and long-horizon reasoning.

Prior attempts to instill compact world-modeling or belief-state properties into sequence models face steep computational or theoretical hurdles. The Belief State Transformer (BST) shapes representations via bidirectional prefix-suffix prediction, but accumulates $O(T^2)$ gradient terms across dual transformer encoders, slashing training throughput by more than 3× and creating severe memory pressure. Conversely, multi-token prediction (MTP) and joint token prediction (JTP) operate strictly in the discrete token space. They require an underlying system to be strictly $k$-observable with prediction horizons $d \ge k$ to recover belief states, and supervise the model via sparse, one-hot discrete tokens that fail to provide smooth manifold gradients across intermediate latent trajectories.

This paper tackles the fundamental challenge: can we reinstate the recurrent inductive bias of compact belief states in standard transformers while preserving their pure autoregressive architecture, parallel training efficiency, and inference simplicity? **Core idea: train the transformer's hidden representations to predict their own next-step latent state given the next token via a lightweight MLP dynamics model, provably driving intermediate activations toward sufficient-statistic belief states while unlocking recursive variable-length self-speculative decoding without separate draft heads.**

## Method

### Overall Architecture
NextLat introduces self-supervised latent dynamics modeling on top of the pre-logit hidden states of an autoregressive transformer. Given a sequence of input tokens $X_{1:T}$, the transformer trunk generates pre-logit activations $\mathbf{h}_t$ in parallel across all time steps, and a standard language modeling head $p_\theta$ computes the next-token cross-entropy objective. Simultaneously, NextLat introduces a lightweight latent dynamics model $p_\psi$ parameterized as a 3-layer MLP. This dynamics model accepts the concatenation of the normalized current hidden state $\mathbf{h}_t$ and the next token embedding $X_{t+1}$, predicting the next hidden state $\hat{\mathbf{h}}_{t+1}$. Over a multi-step horizon $d$, the dynamics model unrolls recursively in latent space using teacher-forced tokens. The training objective couples Smooth L1 regression in hidden space with stop-gradient KL divergence matching against the model's own posterior token predictions. During standard inference, the dynamics model is discarded entirely; for fast generation, it enables variable-length speculative decoding directly in latent space.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Token Sequence"] --> B["Transformer Backbone<br/>Parallel forward pass yields hidden states"]
    B --> C["Output Classification Head<br/>Standard next-token cross-entropy loss"]
    B --> D["Latent Dynamics Rollout<br/>Current state concatenated with action token"]
    D --> E["Dual Latent & Distribution Alignment<br/>Smooth L1 regression and stop-gradient KL distillation"]
    D -.->|Inference recursive rollout| F["Variable-Length Self-Speculative Decoding<br/>Draft tokens generated in latent space without draft heads"]
```

### Key Designs

**1. Belief State Convergence Theory: Latent Transition Consistency as Primary Supervision**
Standard next-token prediction incentivizes transformers to perform ad-hoc lookups over past tokens rather than synthesizing history into a sufficient statistic. NextLat formalizes latent transition consistency to guarantee belief state convergence. Theoretically, if the transformer hidden states $\mathbf{h}_t$ satisfy next-token consistency $p_\theta(X_{t+1} \mid \mathbf{h}_t) = \mathbb{P}(X_{t+1} \mid X_{1:t})$ and transition consistency $p_\psi(\mathbf{h}_{t+1} \mid \mathbf{h}_t, X_{t+1}) = \mathbb{P}(\mathbf{h}_{t+1} \mid X_{1:t+1})$, backward induction proves that $\mathbf{h}_t$ is necessarily a belief state—a sufficient statistic of history $X_{1:t}$ for all future tokens $X_{t+1:T}$. The dynamics module $p_\psi$ is parameterized as a lightweight 3-layer GELU MLP that operates on layer-normalized inputs and outputs a residual state update:
$$\hat{\mathbf{h}}_{t+1} = p_\psi(\mathbf{h}_t, X_{t+1}) = f_\psi(\mathbf{h}_t, X_{t+1}) + \mathbf{h}_t$$
Because each latent state $\mathbf{h}_{t+1}$ parameterizes the full categorical predictive distribution over $X_{t+2}$, supervising state transitions provides dense, continuous manifold feedback across the entire vocabulary, dramatically outperforming sparse one-hot token targets in sample efficiency.

**2. Stop-Gradient Multi-Step Regression and KL Distillation: Mitigating Collapse and Refining Semantics**
Self-predictive objectives in deep networks risk representational collapse, where hidden states map to trivial constant embeddings. NextLat guards against this instability using targeted stop-gradient operations. Over an unrolled horizon $d$ with teacher-forced tokens $X_{t+1:t+d}$, the model minimizes a multi-step Smooth L1 regression loss where target hidden representations are strictly detached:
$$\mathcal{L}_{\text{next-h}}(\theta,\psi; d) = \mathbb{E}_t \left[ \frac{1}{d} \sum_{i=1}^d \text{SmoothL1Loss}\big(\mathbf{sg}[\mathbf{h}_{t+i}], \hat{\mathbf{h}}_{t+i}\big) \right]$$
To prevent geometry drift and ensure that predicted latents preserve token-level semantic probabilities, NextLat incorporates a complementary self-distillation objective. The output classification head is frozen ($p_\theta^{\mathbf{sg}}$), and a forward-backward pass forces predicted hidden states $\hat{\mathbf{h}}_{t+i}$ to reproduce the posterior logit distribution of true states via KL divergence:
$$\mathcal{L}_{\text{KL}}(\theta,\psi; d) = \mathbb{E}_t \left[ \frac{1}{d} \sum_{i=1}^d D_{\text{KL}}\!\left(p_\theta^{\mathbf{sg}}(\cdot \mid \mathbf{sg}[\mathbf{h}_{t+i}]) \;\|\; p_\theta^{\mathbf{sg}}(\cdot \mid \hat{\mathbf{h}}_{t+i})\right) \right]$$
Ablation studies reveal that applying stop-gradients to both the target states and the distillation head prevents representation collapse and saves expensive backward passes through large vocabulary projection layers.

**3. Variable-Length Self-Speculative Decoding: Unshackling Inference from Training Horizons**
Standard speculative decoding requires maintaining an auxiliary draft model, while multi-token prediction (MTP) architectures are locked to a fixed drafting horizon $d$ chosen at pretraining time (requiring extra transformer layers per horizon step). In contrast, NextLat's latent dynamics module internalizes the generative rules of the world model. Even when trained on a minimal horizon of $d=1$ or $d=2$, the dynamics model can be unrolled autoregressively in latent space for an arbitrary number of steps:
$$\mathbf{h}_t \xrightarrow{p_\theta} X_{t+1} \xrightarrow{p_\psi} \hat{\mathbf{h}}_{t+1} \xrightarrow{p_\theta} X_{t+2} \xrightarrow{p_\psi} \hat{\mathbf{h}}_{t+2} \cdots$$
The base transformer verifies all drafted tokens concurrently in a single forward pass. Because the latent dynamics remain coherent far beyond the training horizon, NextLat dynamically drafts up to 10 tokens per cycle, achieving remarkable inference speedups without architectural bloat.

### A Worked Example
Consider the Manhattan taxi ride navigation task, where the environment is a grid graph of street intersections:
1. **Context Encoding**: Given an observation history $X_{1:t} = [\text{St } 42, \text{Ave } 5, \dots]$, the transformer processes the sequence in parallel, computing pre-logit vector $\mathbf{h}_t \in \mathbb{R}^{384}$.
2. **Latent Dynamic Transition**: When receiving the next turn action $X_{t+1} = \text{"Turn North"}$, the 3-layer MLP takes $(\mathbf{h}_t, X_{t+1})$ and predicts delta residual update $\hat{\mathbf{h}}_{t+1}$.
3. **State Invariance Verification**: For a divergent traversal history $X'_{1:j}$ arriving at the exact same intersection via an alternative route, NextLat's latent vectors converge to identical coordinates in representation space. The effective rank of hidden states contracts from 160.1 (baseline GPT) to 52.7, achieving a sequence compression consistency of 0.71.
4. **Speculative Lookahead**: At inference, the dynamics model recursively executes multi-step rollouts $(\hat{\mathbf{h}}_{t+1}, \text{"Turn East"}) \to \hat{\mathbf{h}}_{t+2}$ without calling the transformer trunk, proposing a 5-step path that the transformer verifies in one parallel attention check.

### Loss & Training
The composite NextLat loss optimizes parameters $\theta$ (transformer and output head) and $\psi$ (latent dynamics MLP):
$$\mathcal{L}_{\text{NextLat}}(\theta, \psi; d, \lambda_{\text{next-h}}, \lambda_{\text{KL}}) = \mathcal{L}_{\text{next-token}}(\theta) + \lambda_{\text{next-h}} \mathcal{L}_{\text{next-h}}(\theta, \psi; d) + \lambda_{\text{KL}} \mathcal{L}_{\text{KL}}(\theta, \psi; d)$$
Hyperparameters are exceptionally stable across tasks: $\lambda_{\text{next-h}} = 1.0$ (or $2.0$ for small-scale hidden states), and $\lambda_{\text{KL}} = 1.0$ (or $0.1$ for Manhattan). On 100B FineWeb-Edu pretraining, optimization uses AdamW with peak learning rate $4 \times 10^{-4}$, weight decay 0.1, and a Warmup-Stable-Decay schedule. For $d=1$, training step speed matches vanilla GPT exactly (3.09 it/s on NVIDIA B200), incurring zero observable training latency overhead.

## Key Experimental Results

### Main Results
NextLat is evaluated on the Manhattan taxi world model benchmark and across four diverse speculative decoding domains using 1.3B-parameter models trained on 100B FineWeb-Edu tokens.

**Table 1: Manhattan Taxi Rides World Model Evaluation ($d=8$)**
Metrics include top-1 Next-Token accuracy on legal turns, valid trajectory completion under out-of-distribution (OOD) pickup-dropoff pairs, sequence compression rate between intersecting paths, effective latent rank (lower indicates tighter compression), and detour robustness under 75% random forced turns.

| Model | Next-Token Test (↑) | Valid Trajectories (↑) | Sequence Compression (↑) | Effective Latent Rank (↓) | Detour Robustness (↑) |
|---|---|---|---|---|---|
| True World Model | 100% | 100% | 1.00 | — | 100% |
| GPT (Baseline AR) | 100% | 97.0% | 0.65 | 160.1 | 85.0% |
| MTP ($d=8$) | 100% | 98.1% | 0.64 | 57.7 | 95.0% |
| JTP ($d=8$) | 100% | 97.1% | 0.32 | 215.8 | 87.0% |
| **NextLat (Ours, $d=8$)** | **100%** | **98.7%** | **0.71** | **52.7** | **95.0%** |

**Table 2: 1.3B Language Model Self-Speculative Decoding Performance across Domains (8× NVIDIA B200 GPUs)**
Pretrained on 100B tokens of FineWeb-Edu. Accepted tokens metric excludes the base next-token prediction, which is guaranteed acceptance.

| Model | Wikipedia Speedup | Wiki Accepted Tokens | Books Speedup | Books Accepted Tokens | Code Speedup | Code Accepted Tokens | Math Speedup | Math Accepted Tokens |
|---|---|---|---|---|---|---|---|---|
| JTP ($d=1$) | 1.46× | 0.96 | 1.47× | 0.97 | 1.47× | 0.98 | 1.46× | 0.97 |
| JTP ($d=2$) | 1.88× | 1.84 | 1.90× | 1.89 | 1.88× | 1.85 | 1.89× | 1.86 |
| MTP ($d=1$) | 1.38× | 0.91 | 1.39× | 0.95 | 1.40× | 0.97 | 1.39× | 0.95 |
| MTP ($d=2$) | 1.68× | 1.72 | 1.72× | 1.83 | 1.75× | 1.91 | 1.72× | 1.84 |
| **NextLat ($d=1$)** | 2.68× | 3.52 | 2.72× | 3.64 | 2.29× | 2.66 | 2.30× | 2.72 |
| **NextLat ($d=2$)** | **3.21×** | **4.59** | **3.32×** | **4.86** | **2.38×** | **2.83** | **2.87×** | **3.94** |

### Ablation Study
On the TinyStories benchmark, linear probing was conducted on frozen hidden states to evaluate future token predictability across step offsets 1 to 20. Relative cross-entropy difference against baseline GPT is reported (lower is superior).

| Configuration | 1-Step Offset Δ CE | 10-Step Offset Δ CE | 20-Step Offset Δ CE | Mechanism Analysis |
|---|---|---|---|---|
| GPT Baseline | 0.00 | 0.00 | 0.00 | Vanilla AR trunk; lacks predictive belief structure |
| MTP ($d=8$) | +0.08 | +0.15 | +0.22 | Multi-token token loss degrades next-step precision |
| JTP ($d=8$) | +0.10 | +0.18 | +0.25 | Joint token objective harms long-range representations |
| NextLat (Smooth L1 only, $d=1$) | -0.01 | -0.12 | -0.18 | Latent regression alone drives long-horizon belief states |
| NextLat (CE replacing KL, $d=1$) | +0.02 | -0.06 | -0.10 | Discrete CE token alignment inferior to soft distillation |
| NextLat (w/o Target Stop-Gradient) | -0.00 | -0.04 | -0.05 | Omission of stop-gradient allows representation drift |
| **NextLat (Full, $d=1$)** | **-0.02** | **-0.14** | **-0.21** | Preserves 1-step perplexity while mastering 20-step foresight |
| **NextLat (Full, $d=8$)** | **-0.02** | **-0.16** | **-0.24** | Deeper unrolling enhances multi-step predictive fidelity |

### Key Findings
- **High-Fidelity World Models**: In the Manhattan navigation benchmark, although all baseline architectures reach 100% immediate next-token accuracy, vanilla GPT builds an internally broken world model with non-existent overpasses. NextLat achieves an effective latent dimension of 52.7 (over 3× more compressed than GPT's 160.1) and raises detour robustness to 95.0%, accurately recovering physical grid topology.
- **Elimination of Regretful Compromises**: On Countdown arithmetic planning, standard transformers frequently commit myopic errors early on and force an invalid final equation (57.7% calculation failure on Eq 3). NextLat ($d=1$) boosts overall problem accuracy from 33.1% to 54.8%, demonstrating that latent consistency prevents myopic shortcut exploitation.
- **Extrapolation Beyond Training Horizons**: Despite being trained on minimal horizons ($d=1$ or $2$), NextLat maintains coherent rollouts up to 10 tokens during speculative decoding. On the Books domain, NextLat achieves 4.86 accepted tokens per step and a 3.32× wall-clock speedup, far outpacing MTP and JTP trained on $d=4$.

## Highlights & Insights
- **Theoretically Rigorous Belief State Induction**: Demonstrates that combining next-token prediction with latent transition consistency guarantees that hidden states converge to sufficient statistics of historical context, without complex contrastive or bidirectional architectures.
- **Recurrence Without Sequential Bottlenecks**: NextLat acts as the parallel co-training of a transformer and an RNN. The transformer forecasts states across the entire sequence simultaneously, while the lightweight MLP learns sequential update rules with zero cross-token backpropagation bottlenecks.
- **Circuit Complexity Transcedence on $A_5$**: In the $A_5$ permutation group problem (known to be $\text{NC}^1$-complete and unlearnable by constant-depth $\text{TC}^0$ transformers), a 2-layer transformer co-trained with NextLat on 12-token sequences produces an MLP dynamics module that extrapolates to 36 tokens with >95% accuracy, defying circuit depth restrictions.

## Limitations & Future Work
- **Unexplored Dynamics Architectures**: All experiments utilize an off-the-shelf 3-layer MLP. Scaling the latent dynamics model to structured state spaces or hierarchical latent levels remains unexplored.
- **Late-Stage Regression Loss Inversion**: During the learning rate cooldown phase under AdamW optimization, the Smooth L1 loss exhibits an anomalous upward drift while speculative acceptance continues to climb, highlighting unresolved optimization quirks in latent metric geometry.
- **Static Speculative Drafting**: The current implementation utilizes static draft horizons (swept between 2 and 10 tokens); dynamic, uncertainty-aware variable-length drafting policies remain an open research avenue.

## Related Work & Insights
- **vs Belief State Transformer (BST)**: BST requires bidirectional prefix-suffix encoding and incurs $O(T^2)$ gradient memory complexity across dual transformers; NextLat preserves $O(Td)$ training cost and matches BST's theoretical guarantees while training over 3× faster.
- **vs Multi-Token Prediction (MTP) & Joint Token Prediction (JTP)**: MTP and JTP operate in discrete token space, demanding extra parameter heads and failing to guarantee belief state convergence when observability $k > d$; NextLat internalizes transition modeling in continuous latent space, unlocking variable-length drafting with zero parameter bloat.
- **vs LLM-JEPA**: LLM-JEPA requires curated paired data (e.g., text-to-code) to align embeddings; NextLat is fully self-supervised and natively integrates into general autoregressive pretraining pipelines.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant fusion of self-predictive RL principles with transformer sequence modeling under sound belief-state theory.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Thoroughly validated across world modeling, math reasoning, graph search, probing analysis, and 100B-token LM pretraining.
- Writing Quality: ⭐⭐⭐⭐⭐ Lucid exposition, intuitive historical framing, clear proofs, and informative empirical diagrams.
- Value: ⭐⭐⭐⭐⭐ Highly practical, drop-in training objective that sharpens latent representations and delivers immediate 3.3× speculative decoding inference gains.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2026\] Planning in 8 Tokens: A Compact Discrete Tokenizer for Latent World Model](../../CVPR2026/model_compression/planning_in_8_tokens_a_compact_discrete_tokenizer_for_latent_world_model.md)
- [\[NeurIPS 2026\] TriSpec: Ternary Speculative Decoding via Lightweight Proxy Verification](https://en.papernotes.org/NeurIPS2026/model_compression/trispec_ternary_speculative_decoding_via_lightweight_pr/)
- [\[NeurIPS 2026\] Compact SO(3) Equivariant Atomistic Foundation Models via Structural Pruning](https://en.papernotes.org/NeurIPS2026/model_compression/compact_so3_equivariant_atomistic_foundation_models_via_structural_pruning/)
- [\[NeurIPS 2026\] Training Transformers for KV Cache Compressibility](training_transformers_for_kv-cache_compressibility.md)
- [\[ECCV 2026\] Scaling Dense Prediction with Latent Decoding](https://en.papernotes.org/ECCV2026/model_compression/scaling_dense_prediction_with_latent_decoding/)

</div>

<!-- RELATED:END -->
