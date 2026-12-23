---
title: >-
  [Paper Note] Efficient Long-Horizon Learning for Learned Optimization
description: >-
  [ICLR 2027][Optimization & Theory][Learned Optimization] ELO combines a progress-based resume buffer with decoupled progressive expert supervision so learned optimizers meta-trained in under 7 H100 GPU-hours outperform AdamW and Muon on ImageNet-1K and GPT-2 pretraining.
tags:
  - ICLR 2027
  - Optimization & Theory
  - Learned Optimization
  - Long-Horizon Meta-Training
  - Persistent Evolution Strategies
date: 2026-12-19
content_hash: f464d26372039b91
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/optimization/efficient_long-horizon_learning_for_learned_optimization/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/optimization/efficient_long-horizon_learning_for_learned_optimization/) for clean math rendering, diagrams, and cross-venue search.

# Efficient Long-Horizon Learning for Learned Optimization

**Conference**: ICLR 2027  
**arXiv**: [2607.06772](https://arxiv.org/abs/2607.06772)  
**OpenReview**: [https://openreview.net/forum?id=xLkfjG1wVy](https://openreview.net/forum?id=xLkfjG1wVy)  
**Code**: [https://github.com/xiaol827/ELO](https://github.com/xiaol827/ELO)  
**Area**: Optimization & Theory  
**Keywords**: Learned Optimization, Long-Horizon Meta-Training, Resume Buffer, Progressive Expert Supervision, Persistent Evolution Strategies  
**Web**: [https://en.papernotes.org/ICLR2027/optimization/efficient_long-horizon_learning_for_learned_optimization/](https://en.papernotes.org/ICLR2027/optimization/efficient_long-horizon_learning_for_learned_optimization/)  

## TL;DR
This paper introduces Efficient Long-hOrizon (ELO) learning, a meta-training algorithm for learned optimizers that pairs a progress-based resume buffer with decoupled progressive expert supervision, enabling learned optimizers trained in under 7 H100 GPU-hours to outperform well-tuned AdamW and Muon on ImageNet-1K classification and GPT-2 language pretraining.

## Background & Motivation
Learned optimizers (LOs) replace hand-designed update rules such as AdamW and Muon with compact neural networks meta-learned across a distribution of training tasks. Recent research has steadily improved LO architectures and inductive biases—from per-parameter MLPs (`small_fc`) to matrix-orthogonalizing `Celo2` using Newton-Schulz iterations, nominal descent terms, and $\mu$P parameterizations. Yet despite these architectural advances, existing meta-training pipelines still struggle to scale efficiently to long optimization horizons, and the resulting LOs frequently trail strong hand-designed optimizers on realistic workloads.

The underlying bottleneck lies in how standard horizon sampling schemes (log-uniform or curriculum schedules) always reset every inner optimization problem to a random initialization. Because per-step update errors compound along an inner trajectory, early unroll steps exhibit cleaner meta-gradients and are mastered quickly, whereas later steps are far more susceptible to divergence and saturation. Repeatedly restarting from scratch therefore wastes a large share of meta-training compute on already-learned early regimes while leaving long-horizon failure regimes under-trained. Conversely, exposing an immature LO directly to long-horizon states triggers severe error accumulation, noisy meta-gradients, and outright training collapse.

To resolve this tension between compute allocation and stability, the authors redirect compute to failure-prone trajectory points while anchoring early meta-training to a reliable hand-designed expert. **Core idea: combine a resume buffer that restarts inner unrolls from peak-progress checkpoints with progressive expert supervision that blends trajectories and decouples direction from magnitude imitation, smoothly annealing into pure task-driven optimization.**

## Method

### Overall Architecture
ELO operates within a truncated Persistent Evolution Strategies (PES) meta-training loop. At the start of each outer step $t$, the algorithm either resumes an inner optimization trajectory from a stored checkpoint in the resume buffer with probability $P_{\mathcal{B}}$ or starts from a fresh random initialization. Throughout the unroll, both an expert optimizer and the LO compute candidate updates that are linearly blended according to a schedule $\alpha_t$, while the meta-loss smoothly interpolates between a decoupled imitation objective and the inner task loss. After each unroll finishes, the step achieving the largest cumulative loss drop is pushed back into the buffer together with its full PES state, and PES estimates the meta-gradient to update the LO parameters.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Outer Step t<br/>Sample start with prob P_B"] -->|resume| B["Resume Buffer<br/>Load peak-progress state & PES state"]
    A -->|restart| C["Randomly Initialize Inner State"]
    B --> D["Progressive Trajectory Fusion<br/>Blend expert & LO updates by α_t"]
    C --> D
    D --> E["Decoupled Imitation & Matched Expert<br/>Combine dir+mag imitation with task loss"]
    E --> F["Push Peak-Progress Checkpoint<br/>Update LO via Unbiased PES"]
```

### Key Designs

**1. Resume Buffer: Reallocating Meta-Training Compute to Long-Horizon Failure Regimes**

Because update errors propagate and compound across inner steps ($\theta_m - \theta_m^\star \approx \sum_{n=0}^{m-1} C_{n,m}\epsilon_n$), inner trajectories tend to descend smoothly at first and then diverge or plateau. During each unroll of length $N$ starting at step $K$, ELO tracks one-step task loss improvements $\Delta_n^\ell = \mathcal{L}_{n-1}^{\text{task}} - \mathcal{L}_n^{\text{task}}$ and accumulates a running progress score $V_n = \mathcal{L}_K^{\text{task}} - \mathcal{L}_n^{\text{task}}$. Once the unroll ends, ELO selects the step with the highest progress score, $n^\star = \arg\max_n V_n$—the lowest loss achieved right before divergence or saturation—and pushes $(n^\star, s_{n^\star})$ into the buffer $\mathcal{B}$.

When a new unroll begins, ELO samples a checkpoint uniformly from $\mathcal{B}$ with probability $P_{\mathcal{B}}$ (whenever $\mathcal{B}$ is non-empty) and otherwise falls back to random initialization. Keeping the buffer capacity at $C=1$ by default maintains simplicity and avoids stale states. Crucially, because the buffer preserves the full PES perturbation accumulator alongside the inner optimizee state, Corollary A.2 proves that PES meta-gradients estimated from resumed trajectories remain unbiased on quadratic objectives. Without changing the base unroll range $[100, 2000]$, raising $P_{\mathcal{B}}$ from $0.1$ to $0.9$ extends the maximum inner step reached during meta-training from $5{,}153$ to $91{,}221$.

**2. Progressive Trajectory Fusion: Stabilizing Long-Horizon Unrolls via Expert Blending**

Relying on an aggressive resume buffer alone destabilizes early meta-training: an untrained LO pushed repeatedly into late-stage states accumulates errors rapidly, inflating meta-gradient norms, degrading the signal-to-noise ratio of PES loss differences, and causing collapse. To keep inner rollouts well-behaved, ELO computes candidate updates from both an expert optimizer $\mathcal{E}$ and the LO $\mathcal{O}$ at every inner step and interpolates their next parameter states via a linear schedule $\alpha_t = t / (T - 1)$:

$$\theta_{n+1} = (1 - \alpha_t)\theta_{n+1}^{\mathcal{E}} + \alpha_t\theta_{n+1}^{\mathcal{O}}$$

Early in meta-training ($\alpha_t \approx 0$), the inner trajectory stays anchored to the expert's stable path. As the LO improves over outer steps, $\alpha_t$ gradually increases to $1$, transferring full trajectory control to the LO so it learns to sustain long-horizon optimization on its own.

**3. Decoupled Imitation Objective and Architecture-Matched Experts: Aligning Direction Before Surpassing the Expert**

Pure trajectory fusion creates a cold-start issue: when $\alpha_t = 0$, inner states follow the expert exclusively, leaving task-loss meta-gradients uninformative for the LO. Regressing directly onto expert updates with MSE couples directional error and step-size magnitude error. ELO instead separates cosine directional alignment from $L_2$ magnitude matching using a weight $\lambda$, and anneals this imitation loss into the inner task loss under the same schedule $\alpha_t$:

$$\mathcal{L}_n^{\mathrm{imt}} = \lambda \left(1 - \frac{\Delta\theta_n^{\mathcal{E}} \cdot \Delta\theta_n^{\mathcal{O}}}{\|\Delta\theta_n^{\mathcal{E}}\|_2 \|\Delta\theta_n^{\mathcal{O}}\|_2}\right) + (1 - \lambda)\left|\|\Delta\theta_n^{\mathcal{E}}\|_2 - \|\Delta\theta_n^{\mathcal{O}}\|_2\right|$$

$$\mathcal{L}_n^{\mathrm{meta}} = (1 - \alpha_t)\mathcal{L}_n^{\mathrm{imt}} + \alpha_t\mathcal{L}_n^{\mathrm{task}}$$

Sweeps show that prioritizing direction ($\lambda = 0.7$) outperforms both magnitude-heavy weightings and coupled MSE, confirming that matching update direction matters more than matching exact scale. Equally important is matching the expert to the LO's inductive bias: Adam/AdamW is the strongest expert for the element-wise `small_fc`, whereas Muon is the best expert for matrix-based `Celo2` (which applies 5-step Newton-Schulz orthonormalization). Once $\alpha_t$ reaches $1$, imitation vanishes completely and pure task optimization allows the LO to discover rules that surpass the expert.

### Loss & Training
All LOs are meta-trained on four tiny $8\times 8$ image classification benchmarks (MNIST, Fashion-MNIST, CIFAR-10, and SVHN) with a single-layer width-32 MLP as the optimizee. Meta-training runs for 100K outer steps with batch size 64 using AdamW (cosine LR searched over $\{10^{-3}, 3\times 10^{-4}, 10^{-4}\}$, weight decay $10^{-4}$) and task augmentation over $[0.001, 1000]$. Meta-gradients are estimated via antithetic PES with truncation length $R=50$. ELO samples base unroll lengths uniformly from $[100, 2000]$ with default $\lambda=0.7$, $P_{\mathcal{B}}=0.8$, and $C=1$. Every ELO baseline completes meta-training in under 7 hours on a single H100 GPU.

## Key Experimental Results

### Main Results
For realistic vision pretraining, the authors train ResNet-50 and ViT-B/16 from scratch on $224\times 224$ ImageNet-1K (50K steps, batch size 2048, cosine LR schedule, mean $\pm$ std over 3 seeds). Despite being meta-trained only on tiny $8\times 8$ MLPs, ELO-trained LOs substantially outperform their base LOs across all validation sets, and `ELO-Celo2` achieves the highest accuracy in every column.

| Method | ResNet-50 IN-1K | ResNet-50 IN-ReaL | ResNet-50 IN-V2 | ViT-B/16 IN-1K | ViT-B/16 IN-ReaL | ViT-B/16 IN-V2 | 6-Col Avg. |
|--------|-----------------|-------------------|-----------------|----------------|------------------|----------------|------------|
| AdamW | 75.81±0.07 | 82.17±0.02 | 63.39±0.15 | 74.03±0.11 | 80.72±0.18 | 61.30±0.27 | 72.90 |
| `small_fc` | 65.31±0.10 | 73.66±0.03 | 53.51±0.11 | 32.10±0.94 | 37.09±1.10 | 25.69±0.88 | 47.89 |
| `CL-small_fc` | 71.91±0.30 | 79.23±0.26 | 59.58±0.30 | 67.65±0.22 | 74.88±0.16 | 54.73±0.27 | 68.00 |
| `Celo2` | 75.76±0.11 | 82.34±0.07 | 63.39±0.27 | 75.86±0.05 | 81.74±0.05 | 62.76±0.09 | 73.64 |
| `ELO-small_fc` (Ours) | 74.08±0.16 | 81.13±0.12 | 62.10±0.30 | 75.15±0.07 | 81.69±0.05 | 62.08±0.10 | 72.70 |
| `ELO-Celo2` (Ours) | **76.11±0.09** | **82.70±0.02** | **64.03±0.39** | **76.42±0.28** | **82.26±0.31** | **63.89±0.32** | **74.24** |

On out-of-distribution language model pretraining over FineWeb, the authors evaluate GPT-2 (30M for 0.6B tokens; 124M for 2.5B tokens) and GPT-3 (1.3B for ~10B tokens). At both GPT-2 scales, `ELO-small_fc` and `ELO-Celo2` markedly outperform their base LOs, and `ELO-Celo2` achieves the lowest validation loss overall—surpassing both tuned AdamW and Muon. On GPT-3 (1.3B), `ELO-Celo2` continues to generalize much better than base `Celo2` and AdamW, trailing only Muon.

### Ablation Study
The table below summarizes single-H100 wall-clock meta-training costs over 100K outer steps (Table 2) alongside the core component ablations from Figures 4, 7, and 8.

| Config | LO Arch. | Median (s/step) | Total Wall-Time | Relative Overhead | Key Behavior / Note |
|--------|----------|-----------------|-----------------|-------------------|---------------------|
| `small_fc` | `small_fc` | 0.116 | 3h14m | – | Random-restart baseline; weak long-horizon transfer (47.89 avg.) |
| `CL-small_fc` | `small_fc` | 0.122 | 3h23m | +4.6% | Curriculum + alternating offline imitation; improves to 68.00 avg. |
| `ELO-small_fc` | `small_fc` | 0.158 | 4h23m | +35.6% | Full ELO; jumps +24.81 pts to 72.70 avg., near AdamW |
| `Celo2` | `Celo2` | 0.187 | 5h11m | – | Matrix-orthogonalizing LO baseline (73.64 avg.) |
| `ELO-Celo2` | `Celo2` | 0.231 | 6h25m | +23.8% | Full ELO; best overall accuracy (74.24 avg.) |
| `ELO-small_fc-B` | `small_fc` | – | – | – | Buffer only; high meta-gradient norms, low PES SNR, and collapse |
| `ELO-small_fc-E` | `small_fc` | – | – | – | Expert supervision only; stable, but trails full ELO at late steps |

### Key Findings
- **Buffer and expert supervision are synergistic**: Using an aggressive resume buffer alone destabilizes meta-training with noisy PES gradients; progressive expert supervision restores stability and lifts performance, while combining both preserves stability and widens the gain at later downstream steps.
- **Expert choice must match LO architecture**: On GPT-2 (30M), AdamW works best as the expert for element-wise `small_fc`, whereas Muon works best for matrix-based `Celo2`, reflecting that an LO can only effectively imitate update structures its architecture can represent.
- **Directional alignment outweighs exact scale matching**: Sweeping $\lambda \in \{0.1, \ldots, 0.9\}$ peaks at $\lambda = 0.7$ (70% direction, 30% magnitude), and decoupling outperforms standard MSE regression on GPT-2 (30M).
- **Resume probability trades off small-scale vs. long-horizon transfer**: On the small ImageNet-1K $32\times 32$ meta-evaluation MLP, $P_{\mathcal{B}}=0.1$ yields the lowest validation loss, whereas on realistic GPT-2 (124M, 2.5B tokens) pretraining, $P_{\mathcal{B}}=0.8$ delivers the best validation loss.
- **LOs benefit from stronger data augmentation on vision tasks**: On ImageNet-1K ViT-B/16, LOs overfit under AdamW-tuned medium augmentation (4 random operations) and reach peak accuracy under stronger augmentation (6 operations from >20), whereas AdamW degrades under the stronger setting.

## Highlights & Insights
- **Targeting the exact brink of long-horizon failure**: Instead of storing random or fixed-interval snapshots, the resume buffer saves the peak-progress step $n^\star$ right before loss diverges or saturates, focusing meta-training compute directly on the regimes where LOs fail.
- **Preserving PES unbiasedness across resumed rollouts**: Storing the PES perturbation accumulator alongside the optimizee state ensures resumed particles retain the theoretical unbiasedness of PES-A on quadratic objectives, avoiding hidden gradient bias.
- **Coupled trajectory and objective annealing**: Annealing both forward trajectory blending and the decoupled imitation loss under the same schedule $\alpha_t$ solves the early-stage zero-gradient issue while allowing the LO to surpass the expert once $\alpha_t \to 1$. This recipe transfers naturally to long-horizon policy distillation, learned PDE solvers, and learned samplers.

## Limitations & Future Work
- **Small-scale meta-training limits cross-scale transfer**: Meta-training on only four $8\times 8$ single-layer MLP tasks still leaves a cross-scale generalization gap at GPT-3 (1.3B) compared to Muon; combining ELO with $\mu$P or CompleteP parameterizations is a promising next step.
- **Implementation overhead on tiny tasks**: In JAX, extra data movement across nested functions adds +35.6% wall-clock overhead for `ELO-small_fc` (+23.8% for `ELO-Celo2`) because tiny tasks are CPU/memory-bound; relative overhead should shrink substantially as meta-training task scale grows.
- **Fixed buffer heuristics and plot-only LM numbers**: The current design uses a single-slot buffer ($C=1$) and fixed $P_{\mathcal{B}}$ rather than adaptive scheduling; additionally, FineWeb language modeling results are reported as curves (Figure 5) without an accompanying table of exact final validation losses.

## Related Work & Insights
- **vs `CL-small_fc` (Chen et al., 2020)**: Both use behavior cloning from an expert to stabilize LO meta-training, but `CL-small_fc` relies on curriculum unroll lengths with alternating offline imitation and no state buffer. ELO integrates decoupled imitation directly into the meta-loss with trajectory fusion and adds a resume buffer, improving the 6-column ImageNet average by +4.70 points over `CL-small_fc`.
- **vs `Celo2` (Moudgil et al., 2026)**: `Celo2` advances LO architecture via Newton-Schulz matrix orthogonalization, whereas ELO improves the meta-training algorithm itself; combining them (`ELO-Celo2`) yields consistent gains on both vision and language pretraining.
- **vs RL Experience Replay (DQN / PER)**: Standard RL replay buffers store past transition tuples to decorrelate updates, whereas ELO's resume buffer stores inner optimization checkpoints and PES states to chain short unrolls into deep long-horizon trajectories.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Cleanly pairs a failure-aware resume buffer with decoupled progressive expert supervision, backed by an unbiasedness proof for resumed PES gradients.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Strong transfer evidence across ImageNet-1K (ResNet-50, ViT-B/16) and FineWeb (GPT-2 30M/124M, GPT-3 1.3B) with thorough component, expert, hyperparameter, and runtime ablations, though exact LM loss numbers are omitted from tables.
- Writing Quality: ⭐⭐⭐⭐☆ Clear motivation, crisp algorithm presentation, and well-structured ablation analyses.
- Value: ⭐⭐⭐⭐⭐ Demonstrates that <7 H100 GPU-hours of meta-training can produce learned optimizers competitive with or superior to AdamW and Muon on practical vision and medium-scale LM pretraining.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] A Schrödinger Eigenfunction Method for Long-Horizon Stochastic Optimal Control](../../ICLR2026/optimization/a_schrödinger_eigenfunction_method_for_long-horizon_stochastic_optimal_control.md)
- [\[ICLR 2027\] DCEmbed: Scalable Optimization over Neural Surrogates](dcembed_scalable_optimization_over_neural_surrogates.md)
- [\[ICLR 2027\] Optimality in Decentralized Optimization under Bandwidth Constraints](optimality_in_decentralized_optimization_under_bandwidth_constraints.md)
- [\[ICLR 2027\] Stochastic Non-Smooth Convex Optimization with Unbounded Gradients](stochastic_non-smooth_convex_optimization_with_unbounded_gradients.md)
- [\[ICLR 2027\] Equivariance Breaks the Learning Rate](equivariance_breaks_the_learning_rate.md)

</div>

<!-- RELATED:END -->
