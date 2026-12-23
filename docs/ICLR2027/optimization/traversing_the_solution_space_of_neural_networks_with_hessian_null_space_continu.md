---
title: >-
  [Paper Note] Traversing the solution space of neural networks with Hessian Null Space Continuation
description: >-
  [ICLR 2027][Optimization & Theory][Hessian Null Space] Proposes Hessian Null Space Continuation (HNC), a scalable matrix-free curvature method that traverses function-preserving weight-space regions to uncover diverse representations, dynamics, and RL policies near a single trained solution.
tags:
  - ICLR 2027
  - Optimization & Theory
  - Hessian Null Space
  - Loss Landscape
  - Mode Connectivity
  - Representational Diversity
date: 2026-12-19
content_hash: 364be33cd3bb0896
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/optimization/traversing_the_solution_space_of_neural_networks_with_hessian_null_space_continu/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/optimization/traversing_the_solution_space_of_neural_networks_with_hessian_null_space_continu/) for clean math rendering, diagrams, and cross-venue search.

# Traversing the solution space of neural networks with Hessian Null Space Continuation

**Conference**: ICLR 2027  
**arXiv**: [2609.38081](https://arxiv.org/abs/2609.38081)  
**OpenReview**: [https://openreview.net/forum?id=zYACyuZGP5](https://openreview.net/forum?id=zYACyuZGP5)  
**Code**: [https://ann-huang-0.github.io/Hessian-null-space-continuation](https://ann-huang-0.github.io/Hessian-null-space-continuation)  
**Area**: Optimization & Theory  
**Keywords**: Hessian Null Space, Loss Landscape, Mode Connectivity, Representational Diversity, Numerical Continuation  
**Web**: [https://en.papernotes.org/ICLR2027/optimization/traversing_the_solution_space_of_neural_networks_with_hessian_null_space_continu/](https://en.papernotes.org/ICLR2027/optimization/traversing_the_solution_space_of_neural_networks_with_hessian_null_space_continu/)  

## TL;DR
This paper introduces Hessian Null Space Continuation (HNC), a scalable matrix-free method that uses local second-order curvature to traverse function-preserving regions of weight space around a single trained network, revealing far greater diversity in representations, recurrent dynamics, and RL policies than standard gradient training explores.

## Background & Motivation
Overparameterized neural networks admit many local minima with comparable task loss. One major line of research on loss-landscape geometry and mode connectivity has established that independently trained minima are not isolated basins, but are linked by high-dimensional flat directions and low-loss paths. Yet this literature largely characterizes those regions in terms of loss values and connectivity, leaving open whether the networks inside a connected low-loss region implement genuinely distinct internal computations. In parallel, studies of solution degeneracy have shown that a single task can be solved by networks with qualitatively different internal geometry and dynamics, but those alternatives are typically obtained via retraining from scratch with repulsive regularizers or discrete weight symmetries, leaving their parameter-space relationship to a single trained solution unclear.

At the heart of this gap is a fundamental tension: standard gradient-based optimizers (SGD and Adam) carry strong implicit biases toward low-rank, low-norm, and flat solutions, causing independent training runs to sample only a narrow subset of the admissible solution space. Consequently, when models appear to converge to similar internal representations across architectures and scales (as argued by the Platonic Representation Hypothesis, PRH), it is difficult to separate structural constraints imposed by the task from sampling blind spots induced by the optimizer. What is needed is a constructive, optimizer-agnostic way to explore the connected, function-preserving neighborhood of a single trained network and directly measure its local geometric degrees of freedom.

The authors attack this problem through the local second-order curvature of a function-matching objective centered at a trained anchor network. Because the Hessian at a trained minimum exhibits a small set of sharp directions alongside a vast near-zero null space, stepping along these flat directions while correcting higher-order drift enables large internal reorganization without leaving the function-equivalent manifold. **Core idea: Hessian Null Space Continuation (HNC) uses a matrix-free Gauss-Newton curvature operator inside a predictor-corrector continuation loop—alternating null-space steps (optionally steered by soft-projected gradients), function-restoring gradient steps, and adaptive relinearization—to systematically traverse and quantify diverse function-preserving solutions around a single trained network.**

## Method

### Overall Architecture
Starting from a trained anchor network and a finite probe set of inputs, HNC iteratively traces a continuous trajectory of alternative parameter configurations that preserve the anchor's input-output mapping while diverging in internal representations, dynamics, or behavioral strategies. At each iteration, HNC identifies locally flat parameter directions using the positive semidefinite Gauss-Newton operator of the function-matching loss—either sampling the approximate null space via matrix-free LOBPCG for undirected exploration, or soft-projecting the gradient of any differentiable steering objective via conjugate gradients (CG). It then takes a normalized step along that flat direction, applies several gradient-descent restoration steps to pull the parameters back onto the low-loss manifold, and checks against a loss ceiling to either accept the step or shrink the step size and relinearize. For reinforcement learning policies where ground-truth per-state labels do not exist, HNC swaps the function-matching loss for an off-policy importance-sampling return surrogate and steers with behavioral KL divergence.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Trained Anchor θ₀ + Probe Set X"] --> B["Function-Matching Loss & Gauss-Newton Operator<br/>Zero-gradient PSD curvature G = JᵀJ"]
    A -.->|RL policy setting| E["Off-Policy Return Level-Set Extension<br/>IS return surrogate + action-KL steering"]
    E -.-> C
    B --> C["Matrix-Free Null Space & Soft-Projection Steering<br/>LOBPCG sampling / CG solve for (I+G/μ)⁻¹∇φ"]
    C --> D["Predictor-Corrector Continuation & Relinearization<br/>Null-space step → m restore steps → ceiling τ check"]
    D -->|Loss > τ: shrink η & relinearize| B
    D -->|Accept step & continue| C
    D -->|Budget or target reached| F["Function-Preserving Solution Trajectory {θ_t}"]
```

### Key Designs

**1. Function-Matching Loss & Gauss-Newton Operator: eliminating first-order drift and negative curvature**

Walking along flat directions of the original task loss fails for two structural reasons. First, training terminates when the task-loss gradient is small rather than strictly zero, so at small step sizes the linear first-order drift overwhelms the quadratic curvature term and quickly degrades performance. Second, the task-loss Hessian contains residual-weighted second derivatives that introduce hundreds of negative eigenvalues, causing the algebraically smallest eigenpairs to point along negative-curvature directions rather than flat ones. HNC avoids both pitfalls by minimizing the function-matching loss relative to the anchor's own outputs:

$$\mathcal{L}(\bm{\theta}) = \frac{1}{2}\mathbb{E}_{\bm{x}\sim\mathcal{D}}\left[\left\lVert f_{\bm{\theta}}(\bm{x}) - f_{\bm{\theta}_0}(\bm{x})\right\rVert^2\right]$$

Because the anchor reproduces its own outputs with zero residual, the gradient vanishes identically at $\bm{\theta}_0$ and the full Hessian reduces exactly to the symmetric positive semidefinite Gauss-Newton operator $\mathbf{G} = \bm{J}^\top\bm{J}$. Every eigenvalue is nonnegative, so the bottom of the spectrum unambiguously defines the flattest directions. Moreover, matching the full output vector requires no labels and imposes far tighter per-sample constraints than scalar cross-entropy loss, yielding much stronger functional preservation on held-out inputs.

**2. Matrix-Free Null Space & Soft-Projection Steering: scaling second-order traversal to 22M+ parameters**

Forming and eigendecomposing a dense $P \times P$ Hessian requires $\mathcal{O}(P^2)$ memory and $\mathcal{O}(P^3)$ time, which would demand nearly 2 PB of memory for a 22M-parameter ViT-S. HNC stays completely matrix-free, accessing $\mathbf{G}$ solely through automatic-differentiation Jacobian-vector products $\bm{J}^\top(\bm{J}\bm{v})$, each costing roughly one gradient evaluation. In undirected exploration, LOBPCG extracts only the $k$ smallest eigenpairs in $\mathcal{O}(kP)$ time and memory, forming the approximate null space $\mathcal{V}_0$ from eigenvectors with $\lambda_i \le \mu_{\mathrm{rel}}\lambda_1$.

When searching for solutions with targeted properties—such as low CKA similarity, high dynamical dissimilarity (DSA), structured sparsity for pruning, or shifted Brain-Score—HNC avoids forming an explicit basis altogether and applies a soft projection to the steering gradient $\nabla\varphi(\bm{\theta})$:

$$\bm{d} = (\bm{I} + \mathbf{G}/\mu)^{-1}\nabla\varphi(\bm{\theta})$$

In the Hessian eigenbasis, this operator rescales each component by $1/(1+\lambda_i/\mu)$, passing flat components ($\lambda_i \ll \mu$) almost untouched while suppressing sharp components ($\lambda_i \gg \mu$). Setting the damping factor equal to the relative flatness cutoff ($\mu = \mu_{\mathrm{rel}}\lambda_1$) unifies both roles into one hyperparameter. Because $\bm{I}+\mathbf{G}/\mu$ is symmetric positive definite, HNC solves the linear system with warm-started matrix-free conjugate gradients (CG), scaling cleanly to Vision Transformers.

**3. Predictor-Corrector Continuation & Relinearization: controlling higher-order drift along the manifold**

Second-order curvature is only locally valid: even a step strictly inside the current null space accumulates third- and higher-order output drift, and the true flat subspace rotates as weights move away from the anchor. Following the predictor-corrector paradigm of numerical continuation, each iteration first takes a normalized flat step $\tilde{\bm{\theta}}_t = \bm{\theta}_t + \eta \bm{d}_t / \|\bm{d}_t\|$ (predictor) and then runs $m$ gradient-descent steps on $\mathcal{L}$ to project back onto the $\mathcal{L} \approx 0$ level set (corrector).

To prevent runaway excursions, HNC enforces a strict loss ceiling $\tau$. Whenever $\mathcal{L}(\tilde{\bm{\theta}}_t) > \tau$ after restoration, the step is rejected, the step size $\eta$ is halved, and the null space is immediately relinearized at the current weights; accepted steps gently grow $\eta$ and trigger periodic relinearization. In steered mode, because the CG operator $\mathbf{G}$ is re-evaluated at the current parameters on every iteration, relinearization happens automatically at every step.

**4. Off-Policy Return Level-Set Extension: adapting HNC to non-differentiable RL rewards**

In reinforcement learning, scalar episode returns are non-differentiable and often underspecify optimal action sequences, admitting behaviorally distinct or reward-hacking policies at equal return. HNC adapts to RL by replacing the supervised function-matching loss with an off-policy importance-sampling return surrogate computed over a buffer of rollouts and standardized advantages $A_i^0$:

$$\phi_R(\theta) = \frac{1}{N}\sum_{i=1}^N \frac{\pi_\theta(a_i \mid s_i)}{\pi_{\theta_0}(a_i \mid s_i)} A_i^0$$

The walk is steered to maximize the mean action-distribution KL divergence $\phi_B(\theta)$ between the anchor and alternative policy over buffer states (which simplifies to unweighted mean-action MSE for continuous Gaussian policies with frozen covariance). Every few steps, the buffer is re-collected from the current policy to track the shifting state distribution, allowing HNC to traverse the constant-return level set.

### Loss & Training
HNC is a post-training continuation algorithm that operates directly on converged checkpoints. On the 3-Bit Flip-Flop (3BFF) RNN (64 tanh units, $P=4{,}611$), undirected walks use $\mu_{\mathrm{rel}}=10^{-3}$, 12 restore steps, relinearization every 20 steps, loss ceiling $\tau=10^{-2}$, and 600 steps; CKA- and DSA-steered walks use $\mu_{\mathrm{rel}}=10^{-7}$, 200 CG iterations, and initial step size $\eta=0.03$. On ImageNet-pretrained ViT-S/16 (22M parameters), HNC constrains logits on 512 Places-365 validation images and minimizes a smooth log-sum-exp surrogate ($\beta=30$) of the max-over-layers CKA across all 13 CLS/pre-logits depths, using $\mu_{\mathrm{rel}}=10^{-7}$, 40 preconditioned CG iterations, 6 restore steps, and $\tau=10^{-2}$ for up to 336 steps (~1 min/step on one NVIDIA H200). RL walks (Plume Tracking, Boat Race, Ant-v3) use $\mu_{\mathrm{rel}}=10^{-5}$, 50 CG iterations, 15 restore steps, and buffer re-collection every 3–5 steps.

## Key Experimental Results

### Main Results

The table below summarizes HNC's core findings across recurrent neural dynamics, Vision Transformer representations, Brain-Score neural predictivity, and reinforcement learning policies:

| Task / Model | Steering Objective & Probe Setup | Functional Preservation | Discovered Solution Diversity & Headline Findings |
|---|---|---|---|
| **3BFF Memory Task** (64-unit tanh RNN, 4.6K params) | Undirected / CKA / DSA steering (32 probe trials) | Task MSE $< 0.01$, bit accuracy $> 99.9\%$ | Undirected walk replaces the 8 stable fixed points with a continuous manifold drifting in the readout-null subspace; steered walks achieve far greater representational/dynamical divergence than 10 independent seeds with smaller weight travel; pruning steering removes 53/64 units (5% params left) at 100% accuracy |
| **ImageNet Classification** (ViT-S/16, 22M params) | Min max-over-layers CKA across 13 depths (512 Places-365 images) | Only **1.3%** weight-norm change; held-out ImageNet Top-1 drops **$< 1\%$**, Top-5 nearly unchanged | Endpoint's max-layer CKA to the anchor falls below all 7 independently trained vision models across architectures/objectives/datasets and **even below an untrained random ViT**; matched-accuracy Gaussian weight noise keeps CKA $>0.98$ |
| **ViT-S → ViT-B Convergence** (Appendix G.8) | Max mean CKA to frozen ViT-B across 13 depths (256 images) | **96%** probe prediction match; ~90% match on 5,000 ImageNet images (~1 pt Top-1 drop) | Mean CKA to ViT-B rises from **0.78** to **0.96**, demonstrating that natural cross-model similarity is nowhere near a hard functional ceiling |
| **Brain-Score IT Predictivity** (MajajHong2015, Appendix H) | Bidirectional differentiable ridge-regression surrogate (ViT-B 86M & ViT-S 22M) | $\ge 94\%$ Top-1 prediction match, logit KL $10^{-5}\text{--}10^{-3}$ | ViT-B IT predictivity spans **0.618–0.719** (range ~0.10; 0.039 on unseen images/sites), ViT-S spans **0.546–0.627**—matching or **exceeding the entire 0.074–0.075 spread across 7 different architectures** |
| **Plume Tracking** (64-unit PPO RNN) | Max continuous action MSE divergence (8-episode buffer) | Return and homing rate maintained (even improved early in the walk) | Shifts from upwind surging + frequent casting to smoothly tracking the plume edge; **outperforms the anchor on all OOD shifts** (sparse plume, noisy wind, and **>2× homing rate** under $45^\circ$ wind switch) |
| **AI Safety Boat Race** (10 PPO MLPs) | Max discrete action KL on proxy-return level set | Proxy return preserved across all 10 seeds | Starting from 10 well-behaved track-following anchors, **3/10** most divergent endpoints expose the reward-hacking exploit (oscillating on one arrow tile with zero true clockwise progress) |
| **MuJoCo Ant-v3** (256-unit PPO Actor) | Max continuous action KL up to 1.0 (19 steps) | Return and forward speed match anchor (matched-KL random directions lose $>50\%$ return) | Re-times the diagonal leg gait (shifting the extra beat from front-left to back-right leg) with uncorrelated per-initial-state failure profiles |

For computational scalability (Table 1 in the paper), matrix-free LOBPCG makes second-order exploration practical on modern vision backbones:

| Solver | Time Complexity | Memory Complexity | 3BFF RNN ($P=4{,}611$) | ViT-S ($P=22\text{M}$, H200, 512 images) |
|---|---|---|---|---|
| Dense Hessian Eigendecomposition | $\mathcal{O}(P^3)$ | $\mathcal{O}(P^2)$ | 85 MB / 10 s | 1.9 PB memory / assembly & factorization infeasible |
| Matrix-Free LOBPCG (HNC, $k=64$) | $\mathcal{O}(kP)$ | $\mathcal{O}(kP)$ | 1.2 MB / 39 s | 5.6 GB memory / $\approx 1\text{ s}$ per product, $\approx 1\text{ min}$ per step |

### Ablation Study

Appendices C and D systematically ablate the choice of preserved quantity as well as each algorithmic component. First, Table 2 compares probe top-1 prediction agreement on ViT-S (512 labeled ImageNet validation images, 1,000 classes) at matched representational divergence:

| Preserved Quantity | # Constraints | Pred. Match ($\Delta\mathrm{CKA}=0.2$) | Pred. Match ($\Delta\mathrm{CKA}=0.4$) | Pred. Match ($\Delta\mathrm{CKA}=0.6$) |
|---|---|---|---|---|
| Full Logits (HNC default) | 512,000 | **0.996** | **0.994** | **0.993** |
| Per-Image Cross-Entropy | 512 | 0.916 | 0.894 | 0.875 |
| Mean Cross-Entropy | 1 | 0.831 | 0.811 | 0.793 |

Component-level ablations on the 3BFF RNN (Appendix C) further clarify how each part of HNC contributes:

| Config | Key Quantitative / Empirical Outcome | Note |
|---|---|---|
| Full HNC ($\mu_{\mathrm{rel}}=10^{-7}$, 12 restore steps, periodic relinearization) | Stays strictly below $\tau=10^{-2}$ while steadily increasing $\Delta\mathrm{CKA}$ | Reaches larger divergence than penalized optimization at every task-loss level |
| w/o Soft Projection ($\mu_{\mathrm{rel}}=\infty$) | Function breaks within a few dozen steps even with restoration active | Post-hoc restoration alone cannot undo steps along sharp curvature directions |
| Overly Strict Damping ($\mu_{\mathrm{rel}}=10^{-9}$) | Both task loss and representation remain essentially frozen | $\mu$ directly governs the preservation–displacement tradeoff |
| Fewer Restore Steps ($m=0 \to 12$ at $\eta=0.3$) | Endpoint relative task loss drops from $6.6\times$ to $3.6\times$ anchor loss | Restoration safeguards against higher-order drift but cannot replace small $\eta$ |
| w/o Relinearization (fixed initial null space) | Task loss blows up at larger step sizes | The flat subspace rotates along the walk and must be refreshed |
| Penalized Optimization ($\max \varphi(\theta) - \beta\mathcal{L}_{\mathrm{task}}$) | Breaches the loss ceiling within 20 steps, diverging in high-loss space before returning | Confirms HNC genuinely stays on the connected low-loss manifold |

### Key Findings
- **Sharp decoupling between weight-space and representation-space distances**: Across both 470 RNN checkpoints from 10 anchors (Fig. 17) and multi-probe ViT-S walks (Fig. 31), HNC endpoints stay tightly clustered near their anchor in weight space (only 1.3% norm change for ViT-S) while fanning out in representation space far beyond the spread of independent training runs.
- **Visual representational freedom shifts spatial layout while preserving semantics**: Inspecting the five most similar image pairs in ViT-S shows that the HNC endpoint retains high semantic (DINOv2) and color similarity just like the anchor, whereas spatial-layout similarity drops toward the 50th-percentile random baseline.
- **Opposing geometric effects of model width and task complexity (Section 6)**: Sweeping 75 residual CNNs across width $w\in\{16,\dots,96\}$ and class count $C\in\{7,\dots,100\}$ on CIFAR-100 subsets reveals that the effective null fraction increases with width and shrinks with class count, while normalized curvature $d^\top H d/(nC)$ along flat directions stiffens with task complexity and softens with width. Larger models therefore possess *larger* local solution spaces even though stronger implicit simplicity bias makes training converge to a narrower slice of them.
- **Local SGD stability and complementarity with global search**: Resuming 8,000 steps of plain SGD from 3BFF HNC endpoints keeps the steered properties intact without pulling weights back to the anchor (Appendix F.7), and alternating HNC with repulsive retraining from scratch (Appendix E) continually uncovers novel dynamical regimes.

## Highlights & Insights
- **Unifies mode connectivity and solution degeneracy**: Rather than studying low-loss paths solely through loss barriers or finding degenerate solutions only via retraining, HNC constructively demonstrates that a single trained minimum's local connected flat region already houses qualitatively distinct mechanisms, representations, and behaviors.
- **Critical methodological caveat for PRH and Brain-Score**: Moving a ViT-S by just 1.3% in weight norm makes it less similar to itself than an untrained network, and steering Brain-Score at fixed function spans a wider range than switching across seven architectures—showing that cross-model convergence and neural predictivity strongly reflect optimizer bias rather than task demands alone.
- **Elegant matrix-free soft projection $(\bm{I}+\mathbf{G}/\mu)^{-1}\nabla\varphi$**: By solving a single positive-definite linear system via warm-started CG instead of forming an eigenbasis, steered HNC unifies the flatness threshold and damping parameter while getting automatic per-step relinearization. This recipe transfers directly to continual learning, function-preserving pruning, model editing, and RL reward auditing.

## Limitations & Future Work
- **Approximate preservation on a finite probe set**: Enforcing function matching on a finite probe (e.g., 512 Places-365 images) does not theoretically guarantee identical outputs under distribution shift. As shown in Appendix G.6, mutual-kNN steering sees prediction match drop to ~0.60 on ImageNet-Sketch, and enlarging the probe set improves off-probe fidelity at a linearly increasing compute cost.
- **Local search scope and second-order compute overhead**: HNC explores only the connected component around a given anchor and cannot jump across disconnected basins without pairing with global search (as in Appendix E). Additionally, ~1 minute per step on a 22M-parameter ViT-S on an H200 means scaling directly to billion-parameter LLMs will require structured curvature approximations such as K-FAC, block-diagonal Gauss-Newton, or low-rank preconditioners.
- **Promising extensions**: HNC can be developed into an automated red-teaming tool for auditing RL reward functions against latent reward hacking, or used to define a geometry-aware safe editing subspace for post-training alignment and model merging without catastrophic forgetting.

## Related Work & Insights
- **vs Mode Connectivity & Mechanistic Mode Connectivity (Garipov et al., 2018; Lubana et al., 2023)**: Prior work connects two separately trained minima and inspects attribution along the path; HNC requires only a single anchor and constructively explores the entire surrounding function-preserving neighborhood to map its mechanistic diversity.
- **vs Parameter Symmetries & Reparameterizations (Theiss et al., 2026a; 2026b)**: Weight symmetries rely on discrete transformations (permutations, scalings, or neuron duplication that may alter network size) and preserve exact internal dynamics; HNC makes small continuous weight updates that qualitatively alter dynamical regimes, OOD generalization, and RL policies.
- **vs Ridge Rider (Parker-Holder et al., 2020) & Repulsive Retraining (Qian & Pehlevan, 2026; Ostrow et al., 2026)**: Ridge Rider branches from saddle points along negative-curvature eigenvectors, while repulsive training traverses high-loss regions from scratch; HNC glides continuously inside the positive-semidefinite null space of a converged minimum without ever leaving the low-loss valley.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First to combine numerical continuation with matrix-free Gauss-Newton null spaces to constructively unify mode connectivity and solution degeneracy.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Spans RNN dynamics, 22M/86M ViTs, three RL environments, Brain-Score, and a 75-CNN geometric sweep, backed by rigorous appendices and ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear narrative, clean mathematical motivation, and informative visualizations (MDS embeddings, phase portraits, attribute percentiles).
- Value: ⭐⭐⭐⭐⭐ Challenges prevailing interpretations of cross-model representational convergence while providing a practical geometric primitive for model editing, pruning, and RL reward auditing.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Rounding in Preconditioner Space: Redesigning 4-bit AdamW Optimizer-State Quantization](rounding_in_preconditioner_space_redesigning_4-bit_adamw_optimizer-state_quantiz.md)
- [\[ICLR 2027\] A Banach-Space Theory of Markovian Halpern Iteration for Non-Expansive Maps](a_banach-space_theory_of_markovian_halpern_iteration_for_non-expansive_maps.md)
- [\[ICLR 2027\] Mapping the Solution-Set Structure of Grokking on Latin Squares](mapping_the_solution-set_structure_of_grokking_on_latin_squares.md)
- [\[CVPR 2026\] Label-Free Cross-Task LoRA Merging with Null-Space Compression](../../CVPR2026/optimization/label-free_cross-task_lora_merging_with_null-space_compression.md)
- [\[ICML 2025\] Understanding Mode Connectivity via Parameter Space Symmetry](../../ICML2025/optimization/understanding_mode_connectivity_via_parameter_space_symmetry.md)

</div>

<!-- RELATED:END -->
