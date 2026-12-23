---
title: >-
  [Paper Note] Intelligence from Learnable Novelty
description: >-
  [ICLR 2027][Learning Theory][Learnable Novelty] A closed-form, differentiable reservoir estimator of epiplexity that unifies emergent computation, unsupervised MNIST abstraction, and intrinsic RL exploration.
tags:
  - ICLR 2027
  - Learning Theory
  - Learnable Novelty
  - Epiplexity
  - Reservoir Computing
date: 2026-12-19
content_hash: afe74352d822a484
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/learning_theory/intelligence_from_learnable_novelty/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/learning_theory/intelligence_from_learnable_novelty/) for clean math rendering, diagrams, and cross-venue search.

# Intelligence from Learnable Novelty

**Conference**: ICLR 2027  
**arXiv**: [2607.18433](https://arxiv.org/abs/2607.18433)  
**OpenReview**: [https://openreview.net/forum?id=gXNJmkvOLi](https://openreview.net/forum?id=gXNJmkvOLi)  
**Code**: [https://github.com/Zhangyanbo/learnable-novelty](https://github.com/Zhangyanbo/learnable-novelty)  
**Area**: Learning Theory  
**Keywords**: Learnable Novelty, Epiplexity, Minimum Description Length, Reservoir Computing, Neural Cellular Automata  
**Web**: [https://en.papernotes.org/ICLR2027/learning_theory/intelligence_from_learnable_novelty/](https://en.papernotes.org/ICLR2027/learning_theory/intelligence_from_learnable_novelty/)  

## TL;DR
This paper turns epiplexity into a closed-form, differentiable optimization objective ("learnable novelty") using a frozen random reservoir and ridge regression, demonstrating that maximizing this single scalar unifies Turing-complete dynamics (ranking Rule 110 first and growing solitons in NCAs), unsupervised MNIST representation clustering (0.89 linear-probe accuracy), and intrinsic RL exploration (improving over task baselines in 9 of 10 environments without collapse).

## Background & Motivation
Intelligence manifests under seemingly unrelated names across disciplines: data compression in statistics and machine learning, universal computation in dynamical systems, and open-ended adaptive behavior in embodied agents. When turned into optimization objectives, the two dominant intrinsic drives fail in exact mirror image. Novelty search maximizes surprise and becomes transfixed by a noisy television screen—unpredictable forever yet devoid of learnable structure—while the free-energy principle minimizes surprise and retreats into a dark room where nothing happens at all.

Both pathologies stem from the same conceptual conflation. Under prequential coding, the cumulative surprise $L$ paid by a compute-bounded observer over a data stream equals its minimum description length (MDL), which splits into two distinct parts: the program length $|M|$ of the best model the learner can fit, and the irreducible noise residual that no model within its budget can compress. Novelty search maximizes the sum and is hijacked by the residual; the free-energy principle minimizes the sum and discards learnable structure alongside noise. Finzi et al. (2026) recently formalized the learnable model length $|M_\phi^*|$ as epiplexity, but evaluating it required training a full neural network for every system scored—making it expensive, opaque to gradients, and usable only as a static measurement rather than an optimization objective.

This paper recognizes that the definition of epiplexity does not prescribe a particular learner architecture, only a bounded learning capacity. Instantiating the bounded observer as a frozen, randomly initialized nonlinear reservoir concentrates all learnable capacity into a single linear readout whose ridge-regression optimum is closed-form, deterministic, and differentiable. **Core idea: reinterpret epiplexity as learnable novelty and estimate it via a frozen edge-of-chaos reservoir paired with a differentiable ridge-regression spectral description length, turning a static information measure into a unified objective for dynamics, representation learning, and exploration.**

## Method

### Overall Architecture
The pipeline forms a closed loop from an observed system through a frozen bounded observer to a single scalar score $S^\phi$ that reshapes the system. Input-target pairs $(X, Y)$—whether dynamical states and future windows, images and encoder codes, or RL observation trajectories—first pass through a geometry-matched random reservoir pinned to the edge of chaos via pre-activation normalization. A standardized, numerically stable closed-form ridge solver (augmented QR factorization in batch mode, recursive least squares online) then fits the linear readout $W_\lambda$, and a log-determinant spectral description length condenses $W_\lambda$ into $S^\phi$. When the data generator is differentiable (NCAs or image encoders), gradients backpropagate directly through the QR solve and SVD to update system parameters; when the environment is non-differentiable (RL), the per-step marginal increment $S^\phi_t - S^\phi_{t-1}$ serves as a dense intrinsic reward for PPO.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input-Target Pairs (X, Y)<br/>Dynamics / Image Codes / RL Trajectories"] --> B["Edge-of-Chaos Frozen Reservoir<br/>Geometry-Matched Map + Pre-Act Norm"]
    B --> C["Closed-Form Differentiable Ridge Solve<br/>Feature Norm + Batch QR / Online RLS"]
    C --> D["Spectral Description Length Estimator<br/>Singular-Value Log-Det Score S^phi"]
    D -->|Differentiable System: Gradient Ascent| E["Unified Three-Domain Optimization<br/>NCA Solitons / Unsupervised MNIST"]
    D -->|Non-Differentiable Env: Step Increment| F["Unified Three-Domain Optimization<br/>Intrinsic PPO Exploration Bonus"]
```

### Key Designs

**1. Edge-of-Chaos Frozen Reservoir: Keeping untrained random features expressive across depths**

Eliminating inner-loop neural training requires freezing the observer $\phi$ at initialization, yet plain random feedforward networks behave poorly under $O(1)$ inputs. Their pre-activations have small standard deviations, pushing ELU units near the origin where they act almost linearly, while the per-layer perturbation multiplier $\chi = \mathbb{E}[\|\delta h^{(\ell+1)}\| / \|\delta h^{(\ell)}\|]$ remains trapped in the ordered phase ($\chi \approx 0.55\text{--}0.75$), causing signals and gradients to decay exponentially with depth.

The authors resolve this with a single rule: normalize pre-activations across the feature (channel) axis to zero mean and unit variance immediately before every nonlinearity. This pins $\chi \approx 1$ at the edge of chaos regardless of network depth, input scale, or architecture (MLP, 1D-CNN, or 2D-CNN). The reservoir topology is matched to the data geometry—circular 1D convolutions for cellular automata and 4-layer random MLPs for continuous flows, flattened MNIST images, and RL trajectories—yielding a fixed, bounded observer with stable nonlinear sensitivity.

**2. Closed-Form Differentiable Ridge Solve: Compressing MDL search into a well-conditioned operator**

Directly minimizing the MDL sum of Gaussian residual error and spectral log-determinant complexity admits no closed-form solution, requiring an iterative inner loop that slows scoring and obstructs gradient flow. Using the small-norm Taylor approximation $\log_2 \det(I_m + \eta W W^\top) \approx \eta \|W\|_F^2 / \ln 2$, the authors replace the exact optimization with ridge regression controlled by $\lambda$. Reservoir features are standardized per column and scaled by $1/\sqrt{m}$ for width invariance, whereas targets are centered and divided by a fixed measurement scale $u_Y$ rather than their empirical standard deviation so that target magnitude still carries bits of information.

Because low-epiplexity regimes produce nearly collinear features, solving normal equations $\tilde{H}^\top \tilde{H}$ squares the condition number and corrupts single-precision gradients. In batch mode, the method never forms the Gram matrix; instead it solves the augmented least-squares system $\tilde{H}_{\mathrm{aug}} = [\tilde{H}; \sqrt{\lambda} I_m]$ via reduced QR factorization and triangular back-substitution. This preserves full column rank, reduces conditioning to its square root, and remains fully differentiable through automatic differentiation. Appendix D verifies that while exact iterative MDL minimization extracts 1 to 2.3 times more bits, its ranking across all 88 elementary cellular automata matches the closed-form ridge readout almost identically (Spearman $\rho = 0.997$). For online RL, covariance-form recursive least squares (RLS) updates the readout via Sherman-Morrison rank-1 steps in $O(m^2)$ time per timestep.

**3. Spectral Description Length Estimator: Pricing independent learnable directions via log-det**

Using a raw Frobenius norm to measure model complexity would allow a system to game the score by simply rescaling outputs or duplicating redundant directions. Instead, the closed-form readout $W_\lambda$ is evaluated by its spectral description length (equivalently derived in Appendix C by marginalizing an isotropic Wishart precision prior over a matrix-Gaussian readout):

$$
S^{\phi}(Y \mid X) = \frac{1}{2}\log_{2}\det\!\big(I_{m}+\eta\,W_{\lambda}W_{\lambda}^{\top}\big) = \frac{1}{2}\sum_{i}\log_{2}\!\big(1+\eta\,s_{i}(W_{\lambda})^{2}\big)
$$

where $s_i(W_\lambda)$ are the singular values of $W_\lambda$ and $\eta$ is a resolution parameter. Scaling an existing direction adds only logarithmic bits, and collinear directions collapse onto the same singular value without adding independent capacity. Consequently, $S^\phi$ rewards systems only for generating new, mutually independent structures recoverable by the bounded observer. A dark room yields $W_\lambda = 0$ ($S^\phi = 0$), and a noisy TV produces uncorrelated pairs that ridge regularization shrinks toward zero, neutralizing both classical failure modes by construction.

**4. Unified Three-Domain Optimization: Dynamics, unsupervised abstraction, and intrinsic RL reward**

The exact same scalar estimator drives intelligence across three distinct substrates. For 1D two-channel neural cellular automata (NCAs) on a width-64 ring, each batch undergoes 32 gradient-free burn-in steps plus Gaussian noise ($\sigma = 0.1$) to escape spatially uniform zero-gradient fixed points, followed by a differentiable $\tau = 8$ rollout maximized directly via gradient ascent on $S^\phi(Y_\theta(X,\tau) \mid X)$. For unsupervised representation learning on MNIST, a trainable MLP maps images to 64D unit-norm codes $z = E_\theta(x)$ scored under strong ridge regularization ($\lambda = 3, \eta = 30$); this tight bound acts like an implicit information bottleneck, filtering out background redundancy and favoring functions smooth along the data manifold so digit classes separate without labels. For reinforcement learning, standardized observations $o_t$ are mapped to stacked future windows $(o_{t+1}, \dots, o_{t+\tau})$ through a narrow reservoir (width 32, preventing the observer from fitting chaotic trajectories), and the telescoping marginal increment $S^\phi_t - S^\phi_{t-1}$ is added to the task reward with a calibrated weight $\beta$ to guide PPO exploration.

### Loss & Training
- **Inverse NCA design**: Batch size 2048, residual or direct site-wise unit-norm update, AdamW with cosine annealing ($\text{lr}=1\times 10^{-4}$), $S^\phi$ scaled by $1/100$, gradient clip 0.5, 2,000 steps; 4-layer 256-channel circular 1D-CNN reservoir ($\lambda=0.3, \eta=1$).
- **Unsupervised MNIST encoder**: 3-hidden-layer MLP (64-128-256) outputting 64D unit-norm codes, batch size 128, AdamW with cosine annealing for 500 steps; 4-layer width-2048 random MLP reservoir ($\lambda=3, \eta=30$).
- **RL policy optimization**: PPO via Stable-Baselines3 (8 parallel envs, rollout 1024, minibatch 256, $\gamma=0.999$, GAE $\lambda=0.98$, $\text{lr}=3\times 10^{-4}$, 600,000 steps, 10 seeds); 4-layer width-32 random MLP reservoir ($\lambda=0.3, \eta=1$), with $\beta$ calibrated so the episode-level bonus equals $0.1\times$ random-policy task return scale.

## Key Experimental Results

### Main Results
Across 10 RL environments spanning sparse/deceptive classic control, MuJoCo/Box2D locomotion, sparse navigation, and dense-reward control (mean $\pm$ std over 10 seeds at 600,000 steps), `Task + epiplexity` improves over the task-reward baseline on 9 of 10 tasks and never collapses. By contrast, an identically calibrated state-magnitude control (`Task + magnitude`) collapses severely on Hopper and LunarLander.

| Task (Category) | Task reward | Epiplexity only | Task + magnitude | Task + epiplexity |
|---|---|---|---|---|
| Acrobot (Sparse/deceptive) | $-167 \pm 166$ | $-500 \pm 0$ | $-89 \pm 4$ | **$-83 \pm 2$** |
| MountainCarContinuous (Sparse/deceptive) | $28 \pm 43$ | $-97 \pm 4$ | **$93 \pm 1$** | **$93 \pm 1$** |
| Hopper (Locomotion) | $1879 \pm 325$ | $1006 \pm 21$ | $516 \pm 128$ | **$2192 \pm 270$** |
| BipedalWalker (Locomotion) | $125 \pm 74$ | $-59 \pm 42$ | $146 \pm 51$ | **$151 \pm 49$** |
| HalfCheetah (Locomotion) | $362 \pm 201$ | $-181 \pm 244$ | **$623 \pm 212$** | $393 \pm 260$ |
| Walker2d (Locomotion) | $296 \pm 45$ | **$327 \pm 45$** | $294 \pm 32$ | $285 \pm 41$ |
| Swimmer (Locomotion) | $181 \pm 76$ | $-12 \pm 26$ | $194 \pm 76$ | **$206 \pm 86$** |
| PointMaze (Sparse navigation) | $229 \pm 77$ | $6 \pm 3$ | $242 \pm 79$ | **$256 \pm 22$** |
| LunarLander (Dense control) | $169 \pm 74$ | $-438 \pm 393$ | $-171 \pm 35$ | **$208 \pm 25$** |
| Pendulum (Dense control) | $-1044 \pm 42$ | $-1092 \pm 56$ | $-1016 \pm 21$ | **$-987 \pm 23$** |

On dynamical ranking, inverse dynamical design, and unsupervised representation learning, the same closed-form estimator yields consistent structure with zero supervision:

| Domain | Task & Setup | Core Quantitative Result | Key Emergent Behavior |
|---|---|---|---|
| Discrete Dynamics | 88 locally unique ECAs, 3-layer 1D-CNN reservoir, $\tau=32$ | **Rule 110 ranks 1st** by 20.7 bits over runner-up Rule 25 (3-draw mean); complex Rule 54 is 4th vs. chaotic Rule 30 at 12th ($10.9 \pm 1.0$ bits gap) | Constant-attractor rules score 0; simple periodic Rules 1 and 2 score near the bottom, recovering Wolfram's complexity classes |
| Continuous Flows | 3 chaotic systems vs. 3 2D linear flows, 4-layer width-64 MLP reservoir | Lorenz **46** > Rossler **25** > Thomas **17** >> linear flows **6.9–8.4** | Cleanly separates chaotic strange attractors from linear dynamics without supervision |
| Inverse Dynamics | 1D 2-channel NCA (residual & direct updates, 9 seeds each, 2,000 steps) | Residual $\tau=8$ plateaus at $S^\phi \in [86, 89]$; 9/9 seeds converge to a tight score band for both rules | Spontaneously develops traveling, colliding **solitons** that persist on wider test lattices |
| Representation Learning | Unsupervised MNIST 64D unit-norm MLP encoder, 500 steps (zero labels) | Linear probe rises **0.53 $\to$ 0.89**; 5-NN rises **0.66 $\to$ 0.89** (chance 0.10) | t-SNE reveals compact separation into 10 digit clusters while discarding shared background redundancy |

### Ablation Study
The authors systematically validate the ridge approximation, hyperparameter robustness, and reservoir criticality:

| Ablation / Config | Key Metric | Note |
|---|---|---|
| Ridge readout $S^\phi$ vs. exact MDL minimizer $S^\phi_{\mathrm{MDL}}$ (88 ECAs) | Spearman $\rho = 0.997$; Rule 110 ranks 1st under both (margin 24.7 $\to$ 38.7 bits) | Exact minimization extracts 1–2.3x more bits, but yields an identical top-14 set and $r=0.996$ along NCA training trajectories |
| ECA one-at-a-time hyperparameter sweep ($\eta, \lambda, \tau$, depth, kernel, channels, $N$) | Rule 110 stays 1st across all axes (margin 9.6–28.4 bits, $\rho > 0.90$) except $\tau=4$ or depth $\le 2$ | Fails only when the observer's receptive field or window shrinks below Rule 110's structural scale; wider receptive fields (radius $>2$) flip Rule 30 above Rule 54 |
| Pre-activation normalization vs. plain random reservoir | Normalized holds $\chi \approx 1$ across all depths/architectures; plain sits at $\chi \approx 0.55\text{--}0.75$ | Without pre-activation norm, deep random networks contract perturbations exponentially into near-linear maps |
| MNIST encoder sensitivity sweep (150 steps) | Linear probe stays 0.80–0.90 across lr, batch size, code dim, and depth; drops $<0.50$ if $\lambda \le 0.3$ or $\eta \le 0.1$ | Strong ridge regularization ($\lambda=3$) and high resolution ($\eta=30$) are essential to enforce compression onto semantic factors |

### Key Findings
- **Stability, not just peak return, distinguishes learnable novelty**: On sparse/deceptive tasks (Acrobot and MountainCarContinuous), the epiplexity bonus reduces across-seed std from 166 to 2 and from 43 to 1, turning erratic exploration into consistent solving. Meanwhile, the state-magnitude control collapses LunarLander to $-171$ because rarely triggered leg-contact flags have tiny normalization variance and create huge reward spikes—a degenerate-coordinate hijack to which epiplexity is immune.
- **Clear division of labor between intrinsic drive and task reward**: Pure epiplexity without task feedback does not solve arbitrary external goals (and in Acrobot avoids termination to prolong novelty), yet in Hopper (1006) and Walker2d (327, surpassing the 296 task baseline), forward locomotion itself generates the richest learnable trajectory, enabling goal-free walking.
- **Observer bounds define what counts as structure**: In ECAs, increasing receptive field radius past 2 makes Rule 30's short-range chaos learnable and flips its rank above Rule 54; in MNIST, loosening $\lambda$ or enlarging code dimension raises raw $S^\phi$ while degrading digit clustering. Properly bounding the observer is what selects for natural abstractions.

## Highlights & Insights
- **Analytical bridge from information theory to gradient descent**: Replacing full neural-network training with a frozen critical reservoir, augmented QR ridge solve, and spectral log-det converts epiplexity into a fast, differentiable layer. This pattern of backpropagating through closed-form inner learners can transfer directly to neural architecture search, automated curriculum generation, and open-ended environment design.
- **Simultaneous resolution of noisy TV and dark room traps**: By scoring only the spectral description length of the fitted linear readout, zero-change dark rooms give zero weights and pure random noise gets shrunk to zero by ridge regularization. Remarkably, ascending this single unsupervised scalar grows Rule-110-like solitons in NCAs, separates MNIST digits, and stabilizes locomotion exploration.
- **Zero-tuning criticality for random feature maps**: Channel-wise pre-activation normalization locks untrained MLPs and CNNs at $\chi \approx 1$ across arbitrary depths and input scales. This simple trick is immediately reusable in reservoir computing, extreme learning machines, and fast random-feature baselines.

## Limitations & Future Work
- **Saturation from a fixed observer (acknowledged by authors)**: Freezing the reservoir buys a closed-form score but permanently caps what counts as learnable to structures linearly readable from fixed random features. Co-evolving the observer and observed system—for instance using an LLM's in-context learning simultaneously as bounded sequential observer and sequence generator—is needed for open-ended growth.
- **External anchoring and finite-horizon deferral in RL (acknowledged by authors)**: In finite-episode games, pure learnable novelty incentivizes survival over reaching terminal goals, so task rewards must still anchor optimization direction. Extending the framework to infinite-horizon environments or letting task rewards modulate the novelty landscape rather than summing linearly remains open.
- **Limited benchmark scale and missing curiosity baselines**: Representation learning is evaluated only on MNIST, leaving open whether frozen random MLP features can organize high-dimensional natural images like CIFAR-10 or ImageNet. In RL, the study compares only against a state-magnitude control and lacks head-to-head benchmarks against RND or ICM under the same 600k-step budget and noisy-TV perturbations.

## Related Work & Insights
- **vs Epiplexity (Finzi et al., 2026)**: Finzi et al. formalized bounded-compute extractable structure as epiplexity but estimated it via full neural network training, restricting it to an expensive, non-differentiable data metric; this paper's frozen reservoir and closed-form ridge solver make it cheap and differentiable, elevating it to a direct optimization objective.
- **vs Compression Progress (Schmidhuber, 2009/2010)**: Both view learning as compression, but compression progress rewards the rate at which description length shrinks, which in the long run favors low-Kolmogorov-complexity bland trajectories (recreating the dark-room trap); learnable novelty directly maximizes the extracted model's spectral program length, where a dark room scores zero.
- **vs Prediction-Error Curiosity / RND & ICM (Pathak et al., 2017; Burda et al., 2019)**: Prediction-error methods train an auxiliary predictor online alongside the policy and can be lured by stochastic environmental noise; the reservoir estimator eliminates inner-loop training via closed-form RLS and is structurally immune to white noise, though bounded by fixed random features.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elevates epiplexity into a closed-form differentiable objective unifying dynamics, unsupervised representation learning, and RL exploration under one principle.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Thorough cross-domain validation, sensitivity sweeps, and exact-MDL verification, though representation tests stop at MNIST and RL lacks direct RND/ICM baselines.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp, engaging narrative with tight alignment between intuitive motivation, mathematical rigor, and comprehensive appendices.
- Value: ⭐⭐⭐⭐⭐ Introduces a lightweight, differentiable primitive for open-ended emergence, unsupervised compression, and stable intrinsic exploration with broad cross-disciplinary appeal.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICML 2026\] Is Spurious Correlation Removal Always Learnable?](../../ICML2026/learning_theory/is_spurious_correlation_removal_always_learnable.md)
- [\[ICLR 2026\] Deep Learning with Learnable Product-Structured Activations](../../ICLR2026/learning_theory/deep_learning_with_learnable_product-structured_activations.md)
- [\[ICLR 2027\] Provable Compositional Reasoning via Curriculum Learning](provable_compositional_reasoning_via_curriculum_learning.md)
- [\[ICLR 2027\] Consistent Learning-to-Defer with Expert-Conditional Advice](consistent_learning-to-defer_with_expert-conditional_advice.md)
- [\[ICLR 2027\] Universal interpolation for deep residual self-attention networks](universal_interpolation_for_deep_residual_self-attention_networks.md)

</div>

<!-- RELATED:END -->
