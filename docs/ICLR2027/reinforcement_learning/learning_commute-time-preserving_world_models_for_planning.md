---
title: >-
  [Paper Note] Learning Commute-Time-Preserving World Models for Planning
description: >-
  [ICLR 2027][Reinforcement Learning][World Models] CTWM combines action-conditioned residual displacement prediction with log-determinant entropy regularization in a JEPA world model to provably recover scaled Laplacian embeddings whose Euclidean distances match commute times, outperforming LeWM across six pixel planning benchmarks with half the parameters.
tags:
  - ICLR 2027
  - Reinforcement Learning
  - World Models
  - Latent Planning
  - Laplacian Representation
date: 2026-12-19
content_hash: c04e645aeab26a11
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/reinforcement_learning/learning_commute-time-preserving_world_models_for_planning/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/reinforcement_learning/learning_commute-time-preserving_world_models_for_planning/) for clean math rendering, diagrams, and cross-venue search.

# Learning Commute-Time-Preserving World Models for Planning

**Conference**: ICLR 2027  
**arXiv**: [2610.01373](https://arxiv.org/abs/2610.01373)  
**OpenReview**: [https://openreview.net/forum?id=p3geD5SoOp](https://openreview.net/forum?id=p3geD5SoOp)  
**Code**: [https://github.com/fmi-basel/commute-time-preserving-world-models](https://github.com/fmi-basel/commute-time-preserving-world-models)  
**Area**: Reinforcement Learning  
**Keywords**: world models, latent planning, commute-time distance, Laplacian representation, self-supervised learning  
**Web**: [https://en.papernotes.org/ICLR2027/reinforcement_learning/learning_commute-time-preserving_world_models_for_planning/](https://en.papernotes.org/ICLR2027/reinforcement_learning/learning_commute-time-preserving_world_models_for_planning/)  

## TL;DR
This paper introduces CTWM, a reconstruction-free JEPA-style world model that pairs action-conditioned residual displacement prediction with log-determinant covariance regularization to provably recover the eigenvalue-scaled graph Laplacian representation, aligning latent Euclidean distances with environment commute times and matching or outperforming LeWM across six pixel-based continuous planning benchmarks using half the parameters (9M vs. 18M).

## Background & Motivation
Task-agnostic world models aim to learn both state representations and environment dynamics from reward-free offline interaction data so that an agent can plan zero-shot to arbitrary goals at test time. Reconstruction-based approaches such as Dreamer risk spending representation capacity on task-irrelevant pixel details, whereas recent JEPA-style methods such as LeWM drop the pixel decoder and train the encoder and latent predictor end-to-end with a lightweight anti-collapse regularizer (SIGReg). However, preventing representational collapse alone does not produce a latent geometry suited for planning: test-time planners such as CEM or gradient-based optimization score candidate trajectories by the $L_2$ distance to an encoded goal, which must reflect true reachability and obstacle-aware traversal cost rather than raw visual similarity.

In classical discrete-state RL, a principled geometry for this purpose is the scaled Laplacian representation of the transition graph: when each Laplacian eigenvector $u_k$ is rescaled by $\lambda_k^{-1/2}$, squared Euclidean distances in the embedding space equal graph commute-time distances (the expected number of random-walk steps from state $s$ to $s'$ and back). Instantiating the graph Laplacian explicitly is intractable in high-dimensional continuous pixel environments, yet turning to standard self-supervised learning (SSL) introduces a fundamental clash. Existing anti-collapse regularizers—including orthonormality constraints, VICReg/VCReg, and SIGReg—explicitly or implicitly push embeddings toward an isotropic covariance spectrum, destroying the anisotropic eigenvalue-dependent scaling ($\operatorname{Var}(\phi_k) \propto \lambda_k^{-1}$) needed to preserve commute times.

This paper bridges the scalability of reconstruction-free JEPA world models with the planning optimality of spectral graph geometry. By having the latent dynamics model predict penalized residual displacements and replacing isotropic regularization with the log-determinant of the embedding covariance, the global optimum naturally aligns with the scaled Laplacian space. **Core idea: combine action-conditioned residual displacement prediction (with a displacement-norm penalty) and log-determinant covariance entropy regularization in a reconstruction-free JEPA world model (CTWM) that provably recovers the $\lambda_k^{-1/2}$-scaled Laplacian representation under deterministic reversible dynamics, turning latent $L_2$ distances into commute-time distances for long-horizon visual planning.**

## Method

### Overall Architecture
CTWM is an end-to-end JEPA world model built from a shared visual encoder and an action-conditioned latent dynamics predictor. Given reward-free offline transitions $(s, a, s')$, the shared encoder $\phi$ maps consecutive pixel observations to latent states $z$ and $z'$; the predictor $T$ takes the current embedding and action to output a norm-penalized residual displacement added via a residual connection; concurrently, a log-determinant regularizer on the batch embedding covariance maximizes representational entropy while permitting anisotropic eigenvalue scaling. At test time, planning rolls out the dynamics with a theoretically derived $(1+\beta)$ fixed-point scaling correction and minimizes the terminal $L_2$ distance to the encoded goal using CEM or first-order gradient optimization.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Pixel Transitions (s, a, s')"] --> B["Shared ViT-T Encoder<br/>Maps observations to z and z'"]
    B --> C["Action-Conditioned Residual Displacement Prediction<br/>Predicts Δ with β norm penalty"]
    B --> D["Log-Determinant Entropy Regularization<br/>Maximizes log|Σ| for λ⁻¹ variance spectrum"]
    C --> E["Joint CTWM Objective<br/>Recovers scaled Laplacian space"]
    D --> E
    E -->|Test-time rollout| F["Fixed-Point Rescaled Planning<br/>z' = z + (1+β)T(z,a) + CEM optimization"]
```

### Key Designs

**1. Action-Conditioned Residual Displacement Prediction: turning dynamics learning into a temporal slowness objective**

In standard JEPA world models that predict the next latent state $z'$ directly, a sufficiently expressive predictor can absorb arbitrarily large jumps, leaving the encoder with no pressure to place temporally adjacent states nearby. CTWM instead trains the predictor to estimate the residual displacement $\Delta(z, z') = z' - z$, forming the next-state prediction as $z + T(z, a)$, while adding a quadratic penalty $\beta \|T(z, a)\|^2$ on the predicted displacement. Because achieving a low loss requires both accurate displacement prediction and small predictor outputs, the encoder is forced to keep consecutive states close in latent space, acting as a slowness constraint akin to slow feature analysis.

Using a multivariate bias-variance decomposition (Lemma 1), the authors show that at the predictor's unique closed-form fixed point $T^\star(z,a) = \mathbb{E}[\Delta \mid z, a] / (1+\beta)$, the joint objective splits into a conditional variance term (making transitions predictable) and a mean-displacement term weighted by $\frac{\beta}{1+\beta}$ (pulling temporally correlated states together). Under deterministic dynamics the conditional variance vanishes, reducing the prediction and smoothness terms directly to the graph Laplacian quadratic form $\operatorname{tr}(A \Lambda A^\top)$ and tying latent dynamics directly to the spectrum of the environment's transition graph.

**2. Log-Determinant Entropy Regularization: avoiding isotropy to recover $\lambda_k^{-1/2}$ commute-time scaling**

Temporal smoothness alone would collapse all states to a single point, and the choice of anti-collapse regularizer dictates the resulting spectral scaling. The paper analyzes three alternatives: hard orthonormality constraints fix every coordinate's variance to $1$ and lose all eigenvalue scaling; VCReg imposes a hinge floor on standard deviations, leaving the slowest modes flat while decaying faster modes as $\lambda_k^{-2}$; and SIGReg explicitly matches projected embeddings to an isotropic Gaussian. None of these is compatible with the anisotropic $\lambda_k^{-1/2}$ scaling (variance $\propto \lambda_k^{-1}$) required for Euclidean distances to match commute times.

CTWM replaces them with $-\frac{\gamma}{2}\log |\Sigma|$, the negative log-determinant of the embedding covariance matrix (corresponding to multivariate Gaussian differential entropy). Because the log-determinant constrains only the product of eigenvalues rather than enforcing equal variance or a hard per-coordinate floor, slow modes naturally expand while fast modes are suppressed. Theorem 1 proves—without assuming prior alignment to the eigenbasis—that under deterministic dynamics and an eigengap $\lambda_d < \lambda_{d+1}$, every global minimizer of the reduced CTWM objective is, up to an orthogonal transformation and translation, the scaled Laplacian representation:

$$
\phi^\star(s) = \sqrt{\frac{\gamma(1+\beta)}{4\beta}}\,O\,\psi(s) + b,\qquad \psi_k(s) = \lambda_k^{-1/2} u_k(s)
$$

Corollaries 1.1 and 1.2 follow immediately: squared $L_2$ distances between learned embeddings are exactly proportional to the rank-$d$ truncated commute-time distance $C_d(s, s')$, and the $k$-th eigendirection carries variance $\operatorname{Var}(\phi_k^\star(s)) = \frac{\gamma(1+\beta)}{4\beta\lambda_k}$. In a two-room layout connected by a door, states separated by a wall are unfolded around the doorway and placed far apart in latent space even when spatially adjacent.

**3. Fixed-Point Rescaled Planning: correcting displacement shrinkage during test-time rollouts**

Because the $\beta \|T(z, a)\|^2$ penalty shrinks the predictor's optimal output to $T^\star(z, a) = \frac{\mu(z, a)}{1+\beta}$, rolling out $z + T(z, a)$ naively at test time systematically underestimates per-step displacements. CTWM compensates for this shrinkage analytically by using $\hat{z}_{t+1} = z_t + (1+\beta)T(z_t, a_t)$ when simulating candidate action sequences over horizon $H$.

Ordinary least-squares fits on PushT confirm that the empirically optimal scaling $\beta_{\text{est}}$ closely matches the theoretical $\beta$ across two orders of magnitude (e.g., $\beta_{\text{est}} = 0.108$ at $\beta = 0.1$, and $\beta_{\text{est}} = 1.04$ at $\beta = 1.0$). With this rescaled rollout, both derivative-free CEM and Adam-based gradient planning can directly minimize the terminal latent $L_2$ distance to an encoded goal image for zero-shot goal-reaching.

### Loss & Training
CTWM optimizes the shared encoder $\phi$ and residual predictor $T$ end-to-end with a single self-supervised objective:

$$
\mathcal{L}(\phi, T) = \mathbb{E}_{(s,a,s')}\Big[\|\Delta(z, z') - T(z, a)\|^2 + \beta \|T(z, a)\|^2\Big] - \frac{\gamma}{2}\log |\Sigma|
$$

where $\Delta(z, z') = \phi(s') - \phi(s)$ and $\Sigma = \operatorname{Cov}_\rho(\phi(s))$ is the batch covariance matrix (stabilized with $\epsilon = 10^{-6}$). On continuous pixel benchmarks, CTWM keeps LeWM's 5.5M-parameter ViT-Tiny encoder ($224 \times 224$ inputs) and 6-layer deep-AdaLN Transformer predictor, but narrows the embedding dimension from $D=192$ to $D=64$, cutting the predictor from 11M to 3.3M parameters and total model size from 18M to ~9M. All models are trained with AdamW (learning rate $5\times 10^{-5}$, batch size 128, 10 epochs, context length 3, frame skip $k=5$, $\beta=0.1$, $\gamma=1.0$). Planning is evaluated over 200 episodes using CEM (300 samples, 30 iterations, 30 elites) under both the standard setting (25-step goal offset, 50-step budget) and an extended long-horizon setting (100-step goal offset, 125-step budget).

## Key Experimental Results

### Main Results
On a discrete torus graph whose vertices are observed via stochastically sampled three-digit MNIST images, CTWM recovers the ground-truth Laplacian subspace with similarity $\approx 0.9$ and achieves the highest linear correlation between squared latent $L_2$ distance and true commute time ($R^2 = 0.960 \pm 0.015$), outperforming ALLO ($0.876 \pm 0.097$), VICReg ($0.845 \pm 0.010$), WM-GDO ($0.575 \pm 0.173$), and LeWM ($0.382 \pm 0.138$). Across six pixel-based continuous control benchmarks (3 seeds, 10 epochs, CEM planning), success rates (%) for both standard (25-step) and extended (100-step) goal distances are summarized below:

| Environment | Goal Offset | Random | LeWM (18M) | LeWM-TS | DINO-WM | PLDM | CTWM (9M) | Gain vs. LeWM |
|-------------|-------------|--------|------------|---------|---------|------|-----------|---------------|
| Reacher | 25 steps | 13.0 ± 2.3 | 83.3 ± 2.1 | 82.3 ± 1.2 | 79.3 ± 5.7 | 78.7 ± 5.8 | **86.7 ± 1.6** | +3.4 |
| Cube | 25 steps | 45.2 ± 0.9 | 64.8 ± 1.3 | 72.7 ± 2.4 | 86.0 ± 5.3 | 65.3 ± 3.1 | **90.7 ± 1.7** | +25.9 |
| Two-Room | 25 steps | 24.3 ± 2.7 | 88.8 ± 1.6 | 93.3 ± 0.2 | **100.0 ± 0.0** | 97.3 ± 1.2 | **100.0 ± 0.0** | +11.2 |
| PushT | 25 steps | 4.3 ± 2.1 | **91.5 ± 1.1** | 56.3 ± 2.4 | 74.7 ± 4.1 | 78.0 ± 5.0 | 89.3 ± 0.6 | -2.2 |
| Scene | 25 steps | 49.8 ± 3.1 | 69.3 ± 2.6 | 68.5 ± 1.4 | – | – | **78.0 ± 2.5** | +8.7 |
| Pointmaze | 25 steps | 14.3 ± 1.7 | 68.5 ± 1.8 | 63.5 ± 0.4 | – | – | **100.0 ± 0.0** | +31.5 |
| Reacher | 100 steps | 7.3 ± 1.9 | 81.0 ± 0.8 | 81.3 ± 1.8 | – | – | **98.8 ± 0.2** | +17.8 |
| Cube | 100 steps | 45.5 ± 2.5 | 61.7 ± 1.4 | 62.5 ± 1.1 | – | – | **74.5 ± 1.5** | +12.8 |
| Two-Room | 100 steps | 1.0 ± 0.4 | 17.3 ± 0.8 | 52.5 ± 3.9 | – | – | **97.3 ± 0.6** | +80.0 |
| PushT | 100 steps | 0.3 ± 0.2 | 15.3 ± 1.4 | 9.5 ± 1.5 | – | – | **26.2 ± 2.1** | +10.9 |
| Scene | 100 steps | 24.2 ± 1.7 | 40.3 ± 2.5 | 39.8 ± 3.3 | – | – | **58.3 ± 2.1** | +18.0 |
| Pointmaze | 100 steps | 11.3 ± 1.0 | 28.2 ± 1.2 | 31.3 ± 1.9 | – | – | **99.2 ± 0.5** | +71.0 |

### Ablation Study
Mean planning success rates (%) averaged across Reacher, Cube, Two-Room, and PushT (3 seeds, standard 25-step setting):

| Config (Regularizer + Predictor / Dim) | Mean Success (%) | Note |
|----------------------------------------|------------------|------|
| Log-det + Residual ($D=64$, full CTWM) | **91.6 ± 0.6** | Full model, best performance at half the size |
| Log-det + Residual ($D=192$) | 87.8 ± 0.9 | Wider latent dimension drops performance by 3.8 pts |
| Log-det + Affine ($D=64$) | 87.6 ± 0.8 | Simple linear dynamics $M(a)z+b(a)$ still beats LeWM |
| Log-det + Non-residual ($D=64$) | 86.4 ± 1.1 | Removing residual prediction drops 5.2 pts |
| SIGReg + Residual ($D=192$) | 84.7 ± 0.7 | Adding residual prediction to LeWM gains 2.6 pts |
| SIGReg + Non-residual ($D=192$, LeWM) | 82.1 ± 0.8 | Original LeWM baseline |
| SIGReg + Non-residual ($D=64$) | 80.6 ± 0.8 | Shrinking LeWM to $D=64$ degrades performance |
| Smoothness rooted in encoder ($\|\phi(s)-\phi(s')\|^2$) | 91.4 ± 0.8 | Matches predictor-rooted ($91.6 \pm 0.6$) without needing $\beta$ scaling at planning |

### Key Findings
- **Gains widen dramatically on long-horizon and bottleneck tasks**: Increasing the goal offset from 25 to 100 steps causes LeWM to collapse on obstacle-rich navigation (17.3% on Two-Room, 28.2% on Pointmaze), whereas CTWM maintains near-ceiling success (97.3% and 99.2%), directly validating the global navigation value of commute-time geometry.
- **Both components contribute synergistically, with log-det providing the larger lift**: Replacing SIGReg with log-det alone raises the 4-task mean from 82.1% to 86.4% (+4.3 pts), adding residual prediction alone yields 84.7% (+2.6 pts), and combining both reaches 91.6% (+9.5 pts).
- **Compact latent dimensions and gradient-based planners both benefit**: CTWM performs better at $D=64$ than $D=192$ (91.6% vs. 87.8%), indicating that a decaying spectral geometry avoids high-dimensional redundancy. Under first-order Adam planning (Appendix E), CTWM also outperforms LeWM on 5 of 6 tasks (e.g., 80.2% vs. 60.2% on Cube, 100.0% vs. 88.3% on Pointmaze).
- **Empirical spectral verification in continuous pixels**: Discretizing Pointmaze into a graph confirms that CTWM's normalized latent $L_2$ distances closely track ground-truth commute times and its top-64 feature variances follow the predicted eigenvalue decay, whereas LeWM exhibits a flatter, near-isotropic spectrum.

## Highlights & Insights
- **Bridging spectral graph theory and pixel-level world models with a minimal SSL objective**: Without explicit graph construction, negative pairs, or constrained optimization (as in ALLO), a three-term JEPA loss (residual prediction + $\beta$ norm penalty + log-det covariance) provably converges to the $\lambda_k^{-1/2}$-scaled Laplacian representation.
- **Exposing the hidden cost of isotropic SSL regularizers for planning**: The paper's sharpest insight is that isotropic anti-collapse regularizers such as SIGReg and VICReg—while well suited for linear probing—flatten the variance hierarchy between slow global modes and fast local modes, directly undermining distance-based planning.
- **Directly transferable recipe**: Any latent-space decision system relying on Euclidean distance to goals (visual servoing, offline GCRL, hierarchical option discovery) can swap isotropic variance-covariance or Gaussian-matching regularizers for log-det entropy regularization alongside a norm-penalized residual dynamics model and $(1+\beta)$ rollout scaling.

## Limitations & Future Work
- **Deterministic and reversible dynamics assumption**: Theorem 1 relies on deterministic transitions and a symmetrized transition graph, making the learned latent metric symmetric by construction. Although CTWM still performs well on asymmetric manipulation benchmarks (PushT, Cube, Scene) because the action-conditioned predictor restricts rollouts to reachable states within horizon $H$, symmetric distances can create local minima around irreversible transitions; extending the theory to quasimetric or directed-graph Laplacian geometries is an important direction.
- **Dependence on the behavior policy's stationary distribution**: The underlying transition graph and commute times are induced by the offline behavior policy $\pi$ and its stationary distribution $\rho$. Under heavily skewed exploration data, commute times reflect random-walk traversal under $\pi$ rather than optimal shortest paths, and stochastic environment dynamics introduce an additional conditional-variance term not eliminated in Theorem 1.
- **Long-horizon contact-rich manipulation remains challenging**: At the 100-step goal offset on PushT, CTWM improves over LeWM (26.2% vs. 15.3%) but still experiences a steep drop in absolute success rate, suggesting that single-step residual dynamics accumulate rollout errors over intricate contact physics and could benefit from jumpy or temporally abstract predictors.

## Related Work & Insights
- **vs LeWM (Maes et al., 2026b)**: LeWM trains a ViT-T + deep-AdaLN Transformer end-to-end from pixels using SIGReg to prevent collapse; CTWM retains the same architectural family but replaces SIGReg with log-det regularization and adds penalized residual displacement prediction, shifting the latent geometry from isotropic to commute-time-preserving and substantially outperforming LeWM on hard and long-horizon tasks with half the parameters (9M vs. 18M).
- **vs ALLO (Gomez et al., 2024) & Laplacian RL (Wu et al., 2018)**: Prior Laplacian representation methods recover eigenvectors (and in ALLO, eigenvalues) from sampled transitions via constrained optimization, but do not jointly learn an action-conditioned latent world model for multi-step rollouts, and standard orthonormality penalties lose the $\lambda_k^{-1/2}$ commute-time scaling; CTWM unifies scaled spectral embedding and dynamics prediction in one JEPA objective.
- **vs Quasimetric GCRL (Wang et al., 2023; Myers et al., 2026)**: Quasimetric methods estimate asymmetric transit times via temporal-difference learning, handling irreversible transitions naturally, but they do not train an end-to-end latent forward dynamics model for trajectory simulation; CTWM provides full imagined rollouts while preserving symmetric commute-time geometry.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First to rigorously prove that a JEPA-style world model with penalized residual displacement prediction and log-det covariance regularization recovers the commute-time-preserving scaled Laplacian representation.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers ground-truth discrete MNIST-Torus verification, six pixel continuous-control benchmarks at both 25-step and 100-step horizons, continuous Pointmaze spectral analysis, first-order gradient planning, and clean ablations; stochastic-dynamics or real-robot tests would make it even stronger.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear motivation, intuitive geometric framing, and a crisp four-step matrix proof that connects tightly to every discrete and continuous experiment.
- Value: ⭐⭐⭐⭐⭐ Identifies a general flaw in isotropic SSL regularizers for planning and delivers a lightweight drop-in objective that halves parameter count while dramatically boosting long-horizon planning.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Bilinear World Models: Learning Representations with Structured Dynamics for Efficient Control](bilinear_world_models_learning_representations_with_structured_dynamics_for_effi.md)
- [\[ICLR 2027\] Latent World Models Should Plan with Distances Along the Latent Manifold](latent_world_models_should_plan_with_distances_along_the_latent_manifold.md)
- [\[ICML 2025\] Continual Reinforcement Learning by Planning with Online World Models](../../ICML2025/reinforcement_learning/continual_reinforcement_learning_by_planning_with_online_world_models.md)
- [\[ICLR 2027\] Three Steps at a Time: Learning Representations from Action Sequences in Contrastive RL](three_steps_at_a_time_learning_representations_from_action_sequences_in_contrast.md)
- [\[ICML 2026\] Laplacian Representations for Decision-Time Planning](../../ICML2026/reinforcement_learning/laplacian_representations_for_decision-time_planning.md)

</div>

<!-- RELATED:END -->
