---
title: >-
  [Paper Note] Hyperbolic Inverse Reinforcement Learning
description: >-
  [ICLR 2027][Reinforcement Learning][Inverse Reinforcement Learning] Parameterizes MaxEnt IRL rewards as negative squared Lorentzian hyperbolic distance, outperforming linear and neural baselines in low-data and dense-object settings while uncovering behaviorally aligned conjunctive feature coupling.
tags:
  - ICLR 2027
  - Reinforcement Learning
  - Inverse Reinforcement Learning
  - Hyperbolic Geometry
  - Riemannian Optimization
date: 2026-12-19
content_hash: 8fde934d565571e5
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/reinforcement_learning/hyperbolic_inverse_reinforcement_learning/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/reinforcement_learning/hyperbolic_inverse_reinforcement_learning/) for clean math rendering, diagrams, and cross-venue search.

# Hyperbolic Inverse Reinforcement Learning

**Conference**: ICLR 2027  
**arXiv**: [2610.42104](https://arxiv.org/abs/2610.42104)  
**OpenReview**: [https://openreview.net/forum?id=V7TOJEo6ZT](https://openreview.net/forum?id=V7TOJEo6ZT)  
**Area**: Reinforcement Learning  
**Keywords**: Inverse Reinforcement Learning, Hyperbolic Geometry, Maximum Entropy IRL, Riemannian Optimization, Conjunctive Feature Coding  
**Web**: [https://en.papernotes.org/ICLR2027/reinforcement_learning/hyperbolic_inverse_reinforcement_learning/](https://en.papernotes.org/ICLR2027/reinforcement_learning/hyperbolic_inverse_reinforcement_learning/)  

## TL;DR
This paper introduces Hyperbolic IRL, which parameterizes the reward function in Maximum Entropy IRL as the negative squared geodesic distance on a Lorentzian hyperboloid between state features and a learned parameter vector, outperforming linear and neural IRL baselines in low-data and high-density environments with linear-level parameter counts while revealing non-separable conjunctive feature coupling aligned with real human museum navigation.

## Background & Motivation
Inverse Reinforcement Learning (IRL) infers an underlying reward function from expert demonstrations, typically defined over state features rather than raw states to support generalization. Classic methods such as Maximum Entropy IRL (MaxEnt IRL) model reward as a linear dot product over features, while nonlinear extensions replace it with Gaussian processes or neural networks such as DeepIRL. Despite their differences in expressiveness, both linear and neural IRL approaches implicitly assume that the underlying feature space is flat and Euclidean; as environments grow denser and more complex, flat representations struggle to compress curved reward structure without either heavy distortion or large parameter counts.

The core tension is that real-world decision-making and biological behavior—such as navigating dense multi-object spaces or spatial foraging—involve nonlinear, multi-feature conjunctive rewards that need both sharp spatial localization and strong sample efficiency. Linear IRL fails to capture non-additive feature interactions, whereas over-parameterized neural rewards like DeepIRL easily overfit in the low-data regime typical of behavioral studies and obscure how individual features interact. Extending standard ML formulations to curved manifolds is further hindered because the dot product is inherently Euclidean, whereas geodesic distance is well defined on any Riemannian manifold—and hyperbolic geometry is already observed in biological neural circuits such as hippocampal spatial and olfactory representations.

By replacing the dot product with a distance-based reward on a tunable-curvature hyperboloid, the paper leverages the exponential volume growth of hyperbolic space so that densely packed reward sources remain well separated without inflating parameter count. **Core idea: parameterize the MaxEnt IRL reward as the negative squared geodesic distance on a constant-curvature Lorentzian hyperboloid and optimize it via stabilized Riemannian gradient descent, achieving strong low-data generalization and interpretable non-separable conjunctive feature structure with the same parameter count as linear IRL.**

## Method

### Overall Architecture
Hyperbolic IRL builds on Maximum Entropy IRL (MaxEnt IRL), taking expert demonstration trajectories and $d$-dimensional state feature vectors as input and learning a single reward parameter vector along with its induced deterministic or soft-optimal policy. Each iteration lifts both state features and the reward parameter onto a radius-$R$ Lorentzian hyperboloid to evaluate negative squared geodesic distances as state rewards, runs soft value iteration to estimate policy visitation expectations, and updates the parameter along the manifold via stabilized Riemannian gradient descent; after training, a pairwise feature-coupling probe decomposes the learned reward surface to quantify and statistically validate non-additive feature interactions.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Expert Demonstrations &<br/>d-dim State Features"] --> B["Hyperbolic Distance Reward Parameterization<br/>Lift to Lorentz Hyperboloid & Compute -0.5 d^2"]
    B --> C["MaxEnt Soft Value Iteration<br/>Estimate Policy State Visitations"]
    C --> D["Stabilized Riemannian Optimization<br/>Practical Gradient + Tangent Projection + Capped Exp Map"]
    D -->|Iterate until convergence| B
    D --> E["Learned Reward Parameter & Policy"]
    E --> F["Non-Separable Feature Coupling Probe<br/>Mixed Second Difference & Permutation Test"]
```

### Key Designs

**1. Hyperbolic Distance Reward Parameterization: replacing flat dot products with tunable-curvature geodesic distance**

Standard MaxEnt IRL defines state reward as an inner product between features and weights, enforcing additive separability across feature dimensions; even replacing the dot product with negative squared Euclidean distance expands to the linear form plus norm terms that still lack cross-feature coupling. The paper keeps a unified negative squared distance reward $R(s_t) = -\frac{1}{2} d^2$, but evaluates distance on the Lorentz model of hyperbolic space $\mathbb{H}^d \subset \mathbb{R}^{d+1}$ equipped with the Minkowski inner product $\langle \vec{u}, \vec{v} \rangle_{\mathcal{M}} = -u_0 v_0 + \sum_{n=1}^d u_n v_n$. Both the $d$-dimensional feature vector and parameter vector are lifted onto the radius-$R$ hyperboloid (constant curvature $\kappa = -1/R^2$, constraint $\langle \vec{x}, \vec{x} \rangle_{\mathcal{M}} = -R^2$) by prepending a time-like coordinate $v_0 = \sqrt{R^2 + \|\vec{v}\|^2}$.

On this hyperboloid, the geodesic distance and resulting state reward are given by:

$$d_R(\vec{\theta}, \vec{\phi}(s_t)) = R \operatorname{arcosh}\!\left(-\frac{\langle \vec{\theta}, \vec{\phi}(s_t) \rangle_{\mathcal{M}}}{R^2}\right), \qquad R(s_t) = -\frac{1}{2} d_R^2$$

Treating curvature $\kappa = -1/R^2$ as a hyperparameter (testing $\kappa \in \{-1, -4, -25\}$ alongside the flat Euclidean limit $\kappa = 0$) lets the model match the geometry of the true reward manifold. Because ball volume in hyperbolic space grows exponentially with radius, high-reward zones around densely distributed objects remain sharply localized without overlapping, while the nonlinear $\operatorname{arcosh}$ mapping induces genuine cross-feature interactions at the exact same $d$-parameter budget as linear IRL.

**2. Stabilized Riemannian Optimization: preventing vanishing gradients and exponential-map overflow**

Because the parameter vector must remain on the hyperboloid, ordinary Euclidean gradient updates move it off the manifold. The method first computes the ambient gradient of the MaxEnt negative log-likelihood under the Minkowski metric $g = \mathrm{diag}(-1, 1, \dots, 1)$ by negating the time-like partial derivative. However, the exact gradient contains a $1/\sinh(d)$ factor that collapses exponentially toward zero for states far from the parameter; following distance-based matrix factorization practice, the authors drop $1/\sinh(d)$ and use the practical ambient gradient $\nabla_\theta \mathcal{L} \approx \mathbb{E}_{\mu_\pi}[d\,\vec{\phi}] - \mathbb{E}_{\mu_E}[d\,\vec{\phi}]$.

This ambient gradient is projected onto the tangent space $T_\theta \mathbb{H}^d$ via $\nabla_\theta^{\mathcal{H}} \mathcal{L} = \nabla_\theta \mathcal{L} + \frac{1}{R^2}\langle \vec{\theta}, \nabla_\theta \mathcal{L} \rangle_{\mathcal{M}} \vec{\theta}$ and applied along the geodesic through the exponential map:

$$\theta \leftarrow \mathrm{Exp}_\theta\!\left(-\eta\,\nabla_\theta^{\mathcal{H}} \mathcal{L}\right), \quad \mathrm{Exp}_\theta(y) = \cosh\!\left(\frac{\|y\|_{\mathcal{M}}}{R}\right)\vec{\theta} + R\sinh\!\left(\frac{\|y\|_{\mathcal{M}}}{R}\right)\frac{y}{\|y\|_{\mathcal{M}}}$$

As the parameter moves away from the origin during training, fixed learning rates cause two numerical failure modes: catastrophic cancellation in $\langle y, y \rangle_{\mathcal{M}}$ once components exceed roughly $10^8$ (yielding invalid negative norms), and double-precision overflow in $\cosh/\sinh$ once the geodesic step exceeds roughly $709$. Both are prevented at their source by checking the cheap Euclidean norm of the proposed step before any hyperbolic evaluation: whenever $\eta \|\nabla_\theta^{\mathcal{H}} \mathcal{L}\|_2 > S_{\max}$ (with $S_{\max} = 5$ throughout), the step size is rescaled down to cap the update.

**3. Non-Separable Feature Coupling Probe: quantifying and validating conjunctive reward structure**

To test whether a learned reward encodes genuine feature combinations rather than independent additive weights, the authors probe the fitted reward surface directly. For each pair of exhibit-distance features, all other features are held at their median values while sweeping $(\phi_i, \phi_j) \in [0, 1]^2$; subtracting the best two-way ANOVA main-effects additive approximation leaves a residual surface capturing pure interaction. To summarize this non-additivity as a single scalar per pair—termed the conjunctive effect—the paper evaluates the mixed second difference at corner values $\text{hi} = 0.9$ and $\text{lo} = 0.1$:

$$\Delta^2 R = R(\text{hi}, \text{hi}) - R(\text{hi}, \text{lo}) - R(\text{lo}, \text{hi}) + R(\text{lo}, \text{lo})$$

This quantity is identically zero for any additively separable reward. To verify that the fitted coupling reflects real visitor behavior rather than a parameterization artifact, the authors construct a model-free behavioral metric $\mathrm{co\_attendance}(i, j)$ (the across-visitor correlation between closest approaches to exhibits $i$ and $j$) and test its alignment with $\Delta^2 R$ across all 78 pairs using a 10,000-shuffle Mantel permutation test over the 13 exhibit labels, together with a partial correlation controlling for physical exhibit-to-exhibit distance.

### Loss & Training
All models minimize the MaxEnt IRL negative log-likelihood $\mathcal{L}(\theta) = \log Z(\theta) - \frac{1}{N}\sum_{i=1}^N R(\tau_i)$. For the Euclidean distance model, the gradient simplifies to $\mathbb{E}_{\mu_\pi}[\vec{\phi}(s_t) - \vec{\theta}] - \mathbb{E}_{\mu_E}[\vec{\phi}(s_t) - \vec{\theta}]$; for the Hyperbolic models, optimization uses the practical ambient gradient (without $1/\sinh(d)$), tangent-space projection, and exponential-map updates capped at $S_{\max} = 5$ geodesic units. Learned rewards are evaluated under both deterministic optimal policies $\arg\max_a Q(s, a)$ and stochastic soft-value-iteration policies $\pi(a \mid s) \propto \exp(Q_{\text{soft}}(s, a))$.

## Key Experimental Results

### Main Results
The paper evaluates Classic MaxEnt IRL, Euclidean distance IRL, Hyperbolic IRL ($\kappa = -1, -4, -25$), and DeepIRL on the synthetic Objectworld benchmark (32×32 grid, 30% action stochasticity, nonlinear two-color conjunctive ground-truth reward) and the real-world HUMEX museum navigation dataset (LACMA ceramics gallery, 13 exhibits, 0.3 m grid, 18 train / 4 val / 4 test trajectories). Note that Objectworld EVD and museum ADE/FDE are presented as plotted curves and bar charts rather than numerical tables in the original paper; the table below summarizes model parameter counts and benchmark outcomes reported in the text and figures.

| Benchmark / Evaluation | Metric | Baselines & Parameter Count | Ours (Hyperbolic $\kappa=-4$) | Key Outcome |
|---|---|---|---|---|
| Objectworld (32×32, 50 objects) | EVD (deterministic & stochastic, 16 repeats) | Classic / Euclidean / Hyperbolic ($\kappa=-1,-4$) / DeepIRL | Best EVD as demo count grows; strong in low-data limit | Both hyperbolic models beat Classic, Euclidean, and DeepIRL |
| Objectworld Transfer (4 held-out layouts) | EVD (unseen object placements) | Same as above | Lowest EVD across both policy types | Generalizes across layout shifts without overfitting |
| Objectworld Density Sweep | EVD (8 / 15 / 30 / 50 objects; 0.8%–4.9% density) | Same as above | Leading performance across all densities, widening gap at high density | Confirms hyperbolic separation advantage in dense environments |
| HUMEX Museum Navigation | ADE / FDE (mean over 10 rollouts) | Classic / Euclidean / Hyperbolic: 15 params; DeepIRL: 1,601 params | Best ADE and FDE among all models | Outperforms DeepIRL with ~107× fewer parameters (15 vs 1,601) |

### Ablation Study
The table below reproduces Appendix Table 1, comparing alignment between each geometry's fitted conjunctive effect ($\Delta^2 R$) and real visitor $\mathrm{co\_attendance}$ across all 78 exhibit pairs, with 10,000-shuffle Mantel permutation $p$-values and physical-distance-controlled partial correlations.

| Geometry Config | Raw Pearson $r$ | Naive $p$ | Perm. $p$ | Partial $r$ (dist.-ctrl.) | Partial Naive $p$ | Partial Perm. $p$ |
|---|---|---|---|---|---|---|
| Classic MaxEnt IRL | -0.070 | 0.54 | 0.48 | -0.048 | 0.68 | 0.65 |
| Euclidean Distance | +0.075 | 0.51 | 0.53 | +0.058 | 0.62 | 0.63 |
| Hyperbolic ($\kappa=-25$) | +0.477 | $1.0\times 10^{-5}$ | 0.0021 | +0.507 | $2.2\times 10^{-6}$ | 0.0011 |
| Hyperbolic ($\kappa=-4$) | **+0.516** | $1.3\times 10^{-6}$ | 0.0026 | **+0.539** | $3.5\times 10^{-7}$ | 0.0019 |
| Hyperbolic ($\kappa=-1$) | +0.419 | $1.3\times 10^{-4}$ | 0.0034 | +0.421 | $1.2\times 10^{-4}$ | 0.0035 |
| DeepIRL (1,601 params) | +0.205 | 0.071 | 0.084 | +0.228 | 0.045 | 0.056 |

### Key Findings
- **Curvature choice drives accuracy**: Moving from flat space ($\kappa = 0$) to negative curvature yields a sharp gain, with $\kappa = -4$ delivering the strongest overall results across Objectworld sample scaling, object density, museum ADE/FDE, and co-attendance alignment (raw $r = +0.516$, partial $r = +0.539$).
- **Only hyperbolic geometry captures statistically significant conjunctive behavior**: Classic and Euclidean models show essentially zero correlation with visitor co-attendance (permutation $p \ge 0.48$). Despite its 1,601 parameters, DeepIRL fails to reach permutation significance on the 18-trajectory training set (partial permutation $p = 0.056$), whereas all three hyperbolic curvatures remain highly significant ($p \le 0.0035$).
- **Not an artifact of spatial proximity**: Controlling for physical exhibit-to-exhibit distance slightly strengthens the Hyperbolic ($\kappa = -4$) correlation from $+0.516$ to $+0.539$, ruling out mere proximity as a confound. Mapping the 8 strongest conjunctive pairs onto the gallery floorplan reveals exhibits 3 and 12 as behavioral hubs, while all weakest interactions involve exhibit 6.

## Highlights & Insights
- **Geometric inductive bias over parameter scaling**: Replacing the Euclidean dot product with Lorentzian hyperbolic distance introduces nonlinear cross-feature coupling and dense-object separation without adding a single extra parameter (15 vs 1,601 for DeepIRL), offering an unusually clean inductive bias for data-scarce IRL.
- **Practical Riemannian stabilization recipe**: Identifying the exact failure mechanisms behind $1/\sinh(d)$ gradient collapse, Minkowski-norm cancellation, and $\cosh/\sinh$ overflow—and resolving them with a simple practical gradient and Euclidean step-norm cap ($S_{\max} = 5$)—makes Lorentz-manifold IRL easy to implement and transfer to other hyperbolic RL settings.
- **Bridging IRL and neuroscience conjunctive coding**: Combining two-way ANOVA residuals, mixed second differences, and Mantel permutation tests against model-free behavioral co-attendance turns the learned reward surface into an interpretable scientific instrument for studying foraging and spatial decision-making.

## Limitations & Future Work
- **Discrete manual curvature selection**: Curvature $\kappa = -1/R^2$ is currently swept over a fixed discrete set ($\{-1, -4, -25\}$); the authors plan to learn curvature adaptively via a Bayesian approach in future work.
- **Scope limited to discrete gridworld MaxEnt IRL**: All experiments rely on exact soft value iteration over discrete grids (32×32 Objectworld and 0.3 m museum cells), leaving continuous-control and sample-based or adversarial IRL extensions (e.g., AIRL) untested.
- **Small real-world sample and trajectory-level dependence**: The HUMEX evaluation uses only 26 trajectories (4 held out for testing), and as the authors explicitly note, the Mantel permutation test accounts for pairwise dependence among the 78 exhibit pairs but not trajectory-level non-independence; testing on larger behavioral cohorts and paired neural recordings remains open.

## Related Work & Insights
- **vs Classic MaxEnt IRL (Ziebart et al., 2008)**: Both share the same maximum-entropy trajectory distribution and $d$-parameter budget, but Classic MaxEnt IRL uses a flat dot product that forces additive feature independence, whereas Hyperbolic IRL captures non-separable feature conjunctions and dense-object separation.
- **vs DeepIRL (Wulfmeier et al., 2015)**: DeepIRL uses a neural network to approximate nonlinear rewards, offering flexibility at high data volume but requiring over 100× more parameters on the museum task (1,601 vs 15); Hyperbolic IRL generalizes better in low-data regimes and exposes interpretable pairwise feature coupling.
- **vs Hyperbolic Distance Embeddings (Praturu & Sharpee, 2025; Nickel & Kiela, 2018)**: Prior work established Lorentzian optimization and distance-based similarity in matrix factorization and hierarchical embeddings; this paper adapts the framework to inverse reinforcement learning and adds step-capped Riemannian stability plus behavioral conjunctive-effect validation.

## Rating
- Novelty: ⭐⭐⭐⭐☆ First work to parameterize MaxEnt IRL rewards via tunable-curvature Lorentzian hyperbolic distance and connect the resulting non-separable reward structure to conjunctive coding.
- Experimental Thoroughness: ⭐⭐⭐☆☆ Rigorous sweeps over sample size, transfer, object density, and Mantel/partial-correlation checks, though limited to discrete grid environments, a small 26-trajectory human dataset, and plotted rather than tabulated EVD/ADE/FDE metrics.
- Writing Quality: ⭐⭐⭐⭐☆ Clear motivation, thorough mathematical and numerical-stability derivations in the appendix, and candid discussion of statistical and modeling caveats.
- Value: ⭐⭐⭐⭐☆ Provides a lightweight, interpretable geometric framework well suited for behavioral neuroscience, foraging analysis, and low-data inverse reinforcement learning.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Outperforming 1000 Euclidean Layers With Hyperbolic Contrastive RL](outperforming_1000_euclidean_layers_with_hyperbolic_contrastive_rl.md)
- [\[ICLR 2026\] Understanding and Improving Hyperbolic Deep Reinforcement Learning](../../ICLR2026/reinforcement_learning/understanding_and_improving_hyperbolic_deep_reinforcement_learning.md)
- [\[ICML 2026\] Distributional Inverse Reinforcement Learning](../../ICML2026/reinforcement_learning/distributional_inverse_reinforcement_learning.md)
- [\[ICLR 2026\] GRACE: A Language Model Framework for Explainable Inverse Reinforcement Learning](../../ICLR2026/reinforcement_learning/grace_a_language_model_framework_for_explainable_inverse_reinforcement_learning.md)
- [\[ICLR 2027\] IDRF: Inverse-Distilled Reward Fine-Tuning of Masked Discrete Diffusion Models](idrf_inverse-distilled_reward_fine-tuning_of_masked_discrete_diffusion_models.md)

</div>

<!-- RELATED:END -->
