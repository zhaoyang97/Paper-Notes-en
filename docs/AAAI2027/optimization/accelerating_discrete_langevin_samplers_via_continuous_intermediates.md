---
title: >-
  [Paper Note] Accelerating Discrete Langevin Samplers via Continuous Intermediates
description: >-
  [AAAI 2027][Others][Discrete sampling] A projected continuous intermediate guides parallel discrete Langevin proposals, with optional Metropolis–Hastings correction.
tags:
  - AAAI 2027
  - Others
  - Discrete sampling
  - Langevin proposals
  - Markov chain Monte Carlo
content_hash: f032b44cc6715902
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/optimization/accelerating_discrete_langevin_samplers_via_continuous_intermediates/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/optimization/accelerating_discrete_langevin_samplers_via_continuous_intermediates/) for clean math rendering, diagrams, and cross-venue search.

# Accelerating Discrete Langevin Samplers via Continuous Intermediates

**Conference**: AAAI 2027 (acceptance as stated by the authors)  
**arXiv**: [2612.09123](https://arxiv.org/abs/2612.09123)  
**Area**: Optimization  
**Keywords**: discrete sampling, Markov chain Monte Carlo, Langevin proposals, continuous intermediates, Metropolis–Hastings  
**Web**: [https://en.papernotes.org/AAAI2027/optimization/accelerating_discrete_langevin_samplers_via_continuous_intermediates/](https://en.papernotes.org/AAAI2027/optimization/accelerating_discrete_langevin_samplers_via_continuous_intermediates/)  

## TL;DR

Before drawing each discrete proposal, cDLS takes a gradient step to a continuous intermediate and recomputes the gradient there to guide a parallel discrete update; the unadjusted variant performs well on fixed Ising and RBM targets, while the adjusted variant is more robust when training deep energy-based models.

## Background & Motivation

Sampling a discrete energy-based model is not about finding the highest-scoring configuration. The chain needs to visit configurations in proportion to their target probabilities. Gibbs sampling often updates one coordinate at a time; when many variables interact, changing just one may do little to move the chain. Gibbs with Gradients (GWG) uses gradient information to select a coordinate to flip, whereas the discrete Langevin proposal (DLP) uses one gradient evaluation to assign weights for all coordinates at once. This parallelism belongs to the proposal, not to the target distribution, whose variables can still be dependent.

DLP already uses a differentiable extension of the energy function, but evaluates its gradient only at the current discrete configuration. If the gradient changes direction shortly after leaving that vertex, a first-order extrapolation from the vertex may miss useful moves. Running the entire chain in continuous space and discretizing only at the end raises a different problem: ensuring that the mapped samples follow the original distribution. This paper keeps the original target space but changes where each proposal reads the local geometry. **Core Idea**: take a short deterministic excursion into continuous space, then use the gradient at its endpoint to propose a discrete candidate, recording only discrete states in the chain.

## Method

### Overall Architecture

The sampler takes a finite coordinate-factorized discrete space, an unnormalized log weight $U$ with a differentiable extension, an initial state, and two step sizes. The target weights are proportional to $\exp(U)$. Each iteration applies a gradient step and projection to obtain the continuous intermediate, draws a candidate through a parallel discrete proposal, and then uses an optional MH correction to decide whether to move. Both branches return a sequence of discrete states. When used to train an energy-based model, the sampler runs inside each training iteration, separately from the optimizer, to provide samples for expectations under the model distribution.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Current discrete state"] --> B["Gradient step and projection"]
    B --> C["Parallel discrete proposal"]
    C -->|cDMALA| D["Optional MH correction"]
    C -->|cDULA| E["Next discrete state"]
    D -->|Accept candidate or retain current state| E
```

### Key Designs

**1. Gradient step and projection: explore within a feasible region**

From the current discrete state $\theta$, the sampler takes one step in the direction of increasing $U$, then projects in Euclidean distance onto a closed convex set $K$ containing the discrete space (Eqs. 6–7).

$$
\theta_c=\operatorname{Proj}_K\!\left(\theta+\frac{\alpha_0}{2}\nabla U(\theta)\right).
$$

For $\{0,1\}^d$, one can choose the unit box and clip each coordinate. Projection is not rounding: an intermediate can still lie between two discrete values. This step adds no Gaussian noise and does not produce a continuous sample to retain. The exploration step size $\alpha_0$ controls the displacement and recovers the original state when set to zero. If the gradient pushes the intermediate beyond the discrete space, projection prevents the next proposal from relying too heavily on the extension far from the feasible region. Even with identical weights at the discrete vertices, different differentiable extensions can yield different intermediates and proposals.

**2. Parallel discrete proposal: reevaluate the gradient at the intermediate**

The sampler recomputes the gradient at the continuous intermediate, then scores discrete values coordinate by coordinate using that gradient and their distance from the intermediate. For a candidate value $v\in\Theta_i$ of coordinate $i$, Eq. 10 gives the weight

$$
q_i(v\mid\theta_c)\propto\exp\!\left[\frac12\nabla_i U(\theta_c)(v-\theta_{c,i})-\frac{(v-\theta_{c,i})^2}{2\alpha}\right].
$$

The first term assesses the candidate's direction using the gradient at the new location; the second penalizes moves far from that location. Increasing $\alpha$ weakens the distance penalty. Because the exponent is additive and the allowed states form a Cartesian product, each coordinate can be normalized separately without enumerating the entire space. For binary variables, the two weights can be normalized to obtain a flip probability (Appendix A), allowing several bits to flip in one iteration. For categorical variables, the sampler scores the one-hot candidates (Appendix B). Neither case amounts to rounding the intermediate or treating a deterministic gradient step as a discrete update.

**3. Optional MH correction: separate candidate generation from target invariance**

The unadjusted variant, cDULA, simply writes the candidate into the chain. To leave the target distribution exactly invariant, the adjusted variant repeats the excursion and projection starting from the candidate $\theta'$ to obtain a reverse intermediate $\theta_c'$, then computes the probability of proposing the original configuration from there. cDMALA accepts according to Eq. 11 and otherwise stays put:

$$
A(\theta\!\to\!\theta')=\min\!\left\{1,\exp\!\big[U(\theta')-U(\theta)\big]\frac{q(\theta\mid\theta_c')}{q(\theta'\mid\theta_c)}\right\}.
$$

Both proposal probabilities are products of normalized coordinate probabilities. Comparing only unnormalized scores or reusing the forward intermediate for the reverse calculation would give a different rule. The target's partition function cancels in the ratio. Detailed balance holds with respect to the original discrete target; the continuous intermediate need not follow any particular marginal distribution. The costs are the extra work of forming the reverse proposal and the lack of progress when a candidate is rejected.

The paper distinguishes two theoretical results. Theorem 1 and Appendix E concern cDULA without projection. For a log-quadratic energy and the minimum unit separation between discrete states used in the proof, the chain is reversible with respect to its own stationary distribution. The theorem guarantees convergence of that distribution to the target as the discrete step size satisfies $\alpha\to0$ and $\alpha_0=o(\alpha)$. The bias bound includes an extra term of order $\alpha_0/\alpha$ and an exponential term; even when positive curvature reduces the latter, this does not establish a reduction in total bias. The result does not guarantee that projected cDULA is unbiased at fixed step sizes.

Theorem 2 and Appendix F instead concern projected cDMALA. When the energy gradient is Lipschitz continuous, the nonexpansiveness of projection controls the intermediate's displacement and thereby bounds differences in proposal log weights. This yields a positive transition lower bound proportional to the target distribution and uniform over starting states, giving geometric convergence in total variation and a central limit theorem for sample means. At fixed $\alpha$, introducing $\alpha_0$ does not increase this conservative lower bound. The theorem guarantees convergence, not faster convergence than DMALA. Asymptotic normality of the sample mean does not imply independent draws.

### A Worked Example

Consider the binary implementation in Appendix A and start from $(0,1)$. If the gradient pushes the first coordinate into the box and the second out of it, projection can leave the first coordinate between 0 and 1 while clipping the second back to 1. The sampler then assigns probabilities to both 0 and 1 for each bit. If both draws differ from the original values, the candidate is $(1,0)$. cDULA moves there directly; cDMALA first constructs a separate intermediate from $(1,0)$ and compares the probability of proposing $(0,1)$ in reverse with that of proposing $(1,0)$ forward. The example uses no numerical gradients or acceptance rates; it illustrates how one iteration can change several bits.

## Key Experimental Results

### Main Results

Sampling from a fixed distribution and training an EBM answer different questions. The former tests how well the chain explores a known target; the latter tests whether negative samples can support parameter learning. The deep EBM experiments use a ResNet to represent the energy and train through persistent contrastive divergence (PCD) with a replay buffer. Each parameter update uses 10 sampling steps, except on Caltech Silhouettes, which uses 30. The table reports test log-likelihood estimated by annealed importance sampling (AIS), not sampling time or exact likelihood.

| Dataset | Metric | Ours: cDULA / cDMALA | Best baseline: ACS | Gain of best variant |
|---|---|---:|---:|---:|
| MNIST | Test log-likelihood ↑ | -80.42 / -79.55 | -79.76 | +0.21 |
| Dynamic MNIST | Test log-likelihood ↑ | -79.50 / -79.62 | -79.70 | +0.20 |
| Omniglot | Test log-likelihood ↑ | -111.72 / -91.01 | -91.32 | +0.31 |
| Caltech Silhouettes | Test log-likelihood ↑ | -102.56 / -87.82 | -88.34 | +0.52 |

Sources: Table 1 and Appendix Table 5. The gain subtracts ACS from the better of the two proposed variants; it does not mean both beat ACS. cDMALA beats ACS on all four datasets, whereas cDULA beats it only on Dynamic MNIST.

For fixed RBMs, chains start from random states and target the pretrained model's visible-variable marginal. Figure 3 compares samples with a Block-Gibbs reference via maximum mean discrepancy (MMD), the distance between mean embeddings in a kernel feature space. Appendix G.3 also reports effective sample size (ESS) from 100 parallel chains of 5,000 steps each. ESS expresses an autocorrelated sample in terms of an equivalent count of independent draws; it is not ESS per second or a measure of distributional accuracy. The three rows below are from Appendix Table 3 and preserve its ± notation.

| Dataset | Metric | cDULA | cDMALA | Best prior baseline for the row: ACS |
|---|---|---:|---:|---:|
| MNIST | ESS ↑ | 1948.68±1868.10 | 989.63±1518.10 | 878.55±768.21 |
| Fashion | ESS ↑ | 1357.86±1555.12 | 781.11±1387.46 | 977.23±1029.32 |
| Omniglot | ESS ↑ | 709.58±1395.64 | 504.40±1104.62 | 573.49±807.91 |

### Ablation Study

These are variant and sensitivity comparisons, not a full factorial ablation. The matched-step-size Ising comparisons differ from the standard main-experiment setup in Appendices G.1–G.2. The table reports trends stated by the authors rather than inferring curve values from axis labels in the text extraction.

| Config | Metric | Note |
|---|---|---|
| RBM: no projection, with MH | Acceptance probability 0.001% | Unprojected example in Appendix C |
| RBM: with projection and MH | Average acceptance probability 62% | cDMALA comparison in Appendix C, separate from the per-dataset values in Appendix Table 4 |
| 5 × 5 Ising: DULA vs cDULA, $\alpha=0.2$ | Log MMD curve | Fig. 2(d): DULA is unstable; cDULA stays stable over the reported budget |
| 5 × 5 Ising: DULA vs cDULA, $\alpha=0.1$ | Finite-step sampling performance | Main-text Ising results: cDULA's advantage persists at the smaller shared step size |

### Key Findings

- On the fixed Ising distribution, cDULA has the highest ESS per second among the methods in Figure 2(a). For both configurations of coupling strength and external field, it has the lowest or competitive RMSE between the empirical and true means. Low RMSE under a finite budget does not imply zero stationary bias.
- The ESS advantage on fixed RBMs does not automatically translate into better learning. For example, on Omniglot RBM learning, Appendix Table 6 reports an AIS log-likelihood of -190.47 for cDULA, below -177.83 for the structure-specific Block-Gibbs sampler. This is separate from the deep EBM experiment.
- The metrics for binary Bayesian neural networks in Appendix Table 7 also need to be read separately: on COMPAS, cDULA has the lowest test RMSE, 0.4674±0.0029, but its training log-likelihood of -0.3431±0.0001 is below Gibbs at -0.3102±0.0029.

## Highlights & Insights

- The continuous extension is a tool for constructing proposals rather than a continuous model that redefines the target. Different extensions can therefore affect exploration efficiency without changing the discrete target of the MH-adjusted chain.
- The two step sizes have distinct roles: $\alpha_0$ changes where the gradient is evaluated, while $\alpha$ controls the penalty for discrete displacement. Comparing DULA and cDULA at the same discrete step size tests whether the benefit comes solely from weakening that penalty.
- Projection does more than enforce feasibility: it changes MH acceptance. Looking at acceptance, ESS, and distributional error together helps distinguish frequent rejections, high sample autocorrelation, and exploration of the wrong regions.

## Limitations & Future Work

- The sampler needs a meaningful differentiable extension and exploits a product structure for parallel proposals. Its normalization scheme cannot be carried over unchanged to global combinatorial constraints that preclude choosing coordinates independently.
- The paper does not establish an adaptive rule for $\alpha_0$; Appendix G.4 leaves cross-dataset tuning for RBM learning as future work. Extra gradient evaluations are not free either, so comparisons should report iterations, gradient evaluations, and wall-clock time.
- For deep EBM learning, Appendix G.1 Table 2 lists the cDULA step size as $0.15$, while the prose in G.4 gives $0.1$; neither is selected here as the reproduction setting. Table 1's final likelihoods also cannot independently establish the stability claim. Consult the paper for notation that is unclear in the text extraction.

## Related Work & Insights

- **vs DULA / DMALA**: cDLS retains the factorized discrete Langevin proposal and optional MH, but moves the proposal's reference point and gradient evaluation to the continuous intermediate. Setting $\alpha_0=0$ recovers the corresponding baseline.
- **vs GWG**: GWG uses gradients to weight flip locations. The cGWG variant in Appendix D also introduces an intermediate but still updates one coordinate at a time. Figure 4 compares RBM MMD against both steps and time, showing that the idea does not rely on parallel multi-bit updates.
- **vs ACS**: ACS uses a cyclical schedule to change sampling behavior, while cDLS changes the local information used by each proposal. These can be controlled separately; whether combining them helps would need a controlled comparison.

## Rating

- Novelty: 4/5 — Adds a deterministic continuous excursion to the discrete proposal rather than just retuning its original step size.
- Experimental Thoroughness: 4/5 — Covers fixed targets, energy-based learning, and posterior sampling, but lacks a unified comparison by gradient cost.
- Writing Quality: 4/5 — The algorithm and the two theoretical results are easy to compare, but the appendix leaves the step size ambiguous.
- Value: 4/5 — Offers a testable modification to existing gradient-based discrete samplers, with applicability still dependent on the extension and tuning.
