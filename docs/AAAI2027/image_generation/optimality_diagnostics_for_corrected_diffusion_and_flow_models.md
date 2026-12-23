---
title: >-
  [Paper Note] Optimality Diagnostics for Corrected Diffusion and Flow Models
description: >-
  [AAAI 2027][Image Generation][Path Diagnostics] Endpoint factorization and action duality diagnose and select feasible corrections for frozen diffusion and flow models.
tags:
  - AAAI 2027
  - Image Generation
  - Diffusion Models
  - Flow Matching
  - Path Diagnostics
content_hash: 4baa39c3dcca96f5
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/image_generation/optimality_diagnostics_for_corrected_diffusion_and_flow_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/image_generation/optimality_diagnostics_for_corrected_diffusion_and_flow_models/) for clean math rendering, diagrams, and cross-venue search.

# Optimality Diagnostics for Corrected Diffusion and Flow Models

**Conference**: AAAI 2027 (acceptance author-reported, not independently verified)  
**arXiv**: [2612.07068](https://arxiv.org/abs/2612.07068)  
**Area**: Image Generation  
**Keywords**: diffusion model, flow matching, Schrödinger bridge, path diagnostics, action duality  
**Web**: [https://en.papernotes.org/AAAI2027/image_generation/optimality_diagnostics_for_corrected_diffusion_and_flow_models/](https://en.papernotes.org/AAAI2027/image_generation/optimality_diagnostics_for_corrected_diffusion_and_flow_models/)  

## TL;DR

The paper uses recorded trajectories to test whether diffusion and flow corrections produce their actual endpoint distributions at minimum cost, then uses that diagnostic to select feasible image reconstruction policies without retraining the generator.

## Background & Motivation

Image inpainting and super-resolution often add projection or observation-residual guidance to the sampling process of an existing generator. This can improve agreement with the observation, but the observation error only sees the final output, not unnecessary control along the way. Two corrections can even induce exactly the same terminal distribution at different path costs. Stronger control is not necessarily wasteful, and weaker control is not necessarily efficient.

Schrödinger bridges and dynamic optimal transport offer a reference at the path level, but typical solvers start with a prescribed target law. Here the target law only emerges after the correction runs, and changing the policy can change that law. Fitting a neural bridge or learning an optimal flow for every candidate would make this reference difficult to use as a routine sampler diagnostic.

**Core idea: fix the endpoints induced by each candidate, test optimality with stochastic endpoint factorization or deterministic action duality, and use the path diagnostic to select policies only after enforcing task feasibility.**

## Method

### Overall Architecture

The inputs are a fixed set of correction policies, a shared uncorrected reference process, and paired pilot trajectories. Endpoint feasibility screening removes candidates that miss the task tolerance and defines the comparator for each candidate using its own conditional endpoint marginals. The noise level determines whether to use the stochastic factorization diagnostic or deterministic action duality. Feasible policy freezing then fits and compares the diagnostics on pilot conditions; only the selected correction runs on unseen conditions, without retuning on test image quality.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Reference process and paired paths"] --> B["Endpoint feasibility screening"]
    B -->|Positive noise| C["Stochastic factorization diagnostic"]
    B -->|Zero noise| D["Deterministic action duality"]
    C --> E["Feasible policy freezing"]
    D --> E
    E --> F["Run the selected policy on unseen conditions"]
```

### Key Designs

**1. Endpoint feasibility screening: separate task success from path optimality**

The uncorrected drift serves as the reference, with $u$ denoting the additional control. At positive noise $\tau>0$, path cost is relative entropy with respect to the reference, multiplied by $\tau$; at zero noise, it is the integral of half the squared correction velocity along candidate trajectories, called the action. The own-endpoint defect $D_\tau$ subtracts the minimum admissible cost for the same endpoints from the candidate's cost. With static context $Z$, such as a label, observation, or degradation operator, the comparison fixes the initial and terminal marginals within each context, not the pooled marginals or the entire joint coupling of endpoints. Equation (4) makes the defect distinct from both total control energy and image error.

The uncorrected reference has zero defect but may fail the observation constraint entirely. A low defect is no substitute for low observation error. Algorithm 1 therefore screens candidates against a prespecified task tolerance and admits only those within it to the path comparison. Finding the best route to a policy's own endpoint does not mean finding the best endpoint for the task.

**2. Stochastic factorization diagnostic: remove the part of path density explained by endpoints**

Competitors with the same endpoints share their endpoint marginals. If the candidate-to-reference density ratio is a product of an initial factor and a terminal factor, changing to another path law with those marginals leaves the expected endpoint log terms unchanged. The relative-entropy decomposition identifies the remaining cost as a nonnegative discrepancy from the optimal bridge (Theorem 1 and Equation (8)). With a regular positive terminal potential, the Doob transform expresses the optimal correction as a potential gradient governed by a viscous Hamilton–Jacobi–Bellman (HJB) equation. The diagnostic avoids recovering this unknown optimal drift. If the candidate is dominated by the reference ($P\ll R$), it fits the square root of the density ratio on reference paths with a product of two nonnegative functions of the individual endpoints and the context. The Hellinger residual $R_H^Z$ is the minimum mean squared fitting error, scaled as $D_\tau^H=2\tau R_H^Z$. With a closed product class and a unique conditional bridge admitting measurable factors, its zero set is exactly the optimum. Evaluation under the reference still sees paths where candidate density is zero.

**When the reference and candidate laws are equivalent, the paper regresses the full path log likelihood ratio on the sum of two conditional endpoint functions, rather than treating raw likelihood-ratio fluctuations as the defect.** With $L=\log(dP/dR)$, the scaled quantity used for local calibration is

$$
D_\tau^{\mathrm{fac}}=\frac{\tau}{2}\inf_{a,b}\mathbb{E}_P\big[(L-a(X_0,Z)-b(X_1,Z))^2\big].
$$

For discrete Markov samplers with the same initial law, $L$ is the sum of corrected-to-reference log transition density ratios, so no bridge needs to be inferred from endpoint samples. The separate zero test divides the unscaled mean squared residual by the average within-context variance, omitting the denominator when that variance vanishes. Policy selection uses the scaled defect per state dimension instead. Given the required integrability and closed additive space, the log residual has the same zero set. Domination without equivalence can make log regression miss paths absent from the candidate; failure even of domination, as in the continuous reflected limit of hard projection under the stated regularity conditions, makes the stochastic diagnostic inapplicable. Proposition 2 establishes second-order equivalence with the true defect only near an optimum at fixed positive noise, under expansion and projection stability assumptions.

**3. Deterministic action duality: subtract the endpoint dual payoff from total action**

Deterministic path laws generally do not admit the stochastic likelihood-ratio approach. The paper keeps the generator and correction fixed, estimates action $A$ from recorded base and correction velocities, and fits a scalar potential $\phi$ depending on time, state, and context. Fitting seeks to maximize the difference between average terminal and initial potential. The potential must satisfy the inviscid HJB inequality $H_0\phi=\partial_t\phi+f_t^0\cdot\nabla\phi+\|\nabla\phi\|^2/2\leq 0$, where $f_t^0$ is the reference velocity. A feasible potential supplies a lower bound on minimum action, so subtracting its endpoint payoff from candidate action gives an upper bound on the defect, tight at a dual optimum. Equation (9) decomposes the true defect into a squared mismatch with the optimal potential gradient and HJB slack accumulated along candidate paths. Only when the slack vanishes does the velocity mismatch give the whole defect.

The fit penalizes positive HJB violations, then subtracts a time-linear term with slope equal to the largest positive held-out collocation violation. This ensures feasibility on recorded points, not across the entire state space. The reported gap is accompanied by root-mean-square and maximum HJB violations. Dividing by candidate action gives a dimensionless check, whereas policy selection uses the gap per state dimension. The positive- and zero-noise defects use compatible scales: Proposition 1 proves $D_\tau\to D_0$ under equicoercivity, variational convergence, convergence of endpoints and constrained minima, and the recovery-sequence assumption. It gives no universal rate for arbitrary policies or numerical estimates.

**4. Feasible policy freezing: distinguish approximate scores from certified rankings**

An exact population zero set does not imply that the log residual ranks policies correctly far from optimality. Theorem 3 instead minimizes the relative entropy from the candidate to a family of exponentially endpoint-tilted reference laws. With attained endpoint duality, this yields the true defect. If the conditionally centered log residual at both the quadratic and global optima admits a population bound independent of evaluation data, the quadratic score yields lower and upper comparisons for the true defect. Strict ordering follows only when the corresponding defect intervals separate. For unbounded Gaussian transitions, Theorem S1 instead estimates the global objective on independent conditions, accounting for inner simulation, function class, optimization, and approximation error under the stated tail and approximation controls.

Diagnostic fitting and evaluation are separated. Multiple paths for one observation reduce inner sampling noise but do not increase the number of independent conditions. The method freezes the lowest-scoring feasible policy in the prespecified candidate set, not a newly trained generator. If global intervals overlap, the empirical score order should not be read as a certified defect order. At test time the sampler simply applies the frozen correction, while image quality is measured on independent conditions.

### A Worked Example

The one-dimensional Brownian example in Figure 1 uses drift $1+\lambda(2t-1)$. The extra drift integrates to zero, so both $\lambda=0$ and $\lambda=1$ end at $\mathcal{N}(1,1)$. The latter nevertheless lags by $1/4$ in mean position at the midpoint and makes up that displacement later. The constant drift is the own-endpoint bridge; the two defects are $0$ and $1/6$. Endpoint metrics cannot distinguish them. The temporal component of the path log ratio cannot be explained by endpoints, and in this particular Gaussian construction the scaled population log residual equals the true defect (Sections S5.1 and S5.7).

## Key Experimental Results

### Main Results

The independent SiT XL 2 ImageNet 256 quality evaluation averages $\tau=0$ and $\tau=1$, with 10,000 outputs for FID 10k. Relative constraint error uses the uncorrected error on the same task as its reference, and the selection threshold is 0.10. The results below are from Table 2 and compare correction policies on one backbone, not competing architectures.

| Task | Policy | Relative constraint error ↓ | FID 10k ↓ | LPIPS ↓ |
|---|---|---:|---:|---:|
| Inpainting | Diagnostic selection | 0.042 | 34.7 | 0.214 |
| Inpainting | Fixed full correction | 0.006 | 39.4 | 0.228 |
| Inpainting | Relaxed correction | 0.073 | 60.6 | 0.429 |
| Fourfold super-resolution | Diagnostic selection | 0.038 | 47.0 | 0.438 |
| Fourfold super-resolution | Fixed full correction | 0.001 | 52.1 | 0.475 |
| Fourfold super-resolution | Relaxed correction | 0.041 | 60.0 | 0.588 |

**On independent ImageNet evaluation, frozen diagnostic selection reduced FID relative to relaxed correction by 42.7% for inpainting and 21.7% for fourfold super-resolution.** Fixed full correction still achieved lower observation error. The main text attributes paired LPIPS effects against relaxed correction to full correction, whereas Section S5.4 attributes the corresponding intervals to diagnostic selection. Given this discrepancy, the note uses only the descriptive LPIPS means in Table 2.

### Ablation Study

The second table compares calibration and path discrimination settings, not retrained generator variants. Gaussian calibration covers dimensions 1, 16, 64, 256, and 1024, with 20 independent replicates and 65,536 fresh evaluation paths per replicate. The three EDM2 schedules share initial states and noise increments and use the same guidance strength of 0.4.

| Source | Variation | Quantity | Result |
|---|---|---|---:|
| Figure 3 | 24 / 48 / 96 training paths per endpoint parameter | Gaussian mean absolute relative error | 4.75% / 2.25% / 1.08% |
| Figure S4 | Dimension 64, affine fit with 128 / 8192 paths | Relative error | 101.0% / 1.14% |
| Figure S4 | Constant endpoint model on the same problem | Relative error | About 302% |
| Table S4 | EDM2 early / uniform / late guidance | Held-out path score | 26.0 / 2293.7 / 30982.1 |
| Table S4 | EDM2 early / uniform / late guidance | Scaled action | 12.6 / 140.4 / 461.3 |

### Key Findings

- Estimates in the zero-defect Gaussian setting were below $1.14\times10^{-9}$ (Figure 3). The constant endpoint model still produced large errors on held-out paths, so holding out evaluation data does not replace checking model capacity.
- The three SiT schedules approached their independently fitted zero-noise scores, with fitted small-noise slopes of 1.87–1.94 (Figure 4). This is an empirical finding, not a rate guaranteed by Proposition 1.
- Paired tests found no significant differences in EDM2 terminal class metrics, entropy, or diversity after Holm correction. This neither establishes equal endpoint distributions nor certifies the path score ratios as ratios of true defects.
- At 1024 pixels, SD3 Medium selected nonfull corrections on all three tasks. All remained feasible and on the empirical observation-error versus LPIPS Pareto set on the independent COCO cohort. Endpoint duality explained 75%, 80%, and 66% of the selected actions and changed the action-only choice on both inpainting tasks (Figure 5 and Section S5.5).

## Highlights & Insights

- A candidate's action can be separated into the cost required by its endpoints and the excess cost of its particular route. This explains why comparing raw control expenditure can lead to different choices.
- Computing the square-root residual under the reference does more than change variables. It keeps zero candidate-density regions in the loss and exposes false zeros that log regression can produce under nonequivalence.
- Using paired pilot paths for selection and independent conditions for quality reporting separates the diagnostic signal from test-set tuning. The same split is useful when comparing constrained samplers under a new observation operator.

## Limitations & Future Work

- The method needs full paths and either computable transition likelihoods or correction velocities. A black-box interface returning only final images is insufficient, and singular transitions cannot be forced into stochastic regression.
- Finite-sample estimates depend on endpoint model capacity, fitting error, and the number of independent conditions. Population rankings require additional assumptions, and the SD3 collocation checks do not certify global dual feasibility.
- Gains observed for fixed references, candidate sets, and task tolerances do not guarantee that quality improves monotonically with the defect on new tasks. Future evaluations could calibrate independently across references and observation operators, then report unresolved policy pairs and uncovered regions separately.

## Related Work & Insights

- **vs Schrödinger bridge solvers**: These usually learn transport for prescribed endpoints. This paper uses the bridge's optimality structure to test existing corrections without training a separate bridge for each candidate.
- **vs path log-variance methods**: Raw variance can remain nonzero for an optimal bridge with nonconstant endpoint factors. Removing the endpoint-explainable component makes the zero set correspond to own-endpoint optimality.
- **vs HOTA**: HOTA learns both velocity and potential. This paper fixes velocity and fits only a dual witness, so the learned potential is not itself a new sampling policy.

## Rating

- Novelty: 4/5. Turns endpoint factorization and action duality into comparable sampling diagnostics rather than solving for a new generative path.
- Experimental Thoroughness: 4/5. Combines solvable Gaussian calibration with several image backbones, though the policy sets are limited.
- Writing Quality: 4/5. The boundaries of zero testing and ranking are clear, but the attribution of some paired effects needs clarification.
- Value: 4/5. Provides a decision criterion separate from image quality when full constrained-generation trajectories are available.
