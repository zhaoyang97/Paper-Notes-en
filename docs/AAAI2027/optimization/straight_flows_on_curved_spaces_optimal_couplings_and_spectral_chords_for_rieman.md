---
title: >-
  [Paper Note] Straight Flows on Curved Spaces: Optimal Couplings and Spectral Chords for Riemannian Flow Matching
description: >-
  Optimal endpoint coupling removes within-plan geodesic supervision variance, while spectral chords replace simulated training paths on meshes.
tags:
  - AAAI 2027
  - 3D Vision
  - Riemannian flow matching
  - Optimal transport
  - Spectral chords
content_hash: b15a8138041745d4
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/optimization/straight_flows_on_curved_spaces_optimal_couplings_and_spectral_chords_for_rieman/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/optimization/straight_flows_on_curved_spaces_optimal_couplings_and_spectral_chords_for_rieman/) for clean math rendering, diagrams, and cross-venue search.

# Straight Flows on Curved Spaces: Optimal Couplings and Spectral Chords for Riemannian Flow Matching

**Conference**: AAAI 2027 (acceptance author-reported, not independently verified)  
**arXiv**: [2612.10304](https://arxiv.org/abs/2612.10304)  
**Code**: [https://github.com/wenjie-cai-cdqg/rocfm](https://github.com/wenjie-cai-cdqg/rocfm)  
**Area**: Optimization  
**Keywords**: Riemannian flow matching, optimal transport, geodesics, cut locus, spectral chords  
**Web**: [https://en.papernotes.org/AAAI2027/optimization/straight_flows_on_curved_spaces_optimal_couplings_and_spectral_chords_for_rieman/](https://en.papernotes.org/AAAI2027/optimization/straight_flows_on_curved_spaces_optimal_couplings_and_spectral_chords_for_rieman/)  

## TL;DR

RO-CFM pairs noise with data by optimal transport and replaces numerical path simulation on meshes with spectral chords: the former eliminates supervision variance within an optimal geodesic plan, while the combined mesh recipe achieves about 13 times the end-to-end training throughput of original RFM on a torus mesh.

## Background & Motivation

Riemannian flow matching (RFM) turns distribution generation on a manifold into supervised learning: draw a point from the base distribution and another from the data distribution, sample a time on the conditional path connecting them, and regress its tangent velocity. Geometries such as spheres admit closed-form geodesics and therefore direct supervision. On an ordinary triangle mesh, however, obtaining the target at a particular time typically requires integrating a spectral-premetric descent field. The other RFM default is to draw the two endpoints independently. Fixing the endpoint distributions does not fix where a path goes in between, or which way it points there.

The regressor sees time and position, not the endpoint pair that supplied the training target. If paths prescribe different velocities at the same place and time, a bigger network can only fit their average more closely. Separately, small changes to a near-antipodal endpoint on a sphere can sharply rotate the initial geodesic direction. The first is a statistical conflict between conditional velocities; the second is geometric sensitivity of the target to an endpoint. Removing a few unstable pairs need not solve both. **Core Idea**: optimize endpoint pairing to reduce conflicts in geodesic supervision, then use the same spectral distance for mesh pairing and construct conditional paths as directly queryable spectral chords.

## Method

### Overall Architecture

Training takes samples from the base and data distributions and the known geometry. Optimal Pairing first reassigns endpoints within the batch; a closed-form geodesic or Spectral Chord Decoding then provides the position and tangent velocity at a random time for the original RFM regression loss. Inference uses neither the pair assignments nor the conditional paths: it samples from the base distribution, integrates the learned velocity field, and returns new points on the manifold.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Two sample batches and geometry"] --> B["Optimal Pairing"]
    B -->|Closed-form geodesics| C["Get geodesic position and velocity"]
    B -->|Triangle mesh| D["Spectral Chord Decoding"]
    C --> E["Train the velocity field"]
    D --> E
    E -->|Use the trained field at inference| F["Integrate from base samples<br/>Return manifold samples"]
```

### Key Designs

**1. Optimal Pairing: make geodesic targets agree at the same place and time**

In each batch, RO-CFM solves an assignment between base and data samples that minimizes squared geodesic cost, then constructs velocity supervision from the new pairs; on meshes, it substitutes squared spectral distance. With equal batch sizes, the Hungarian algorithm assigns each endpoint exactly once. Reordering leaves the empirical marginals unchanged and preserves the original marginals after averaging over random batches. Exact assignment costs $O(B^3)$. The paper also tests entropic Sinkhorn with $K$ iterations at $O(KB^2)$, but soft assignments do not inherit the zero-variance guarantee of exact optimal plans.

View the conditional velocity $u_t$ as a vector drawn in the tangent space at the path position $x_t$. Its conditional mean $\bar u_t(x_t)$ is the regressor's best possible target. For square-integrable conditional velocities, Theorem 4.1 gives the exact decomposition:

$$
\mathcal L(\theta)=\mathbb E\|v_\theta(t,x_t)-\bar u_t(x_t)\|_{g(x_t)}^2+\mathbb E\|u_t-\bar u_t(x_t)\|_{g(x_t)}^2.
$$

Better fitting can reduce the first term; the second is a variance floor for the chosen coupling and path family. For constant-speed minimizing geodesics, Theorem 4.2 invokes cyclical monotonicity of optimal transport: if two paths meet at the same interior time, swapping their destinations cannot reduce total cost, yet routing the swapped paths through the meeting point gives a strictly lower upper bound if their speeds differ. If the speeds agree, equality requires the spliced curves to be minimizing too. They cannot have a corner at the junction, so the velocity vectors agree. The optimal plan thus has zero supervision variance at interior times without a density or Monge-map assumption. This applies to an individual exact optimal batch or the population optimum; mixing random batches can create conflicts again.

The cut locus is a separate issue. As two endpoints on the sphere approach antipodes, the logarithm map amplifies transverse endpoint perturbations by $d/\sin d$, which diverges as $d$ approaches $\pi$. On a compact manifold with an absolutely continuous base, the population optimal plan almost surely avoids the cut locus. Finite-batch reassignment can remove long pairs when a shorter swap exists, but does not guarantee cut-locus avoidance for arbitrary marginals. If all mass must move from one point to its antipode, no optimal plan can avoid that cut pair.

**2. Spectral Chord Decoding: replace target-path integration with one nearest-triangle query**

Original RFM on meshes already uses weighted Laplace–Beltrami eigenfunctions to define a spectral premetric. This paper uses the same coordinates as an embedding $\Phi$: eigenfunction values are stored at vertices and interpolated barycentrically, leaving the embedded mesh piecewise planar. Linearly interpolate the two embedded endpoints, find the nearest point on the embedded mesh, then map its barycentric coordinates back onto the original face. With $\operatorname{dec}$ denoting this decoding, the supervised position is:

$$
x_t=\operatorname{dec}\big((1-t)\Phi(x_0)+t\Phi(x_1)\big).
$$

Each query freezes the selected face and uses forward-mode differentiation to get the local velocity. This requires $O(Fk)$ parallelizable arithmetic for $F$ faces and spectral dimension $k$; evaluating an earlier time is not required. Injectivity permits unambiguous recovery of the endpoints, but not necessarily a continuous decode in between. At the medial axis of the embedded surface, the nearest point can switch to a distant face, and the local derivative does not record that jump. A continuous piecewise-affine decode is absolutely continuous; a path with jumps does not provide defect-free flow matching supervision.

This explains why the mesh assignment and path construction use the same spectral distance. Let $\rho(h)$ be the minimum embedded separation of points that are at least $h$ apart in the original space. A jump of size at least $h$ requires a chord at least $\rho(h)$ long. If this radius is positive, the probability of such a jump is bounded by the mean squared chord length divided by $\rho(h)^2$; the numerator is exactly what the assignment minimizes. Proposition 5.4 also bounds endpoint ambient $W_1$ by the sum of root-mean-square regression misfit and expected cumulative jump length, multiplied by a Lipschitz amplification factor. This requires a continuously differentiable field and exact integration. It is a qualitative explanation, not a numerical error certificate for piecewise projected Euler sampling.

### A Worked Example

Consider sending all mass at the origin on the real line equally to $-1$ and $1$ (Appendix C). The two minimizing line segments are disjoint at every interior time, so location determines velocity and the time-integrated variance floor is zero. At the initial point, however, the two velocities average to zero, so a deterministic one-step update with that mean stays at the origin.

A population Monge plan with almost surely unique minimizing geodesics rules out this initial split. Given the exact marginal velocity, an exponential-map Euler step follows the same geodesic to the next time. Corollary 4.4 therefore permits any time partition, including a single step. The experiments use a learned field and projected Euler; one-step convergence is not an empirical guarantee. Here “straight” means a constant-speed geodesic with zero covariant acceleration, not a field that varies slowly over space.

## Key Experimental Results

### Main Results

Table 2 compares independent RFM with optimally coupled RO-CFM across three seeds. The threshold is 1.15 times the mean converged $W_1$ across the two arms; each reports the median number of Euler steps to reach it. Converged $W_1$ is measured at the largest evaluation step count (50, or 100 for SPD). The floor ratios are nearest-neighbor conditional-variance estimates at $B=256$, not the theoretical floors or ratios of final training losses.

| Manifold and target | Estimated floor reduction | Converged $W_1$: RFM / RO-CFM | Steps to threshold: RFM / RO-CFM |
|---|---:|---:|---:|
| $S^2$, vMF-4 | 80× | 0.071 / 0.071 | 12 / 2 |
| $T^2$, wrap-5 | 58× | 0.115 / 0.111 | 20 / 2 |
| $H^2$, wrap-4 | 39× | 0.116 / 0.114 | 20 / 6 |
| SPD(2) | 15× | 0.109 / 0.109 | 20 / 8 |

At the shared quality threshold, RO-CFM needs 2–8 steps across the four simple manifolds, versus 12–20 for independent pairing. On real geophysical events, the four spherical benchmarks improve held-out negative log-likelihood (NLL) at equal budget, but these results are not directly comparable to published RFM results with a larger budget (Table 3). The land-mesh model generates no points over the ocean because the support is imposed, not because it discovers coastlines.

### Ablation Study

Table 4 crosses path family and coupling on the same genus-1 mesh. $W_1@50$ measures distance to held-out data by matching samples generated with 50 Euler steps, using the spectral premetric as matching cost here. Jump rates are reported only for chords. Iterations per second measure end-to-end throughput for the paper's training recipes, not inference speed.

| Path | Coupling | Spectral-premetric $W_1@50$ | Iterations/sec | Jump rate |
|---|---|---:|---:|---:|
| Numerical simulation | Independent (RFM) | 0.156 ± 0.009 | 4.0 | — |
| Numerical simulation | Optimal | 0.107 ± 0.006 | 3.9 | — |
| Spectral chords | Independent | 0.209 ± 0.009 | 68.4 | 94% |
| Spectral chords | Optimal | 0.145 ± 0.008 | 53.1 | 11% |

The sphere ablation (Table S2) shows that merely restricting near-cut pairs improves NLL from 0.849 to 0.841, close to the exact optimal pairing result of 0.839. The respective final losses are 0.767, 0.673, and 0.006. These latter numbers are final losses, not direct estimates of the variance floor.

### Key Findings

- The hyperbolic plane has no cut locus yet shows a 38.6-fold reduction in the estimated floor (Figure S2, rounded to 39-fold in Table 2). Velocity conflicts and cut-locus sensitivity are thus distinct mechanisms.
- Optimal chords are about 13 times faster than independently paired simulated paths, with spectral-premetric quality close within seed variability; optimal pairing with simulation still achieves the lowest converged distance. Appendix H also finds a substantial simulation cost after matching network evaluations, so fewer supervision points alone do not account for the throughput gain.
- Appendix F measures a reduction in expected cumulative jump length from 1.31 to 0.11 on the torus mesh. This roughly 12-fold change is neither the jump rate in Table 4 nor the factor by which endpoint error fell.

## Highlights & Insights

- The variance decomposition explains why it can pay to change the supervision rather than the network: when inputs do not identify their endpoint pair, more expressive regressors cannot eliminate conflicting targets.
- Spectral chords tie computation and statistics to the same distance. Shorter chords are attainable through assignment, and the separation radius turns their lengths into a constraint on the frequency of large jumps.
- To diagnose efficiency in manifold generators, measure regression misfit, training-path jumps, and sampling discretization error for a given field separately. Final $W_1$ alone does not say where extra computation is useful.

## Limitations & Future Work

- Exact assignment costs training throughput: at $B=512$ on $S^2$, it falls from 162 to 31 iterations/sec. Cross-batch variance does not automatically disappear; the two arms tie in step count on $T^{32}$, so low-dimensional gains do not directly extrapolate.
- More spectral dimensions are not always better: additional coordinates can separate originally distant points in the embedding, but they also lengthen chords. Low-dimensional Stanford bunny embeddings may not be injective, and optimal pairing does not repair remaining jumps.
- As the authors suggest, a possible extension is to fall back to short simulated segments only at detected jumps and compare quality at equal wall-clock time. This is not an implemented result of the paper.

## Related Work & Insights

- **vs Chen and Lipman's RFM**: both regress the same kind of tangent velocity. This work changes how training endpoints are paired and how mesh targets are obtained at arbitrary times, rather than replacing the network architecture.
- **vs Euclidean minibatch OT flow matching**: minimum-cost pairing itself is not new. This work establishes the same-time velocity agreement result for complete Riemannian manifolds and treats cut-locus stability separately. The medial-axis jumps of spectral chords are a third issue not resolved by the geodesic theorem.

## Rating

- Novelty: 4/5. Turns classical optimal transport structure into a concrete regression result and introduces spectral chords with spectral-distance pairing.
- Experimental Thoroughness: 4/5. Covers several geometries and a two-factor mesh ablation, but uses few seeds and the empirically sampled field does not meet every assumption of the endpoint bound.
- Writing Quality: 4/5. Theory and measurements generally connect well, but readers must distinguish within-batch, cross-batch, and population claims.
- Value: 4/5. Offers reusable designs and diagnostics for fast distribution sampling on known manifolds.
