---
title: >-
  [Paper Note] Myopic Best-Response Dynamics in Ride-Hailing Mean-Field Games: Convergence, Multiplicity, and Uniqueness
description: >-
  [AAAI 2027][Others][Mean-Field Games] A planar Filippov analysis shows why fixed tie-breaking yields point convergence in a three-location ride-hailing game and when the equilibrium population state is unique.
tags:
  - AAAI 2027
  - Others
  - Mean-Field Games
  - Best-Response Dynamics
  - Equilibrium Convergence
content_hash: f7e698ca2e3ff8e5
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/optimization/myopic_best-response_dynamics_in_ride-hailing_mean-field_games_convergence_multi/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/optimization/myopic_best-response_dynamics_in_ride-hailing_mean-field_games_convergence_multi/) for clean math rendering, diagrams, and cross-venue search.

# Myopic Best-Response Dynamics in Ride-Hailing Mean-Field Games: Convergence, Multiplicity, and Uniqueness

**Conference**: AAAI 2027 (acceptance reported by the authors; not independently verified)  
**arXiv**: [2612.10945](https://arxiv.org/abs/2612.10945)  
**Code**: [https://github.com/LYP-CUHKSZ/rh-mfg](https://github.com/LYP-CUHKSZ/rh-mfg)  
**Area**: Optimization  
**Keywords**: Mean-field games, myopic best response, Filippov systems, equilibrium convergence, ride-hailing repositioning  
**Web**: [https://en.papernotes.org/AAAI2027/optimization/myopic_best-response_dynamics_in_ride-hailing_mean-field_games_convergence_multi/](https://en.papernotes.org/AAAI2027/optimization/myopic_best-response_dynamics_in_ride-hailing_mean-field_games_convergence_multi/)  

## TL;DR

The paper models myopic best responses by ride-hailing drivers as piecewise-affine dynamics and proves that, with full demand and fixed tie-breaking, every three-location trajectory converges to an equilibrium population state, while extra conditions are needed for all trajectories to converge to the same state.

## Background & Motivation

When deciding where to wait, a ride-hailing driver must consider not just local fares but also the chance of a match and where the passenger will take them. If drivers crowd into one location, its match probability drops, changing where both occupied and empty vehicles go next. A mean-field game (MFG) formulates this feedback as a consistency problem between individual decisions and the population distribution. Even if the discounted Bellman operator is a contraction for an individual driver at a frozen population state, that does not make the population update convergent: the two maps have different inputs and outputs.

In Neumann's (2024) myopic adjustment process, drivers compute best responses to the current distribution without forecasting how other drivers will move. The problem is not only that congestion can change which location is optimal. A tie can also persist across an entire open region, where empty drivers can vary how they split between hubs without any driver choosing a suboptimal action. The aggregate trajectory can then cycle. Conversely, ruling out cycles does not rule out different initial conditions leading to different equilibria.

**Core idea**: Use a fixed priority order to remove free mixing on open tie regions, prove point convergence using the normal jump across switching interfaces and the divergence within cells, and address uniqueness separately with local indices.

## Method

### Overall Architecture

The inputs are origin–destination demand, matched-trip rewards, a discount factor, and an initial driver distribution. At each instant, the dynamics freeze the current population for **Bellman hub selection**, then use **Lexicographic selection and interface convexification** to obtain admissible population velocities, update the distribution, and select again. The **Planar convergence criterion** checks whether this feedback can sustain recurrent motion, while **Equilibrium counting and index** distinguishes a point limit for each trajectory from a single equilibrium for the entire system. These last two steps are analysis, not decisions made by drivers.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Demand, rewards, discount<br/>and initial driver distribution"] --> B["Bellman hub selection"]
    B --> C["Lexicographic selection<br/>and interface convexification"]
    C --> D["Population velocities and trajectories"]
    D -->|Updated distribution| B
    D -.->|Theoretical analysis| E["Planar convergence criterion"]
    E --> F["Equilibrium counting and index"]
```

### Key Designs

**1. Bellman hub selection: the congestion forecast is myopic, not the reward horizon**

Let $d_i$ be the share of drivers at location $i$, $b_i$ its total demand, $q_{ij}$ the probability of going from $i$ to $j$ after picking up a passenger, and $r_i$ the expected reward conditional on being matched at $i$. In one event epoch, the match probability is $m_i=\min\{1,b_i/d_i\}$ (defined as $1$ when $d_i=0$). Matched drivers follow their passengers. Unmatched drivers can move to any location to wait, so they all face the same choice of destination. Given discount factor $\gamma\in(0,1)$, the optimal value at a frozen $d$ satisfies

$$
V_i=m_ir_i+\gamma m_i\sum_j q_{ij}V_j+\gamma(1-m_i)\max_a V_a.
$$

Alternatively, suppose every unmatched driver goes to hub $k$ and solve the linear equations under this fixed policy to obtain branch values $V^{(k)}$. Comparing the diagonal terms $V^{(k)}_k$ identifies all optimal hubs without enumerating separate policies for each origin. This form also makes it easier to differentiate with respect to an oversupplied coordinate: only the row whose match probability changes is directly perturbed, and the discounted transition resolvent propagates that perturbation to other locations (§2.3; Appendices A.1 and C.1).

**2. Lexicographic selection and interface convexification: retain only velocities that occur as limits from neighboring regions**

Population velocity is the distribution after one event update minus the current distribution. Once the set of oversupplied locations and the waiting destination are fixed, matched mass at each location is either constant or equal to its driver share, and unmatched mass is affine as well. This makes the entire velocity field affine in the cell. The original best response allows any split between optimal hubs, giving a convex hull of all optimal pure-response fields. That hull contains zero exactly when some policy is both best-responding and able to sustain the current distribution. For a fixed hub, crossing a supply threshold changes the affine formula but does not produce a velocity jump.

The lexicographic rule selects the lowest-index optimal hub. Filippov regularization takes the convex hull of only those limiting pure-response velocities selected in neighboring full-dimensional regions. Consequently, arbitrary mixing disappears inside open tie regions, while crossing or sliding can still occur at an interface where the two sides select different hubs. An equilibrium need not be a zero of a pure-response field: two nonzero velocities can cancel on an interface. By continuity, choices that keep appearing in the neighborhood are still optimal in the limit. The regularized velocity set is therefore contained in the original best-response set, so every regularized rest point is an equilibrium population state of the original game (§2.4–2.6; Proposition 4).

**3. Planar convergence criterion: use flux to exclude loops made of ordinary and sliding arcs**

On a regular switching arc, orient the normal from the minus side to the plus side, and write $a_-$ and $a_+$ for the two velocities projected onto it. The condition $a_- - a_+\ge 0$ rules out repelling sliding, where both sides point away from the interface, and controls the interface terms in the cellwise Gauss–Green identity. If trajectory arcs enclose a simple curve, negative divergence in the cells gives a negative area integral, and each interior interface contributes a nonpositive term $a_+-a_-$. But the outward flux is zero along ordinary trajectory arcs and nonnegative when measured from the inside of a sliding boundary. The two sides of the identity contradict each other.

Ruling out periodic orbits alone is insufficient: a trajectory might repeatedly approach several arcs connecting equilibria. Planar limit-set decomposition reduces this possibility to a graph of equilibria and connecting arcs. With finitely many equilibria and no closed loops, the graph must be a tree or a single point. If the tree has an edge, repeated entries and exits near a leaf must pass through the same local transversal. At a nonequilibrium point, strict separation gives a direction in which all admissible velocities cross only one way, making repeated entry and exit impossible. The limit set is thus a singleton (Theorem 1; Appendices B.1–B.3).

In the three-location model, a switch only redirects the total unmatched mass $S(d)=\sum_i(d_i-b_i)_+$ from one destination to another. Adding drivers to a congested hub reduces its advantage over a tied hub: within the same pure-response branch, discounted visitation to the congested hub is larger when starting there than when first having to reach it. If at least one competing hub is oversupplied, the switch has a strictly positive normal jump. If neither is oversupplied, redirecting drivers within a fixed supply region changes only tangential velocity. Negative cell divergence comes from the trace of the population-flow Jacobian, while full demand makes every admissible boundary velocity strictly inward (§4.1; Appendices C.1–C.2).

**4. Equilibrium counting and index: rule out equilibrium arcs before distinguishing multiplicity from uniqueness**

The affine field for a fixed supply region and pure-response destination has at most one zero, but this alone cannot rule out a whole arc of sliding equilibria. When two hubs are tied for optimality and the two velocities can mix to zero, the third location receives no unmatched inflow, so its stationarity equation is independent of the mixing weight. Combining this equation with the Bellman tie equations for each supply pattern leaves only finitely many candidates unless the tie is an identity. If an equilibrium arc existed, semialgebraic stratification would locate part of it on a regular interface and force the tie to hold identically in an adjacent supply region. The higher-index hub would never be selected there, so it could not furnish the neighboring velocity required to form the equilibrium arc. Fixed selection thus removes not only the freedom used by the periodic counterexample, but also the continuum that would prevent application of the planar criterion (Proposition 10; Appendix C.3).

The local Filippov index counts how many times the velocity winds around zero while circling an isolated equilibrium, completing the velocity trace with a convex segment at each interface. Strict inwardness on the outer boundary makes the index sum $1$. Thus if every index is $\pm1$, the equilibrium count is odd, but need not be one. To guarantee positive indices, the paper requires the demand at every pair of locations to sum to more than $1$, and the difference in reward between two competing locations to have the opposite sign from the difference in their probabilities of sending a passenger to the third. This excludes optimal ties between two locations that are not oversupplied. With only one oversupplied location, sending more unmatched drivers away along the stationary mixture branch lowers that location's driver share and improves its relative Bellman value. Together with normal attraction, this strict monotonicity makes sliding tangentially attracting. A shift of the switching curve preserves the index for endpoint equilibria, while nonsingularity of convex combinations of Jacobians handles supply-boundary corners (§4.3; Appendices B.4–B.5 and C.5).

### A Worked Example

In the periodic counterexample, $b=(1,1,1/5)$ and $\gamma=1/2$. Whenever $d_3>1/5$, the optimal values at hubs 1 and 2 are both $2$, and the value at location 3 is $1$. Appendix A.4 sets $d_3(t)=7/20+(7/500)\cos t$, solves for $d_1(t)$ from the third-coordinate equation, which does not depend on the split, and finally recovers the share of unmatched drivers sent to hub 1. This share stays between $0$ and $1$, and the trajectory stays inside the open tie region. The resulting exact best-response trajectory has period $2\pi$; the oscillation is not an integration artifact.

The trajectory repeatedly visits a state with nonzero third-coordinate velocity, which cannot be offset by changing the split. Although the original game has a segment of equilibrium population states, the distance to that set does not go to zero. Giving hub 1 priority makes the periodic split unavailable for the same parameters. In Figure 1, the numerical trajectories approach the hub-1 endpoint $(2/5,13/45,14/45)$ of the equilibrium segment (Appendix D.3).

## Key Experimental Results

### Main Results

This is a theory paper. The table distinguishes theorems from the counterexample. Figures 1, 4, and 5 illustrate these mechanisms; they are neither field comparisons of dispatch policies nor convergence theorems for numerical integration.

| Three-location conditions | Dynamics | Result | Source |
|---|---|---|---|
| Full demand: positive demand for every origin–destination pair | Original best response | An exact periodic solution does not approach the equilibrium set | Proposition 3; Appendix A.4 |
| Full demand | Lexicographically selected Filippov dynamics | Every trajectory converges to an equilibrium population state of the original game | Proposition 10, Theorem 3 |
| Full-demand parameter space outside a null set | Original best response | Same as the selected Filippov system; every trajectory converges to an equilibrium population state | Appendix C.8, Theorem 5 |
| A nonempty open subset of full-demand parameters | Lexicographically selected Filippov dynamics | Multiple equilibria persist under small perturbations, including a tangentially unstable sliding equilibrium | Proposition 11; Appendix C.4 |
| Full demand plus the single-oversupply stability conditions | Original best response and selected Filippov dynamics | Both have the same solutions, and all trajectories converge to the same equilibrium population state | Proposition 12, Theorem 4 |

### Ablation Study

The larger-network results compare different dynamics and diagnostics, not component ablations. The rest residual $R_\tau(d)=\|F_\tau(d)\|_2$ measures the speed of the softmax mixture field. Exploitability is the maximum discounted value gained, over all starting locations, by switching to a best response at the fixed population state. Being at rest says the policy sustains the distribution, not that it is optimal.

| Setting | Numerical check | Reported result |
|---|---|---|
| Softmax, $N=4,5,10$, $\gamma=0.9$, $\tau=9/200$ | Rest residual in Figure 2 | All displayed trajectories go below $10^{-6}$ |
| Softmax, $N=4,5,10$, same 1,200 cases per temperature | Maximum final exploitability at temperatures $10^{-1},10^{-2},10^{-3},10^{-4}$ | Respectively $6.3580\times10^{-2}$, $6.4883\times10^{-3}$, $6.4996\times10^{-4}$, and $6.5007\times10^{-5}$ (Appendix D.5, Table 3) |
| Unsmoothed lexicographic selection, $N=20,50,100$, 400 runs each | Maximum exploitability of the policy reconstructed from stationarity in the final interval | Respectively $1.778\times10^{-4}$, $3.943\times10^{-4}$, and $7.195\times10^{-4}$ (Appendix D.6, Table 4) |

### Key Findings

- Figure 4(d) in Appendix D.2 displays an attracting cell equilibrium, an attracting sliding equilibrium, and a normally attracting but tangentially unstable sliding equilibrium, with indices $+1,+1,-1$, respectively. A positive normal jump alone does not guarantee a stable sliding equilibrium.
- An open tie can make the limit depend on the fixed priority order. Reversing the priority of the two hubs in the equilibrium-continuum example of Appendix D.3 selects the other endpoint. If the optimal hub is unique almost everywhere, the fixed order does not affect the Filippov regularization.
- At positive temperature, softmax assigns nonzero weight to suboptimal hubs. The diagnostic policy reconstructed in the unsmoothed experiment is not the pure policy used in the Euler step either. Neither result establishes convergence of arbitrary higher-dimensional trajectories to an exact MFE.

## Highlights & Insights

- Cycling under myopic best response arises from the population's freedom to split among optimal hubs; no driver has to choose a suboptimal action. Fixing the priority order with the same model parameters isolates the effect of this mixing freedom.
- The flux argument rules out more than ordinary periodic orbits: it excludes loops containing sliding segments or arcs connecting multiple equilibria. The absence of smooth periodic orbits alone would not prove point convergence.
- Checking finiteness, limit sets, and indices separately is more reliable than inferring a unique equilibrium from a simulation. Multiple initial states can help find distinct basins, but cannot replace an argument covering all initial conditions.

## Limitations & Future Work

- The main theorem relies on the planar topology of the three-location simplex. Allowing different passenger-trip or repositioning durations adds in-transit states and increases the dimension. Bellman sensitivity can still be studied, but the planar limit-set and index arguments do not directly carry over.
- Full demand requires positive demand for every origin–destination pair. Appendix A.3 notes that irreducibility suffices for immediate entry into the interior, but that does not replace full demand in the strict-inwardness and unconditional finiteness arguments.
- The Euler schemes, near-optimal sets, and softmax in the numerical figures illustrate mechanisms without providing discretization error guarantees for the original discontinuous inclusion. Separate questions are whether sparse demand still permits a finiteness proof and what could replace planar loop exclusion in higher dimensions.

## Related Work & Insights

- **Neumann (2024)** provides the myopic adjustment process for finite-state MFGs. This paper uses the three-location ride-hailing structure to handle sliding and three-way optimal ties. Its corner example in Appendix D.2 violates the bound on simultaneously optimal strategies in Neumann's Theorem 5.4.
- **Cardaliaguet and Hadikhanloo (2017); Cui and Koeppl (2021)** represent fictitious play and entropy-regularized solution methods for MFGs, respectively. This paper checks normal jumps and divergence in the unsmoothed dynamics rather than treating the softmax used in its numerical section as a premise of the main theorem.

## Rating

- Novelty: 4/5. Separates open-tie mixing, planar convergence, and equilibrium multiplicity into independently verifiable claims.
- Experimental Thoroughness: 3/5. Exact examples complement numerical diagnostics, but higher-dimensional results cover only sampled instances and trajectories.
- Writing Quality: 4/5. The theorems and appendices follow the dependencies of the analysis and distinguish the original inclusion from the selected one.
- Value: 4/5. Provides a reusable planar analysis for discontinuous population dynamics induced by discrete choices.
