---
title: >-
  [Paper Note] Approximation Algorithms for Facility Activation Sequencing
description: >-
  [AAAI 2027][Others][Approximation Algorithms] Two LP rounding schemes give a logarithmic approximation for worst-agent cost and a constant approximation for total cost.
tags:
  - AAAI 2027
  - Others
  - Approximation Algorithms
  - Single-Machine Scheduling
  - Linear Programming
content_hash: 1420be248c0e1764
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/optimization/approximation_algorithms_for_facility_activation_sequencing/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/optimization/approximation_algorithms_for_facility_activation_sequencing/) for clean math rendering, diagrams, and cross-venue search.

# Approximation Algorithms for Facility Activation Sequencing

**Conference**: AAAI 2027 (acceptance as reported by the authors)  
**arXiv**: [2612.08916](https://arxiv.org/abs/2612.08916)  
**Area**: Optimization  
**Keywords**: facility activation sequencing, approximation algorithms, single-machine scheduling, linear programming, randomized rounding  
**Web**: [https://en.papernotes.org/AAAI2027/optimization/approximation_algorithms_for_facility_activation_sequencing/](https://en.papernotes.org/AAAI2027/optimization/approximation_algorithms_for_facility_activation_sequencing/)  

## TL;DR

Phase-wise weighted pipage rounding gives a high-probability $O(\log n)$ approximation for the maximum individual cost of a facility activation sequence, while logarithmic kernel rounding gives a $3+2\sqrt{2}+\eta$ approximation in expectation for the total cost.

## Background & Motivation

Static facility location asks which sites to open and where users should go. If every site will open but a single crew must build them one at a time, the question becomes which to open first. Users need not choose the first site: a better match may be worth waiting for. The paper assigns a separate waiting penalty rate to each user–facility pair, multiplies that rate by the activation time, and lets each user choose the least costly facility. Unlike an additive one-time mismatch cost, the match here determines the cost of each extra unit of waiting.

Classical single-machine weighted completion time attaches a fixed weight to each job. No such schedule-independent weight can be assigned to a facility here, because changing the order changes which facility each user chooses. Even on the same instance, protecting the worst-off user and reducing the total cost can favor different orders. The challenge is not assigning users once the order is known, but finding a good order that all users share.

**Core idea**: Rewrite “this user's cost is at most the threshold” as “at least one facility meets the deadline this user imposes on it,” then choose a relaxation and rounding scheme for either the maximum or the total cost.

## Method

### Overall Architecture

The input consists of processing times $p_j>0$ for $m$ facilities and waiting penalty rates $d_{ij}$ for $n$ users. Facilities are built consecutively and nonpreemptively on a single resource, so completion time $C_j^\pi$ is the prefix sum of processing times through facility $j$ in order $\pi$. Inserting idle time cannot improve either objective.

$$
c_i(\pi)=\min_{j\in F} d_{ij}C_j^\pi.
$$

MM-FAS minimizes $\max_i c_i(\pi)$, while MS-FAS minimizes $\sum_i c_i(\pi)$. A user with a zero rate for any facility has zero cost in every order and can be dropped from both objectives. For the remaining users, the deadline for facility $j$ at threshold $\tau$ is $\tau/d_{ij}$. The first branch uses a radius feasibility relaxation and phase-wise weighted rounding; the second uses a threshold area relaxation and logarithmic kernel rounding. Each branch returns its own activation order; they are not consecutive stages.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    I["Processing times and waiting penalty rates"] -->|Maximum cost| A["Radius Feasibility Relaxation"]
    I -->|Total cost| C["Threshold Area Relaxation"]
    A --> B["Phase-wise Weighted Rounding"]
    C --> D["Logarithmic Kernel Rounding"]
    B --> E["Facility activation order"]
    D --> G["Facility activation order"]
```

### Key Designs

**1. Radius Feasibility Relaxation: assign mass only to affordable facility–bucket pairs**

MM-FAS fixes a candidate cost cap $R$ and builds a linear program (LP) on a time grid with ratio $q>1$. The upper endpoint $T_k$ of bucket $k$ grows from the shortest processing time until it covers the total processing time, and $x_{jk}$ denotes the fraction of facility $j$ completed by that endpoint. At each bucket, the processing-weighted completion mass cannot exceed the endpoint. Impossible early completions carry zero mass, and all facilities must be completed by the final bucket. Each user has one unit of assignment mass, and its cumulative assignment to any facility cannot exceed that facility's cumulative completion mass. The LP permits assignments only for facility–bucket pairs with $d_{ij}T_k\le R$, so a binary search over those cost values finds the smallest feasible radius $R_{\mathrm{LP}}$. Rounding the completion times of an optimal integral order up to the nearest grid points preserves capacity feasibility and increases costs by at most a factor of $q$.

**2. Phase-wise Weighted Rounding: control both load and the probability of a hit**

In each phase, the algorithm considers only facilities not yet appended to the order, amplifies their cumulative completion fractions $x_{jk}$ to $\min\{1,\lambda x_{jk}\}$, and rounds them jointly. Weighted pipage rounding moves two fractional coordinates at a time to an endpoint along a line that preserves their processing-weighted sum. The endpoint probabilities preserve the expectation of each coordinate. At most one fractional coordinate remains, and rounding it separately can add at most one bucket endpoint's worth of processing time. Thus each phase adds at most $(\lambda+1)T_k$ processing load, and the facilities selected in that phase can be appended in any order.

For a fixed user, the probability of selecting none of a set of candidate facilities is at most the product of their marginal miss probabilities. The sets that still meet the radius shrink as the buckets get later. If every prior phase missed, all currently eligible facilities must still be unscheduled. The conditional miss bounds can therefore be multiplied, and at least $1$ unit of eligible LP mass puts the per-user failure probability at most $e^{-\lambda}$. A union bound extends this to all users. Actual completion times also include the load of earlier phases, but the geometric spacing bounds their sum deterministically, without another probabilistic event.

**3. Threshold Area Relaxation: charge each user for the range over which it remains uncovered**

MS-FAS asks not whether a user can be served within one radius, but how high the cost threshold must be to serve that user. The continuous LP uses $X_j(t)$ for fractional completion by time $t$: it is nondecreasing, zero before the facility's processing time, and eventually reaches $1$. The processing-weighted cumulative completion mass across facilities cannot exceed $t$. At cost threshold $\tau$, facility $j$ supplies coverage $X_j(\tau/d_{ij})$. If the sum falls short of $1$, the uncovered amount $u_i(\tau)$ fills the gap. The objective minimizes the sum of the areas under the uncovered curves. For an integral order, the uncovered curve is $1$ below the user's actual cost and zero thereafter. Its area equals that cost, so the continuous LP lower-bounds the optimal total cost.

For a finite implementation, Appendix E records $X_j$ on a geometric time grid and embeds those values as right-continuous step functions. A user's coverage can change only at a facility's penalty rate times a grid time. One uncovered variable per interval between successive thresholds suffices, and multiplying it by the interval width gives that interval's area. Rounding integral completion times up to the grid shows that the finite LP optimum is at most $1+\delta$ times the original optimum. This grid represents the LP; it does not introduce separate rounding phases that each add processing load.

**4. Logarithmic Kernel Rounding: carry early coverage forward, then sort by sampled times**

If $X_j$ were used directly as a sampling distribution, many small fractions could add up to full LP coverage for a user while the rounding still regularly missed every facility. The paper first accumulates the fractions through a logarithmic kernel to form a new distribution function. It independently samples a tentative time $T_j$ for each facility and sorts the facilities by increasing tentative time:

$$
Z_j(t)=\min\left\{1,\ \beta\int_0^t \frac{X_j(s)}{s}\,ds\right\},\qquad \beta>1.
$$

Early completion mass contributes to later values of the integral. Expressing the different facility deadlines on the same user's cost axis turns early coverage into an integrable polynomial miss tail. The proof interprets the fractional coverage curve as the distribution function of an auxiliary random variable, uses Jensen's inequality to bound the miss tail by an average over that variable, and integrates it. The expected tentative cost is at most $\beta/(\beta-1)$ times the user's LP cost. Separately, the LP capacity constraint bounds the expected processing load through tentative time $t$ by $\beta t$.

After sorting, tentative times are not actual completion times. Conditioning on a given facility winning for a user at a fixed tentative time imposes only lower bounds on the other facilities' sampled times; it cannot increase their chances of preceding the winner. The winner's conditional expected completion time can therefore be bounded by its own processing time plus the original expected load bound. This adds at most a factor of $\beta+1$ to the expected user cost. Integrating a step function still produces a continuous distribution, so tentative times have no atoms. The finite implementation computes the sampling threshold crossing within each interval and reuses the same analysis without snapping the tentative times to grid points.

### A Worked Example

Figure 1 in the paper shows why the objectives need to be optimized separately. Facilities $A,B$ take $1,2$ time units, respectively. Users $1,2,3$ have penalty rates $(1,100)$, and user $4$ has rates $(100,4)$.

If $A$ opens first, $A,B$ finish at times $1,3$. The first three users pay $1$ each, while user $4$ waits for $B$ and pays $12$. The total is $15$ and the maximum is $12$.

If $B$ opens first, $B,A$ finish at times $2,3$. The first three users pay $3$ each, while user $4$ pays $8$. The total is $17$ and the maximum is $8$. These are the only two orders, so the first is optimal for min-sum and the second for min-max. This is a modeling example, not a performance experiment.

## Key Experimental Results

The paper is theoretical and reports no dataset experiments or ablation studies. The comparisons below concern worst-case approximation guarantees and their conditions, not measured performance.

### Main Results

| Objective and method | Approximation guarantee | Type of guarantee and source anchor |
|---|---|---|
| MM-FAS: phase-wise weighted rounding | $(\lambda+1)q^2/(q-1)$; $q=2$ gives the $(4+o(1))\ln n$ corollary | Success probability at least $1-ne^{-\lambda}$ for the general parameters; high probability in the corollary (Theorem 3.5, Corollary 3.6) |
| MS-FAS: phase-wise weighted rounding | $12.585$ | Randomized polynomial-time approximation in expectation (Theorem C.3) |
| MS-FAS: continuous logarithmic kernel rounding | $3+2\sqrt{2}$ | Continuous relaxation analysis; approximation in expectation (Theorem 4.5) |
| MS-FAS: finite-grid logarithmic kernel rounding | $3+2\sqrt{2}+\eta$ | For any fixed $\eta>0$, randomized polynomial-time approximation in expectation (Corollary 4.6, Theorem E.2) |

### Ablation Study

This table compares theoretical assumptions; it does not report empirical component removals.

| Restriction or parameter condition | Role in the analysis | Source anchor |
|---|---|---|
| MM-FAS: $q>1$, $\lambda\ge1$ | The grid ratio controls bucket and backlog losses; amplification controls the probability of missing the common radius | Lemmas 3.1, 3.3, 3.4; Theorem 3.5 |
| MS-FAS: $\beta>1$ | The tentative-cost tail is integrable; $\beta=1+\sqrt{2}$ minimizes $\beta(\beta+1)/(\beta-1)$ | Lemmas 4.3, 4.4; Theorem 4.5 |
| Unit processing times, two-level penalty rates, min-max | Recovers Set Cover; $\Omega(\log n)$ approximation hardness unless $P=NP$ | Lemma 5.1, Theorem 5.2 |
| Unit processing times, two-level penalty rates, min-sum | Recovers Min-Sum Set Cover; no polynomial-time $(4-\varepsilon)$ approximation for any fixed $\varepsilon>0$ unless $P=NP$ | Lemma 5.3, Theorem 5.4 |

### Key Findings

- The upper and hardness bounds for the maximum cost match in logarithmic order, but do not establish an optimal constant.
- The finite implementation for min-sum gives a $3+2\sqrt{2}+\eta$ approximation in expectation for any fixed $\eta>0$, leaving a gap to the inherited $4-\varepsilon$ hardness bound.
- The two-level reduction sets the rates to $1$ for covering pairs and $M>m$ otherwise, so each user chooses the first set that covers it. The maximum first-cover position is the shortest prefix covering all elements, while the sum of first-cover positions is the Min-Sum Set Cover objective.

## Highlights & Insights

- The same deadline transformation puts both objectives in a common framework. What changes is not how a user chooses a facility, but whether the algorithm must satisfy a common threshold for everyone or bound each user's integrated cost tail.
- The two rounding algorithms differ in how they bound load. For the worst-off user, a deterministic phase-load bound leaves only coverage failures to handle with a union bound. For the expected total, independent sampling and conditional expectations suffice to convert tentative priorities into a real schedule.

## Limitations & Future Work

- Both hardness results use arbitrary nonmetric penalty rates. The reductions do not establish the same hardness for metric or geometric instances, even though the algorithms still apply to such instances.
- The model uses a single nonpreemptive resource and excludes capacity limits, release dates, precedence constraints, and parallel crews. An expected approximation guarantee also need not hold on every run.
- A natural next step is to tighten the min-sum bound or study ordered norms between the maximum and the total. The latter are not resolved directly by the existing single-threshold or sum-of-expectations analyses.

## Related Work & Insights

- **vs Minimum-Latency Facility Location (Chakrabarty and Swamy)**: That problem activates a subset of facilities along a depot-rooted route and includes distinct additive costs. FAS schedules all facilities, derives completion times from single-machine prefixes, and lets users choose by the product of the rate and time.
- **vs kernel rounding for Generalized Min-Sum Set Cover (Bansal et al.)**: FAS borrows the idea of carrying early fractional completion mass forward, but the deadlines are pair-specific and processing times need not be unit length, so the original analysis does not apply directly. The scale invariance of $ds/s$ is what makes it possible to recombine coverage on a common cost axis.

## Rating

- Novelty: 4/5. The model couples ordering with endogenous facility choice and uses two rounding schemes for distinct objectives.
- Experimental Thoroughness: Not applicable. The paper presents approximation theorems and hardness reductions, not empirical experiments.
- Writing Quality: 4/5. The two sources of approximation loss are analyzed separately, with the finite implementation and alternate rounding in the appendices.
- Value: 4/5. The results give comparable theoretical bounds and leave clear questions about the min-sum constant and structured instances.
