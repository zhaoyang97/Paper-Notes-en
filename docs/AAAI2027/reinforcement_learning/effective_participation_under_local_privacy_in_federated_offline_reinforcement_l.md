---
title: >-
  [Paper Note] Effective Participation under Local Privacy in Federated Offline Reinforcement Learning
description: >-
  [AAAI 2027][Safety][Effective Participation] Occupancy-weighted effective participation explains the privacy cost of aggregation in federated offline reinforcement learning, with matching rates on a balanced two-feature family.
tags:
  - AAAI 2027
  - Safety
  - Federated Offline Reinforcement Learning
  - Client-Level Local Differential Privacy
  - Effective Participation
date: 2026-12-10
content_hash: 8c7096f8734317fd
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/reinforcement_learning/effective_participation_under_local_privacy_in_federated_offline_reinforcement_l/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/reinforcement_learning/effective_participation_under_local_privacy_in_federated_offline_reinforcement_l/) for clean math rendering, diagrams, and cross-venue search.

# Effective Participation under Local Privacy in Federated Offline Reinforcement Learning

**Conference**: AAAI 2027 (acceptance reported by the authors; not independently verified)  
**arXiv**: [2612.08804](https://arxiv.org/abs/2612.08804)  
**Area**: Reinforcement Learning  
**Keywords**: federated offline reinforcement learning, client-level local differential privacy, effective participation, pessimistic value iteration  
**Web**: [https://en.papernotes.org/AAAI2027/reinforcement_learning/effective_participation_under_local_privacy_in_federated_offline_reinforcement_l/](https://en.papernotes.org/AAAI2027/reinforcement_learning/effective_participation_under_local_privacy_in_federated_offline_reinforcement_l/)  

## TL;DR

The paper defines effective participation in federated offline reinforcement learning by comparing the feature coverage needed by the optimal policy with accumulated local noise, and derives matching privacy error bounds on a balanced two-feature family, showing why a larger roster need not help.

## Background & Motivation

In offline reinforcement learning, the agent cannot return to the environment to collect missing data; in a federated setting, each client also sees only its own historical trajectories. This need not prevent learning: clients with complementary behavior data can jointly cover the feature directions that a good policy actually uses. Without privacy noise, a client that supplies none of that coverage at least does not inject independent release noise into those directions.

Local differential privacy changes that accounting. The server sees only perturbed statistics, and every additional message brings additional noise. Two federations with the same pooled feature covariance need not yield the same error: how the coverage is divided among clients and the size of each client's public sensitivity radius both affect the noise. If relevance is not public, the server also cannot treat the benchmark that knows the relevant clients in advance as an achievable result.

**Core idea: use the optimal policy's feature occupancy to locate the effect of regression noise, then use effective participation to quantify the privacy cost of aggregation and distinguish public from unknown relevance.**

## Method

### Overall Architecture

The paper studies a finite-horizon episodic linear Markov decision process (MDP). Clients hold fixed trajectories collected under different behavior policies, and each regression target combines a reward with the next-step value. The server performs a two-channel local release, a projected ridge solve, and full-bonus pessimistic recursion. The output is a stage-wise greedy policy that does not require clients to provide training statistics at deployment.

The diagram shows the training data flow. Value feedback occurs only during offline fitting: the algorithm works backward and uses the next-step value it has already computed to request the current target vector. Effective participation belongs to the theoretical analysis, not to the algorithm's inputs, scoring procedure, or client selection.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Offline client trajectories"] --> B["Two-Channel<br/>Local Release"]
    B -->|Aggregate covariance| C["Projected Ridge Solve"]
    C -->|Spectral check passes| D["Full-Bonus<br/>Pessimistic Recursion"]
    B -->|Aggregate target vector| D
    D -.->|Training: broadcast next-step value| B
    D -->|Inference: stage-wise greedy| E["State-to-action policy"]
    C -->|Spectral check fails| F["Fixed fallback policy"]
```

### Key Designs

**1. Two-Channel Local Release: bound sensitivity before the server sees any statistics**

Each step requires two statistics: the sum of feature outer products for the covariance channel, and the sum of features times their regression targets for the target-vector channel. Clients clip each statistic to a public radius and add independent Gaussian noise. Matrix noise is isotropic in orthonormal Frobenius coordinates for symmetric matrices, not independently added to the two entries of each off-diagonal pair. For a client with $N_m$ samples and covariance radius $U_m^{(\Lambda)}$, the target-vector radius is $U_m^{(b)}=2H\sqrt{N_mU_m^{(\Lambda)}}$. Each channel at each stage receives $\rho_{\mathrm{total}}/(2H)$, and raw trajectories are not sent to the server.

The unit of protection is a whole client block. Adjacency compares a nonempty block to an empty block in the same fixed slot, rather than replacing one arbitrary nonempty block with another. An empty block still emits a message with the same format and noise calibration. Targets may adapt to earlier releases: adaptive composition gives $\rho_{\mathrm{total}}$ zero-concentrated differential privacy (zCDP) for the transcript, which converts to $(\varepsilon_{\mathrm{total}},\delta)$-DP. Aggregation and policy output are post-processing. Physical absence disclosed separately by network metadata is not covered. The privacy proof does not depend on whether clipping is active, but the utility guarantee below requires clipping to be inactive with high probability.

**2. Projected Ridge Solve: avoid amplifying perturbations in unresolved directions**

Direct inversion can treat small noise-induced eigenvalues as real information. The server first selects the top eigenspace of the aggregate noisy covariance at a public retained rank and adds a ridge term $\lambda I$ within that subspace. It inverts the block and maps it back to the original feature space only if the smallest eigenvalue of the whole retained block is at least $\lambda/2$. This gives a positive semidefinite projected inverse $M_h$. If the check fails, the server skips bonus evaluation, returns a fixed fallback policy, and fills remaining release slots using fixed broadcasts.

Once the spectral check passes at stage $h$, the server broadcasts the next-step value, aggregates the target vector, and uses the projected inverse to obtain the current Bellman regression coefficients. Reducing the rank is not always helpful: the retained subspace must contain the target occupancy directions, and its boundary eigengap must be large enough relative to covariance noise. Otherwise the projection can discard the very directions that the policy needs. Full rank removes the need to estimate the subspace but does not remove the spectral stability condition.

**3. Full-Bonus Pessimistic Recursion: bound each action's error before averaging under the optimal policy**

At each step, the server subtracts three uncertainty penalties from the Bellman regression prediction before maximizing over actions. They cover sampling error, target-vector noise, and model bias. Model bias here concerns the noisy covariance, ridge bias, and subspace estimation error, not a reward model. The resulting prediction is clipped to the value range allowed by the remaining horizon. Subtracting only the target-vector noise penalty is a simplification used in some numerical diagnostics, not the complete algorithm analyzed by the theorem.

A uniform state–action error bound prevents an unsupported action from looking better just because of noise. Averaging the bound under the state–action distribution visited by the optimal policy then converts estimation error to the initial value gap $V_1^\star-V_1^{\widehat\pi}$. Constructing a pessimistic bonus that applies everywhere and quantifying its cost using optimal occupancy are distinct steps; the occupancy is not a label the server needs.

**4. Effective Participation Analysis: measure how much local noise reaches target directions**

For a fixed public aggregation set $\mathcal C$, let $\bar\Lambda_{h,\mathcal C}$ be the clean sum of feature outer products, and let $\Sigma_h^\star$ be the optimal policy's feature second moment at stage $h$. The paper defines

$$
M_{\mathrm{eff},h}(\mathcal C)=\left[\operatorname{tr}\!\left((\bar\Lambda_{h,\mathcal C}^{\dagger})^2\Sigma_h^\star\right)\sum_{m\in\mathcal C}N_mU_m^{(\Lambda)}\right]^{-1}.
$$

The pseudoinverse is restricted to the retained subspace satisfying the coverage condition. The trace measures how regression propagates noise into the optimal occupancy; the sum is proportional to the aggregate target-vector noise variance. As coverage accumulates in a direction, its inverse square shrinks quickly, while independent noise variance grows only linearly. This dimensionless quantity can be below one and does not by itself account for all covariance-channel error. The simpler proxy $M_U^\star$ can replace it only when the rank-one optimal occupancy aligns with a covariance eigendirection and the two sensitivity sums match.

### A Worked Example

Consider the aligned, sensitivity-matched rank-one case. Of $M$ clients with equal radii, suppose exactly $K$ cover the target direction equally strongly, and the others cover orthogonal directions only. Aggregating all messages yields target-direction signal on the scale of $K$ and noise variance on the scale of $M$, so effective participation scales as $K^2/M$. If the relevant subset is known beforehand, aggregating just that subset yields $K$. This is a comparison between two aggregation rules, not a claim that adding clients makes every algorithm worse.

When relevance is unknown, Proposition 7 uses the expected sum of squared posterior relevance probabilities on its constructed family to quantify usable participation. The square captures whether information can concentrate on the few clients with coverage: weights stay close to the prior and the all-client scale when relevance is hard to distinguish; they approach the known-subset scale only once the releases contain enough statistical evidence. This is a statistical result on a synthetic family, not a procedure for identifying participants in general data.

## Key Experimental Results

### Main Results

The central evidence is theoretical; simulations diagnose scaling behavior. The main theorem bounds policy suboptimality with probability at least $1-\eta-\eta_{\mathrm{clip}}$. The sampling term depends on total trajectories and on covariance coverage of the optimal occupancy by the behavior mixture. The privacy contribution also includes covariance perturbation, ridge bias, and possible subspace error, so the target-vector channel alone does not explain the entire bound.

| Source | Setting | Result and conditions |
|---|---|---|
| Theorem 1 | Fixed slots, whole-block add/remove adjacency, $2H$ releases per client across two channels | Adaptive composition gives $\rho_{\mathrm{total}}$-zCDP; post-processing inherits it, but separate disclosure of physical absence is not covered |
| Theorem 2, Theorem 3, Corollary 4 | Balanced two-feature family, rank-one optimal occupancy, rank-two retained covariance | Under Theorem 3's conditions and lower-order sampling, minimax policy suboptimality is $\widetilde\Theta(\min\{H,H^{5/2}/\sqrt{\rho_{\mathrm{total}}M_{\mathrm{eff}}}\})$ |
| Proposition 7 | Spiked family with independent prior relevance probability $p$ | The poorly identifiable regime scales as $K^2/M$; the transition toward the known-subset scale requires per-client distinguishing information on the order of $\log(1/p)$ |
| Proposition 8 | Unequal public sample sizes and sensitivity radii | The constructed family has $M_{\mathrm{eff}}=\sum_m N_mU_m^{(\Lambda)}/N_{\max}^2$; a comparable upper bound also needs spectral and sampling conditions |
| Proposition 9 | Isotropic rank-$r$ family | $M_{\mathrm{eff}}=\Theta(M/r^{3/2})$; the unsaturated upper and lower privacy risk bounds still differ by a factor of $r^{1/4}$, ignoring logarithms |

### Ablation Study

These are simulation diagnostics, not benchmark accuracy scores. Residual RMS measures the dispersion of realized policy suboptimality about a common monotone fit. Lower values indicate that the horizontal-axis scale explains the errors across configurations more closely. Figure 2 and Appendix F.11 compare bonuses on the same grid; F.12 uses a separate heterogeneous-radius experiment whose residuals should not be compared directly with Figure 2.

| Source and configuration | Fit observations | Effective participation RMS | Aligned coverage proxy RMS | Roster size RMS |
|---|---:|---:|---:|---:|
| Figure 2, F.11: target-vector noise bonus only, both channels perturbed | 135 | 0.026 | Not reported | 0.144 |
| F.11: adds the model bonus for covariance, ridge, and subspace effects | 135 | 0.033 | Not reported | 0.143 |
| Table S2, F.12: heterogeneous radii, passes the experiment's spectral stability criterion | 541 | 0.017 | 0.033 | 0.125 |
| Table S2, F.12: heterogeneous radii, fails that criterion | 404 | 0.026 | 0.028 | 0.052 |

### Key Findings

- On the balanced two-feature family, Corollary 4 establishes the privacy error controlled by effective participation as a minimax limit of the release model, not just an upper bound for the pessimistic estimator.
- The 135 runs in Figure 2 cover 45 configurations and three aggregation rules. Scaling by each rule's own effective participation explains realized errors better than scaling by roster size; adding the model bonus does not reverse this observation.
- In F.12, effective participation fits errors better than the simpler proxy when the spectrum is stable. Outside that regime the two become closer, consistent with covariance noise becoming dominant. This does not show that effective participation suffices under arbitrary spectral conditions.
- In the homogeneous two-feature example, other factors held fixed, the privacy error decreases as $1/M$ under a trusted curator that pools before perturbing, and as $1/\sqrt M$ under local release. This difference is due to the trust boundary, not a comparison of implementations with the same trust assumptions.

## Highlights & Insights

- The paper distinguishes having data, covering the target, and remaining useful after release. Estimating these separately is more informative than counting participating clients when diagnosing why expanding a federation fails to help.
- Using the same occupancy-weighted inverse covariance in the upper and lower bounds is more informative than just showing performance deteriorating with roster size. The balanced two-feature construction makes the covariance releases independent of the hypothesis, isolating the signal for the lower bound in the target-vector channel.
- The algorithm specifies both the fallback policy and how to fill fixed release slots. This distinguishes returning a policy for arbitrary noisy inputs from attaining nontrivial utility on the good event. The fixed fallback policy does not itself come with a separate environmental safety guarantee.

## Limitations & Future Work

- The main matching result concerns a constructed family and an independent, fixed-budget Gaussian local release class; it is not a lower bound for every locally differentially private protocol. The authors leave correlated randomization across clients open.
- The retained subspace must capture optimal occupancy and have a sufficient boundary gap at reduced rank; the algorithm does not directly observe optimal occupancy. Tighter radii can reduce noise but also make inactive clipping, as required by the utility proof, less likely.
- The factor of $r^{1/4}$ between the rank-dependent bounds remains open. A more precise occupancy-weighted treatment of covariance perturbation would be useful; the constructed target-vector lower bound does not settle the full problem.
- Numerical diagnostics use synthetic linear instances and a specified relevance prior. They do not establish deployment gains in real federations, nonlinear function approximation, or clinical settings.

## Related Work & Insights

- **vs Jin, Yang, and Wang's PEVI (2021)**: Pessimism and single-policy coverage are the starting point. The target-vector and covariance noise bonuses and spectral check adapt the utility argument to the local-release trust boundary.
- **vs Woo et al.'s collaborative single-policy coverage (2024)**: Complementary coverage still matters, but local release means that clients covering irrelevant directions contribute noise. Equal pooled coverage no longer implies equal learning difficulty.
- **vs Qiao and Wang's differentially private offline reinforcement learning (2023)**: Central and local privacy differ in who can see unperturbed statistics. Comparing client scaling across trust models is more informative than comparing a privacy-budget number in isolation.

## Rating

- Novelty: 4/5. Effective participation combines coverage geometry and per-client noise in one scale.
- Experimental Thoroughness: 3/5. Several synthetic diagnostics support the scaling trends, but external validation on real tasks is absent.
- Writing Quality: 4/5. The main text separates the release class, estimator, and scope of the bounds, with key proofs and details in the appendices.
- Value: 4/5. The analysis offers testable predictions for when more clients help with federated offline policy learning.
