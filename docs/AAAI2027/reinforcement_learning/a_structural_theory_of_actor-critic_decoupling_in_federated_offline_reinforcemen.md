---
title: >-
  [Paper Note] A Structural Theory of Actor-Critic Decoupling in Federated Offline Reinforcement Learning
description: >-
  [AAAI 2027][Reinforcement Learning][Federated Offline RL] A one-round analysis explains when shared actor–critic weights fail and tests two routes to module-specific aggregation.
tags:
  - AAAI 2027
  - Reinforcement Learning
  - Federated Offline RL
  - Actor–Critic
  - Trajectory Certificates
content_hash: f508b118a117de0c
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/reinforcement_learning/a_structural_theory_of_actor-critic_decoupling_in_federated_offline_reinforcemen/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/reinforcement_learning/a_structural_theory_of_actor-critic_decoupling_in_federated_offline_reinforcemen/) for clean math rendering, diagrams, and cross-venue search.

# A Structural Theory of Actor-Critic Decoupling in Federated Offline Reinforcement Learning

**Conference**: AAAI 2027 (acceptance as stated by the authors)  
**arXiv**: [2612.08702](https://arxiv.org/abs/2612.08702)  
**Area**: Reinforcement Learning  
**Keywords**: Federated offline reinforcement learning, actor–critic, target-relative aggregation, trajectory certificates  
**Web**: [https://en.papernotes.org/AAAI2027/reinforcement_learning/a_structural_theory_of_actor-critic_decoupling_in_federated_offline_reinforcemen/](https://en.papernotes.org/AAAI2027/reinforcement_learning/a_structural_theory_of_actor-critic_decoupling_in_federated_offline_reinforcemen/)  

## TL;DR

The paper uses one-round update error to characterize why the actor and critic in federated offline reinforcement learning value the same clients differently, proves that even optimal shared weights can incur an unbounded relative risk penalty, and tests two routes to module-specific weighting using replicated transcripts or trajectory statistics from ordinary local SGD.

## Background & Motivation

In federated offline reinforcement learning (FORL), each client has a fixed interaction log. Training cannot pool the raw trajectories or fill gaps in the logged actions through online exploration. Methods such as FedAvg assign each client one weight for combining the model updates it sends. That choice does more than specify an averaging rule: it assumes that clients worth trusting for one part of the model are just as useful for the others.

For actor–critic methods, this assumption can fail. The critic fits a Bellman target across the region covered by the federation's data, whereas an advantage-weighted actor emphasizes actions that support policy improvement. A log may cover common state–action pairs well but rarely record the few high-advantage actions. Conversely, a log tilted toward high-advantage actions may poorly represent the broader distribution the critic needs. Even with the true update errors for every client, there may be no shared weight vector that serves both modules well.

**Core Idea: Define client error relative to each module's ideal update before deciding whether weights can be shared; when the modules need different weights, estimate each vector from the observations available.**

## Method

### Overall Architecture

The paper fixes the global starting parameters and local training protocol for one round, then uses target-relative error to assess whether a client's update serves a particular module. It either inverts replicated transcripts to recover the errors or uses trajectory certificates under ordinary local SGD; the server normalizes weights and combines updates separately for the critic and actor. The split is confined to the server's training-time aggregation interface. At inference time, the trained actor still outputs an action distribution given a state, with no additional step.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Round-start parameters<br/>and local offline trajectories"] --> B["Target-Relative Error"]
    B -. "defines what to recover" .-> C["Replicated Transcript Inversion"]
    B -. "defines what to approximate" .-> D["Trajectory Certificates"]
    A -->|independently replicated updates| C
    A -->|one-round updates and statistics| D
    C --> E["Module-Specific Aggregation"]
    D --> E
    E --> F["Updated critic and actor"]
```

### Key Designs

**1. Target-Relative Error: Specify what the update should approximate**

The critic's target occupancy is the mixture of client occupancies under the federation weights. The actor takes that same mixture, reweights it exponentially by advantage, and normalizes it. The ideal update is the expectation of the module's update field under its target distribution. The local update is the difference between the starting and endpoint parameters divided by local step size times the number of steps. For a fixed protocol, this measures the average step direction rather than the unnormalized parameter displacement.

Let $\xi_{m,k}$ be the gap between the local and ideal updates. The paper defines the individual client error as $h_{m,k}=\mathbb E\|\xi_{m,k}\|^2$ and the aggregation risk as $R_m^{\mathrm{full}}(w)=w^\top H_m w$, where $(H_m)_{ij}=\mathbb E\langle\xi_{m,i},\xi_{m,j}\rangle$. The same clients can have opposite error rankings for Bellman regression and advantage-weighted policy improvement because the ideal updates use different target distributions. Under mean orthogonality the cross terms vanish and the diagonal entries are positive. Independent client data alone do not ensure this condition: biased updates can still deviate in the same direction.

**2. Replicated Transcript Inversion: Cancel the unknown target by comparing updates**

For each client, the server computes the squared distance between its local update and the mean update of the remaining clients. Subtracting the same ideal update from both sides leaves the distance unchanged. Under mean orthogonality, the expected distance equals the client's true error plus the sum of the other client errors multiplied by $1/(K-1)^2$. The system of equations can be inverted jointly for $K\ge 3$; with only two clients, the two leave-one-out distances are identical. If the errors can be correlated, even all pairwise second moments only identify $PH_mP$, where $P=I-\mathbf 1\mathbf 1^\top/K$. That is insufficient to identify the risk-minimizing weights on the simplex.

The finite-sample version independently resamples local data and optimizer randomness at the same round start and averages the leave-one-out distances over $R$ runs before inversion. Changing optimizer seeds on a fixed dataset generally does not satisfy this protocol, and $R$ does not count training rounds. With the per-client sample size $N_k$ fixed in each run, the protocol uses $RN_k$ local samples per client and uploads $R$ updates per module. For bounded updates, Theorem 5 gives an $O(R^{-1/2})$ profile error; the error bound must be smaller than the minimum true error to guarantee positive estimates that can be inverted entry by entry.

**3. Trajectory Certificates: Approximate error profiles through bias, sampling, and drift**

With only one update from ordinary local SGD, the paper decomposes the update error relative to the starting point. It first compares the local population update field with the module's ideal field, then isolates finite-sample error in the starting gradient, and finally measures drift as the iterates move away from the start. Under boundedness, Lipschitz continuity, stochastic-moment, and local stability assumptions, these contributions admit an upper bound built from target mismatch and field discrepancy, a stochastic term decreasing with $N_k$, and a drift term increasing with the total local step length $\eta_k E_k$. Target mismatch is measured in 1-Wasserstein distance; for the actor, it can also include the critic's perturbation of the advantage target, unless the field discrepancy already accounts for it.

The evaluated plug-in rule follows the same three-part structure but is not the proven analytic upper bound. In Appendix J1, clients estimate local occupancies and noise statistics, and the server combines the occupancies to construct common targets. The rule compares local and target update means, then adds a term for sample variability and another for the departure of the normalized endpoint update from the starting gradient. Held-out replays are for evaluation only. Absolute tightness is not the key property: inverse normalization cancels any factor common to all clients, but client-specific inflation changes the weights.

For positive profiles $a,b$, projective distortion is defined below; with $a=h_m,b=B_m$, it measures certificate calibration error.

$$
d_{\mathrm{rel}}(b,a)=\log\frac{\max_k(a_k/b_k)}{\min_k(a_k/b_k)}.
$$

Total distortion of the plug-in estimate is bounded by the sum of the distortion between it and the analytic certificate and the distortion between the analytic certificate and the true error. More local samples can reduce only the former. A one-sided upper bound does not ensure the latter is small and can even reverse the client ranking.

**4. Module-Specific Aggregation: Separate the cost of the constraint from estimation loss**

Under mean orthogonality, the risk is the sum of client errors weighted by squared aggregation weights. A large weight amplifies that client's error quadratically, so the module optimum is not a hard choice of the lowest-error client: it normalizes the inverse errors instead. Theorem 2 shows that the two optimal vectors coincide exactly when the two error profiles are proportional. In the three-client, four-atom construction of Theorem 4, even a shared rule with full instance knowledge incurs a relative risk of $\Omega(1/e)$ on at least one module, where $e$ is the target specialization parameter. The price of sharing is $\operatorname{Price}=\min_w\max_m R_m^{\mathrm{full}}(w)/V_{\mathrm{dec},m}$, with $V_{\mathrm{dec},m}$ the module's own full-risk optimum. Rescaling either module does not change this price.

To update each module, the server uses normalized inverse estimates or inverse certificates to combine the transmitted normalized local updates, then subtracts the resulting direction times the server step size from the round-start parameters. Under diagonal risk the optimal weights are interior, so the first-order term vanishes along feasible directions. Equation (19) goes further and expresses the relative excess risk exactly as the squared weighted coefficient of variation of inverse relative estimates. This explains the $O(R^{-1})$ excess at a fixed instance, but the constant is not uniform across levels of specialization. In Appendix G1, the sufficient replicate budget grows with the squared profile condition number. With correlated errors and positive definite $H_m$, Proposition 1 bounds the cost of inverse-error weighting relative to the full-matrix optimum using the condition number of the diagonally normalized matrix; it does not recover the full matrix from differences.

### A Worked Example

Figure 1 matches sample counts, noise, federation weights, and local controls for two clients and changes only where their data supply coverage. Client 1 lacks coverage of the high-advantage atom emphasized by the actor; client 2 has very little coverage of an atom important to the critic. At specialization $e=10^{-3}$, each module gives most of its weight to a different client. Even the best shared weighting of the two clients leaves the worst module at 250 times its own optimal risk. This two-client witness illustrates ranking reversal, but it does not meet the client-count requirement for leave-one-out inversion. The finite-replicate experiment uses the separate family in Theorem 4.

## Key Experimental Results

### Main Results

The controlled ordinary-local-SGD experiment in Appendix L1.5, Table S6, compares worst-module relative risk; lower is better, and 1 is the module-specific full-risk optimum.
Each client uses 200 of its own samples. The full second moments are estimated from 400 independent protocol replays used only for evaluation and numerical optimization of the shared baseline.

| Config | Median over 20 seeds [IQR] | Weighting basis |
|---|---:|---|
| FedAvg | 14.44 [14.14, 15.00] | Uniform shared weights |
| Quality weighting | 21.57 [21.20, 22.27] | Shared weights based on data quality |
| Size–quality split | 9.42 [9.24, 9.77] | Size for the critic and quality for the actor |
| Inverse target mismatch | 5.62 [5.51, 5.79] | Module-specific weights based on target mismatch |
| Best shared (numerical) | 9.76 [9.66, 10.11] | Worst-module optimization using the full risk |
| Plug-in trajectory certificate | 2.38 [2.12, 3.21] | Inverse certificates for each module |

In this controlled eight-client experiment, the plug-in trajectory certificate achieved lower worst-module relative risk than the numerically optimized shared weights on all 20 seeds.
Figure 3 is an additional single run. The plug-in rule, worst-module-optimal shared rule, and sum-risk-optimal shared rule had worst-module risks of 1.89, 9.80, and 24.35, respectively. These are not the medians above.

### Ablation Study

This analysis switches the certificate within the same aggregation interface rather than deleting network modules. Numbers are from Appendix K1.4, Table S3. Weight distance and excess risk use the full-matrix optimum as the reference; projective distortion instead compares the certificate with the true diagonal profile.

| Module | Config | Projective distortion | Weight $\ell_1$ distance | Excess risk |
|---|---|---:|---:|---:|
| Critic | Practical plug-in | 1.189 | 0.451 | $2.37\times 10^{-4}$ |
| Critic | Analytic upper bound | 1.069 | 0.282 | $4.92\times 10^{-5}$ |
| Actor | Practical plug-in | 0.981 | 0.347 | $3.31\times 10^{-3}$ |
| Actor | Analytic upper bound | 0.871 | 0.891 | $1.23\times 10^{-2}$ |

### Key Findings

- The finite-replicate test in Figure 2 generates transcripts directly from the constructed family's importance-weighted Rademacher updates and does not clip the inversion. Fitted slopes are −0.49 for profile error and −1.05 for relative excess risk. At $e=10^{-2}$ and $R=10^4$, Appendix G1 reports positive estimates in all 10 draws and a realized sum-risk ratio of 7.89, close to the population ratio of 7.93.
- In the controlled experiment, the actor's analytic certificate is closer to the true diagonal profile yet farther from the full-risk optimal weights than the practical plug-in. This is not a contradiction: projective distortion does not measure off-diagonal terms. The diagonal-to-full oracle risk ratios reported for the critic and actor are 1.28 and 2.95, respectively.
- In the archived D4RL runs in Appendix L1.1, Table S4, mean normalized return at round 500 increased in all 12 matched pairs across 3 tasks and 4 method families. For FEDORA on Hopper, however, the endpoint rises from 46.90 to 58.14 while the last 5 evaluations average 48.42 instead of 49.54. This is neither a significance test nor a consequence of the one-round theory.

## Highlights & Insights

- A matched-control construction followed by comparison with a shared rule that knows the full risks separates weak estimation from the constraint of submitting only one vector. The same control can be useful for other shared aggregation interfaces with distinct training targets.
- Certificate checks should assess the relative scale across clients within a module, not only rank correlation. A score that identifies the best client can still spread out the top and bottom scores enough to change the solution on the simplex.
- One-round risk better localizes the potential benefit of splitting weights than final return alone. In a separate D4RL split in Appendix L1.4, the best shared weighting came within 1.1% of the decoupled optimum, providing a contrasting case where the split offers little.

## Limitations & Future Work

- The structural guarantee applies only to update risk at a fixed round start. Extending it to multi-round policy return requires control of actor–critic stability and of how target distributions drift during training.
- Replicated inversion consumes independent data and communication. Trajectory certificates avoid that replication budget but depend on calibration. Occupancy estimation rates from finite tabular settings do not immediately carry over to continuous spaces or serially dependent trajectories.
- The archived D4RL runs lack some optimizer, architecture, and partition details needed for replication. With fixed raw-log splits, independent replays or target-update proxies could jointly track calibration, full risk, and subsequent return to identify rounds where splitting the weights helps.

## Related Work & Insights

- **vs FedAvg / FedProx**: The typical shared aggregation interface gives each client one weight. A local proximal term can change the uploaded updates, but it cannot make one shared vector equal two different module optima.
- **vs IQL**: IQL-style advantage-weighted fitting is an example of an actor target that emphasizes high-advantage data. This paper changes how the server merges updates, not the offline policy extraction objective.
- **vs FEDORA**: Sharing weights based on policy performance may capture value on the policy side without producing suitable Bellman regression weights. This paper defines that distinction through two separately measurable error profiles.

## Rating

- Novelty: 4/5. The optimal shared oracle rules out lack of information as the explanation and exposes a diverging cost on controlled instances.
- Experimental Thoroughness: 4/5. Exact witnesses, replicated experiments, and ordinary SGD support the analysis, but evidence across rounds remains diagnostic.
- Writing Quality: 4/5. The main theorems map clearly to the experiments, although the two risk normalizations require care.
- Value: 4/5. The paper gives a testable criterion for module-specific weighting in offline actor–critic.
