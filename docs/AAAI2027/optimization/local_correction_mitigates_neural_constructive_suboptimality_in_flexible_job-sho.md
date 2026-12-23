---
title: >-
  [Paper Note] Local Correction Mitigates Neural Constructive Suboptimality in Flexible Job-Shop Scheduling
description: >-
  [AAAI 2027][Optimization & Theory][Flexible job-shop scheduling] LoCo uses optimal completion values to fine-tune and selectively correct constructive schedulers.
tags:
  - AAAI 2027
  - Optimization & Theory
  - Flexible job-shop scheduling
  - Local correction
  - Process supervision
content_hash: 460c7fdd924c0c13
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/optimization/local_correction_mitigates_neural_constructive_suboptimality_in_flexible_job-sho/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/optimization/local_correction_mitigates_neural_constructive_suboptimality_in_flexible_job-sho/) for clean math rendering, diagrams, and cross-venue search.

# Local Correction Mitigates Neural Constructive Suboptimality in Flexible Job-Shop Scheduling

**Conference**: AAAI 2027 (acceptance reported by the authors only)  
**arXiv**: [2612.11039](https://arxiv.org/abs/2612.11039)  
**Area**: Optimization  
**Keywords**: flexible job-shop scheduling, combinatorial optimization, local correction, process supervision, potential function  
**Web**: [https://en.papernotes.org/AAAI2027/optimization/local_correction_mitigates_neural_constructive_suboptimality_in_flexible_job-sho/](https://en.papernotes.org/AAAI2027/optimization/local_correction_mitigates_neural_constructive_suboptimality_in_flexible_job-sho/)  

## TL;DR

LoCo fine-tunes existing neural schedulers using the best makespan still attainable after each decision, then selectively replaces unreliable proposals during construction, narrowing the scheduling gaps of DANIEL and ReSched on synthetic and standard benchmarks.

## Background & Motivation

Flexible job-shop scheduling (FJSP) assigns each operation a machine and a start time. Operations within a job follow a fixed order, a machine cannot process two operations at once, and the same operation can take different amounts of time on different compatible machines. The objective is to minimize the completion time of the last operation, known as the makespan. Neural constructive schedulers such as DANIEL and ReSched build schedules by committing to operation–machine pairs. They are often faster than solving from scratch, but even a feasible dispatch can occupy a critical machine slot and make the shortest schedule unreachable.

The final makespan does not reveal whether a dispatch ruled out a good schedule or the policy simply failed to find one that was still reachable. Hand-designed reward shaping can provide dense feedback, but its heuristic signals need not agree with the attainable optimum. Imitating a single schedule can also treat equally good alternatives as errors. The authors probe trajectories with an exact solver and find that most examined decisions do not worsen the best attainable value, so there is little reason to replace the entire policy. **Core Idea**: compare the optimal completions left open by candidate actions at the same state, then focus correction on dispatches that worsen the best achievable makespan.

## Method

### Overall Architecture

The input specifies the jobs, eligible machines for each operation, and processing times; the output assigns every operation a machine and a start time. During training, potential-gap labeling on reference trajectories supplies supervision for PIPS fine-tuning and for the verifier and refiner in GGCR gated correction. At inference time, only the trained components construct the schedule step by step; no exact solver is called.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Reference trajectories"] --> B["Potential-gap labeling"]
    B -->|Training supervision| C["PIPS fine-tuning"]
    B -->|Training supervision| D["GGCR gated correction"]
    C -->|Proposal policy| D
    E["Scheduling instance"] --> D
    D --> F["Complete schedule"]
```

### Key Designs

**1. Potential-gap labeling: separate a bad dispatch from bad follow-through**

A feasible action selects a ready operation and a compatible machine, then appends the operation to that machine's existing sequence. The earliest start is determined by the job predecessor's completion and machine availability. The potential $\Phi(x_s)$ of a partial schedule is the minimum makespan of any feasible completion that preserves existing machine assignments and start times without inserting operations into existing machine sequences. It is neither the makespan the current policy actually obtains nor a heuristic estimate of the time remaining. For action $a$, the paper defines the relative potential gap against the best successor potential among all feasible actions at the same state:

$$
\Delta(s,a)=\frac{\Phi(x_{T(s,a)})-\min_{b\in A(s)}\Phi(x_{T(s,b)})}{\min_{b\in A(s)}\Phi(x_{T(s,b)})}.
$$

A zero gap means the action ties for best among the candidates at that state; it need not undo damage from an earlier dispatch. The paper separately tracks the absolute potential increment $J_t=\Phi(x_{s_{t+1}})-\Phi(x_{s_t})$ on the actual trajectory. Equation (2) sums these increments to give exactly the absolute difference between the final makespan and the global optimum. Relative potential gaps compare alternatives, whereas absolute potential increments explain where an entire schedule deteriorated.

LoCo fixes the partial schedule from a greedy rollout of the reference policy and uses CP-SAT to certify the optimal restricted completion for each candidate action. The resulting gaps for all candidates become supervision. Since fewer operations typically remain near the end, labeling works backward along each trajectory. In Appendix B.3.2, each restricted solve has a 5-second limit. If any candidate at a state lacks an optimality certificate, LoCo discards that state and stops the backward pass. This avoids treating a solver incumbent as the true potential, at the cost of weaker coverage of hard early states.

**2. PIPS fine-tuning: increase the probability of low-gap actions without losing reliable behavior**

Potential-induced process supervision (PIPS) applies a temperature-scaled softmax to negative potential gaps to produce the soft target $\rho_\tau$. Lower-gap actions get more weight, all zero-gap actions receive equal target weight, and a higher temperature gives near-optimal actions more weight. Unlike imitation of one reference trajectory, this supervision does not penalize a dispatch merely for being absent from the reference when it leaves an equally good completion.

Matching the soft target directly would also face state imbalance: the reference acts correctly at many more states than it needs to correct. PIPS aligns the target to the new policy using forward KL divergence and downweights reliable states in that term. On reliable states only, a separate KL anchor runs from the reference policy to the new policy. The total loss is $L_{\mathrm{PIPS}}=L_{\mathrm{gap}}+\beta L_{\mathrm{anc}}$: the first term focuses correction on bad dispatches, while the second protects behavior that already works. The implementation in Appendix B.3.3 gives the two state groups equal aggregate weight in the alignment term, not equal weight to every state.

Theorem 1 and Appendix D.2 give a two-stage example in which the branch with the optimal continuation can also lead to a much worse outcome. When that optimal continuation is rare, the branch has a lower expected return than its alternative under the current policy. Terminal policy gradient initially reduces the probability of entering the better-potential branch, weakening the learning signal that depends on entering it. PIPS instead updates directly from a labeled downstream state. With separate logit parameters, exact gradients, and the appendix's reward and probability conditions, the target requires at least $\exp(\Omega(1/q_0))$ time or updates for policy gradient, versus $\Theta(\log(1/q_0))$ for PIPS, where $q_0$ is the initial conditional probability of the optimal continuation. This explains a mechanism; it is not a training-speed guarantee for the actual FJSP networks.

**3. GGCR gated correction: hand over only when the proposal is insufficiently reliable**

Guarded generation with complementary refinement (GGCR) takes a proposal from the PIPS-tuned policy and scores it with a lightweight multilayer perceptron using local scheduling features and policy confidence. The verifier is trained on candidates that receive relatively high probability from the proposal policy, with class-weighted binary classification and a positive label when $\Delta(s,a)\le\epsilon$. The training label tolerates a small gap through $\epsilon$; the inference-time threshold $\lambda$ is applied to the verifier's score. That score is not an exact optimality certificate, and the two thresholds are not interchangeable.

Below $\lambda$, the complementary refiner replaces the proposal and the replacement is executed without a second check or backtracking. The refiner uses the same potential-gap supervision, but gives correction states more weight and weakens the anchor, encouraging it to behave differently where the proposal policy is unreliable. A weaker anchor may hurt a stand-alone proposal policy but can help a fallback that serves only rejected states. In Appendix B.3.4, DANIEL reuses its actor architecture for the refiner, while ReSched uses a separate action-scoring network.

### A Worked Example

This example illustrates the mechanism; it is not an experiment from the paper. Suppose an operation is eligible for two machines, with no other candidate actions. Appending it to the first machine allows a best completion with makespan 100; appending it to the second gives 110. The corresponding gaps are 0 and 0.10. Even if the operation could start earlier on the second machine, it might block a different operation there and leave a loss that later choices cannot recover.

If the reference picks the second machine here, PIPS treats the state as needing correction and moves probability toward the first machine. If the fine-tuned policy still proposes the second machine at inference time and the verifier rejects it, GGCR delegates the choice to the refiner. Should the refiner pick the first machine, that assignment updates the state and the same procedure runs on the next step. This preserves the possibility of a makespan of 100; it does not ensure that the remaining decisions will achieve it.

## Key Experimental Results

### Main Results

Gap measures the percentage difference between the schedule makespan and a reference. For synthetic instances the reference is the best value obtained by any evaluated method; for standard benchmarks it is the best known value. Neither should be assumed to be a certified global optimum. SD1 and SD2 have 100 test instances per scale, and sampling generates 100 solutions per instance, a different budget from greedy decoding. The selected comparisons below are from Tables 1–3. Mean runtime excludes offline labeling and training.

| Setting | Mode | Backbone → corrected | Gap (%) | Time (s) |
|---|---|---|---:|---:|
| SD1 in-distribution, 20 × 5 | Greedy | DANIEL → LoCoD | 4.89 → 2.20 | 0.03 → 0.02 |
| SD2 in-distribution, 10 × 5 | Greedy | ReSched → LoCoR | 16.89 → 11.33 | 0.02 → 0.02 |
| SD1 cross-scale, 30 × 10 | Greedy | DANIEL → LoCoD | 5.70 → 1.53 | 0.05 → 0.05 |
| SD2 cross-scale, 40 × 10 | Sampling | ReSched → LoCoR | 3.49 → 0.19 | 20.36 → 10.22 |
| Behnke standard benchmark | Greedy | DANIEL → LoCoD | 23.25 → 18.84 | 1.32 → 1.21 |
| Chambers standard benchmark | Greedy | DANIEL → LoCoD | 19.86 → 13.75 | 1.26 → 1.14 |
| Brandimarte standard benchmark | Greedy | ReSched → LoCoR | 10.16 → 8.35 | 0.84 → 1.62 |

On the cross-scale SD2 40 × 10 sampling evaluation, LoCoR reduced ReSched's gap to the reference makespan from 3.49% to 0.19%. This shows a substantial benefit in that setting, but not that the global optimum was reached or that runtime falls at every scale.

### Ablation Study

The table draws from Figure 2(a)–(b) and reports mean Gap (%) with greedy DANIEL decoding. The PIPS-only rows come from the progressive comparison; Hard, No-DW, and the weaker anchor come from a separate comparison of PIPS objectives, not the same control group.

| Panel and setting | Config | Mean Gap (%) |
|---|---|---:|
| 2(a), SD1 in-distribution | DANIEL | 9.10 |
| 2(a), SD1 in-distribution | PIPS only | 7.05 |
| 2(a), SD1 in-distribution | PIPS + GGCR | 5.92 |
| 2(a), SD2 cross-scale | DANIEL | 20.24 |
| 2(a), SD2 cross-scale | PIPS only | 16.21 |
| 2(a), SD2 cross-scale | PIPS + GGCR | 13.13 |
| 2(b), standard benchmarks | PIPS | 12.67 |
| 2(b), standard benchmarks | Hard: uniform target over zero-gap actions | 13.32 |
| 2(b), standard benchmarks | No-DW: all labeled states equally weighted | 12.99 |
| 2(b), standard benchmarks | Weaker anchor: $\beta=0.1$ | 15.65 |

### Key Findings

- In the probed ReSched trajectories in Figure 1, over 80% of selected actions have zero potential gap, and the largest 50% of positive increments account for about 80% of the total increase. Appendix B.3.1 restricts this analysis to states at which every candidate's restricted completion was certified optimal, so these frequencies should not be extrapolated directly to harder instances.
- Figure 2(c) considers only states where the proposal is not locally optimal. The refiner matches or improves it in 98.9% of SD1 cases and 96.1% of SD2 cases. This tests complementarity on the error subset, not accuracy over all inference-time decisions.
- In Appendix C.4, Table 5, PIPS lowers the early-stage error rate on SD1 15 × 10 from 13.52% to 11.37%, although only 4.94% of early training states were labeled. That is one example of transfer to earlier stages, not evidence that tail-labeling bias disappears in other distributions.

- Table 1 reports 6.83% for greedy LoCoR on SD2 20 × 5, while Appendix C.4, Table 6 reports 6.36% for GGCR supervised with reference trajectories in that setting. The paper does not explain the difference, so the two values are kept separate.

## Highlights & Insights

- Useful supervision need not designate a single complete trajectory: it can flag actions that make good solutions unreachable. This distinction leaves the policy room to keep its original preferences among equally good choices.
- The same gap labels train both an action distribution and a rejection rule. Using different correction strengths for the proposal policy and its fallback, with the verifier deciding when to switch, fits the observed concentration of errors better than replacing every proposal.
- For other scheduling problems with sequential resource commitments, first check whether optimal completions with fixed prefixes are tractable, then choose exact or approximate labeling. What matters for approximation is whether it reverses the rankings of candidate actions.

## Limitations & Future Work

- In Appendix B.3.2, state coverage ranges from 42.5% to 98.2% across six training settings, and average labeling takes 1.46–6.63 minutes per trajectory. Easier tail states are better represented, and faster inference does not erase the offline cost.
- The verifier can accept a poor proposal and the refiner can produce a worse one. As there is no backtracking, there is no guarantee of better makespan on every test instance. A fixed-budget study could compare acceptance, false acceptance, and the distribution of makespan across thresholds.
- Appendix C.3 approximates potentials with the best completions sampled from the reference policy. These are upper bounds for individual true potentials; the normalized gaps need not preserve action rankings. A possible extension is to tighten and compare lower and upper bounds, reserving exact solves for unresolved actions.

## Related Work & Insights

- **vs CP-SAT**: CP-SAT provides certified offline labels for LoCo and is also a stand-alone evaluation baseline; LoCo outputs an approximate schedule, not a certificate. On the standard benchmarks CP-SAT has a 1800-second cap per instance, while its synthetic results come from the DANIEL repository, so the times are not speedups under a uniform budget.
- **vs behavior cloning and SLIM**: behavior cloning imitates reference actions from a solver, and SLIM imitates the best sampled trajectory. LoCo retains graded comparisons between all candidate actions at a state, but those labels cost more to compute.
- **vs DANIEL and ReSched**: both mainly improve how scheduling states are represented. LoCo adds process supervision and inference-time correction on top of existing representations and proposal policies. The experiments validate these two integrations, not every possible architecture.

## Rating

- Novelty: 4/5. Restricted optimal completions serve three roles: error attribution, fine-tuning, and inference-time gating.
- Experimental Thoroughness: 4/5. Tests cover multiple backbones and scales with ablations, although offline supervision costs still constrain scalability claims.
- Writing Quality: 4/5. The roles of potential gaps and increments are clear; the theory needs to be read with the appendix assumptions.
- Value: 4/5. Offers a way to correct a small number of consequential decisions in combinatorial scheduling problems that can be solved offline.
