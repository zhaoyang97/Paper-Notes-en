---
title: >-
  [Paper Note] Robust Advisory Autonomy for Traffic Optimization via Hierarchical Adversarial Reinforcement Learning
description: >-
  [AAAI 2027][Autonomous Driving][Advisory Autonomy] HA2 coordinates voluntary speed advisories and improves robustness to compliance errors in two traffic simulators.
tags:
  - AAAI 2027
  - Autonomous Driving
  - Advisory Autonomy
  - Traffic Coordination
  - Reinforcement Learning
content_hash: b3cb122b16a74249
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/autonomous_driving/robust_advisory_autonomy_for_traffic_optimization_via_hierarchical_adversarial_r/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/autonomous_driving/robust_advisory_autonomy_for_traffic_optimization_via_hierarchical_adversarial_r/) for clean math rendering, diagrams, and cross-venue search.

# Robust Advisory Autonomy for Traffic Optimization via Hierarchical Adversarial Reinforcement Learning

**Conference**: AAAI 2027 (acceptance reported by the authors, not independently verified)  
**arXiv**: [2612.08707](https://arxiv.org/abs/2612.08707)  
**Area**: Autonomous Driving  
**Keywords**: advisory autonomy, traffic coordination, coarse-grained speed guidance, reinforcement learning, robustness  
**Web**: [https://en.papernotes.org/AAAI2027/autonomous_driving/robust_advisory_autonomy_for_traffic_optimization_via_hierarchical_adversarial_r/](https://en.papernotes.org/AAAI2027/autonomous_driving/robust_advisory_autonomy_for_traffic_optimization_via_hierarchical_adversarial_r/)  

## TL;DR

HA2 coordinates target speeds for voluntary participants with inter-agent autoregressive decoding and trains its advisory policy with a hierarchical compliance error model, yielding lower near-collision rates and higher throughput than all learning-based baselines in the extreme-error setting of both airport surface and roadway simulations.

## Background & Motivation

Coordinating traffic depends not only on whether each operator can maintain an appropriate speed, but also on whether multiple operators will occupy potentially conflicting spaces at the same time.
Rules such as first-come, first-served (FCFS) reduce coordination to a yielding order, but conservative separation in space and time can limit traffic flow.
A learned policy can use richer information about interactions, yet it cannot treat people as actuators that execute every command immediately.
The paper therefore recommends a coarse-grained target speed for a time interval rather than issuing continuous low-level controls; operators retain decision authority.

Even when an advisory is easy to understand, receiving it and being able to follow it are different problems.
Nonparticipants do not receive guidance but can still interact with participants; participants may respond late or act in ways that do not exactly match the target speed.
The first problem calls for joint recommendations for a subset whose size can vary, while the second calls for training signals that reflect executed rather than intended actions.
Treating both as the same noise would obscure whether lost throughput comes from limited coordination coverage or sensitivity to execution error.

**Core Idea: Decode joint guidance only for participants while observing the full traffic interaction graph, and use a bounded hierarchical compliance error model in simulation training to make the advisory policy more robust.**

## Method

### Overall Architecture

Traffic graph encoding extracts individual and global context, and inter-agent autoregressive decoding produces target speeds one at a time for participants with guidance enabled.
During training, a hierarchical compliance error model represents imperfect execution in simulation, and robust policy training updates the policy from the resulting trajectories. At inference time, the system only makes speed recommendations; it neither runs the error model nor takes control.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Traffic state and participant list"] --> B["Traffic graph encoding"]
    B --> C["Inter-agent<br/>autoregressive decoding"]
    C -->|Inference| D["Voluntary speed guidance"]
    C -.->|Simulation training only| E["Hierarchical compliance<br/>error model"]
    E -.-> F["Robust policy training"]
```

### Key Designs

**1. Traffic graph encoding: Separate coordination scope from advisory coverage**

The graph has a node for every simulated traffic agent, with velocity as the node input; potential conflicts form edges that record conflict type and spatial and temporal margins.
Vehicles or aircraft that do not receive guidance therefore remain visible to the policy.
Graph attention uses the edge representation both to weight neighboring nodes and in the messages it aggregates: two neighbors at similar speeds can provide different context if their interactions differ.
After several graph attention layers, node embeddings retain individual differences, and their mean provides global context invariant to node enumeration.
This aggregation does not require a fixed number of agents, nor does it mean the order in which the decoder generates guidance is irrelevant.

**2. Inter-agent autoregressive decoding: Condition later advisories on earlier commitments**

The decoder's node head uses individual embeddings, global context, and decoding history to score participants who have not yet received guidance.
After it selects the next recipient, the action head recommends a discrete target speed, and a gated recurrent unit (GRU) incorporates the committed recipient and action into the history for subsequent decoding steps.
Within a round, each later target speed depends on both the traffic state and previous recommendations rather than being predicted independently.
Given a decoding order, the joint policy thus factors into conditional probabilities (with $m$ denoting the number of recipients in that round, adapting Eq. (5)):

$$
\pi_\theta(a_t\mid s_t) = \prod_{i=1}^{m} \pi_\theta(a_i\mid a_{t,<i},s_t).
$$

This is the internal order for generating a joint advisory, not an instruction for participants to act in sequence.
The same decoder can stop once all listed participants have received guidance, so changing the list does not require replacing a fixed-size output head.

**3. Hierarchical compliance error model: Distinguish response timing from execution magnitude**

In simulation training, a delayed response and a speed execution deviation are different kinds of error: one changes when a new recommendation takes effect, while the other changes how far the executed action is from the recommendation.
The error branch shares the graph representation, modeling response delay first and execution deviation conditional on that information rather than estimating the two independently.
Errors are bounded by the simulator's assumptions. Training need not posit a compliance error distribution for a particular population, and the paper does not establish that the bounds cover all real operator behavior.
This branch is used only to model robustness during training and does not issue new guidance to operators.

**4. Robust policy training: Assign credit from simulated execution, not from intended guidance**

The action-robust Markov decision process separates what was recommended from what was executed in simulation; the latter determines the next state and immediate reward.
The progress reward measures actual distance traveled relative to the maximum travel distance for a step. An agent with lower right-of-way priority also incurs a progress-dependent penalty if a spatial or temporal margin condition is violated.
The simulator thus does not reward progress made by shrinking safety margins in the same way as progress that preserves those margins.
The zero-sum objective trains the advisory policy to improve discounted return in the presence of simulated errors; this empirical robustness objective is not a safety guarantee.

### Loss & Training

Proximal policy optimization (PPO) trains both policies concurrently. The advisory loss includes a clipped surrogate objective, value regression, and entropy bonuses for the node and action heads.
Centralized training shares parameters but computes generalized advantage estimation (GAE) from individual rewards and value estimates, so aggregation across a sparse interaction graph does not drown out local safety signals.
The error branch uses negated advantages. The shared graph features are detached before entering that branch, so its updates do not directly change the advisory policy's representation.
These choices affect learning; they do not add an online game at inference time.

## Key Experimental Results

### Main Results

The paper evaluates an airport surface scenario in OpenTaxi and a roadway roundabout in Highway-env, using a 1-hour simulation window.
Near-collision rate (NCR) is the fraction of potential conflicts counted as near-collisions because a spatial or temporal margin fell below its threshold. Throughput (TP) is the number of agents reaching their destinations per hour.
The table excerpts aggregate results from Table 2. GDR is the closest learning-based baseline in the extreme-error setting; SPC illustrates the trade-off of a conservative rule-based policy.

| Simulation | Method | Nominal compliance NCR / TP | Extreme-error NCR / TP |
|---|---|---:|---:|
| Airport surface | SPC | 0.0% / 44.1 | 0.0% / 37.1 |
| Airport surface | GDR | 0.0% / 58.9 | 0.6% / 52.2 |
| Airport surface | HA2 | 0.0% / 59.3 | 0.2% / 53.5 |
| Roadway | SPC | 0.1% / 561.7 | 0.1% / 507.8 |
| Roadway | GDR | 0.2% / 709.7 | 1.7% / 608.3 |
| Roadway | HA2 | 0.1% / 710.2 | 0.9% / 635.2 |

In the extreme-error setting, HA2 records near-collision rates of 0.2% and 0.9% in the airport surface and roadway simulations, respectively, and throughputs of 53.5 and 635.2 agents per hour, higher than every baseline in both environments.
That does not make HA2 the safest by this metric: SPC records lower near-collision rates in both environments, at lower throughput.

### Ablation Study

In the extreme-error setting of Table 4, the hierarchical compliance error model primarily improves robustness to execution errors, while inter-agent autoregressive decoding further improves throughput.

| Config | Airport surface NCR / TP | Roadway NCR / TP |
|---|---:|---:|
| Neither autoregressive decoding nor error model | 2.6% / 36.0 | 3.2% / 549.4 |
| Error model only | 0.4% / 49.6 | 1.3% / 626.7 |
| Autoregressive decoding only | 2.3% / 41.1 | 2.8% / 574.1 |
| Full HA2 | 0.2% / 53.5 | 0.9% / 635.2 |

### Key Findings

- In Table 3, roadway near-collision rates in the extreme-error setting drop from 2.1% with the independent error model to 1.2% with the flat joint model and 0.9% with the hierarchical model. The ordering supports conditional modeling in this simulation; it does not validate the error model against human behavior.
- Figure 4 varies participation only under nominal compliance, with nonparticipants following the enhanced Intelligent Driving Model (E-IDM). The authors report that autoregressive decoding already improves on all-E-IDM traffic at 20% participation, with most attainable gains realized by 80%. This does not establish effectiveness when low participation and execution errors coincide.
- The robustness discussion describes near-collision rate increases of at most 0.2 percentage points in most cases; in the roadway extreme-error setting Table 2 shows an increase of 0.8 percentage points over nominal. The component ablation text states a maximum throughput loss of 71.5 for roadway policies using the error model, but Table 4 gives a loss of 75.0 for full HA2; 71.5 belongs to the error-model-only variant. The table values are kept distinct here.

## Highlights & Insights

- Separating the recipient list from the scope of observation lets nonparticipants influence guidance. The same interface could be useful in other mixed-traffic simulations where not every agent can receive advice.
- Autoregressive order is a coordination mechanism, not a right-of-way rule. It lets later advisories take already committed speeds into account without exhaustively enumerating joint actions.
- Reporting near-collision rate alongside throughput distinguishes the low near-collision rates of conservative rules from a learned policy's ability to retain throughput under errors. Neither metric alone establishes that one system is better overall.

## Limitations & Future Work

- Evidence is limited to the two simulations and aggregate metrics in the main text. Near-collision rate is a margin-based proxy, not a real-world accident rate or safety certification.
- The participation experiment models nonparticipants with a simulated driving policy and assumes nominal compliance among participants. Further work could cross-test participation rates and execution errors in a closed simulation and report uncertainty across repeated runs.
- Broader applications, including the port vessel operations proposed by the authors, are not evaluated. The current findings cannot be extrapolated directly to them.

## Related Work & Insights

- **vs Kim, Cho, and Wu (2025)**: Domain randomization exposes the policy to compliance errors from a specified distribution. HA2 instead trains with a bounded error model without requiring that distribution in advance. Table 2 shows that randomization baselines matched to the test distribution can still outperform HA2 in their corresponding settings.
- **vs GDR from Xu et al. (2023)**: GDR optimizes over the least favorable mix of predefined behavioral groups; HA2 emphasizes the conditional dependence between response and execution, as well as joint guidance for a variable number of participants.
- **vs CPO from Achiam et al. (2017)**: CPO constrains expected cumulative safety costs. HA2 penalizes safety-margin violations in the simulated reward and focuses on performance under compliance errors; its reward penalty should not be read as a hard constraint.

## Rating

- Novelty: 4/5. It combines hierarchical error modeling with variable-participation advisory decoding in a single traffic coordination task.
- Experimental Thoroughness: 4/5. The two simulators, multiple baselines, and architectural ablations are informative, but joint variation and field evidence are missing.
- Writing Quality: 4/5. The method and metrics are clear, though some prose summaries need to be distinguished from table values.
- Value: 4/5. It provides comparative simulation evidence for voluntary civilian advisory systems, with clear limits on its applicability.
