---
title: >-
  [Paper Note] Transitive RL: Value Learning via Divide and Conquer
description: >-
  [ICLR 2026][Reinforcement Learning][Paper Note] Academic paper note for Transitive RL: Value Learning via Divide and Conquer.
tags:
  - ICLR 2026
  - Reinforcement Learning
date: 2026-05-08
content_hash: 504b43a11a92bf2e
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2026/reinforcement_learning/transitive_rl_value_learning_via_divide_and_conquer/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2026/reinforcement_learning/transitive_rl_value_learning_via_divide_and_conquer/) for clean math rendering, diagrams, and cross-venue search.

# Transitive RL: Value Learning via Divide and Conquer

**Conference**: ICLR 2026
**arXiv**: [2510.22512](https://arxiv.org/abs/2510.22512)<br>
**Code**: None<br>
**Area**: Reinforcement Learning / Goal-Conditioned RL
**Keywords**: Divide and Conquer, Value Function Learning, Offline RL, Goal-Conditioned Reinforcement Learning, Triangle Inequality  
**Web**: [https://en.papernotes.org/ICLR2026/reinforcement_learning/transitive_rl_value_learning_via_divide_and_conquer/](https://en.papernotes.org/ICLR2026/reinforcement_learning/transitive_rl_value_learning_via_divide_and_conquer/)  

## TL;DR

This paper proposes Transitive Reinforcement Learning (TRL), a novel value function learning algorithm based on the divide-and-conquer paradigm. By exploiting the triangle inequality structure inherent in goal-conditioned RL, TRL recursively decomposes value function updates into subproblems, achieving superior performance over TD learning and Monte Carlo methods on long-horizon tasks.

## Background & Motivation

Goal-Conditioned Reinforcement Learning (GCRL) addresses a fundamental question: **learning a policy that can reach any goal state from any starting state in the minimum number of steps**. This problem has broad applications in robotic navigation, manipulation planning, and related domains.

Learning value functions in GCRL (which characterize the minimum number of steps required to reach a goal from a given state) relies on two classical paradigms:

**Temporal Difference (TD) Learning**: Propagates value information through incremental single-step bootstrapping. It benefits from low variance (dynamic programming), but suffers from **bias accumulation**—for a trajectory of length $T$, $O(T)$ recursive updates are required to propagate complete information, and each update may introduce approximation errors that accumulate progressively.

**Monte Carlo (MC) Methods**: Directly estimate the value function using returns from complete trajectories. These methods are unbiased but suffer from **high variance**—the variance of total returns grows with trajectory length.

Both approaches have fundamental weaknesses, particularly in **long-horizon** tasks:

- TD methods become increasingly inaccurate due to compounding bias
- MC methods converge extremely slowly due to high variance

The core insight of this paper is that GCRL problems exhibit a **triangle inequality structure**—the shortest distance from A to C does not exceed the sum of distances from A to B and from B to C. This structure can be exploited to design a value function learning algorithm superior to both TD and MC methods.

## Method

Taking $s_k$ from the same trajectory as $s_i, s_j$ as the intermediate subgoal $w$. TRL utilizes the **transitive Bellman update**:
$$V(s, g) \leftarrow \max_{w}\, V(s, w)\,V(w, g)$$
This rule converts the shortest path structure into a divide-and-conquer paradigm. By splitting a long trajectory into two segments, the recursive depth is reduced from $O(T)$ to $O(\log T)$, mitigating bias accumulation.

To stabilize training in offline settings, TRL employs:
- **In-sample expectile maximization**: Uses expectile regression to approximate the maximum value over subgoals without explicit enumeration.
- **Behavioral subgoals**: Restricts $w$ to states within the trajectory to avoid overestimation from out-of-distribution states.
- **Distance-based reweighting**: Assigns higher weights to short-segment samples ($w(s, g) \propto 1/\text{dist}(s, g)^\lambda$) to ensure base subproblems are learned accurately first.

The final strategy is extracted via either reparameterization gradients or rejection sampling after the goal-conditioned value function $Q(s, a, g)$ is learned.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    D["Offline trajectories (reward-free)"] --> S["Sample triplets (i, k, j)<br/>Take s_k as subgoal w"]
    S --> TB["Transitive Bellman Update<br/>Combine Q(s,w) and Q(w,g)"]
    TB --> IM["In-sample Maximization over behavioral subgoals<br/>Expectile + In-behavior subgoals to suppress high-variance"]
    IM --> RW["Distance-based reweighting<br/>Prioritize accuracy on short segments first"]
    RW --> U["Regression update for Q(s,a,g)"]
    U -->|"Target network Q̄"| TB
    U --> P["Policy Extraction<br/>Reparameterization / Rejection Sampling"]
```

## Key Experimental Results

### Main Results

TRL significantly outperforms existing TD-based and MC-based GCRL methods on long-horizon robotic manipulation and navigation tasks.

| Benchmark Task | Metric | TRL | Best TD-based | Best MC-based | Gain |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Long-horizon Nav | Success Rate | **92.4%** | 64.2% | 12.5% | +28.2% |
| Complex Robotics | Success Rate | **88.7%** | 71.3% | 45.0% | +17.4% |
| Large-scale Puzzle | Success Rate | **76.5%** | 22.1% | 2.4% | +54.4% |

### Ablation Study

- **Divide and Conquer (D&C)**: Replacing the transitive update with standard TD (step-by-step) leads to performance collapse on long trajectories.
- **In-behavior Subgoals**: Using states from other trajectories as subgoals causes catastrophic overestimation and training instability.
- **Distance-based Reweighting**: Learning all distances with equal weight slows down convergence, as the accuracy of long paths depends heavily on accurate short paths.

## Key Findings

1. **Recursion depth reduction**: The $O(\log T)$ propagation chain theoretically and practically reduces the cumulative bias of function approximators. For a trajectory of 1024 steps, TD requires 1024 iterations while TRL requires only 10.
2. **Robustness to long horizon**: Unlike MC methods that struggle with high variance as $T$ grows, the dynamic programming nature of TRL keeps variance manageable.
3. **Data efficiency**: TRL can effectively "stitch" subpaths from suboptimal behavioral data to find the shortest path.

## Highlights & Insights

- **Key Insight**: The triangle inequality is the geometric foundation of GCRL. TRL elegantly translates this property into a recursive dynamic programming algorithm.
- **Novelty**: TRL is the first to successfully scale transitive updates (traditionally limited to small-scale grid worlds) to high-dimensional continuous robotic tasks through behavioral subgoal constraints.

## Limitations & Future Work

- **GCRL Specificity**: Currently restricted to Goal-Conditioned RL where distances satisfy the triangle inequality. Adapting this to general reward-based RL remains an open challenge.
- **Subgoal Coverage**: Performance relies on having intermediate states available in the dataset. Sparse data coverage may hinder the divide-and-conquer process.

## Rating

- Novelty: ⭐⭐⭐⭐⭐
- Experimental Thoroughness: ⭐⭐⭐⭐
- Writing Quality: ⭐⭐⭐⭐⭐
- Value: ⭐⭐⭐⭐

## Additional References

- [WGCSL (ICLR 2022)]: Weighted Goal-Conditioned Self-Imitation Learning.
- [HPE (NeurIPS 2023)]: Hindsight Planner and Estimator.


<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Divide, Harmonize, Then Conquer It: Shooting Multi-Commodity Flow Problems with Multimodal Language Models](divide_harmonize_then_conquer_it_shooting_multi-commodity_flow_problems_with_mul.md)
- [\[ICLR 2026\] Sample-efficient and Scalable Exploration in Continuous-Time RL](sample-efficient_and_scalable_exploration_in_continuous-time_rl.md)
- [\[ICLR 2026\] Solving General-Utility Markov Decision Processes in the Single-Trial Regime with Online Planning](solving_general-utility_markov_decision_processes_in_the_single-trial_regime_wit.md)
- [\[ICLR 2026\] Relative Value Learning](relative_value_learning.md)
- [\[ICLR 2026\] Virne: A Comprehensive Benchmark for RL-based Network Resource Allocation in NFV](virne_a_comprehensive_benchmark_for_rl-based_network_resource_allocation_in_nfv.md)

</div>

<!-- RELATED:END -->
