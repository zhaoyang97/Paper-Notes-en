---
title: >-
  [Paper Note] Similarity Is Not Recurrence: Self-Normalized Occupancy Routing for Continual Offline Navigation
description: >-
  [AAAI 2027][Reinforcement Learning][Spatial Occupancy] OccRoute normalizes spatial occupancy distances by within-batch variation to route policy copies in simulated navigation, with recovery depending on demonstration coverage and the decision threshold.
tags:
  - AAAI 2027
  - Reinforcement Learning
  - Continual Offline Reinforcement Learning
  - Spatial Occupancy
  - Task Recurrence
content_hash: 067d06c7a13fb071
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/reinforcement_learning/similarity_is_not_recurrence_self-normalized_occupancy_routing_for_continual_off/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/reinforcement_learning/similarity_is_not_recurrence_self-normalized_occupancy_routing_for_continual_off/) for clean math rendering, diagrams, and cross-venue search.

# Similarity Is Not Recurrence: Self-Normalized Occupancy Routing for Continual Offline Navigation

**Conference**: AAAI 2027 (acceptance author-reported, not independently verified)  
**arXiv**: [2612.05201](https://arxiv.org/abs/2612.05201)  
**Code**: [https://github.com/ChaofanSWUFE/OccRoute](https://github.com/ChaofanSWUFE/OccRoute)  
**Area**: Reinforcement Learning  
**Keywords**: continual offline reinforcement learning, spatial occupancy, task recurrence, policy routing, parameter masks  
**Web**: [https://en.papernotes.org/AAAI2027/reinforcement_learning/similarity_is_not_recurrence_self-normalized_occupancy_routing_for_continual_off/](https://en.papernotes.org/AAAI2027/reinforcement_learning/similarity_is_not_recurrence_self-normalized_occupancy_routing_for_continual_off/)  

## TL;DR

OccRoute uses the spatial occupancy of demonstrations and its within-batch variation to decide whether to reuse or create a policy copy, recovering all 9 maze partitions across three full-batch simulated navigation streams, but depending on coverage and threshold choice once recurring batches no longer share trajectories.

## Background & Motivation

In continual offline reinforcement learning (RL), the learner receives only a fixed batch of demonstrations for the current task. Knowing when a batch arrives is not the same as knowing which environment produced it: without online trials or replay of past trajectories, the learner still has to decide which policy copy to use before training. Methods such as TSN-Affinity measure affinity using action prediction loss or differences between latent distributions. But moving forward and turning are useful in many mazes; they do not tell the learner which maze was traversed.

Always creating a new copy isolates training on each occurrence but allocates redundant capacity when a task returns; always sharing makes unrelated tasks compete for parameters. Final navigation success alone cannot distinguish recognizing a recurring environment from preventing overwrite by allocating enough copies. Even with spatial distributions, two sets of demonstrations from the same maze may cover different corridors. An absolute distance threshold does not distinguish this sampling variation from a change of environment.

**Core Idea: interpret the distance between an incoming batch and a candidate prototype relative to their own occupancy variation, and evaluate partition recovery separately from navigation success.**

## Method

### Overall Architecture

At each task boundary, the **Occupancy Descriptor** reduces positions in a known shared coordinate frame to a batch center. **Self-Normalized Routing** assigns a policy copy, and the **Protected Copy Update** trains that copy on current demonstrations. In simulation evaluations, the recorded task assignment selects the copy and mask; the hierarchical behavior cloning (HBC) policy predicts a waypoint and then emits low-level actions. Occupancy routing is not repeated at each action step.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["New-task demonstrations"] --> B["Occupancy Descriptor"]
    B --> C["Self-Normalized Routing"]
    C -->|Reuse or create| D["Protected Copy Update"]
    A -. Current-batch supervision .-> D
    D -->|Select by recorded assignment at evaluation| E["Waypoint and low-level actions"]
```

### Key Designs

**1. Occupancy Descriptor: record where demonstrations go, not how they move**

Positions in the first batch determine the two axes with the largest variance and the fixed bounds of a $12\times12$ grid. Later batches use that same grid and clip out-of-range positions to boundary cells rather than resetting the coordinates. Otherwise, the same histogram cell might refer to different places in different batches. Visited-cell counts are normalized separately for each trajectory, then the histograms are averaged with equal episode weight to produce the batch center $\phi_t$. A longer demonstration therefore does not get more weight just because it has more samples.

Cosine distance compares the shapes of the distributions. A center takes about 1.1 KiB in double precision. It is not a map: the histogram discards traversal order and cannot infer connectivity through regions the agent did not visit. In the SimpleTown diagnostic in Figure 3, action-moment distances between mazes are compressed near zero, whereas occupancy distances spread out. This motivates occupancy as a descriptor without guaranteeing that a given threshold will recover maze identity.

**2. Self-Normalized Routing: assess differences at the scale of each batch's own variation**

The router draws half the trajectories without replacement and computes the subset center, repeating this 32 times. The linearly interpolated 0.95 quantile of cosine distances from these centers to the full batch center defines the within-task radius $r_t$. The deterministic subsampling seed in Appendix A.1 includes the environment string; the string affects sampling but is not a comparison feature or a directly queried maze label. For the fixed prototype $(\phi_i,r_i)$ created from the first batch assigned to copy $i$, the routing score is:

$$
z_{t,i}=\frac{d_{\cos}(\phi_t,\phi_i)}{\max(r_t+r_i,10^{-12})}.
$$

If a candidate exists and the smallest score does not exceed threshold $\gamma$, the router reuses that copy; otherwise it creates a copy and stores the incoming prototype. Reuse does not update the prototype. The denominator accounts for variation in both demonstration batches: the same distance is more convincing evidence of a difference when both batches are stable. Conversely, inadequate coverage can inflate the radius and cause different environments to merge. The radius is an empirical measure of variation, not a confidence region with a fixed error rate. The router has no trainable parameters but does have hyperparameters: the default $\gamma=2$ was selected on standard streams, not derived as a universal statistical constant.

**3. Protected Copy Update: reusing a policy still leaves a mask per occurrence**

Each copy contains a high-level and low-level policy. Whether a copy is reused or created, the current task occurrence receives a new binary high-level mask. Later tasks do not update previously occupied high-level parameter positions, and non-maskable high-level parameters freeze after the first task in that copy. The high-level mask keep ratio is 0.25. The low-level network follows the same copy assignment, but is unmasked and remains trainable. This limits overwrite at the waypoint level without making the whole previously learned policy immutable.

The routing state retains only the grid, first-occurrence prototypes, and task-to-copy assignments, not demonstration trajectories. Reuse avoids storing another set of policy weights, but each occurrence still adds a high-level mask. Keeping the copy count fixed is therefore not the same as keeping the retained state fixed.

### A Worked Example

Appendix Figure A3 shows four disjoint batches for the same high-height maze in AmazeVille Topo-1: T2, T3, T5, and T7, with radii of 0.016, 0.018, 0.015, and 0.025, respectively. The T2 center and radius become the prototype for copy 2. The normalized scores send all three later batches back to copy 2, each with a new mask to train. Maze labels can verify that grouping after the fact, but the boundary decision does not directly query them.

### Loss & Training

Routing changes the capacity assignment, not the supervised HBC objective. The high level learns waypoint selection and relative waypoint coordinates; the low level learns discrete movement controls and the sine and cosine of rotation. The training loss sums Bernoulli and diagonal Gaussian negative log-likelihood terms appropriate to the outputs of the two levels. The navigation setup in Appendix A.1 uses 100,000 updates per task and mini-batches of 64. Training does not use online interaction.

## Key Experimental Results

### Main Results

Table 2 covers three standard Continual NavBench streams of 8 task occurrences each. Results report the mean ± sample standard deviation over three seeds. Final-average success averages success over all tasks after the last update. Exact recovery requires the predicted grouping to match the true maze partition, regardless of copy numbering.

| Method | SimpleTown Topo-1 | AmazeVille Topo-1 | AmazeVille Topo-2 | Copies (in stream order) | Exact recovery, total |
|---|---:|---:|---:|---:|---:|
| OccRoute | 0.978 ± 0.004 | 0.861 ± 0.021 | 0.899 ± 0.018 | 5 / 4 / 4 | 9/9 |
| Fixed-threshold occupancy | 0.978 ± 0.004 | 0.859 ± 0.012 | 0.819 ± 0.048 | 5 / 3 / 2 | Not listed |
| PNN | 0.988 ± 0.003 | 0.885 ± 0.018 | 0.927 ± 0.018 | 8 / 8 / 8 | Not listed |
| TSN-Affinity action loss (HBC) | 0.973 ± 0.005 | 0.844 ± 0.023 | 0.875 ± 0.025 | 8 / 4.3 / 4.3 | 3/9 |
| TSN-Affinity latent KL (HBC) | 0.968 ± 0.008 | 0.847 ± 0.002 | 0.847 ± 0.071 | 2.7 / 2.7 / 3.3 | 2/9 |

The 9/9 result on standard streams does not establish recurrence recognition across different demonstrations. Returns to the same maze use identical episode sets; duplicate-set detection or a fixed threshold of $\tau=0.05$ also achieves 9/9 (Appendix A.2). The fixed-threshold baseline in the table uses $\tau=0.15$; its per-transition and episode-weighted aggregation variants make identical assignments in these 9 runs.

### Ablation Study

The lower block of Table 4 and Appendix Tables A14–A15 use $K=25$ disjoint demonstrations per occurrence on AmazeVille Topo-2. Pairwise F1 treats pairs of occurrences of the same maze as positives and takes the harmonic mean of precision and recall for the prediction that both use the same copy. Leave-one-stream-out (LOSO) calibration uses labels on the other two streams to select thresholds, but target-stream routing does not use labels. All occupancy variants use the same episode-weighted histograms.

| Config | Final-average success | Pairwise F1 | Copies (mean ± sample SD) | Exact recovery |
|---|---:|---:|---:|---:|
| Self-normalized, LOSO $\gamma=1.17$ | 0.800 ± 0.036 | 0.594 ± 0.035 | 3.0 ± 1.0 | 0/3 |
| Self-normalized, default $\gamma=2$ | 0.741 ± 0.110 | 0.471 ± 0.146 | 1.7 ± 0.6 | 0/3 |
| Fixed threshold, LOSO $\tau=0.086$ | 0.788 ± 0.029 | 0.413 ± 0.137 | 6.7 ± 0.6 | 0/3 |
| Fixed threshold, default $\tau=0.15$ | 0.807 ± 0.029 | 0.663 ± 0.202 | 4.3 ± 0.6 | 0/3 |
| Random allocation (matched copies) | 0.748 ± 0.119 | 0.421 ± 0.202 | 3.0 ± 1.0 | 0/3 |
| HBC action affinity (matched copies) | 0.736 ± 0.062 | 0.186 ± 0.017 | 3.0 ± 1.0 | 0/3 |

Under the disjoint-demonstration protocol on AmazeVille Topo-2, LOSO OccRoute and the two matched controls use identical final copy counts and model bytes per seed. OccRoute gains an average of 6.42 percentage points over HBC action affinity and 5.29 percentage points over random allocation, but recovers no seed's exact partition. The random control beats OccRoute in one of the three seeds. Without matching the copy budget, default fixed-threshold occupancy achieves higher mean success.

### Key Findings

- Step counts alone do not measure coverage. In AmazeVille Topo-2, sampling 16 steps uniformly along a trajectory yields cell recall of 0.983 and task identity AUROC of 0.946; taking the first 16 steps yields 0.125 and 0.529, respectively (Table A10). Default self-normalization on SimpleTown Topo-1 goes from 0/3 at $K=25$ to 3/3 at $K=83$; the fixed-threshold control also reaches 3/3 at $K=83$ (Table A17, routing only).
- The waypoint level is more susceptible to sequential fine-tuning. In Figure 6 and Table A12, the increase in waypoint L1 error is more pronounced than the changes in low-level control errors on SimpleTown Topo-1. On the separate AmazeVille Topo-1 stream, the fixed-threshold hierarchical ablation yields success rates of 0.859 when routing both levels, 0.794 when routing only the high level, and 0.537 when routing only the low level (Table A11). This does not ablate self-normalization itself.
- In a 25-occurrence SimpleTown stream with 50 disjoint demonstrations per occurrence, OccRoute uses $4.0\pm1.0$ copies and achieves pairwise F1 of $0.636\pm0.212$; no seed recovers the full five-maze partition. Task masks grow from 0.65 MiB after the first task to 16.2 MiB. Bit-packing reduces the binary mask payload about 32-fold but does not remove linear growth with occurrence count (Figure 5, Tables A20–A21). The long stream has no matched baseline.

## Highlights & Insights

- Read performance and partition recovery separately. Action affinity reaches 0.973 success on the standard SimpleTown stream by allocating eight copies, but never finds the correct partition. Success alone can make capacity isolation look like recurrence recognition.
- Matching final capacity is more informative than sharing a backbone alone. Equal final copy counts test whether the allocation itself matters, but do not guarantee the same capacity over the course of training or the same total retained bytes once masks and routing samples are included.
- Separate threshold-free retrieval quality from the quality of the final decision. Occupancy reaches an AUROC of 0.971 across five data splits on AmazeVille Topo-2, but end-to-end routing with small batches fails to recover the full partition. A bad assignment changes the prototypes available later, so a good ranking signal need not yield a good stream partition.

## Limitations & Future Work

- The method depends on known batch boundaries, a shared coordinate frame, and representative spatial coverage. First-batch grid construction and frozen first-occurrence prototypes make assignments sensitive to task order, coverage shifts within a maze, and overlapping coverage across mazes. The constructed stress tests in Appendix A.11 do not estimate how often those cases occur naturally.
- The threshold still needs to be selected, and the use of an environment string in the deterministic subsampling seed matters for replication. A useful test would be to combine seeds that do not use environment names with threshold estimation that does not require external labels, then measure whether sampling variation can reliably be distinguished from new environments.
- Protection masks accumulate with task occurrences; compressing their storage does not consolidate their effects. Further work could track forgetting, policy performance, and retained bytes after mask consolidation rather than only counting copies. The simulated control pilot in Appendix A.12 still produces false merges and does not establish cross-domain generalization.

## Related Work & Insights

- **vs TSN-Affinity**: The paper inherits protected masking but swaps boundary comparisons based on action loss or latent KL for comparisons of occupancy prototypes. In navigation, the distinction is not whether parameters are protected, but what evidence assigns a new batch to a policy copy.
- **vs PNN / Scratch-N**: Expansion at every occurrence provides a control that does not need recurrence recognition. OccRoute uses fewer copies on the standard streams, but PNN achieves higher average success, and Scratch-N retains less state than masked OccRoute on SimpleTown Topo-1 (10.5 vs. 17.3 MiB, Table 2). Copy counts cannot replace byte accounting.

## Rating

- Novelty: 4/5. Using within-batch coverage variation for routing without trainable parameters addresses the distinction between affinity and environment identity.
- Experimental Thoroughness: 4/5. The study includes disjoint-demonstration and matched-copy controls, but no matched baseline for the long stream.
- Writing Quality: 4/5. The paper distinguishes partition recovery, success, and capacity and explains the role of threshold and coverage.
- Value: 4/5. Useful for designing reuse evaluations in continual offline RL, not a guarantee of direct reuse across environments.
