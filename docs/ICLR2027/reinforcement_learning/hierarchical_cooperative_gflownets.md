---
title: >-
  [Paper Note] Hierarchical Cooperative GFlowNets
description: >-
  [ICLR 2027][Reinforcement Learning][GFlowNets] Hierarchical Cooperative GFlowNets (HCG) coordinates multiple parallel GFlowNets via a priority hierarchy, a shared mass-weighted ownership classifier, and a disallowed-region repelling trajectory balance loss, improving mode coverage and target approximation across multimodal sampling, combinatorial optimization, and peptide design.
tags:
  - ICLR 2027
  - Reinforcement Learning
  - GFlowNets
  - Cooperative Exploration
  - Trajectory Balance
date: 2026-12-19
content_hash: ff6d6aa83db23ac7
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/reinforcement_learning/hierarchical_cooperative_gflownets/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/reinforcement_learning/hierarchical_cooperative_gflownets/) for clean math rendering, diagrams, and cross-venue search.

# Hierarchical Cooperative GFlowNets

**Conference**: ICLR 2027  
**arXiv**: [2610.33968](https://arxiv.org/abs/2610.33968)  
**OpenReview**: [https://openreview.net/forum?id=fLySmX5HRI](https://openreview.net/forum?id=fLySmX5HRI)  
**Area**: Reinforcement Learning  
**Keywords**: GFlowNets, hierarchical cooperative exploration, ownership classifier, trajectory balance, combinatorial optimization  
**Web**: [https://en.papernotes.org/ICLR2027/reinforcement_learning/hierarchical_cooperative_gflownets/](https://en.papernotes.org/ICLR2027/reinforcement_learning/hierarchical_cooperative_gflownets/)  

## TL;DR
This paper introduces Hierarchical Cooperative GFlowNets (HCG), which coordinates multiple parallel GFlowNets through a priority hierarchy, a shared mass-weighted ownership classifier, and a repelling trajectory balance objective without hand-crafted space partitions or sequential training, substantially improving mode coverage and target approximation across multimodal sampling, combinatorial optimization, and antimicrobial peptide discovery.

## Background & Motivation
Generative Flow Networks (GFlowNets) learn stochastic policies that sample structured objects with probability proportional to a non-negative reward function, making them well-suited for biological sequence design, molecular discovery, causal discovery, and language-model post-training. As search spaces grow, however, single-model exploration deteriorates and learned samplers often collapse onto a few easily reachable high-reward modes while leaving much of the space undiscovered. Training multiple GFlowNets independently in parallel is an obvious way to spend extra compute, yet without coordination, independent models repeatedly converge to the same easy modes (for example, all collapsing onto the inner ring of a two-ring landscape), and no post-hoc convex reweighting can recover modes that none of the models visited.

Existing multi-sampler remedies each hit structural limits. Distributed methods that split work across models rely on domain-specific structure such as log-additive Bayesian posteriors or user-defined partitions of the state graph. Two-sampler exploration methods such as Sibling-augmented GFlowNets (SA) and Adaptive Complementary Exploration (ACE) pair one main sampler with a single auxiliary explorer, offering no clean mechanism to scale to many parallel models and coupling their updates sequentially. Boosted GFlowNets extends coverage to larger ensembles by training each new member on the residual reward missed by earlier frozen members, but this construction is inherently sequential so training time grows linearly with ensemble size.

The core tension is how to train many independently parameterized GFlowNets truly in parallel for complementary exploration without manual space partitions or $O(NK^2)$ pairwise cross-model density queries. The authors argue that parallel samplers need an asymmetric priority structure so they do not compete over already discovered regions. **Core idea: impose a strict priority hierarchy over parallel GFlowNets, train a shared ownership classifier weighted by each model's normalizer and monotonic priority to dynamically partition terminal states, repel lower-ranked models from disallowed regions via a modified trajectory balance loss, and combine the ensemble with normalizer weights to provably recover the global reward-proportional target.**

## Method

### Overall Architecture
HCG maintains $K+1$ independently parameterized GFlowNets ordered in a hierarchy $G_0 \succ G_1 \succ \cdots \succ G_K$ alongside a single shared ownership classifier $C_\phi$. In each iteration, every GFlowNet independently samples trajectories from its own forward policy and queries the classifier to determine the predicted owner of each terminal state; terminals owned by any higher-ranked model fall into that sampler's disallowed region and trigger a repelling loss, while all other terminals follow standard trajectory balance (TB). Each component sends its generated terminals, model index, and learned normalizer $Z_i$ to the coordinator, which periodically updates $C_\phi$; at inference time, the ensemble selects model $G_i$ with probability proportional to $Z_i$ to recover the global target distribution.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Parallel GFlowNets<br/>G_0 ≻ G_1 ≻ ... ≻ G_K"] --> B["Independent Trajectory Rollouts<br/>Terminal States & Normalizer Z_i"]
    B --> C["Mass-Driven Ownership Inference<br/>Shared Classifier C_φ Predicts o_φ(x)"]
    C -->|o_φ(x) ≥ i Allowed| D["Disallowed-Region Repelling TB Loss<br/>Standard TB on True Reward R(x)"]
    C -->|o_φ(x) < i Disallowed| E["Disallowed-Region Repelling TB Loss<br/>Repulsion Term + Aux Reward r(x)=1"]
    D --> F["Local GFlowNet Updates<br/>Send (B_i, i, Z_i) to Coordinator"]
    E --> F
    F -->|Update Every T_C Steps with Z_i·a_i| C
    F --> G["Normalizer-Weighted Ensemble<br/>ω_i = Z_i / Σ Z_j Recovers Target"]
```

### Key Designs

**1. Hierarchical Ownership Partitioning: imposing priority order to stop redundant mode competition**

When multiple parallel GFlowNets compete symmetrically over the same reward landscape, they tend to split the easiest local mode while ignoring distant basins. HCG resolves coverage overlaps by imposing a strict ranking $G_0 \succ G_1 \succ \cdots \succ G_K$ and assigning each terminal state $x$ to the highest-ranked model whose support covers it, yielding disjoint ownership regions $O_i$ that partition the collective support.

Under this hierarchy, the top-ranked model $G_0$ has no disallowed region and may explore the entire space, whereas any lower-ranked model $G_i$ treats the union of higher-ranked ownership regions $\bigcup_{j<i} O_j$ as disallowed. Because ownership is defined over finite-budget empirical supports that evolve during training, the partition adapts automatically without hand-crafted boundaries: as soon as a higher-ranked model captures a mode, that region closes to lower-ranked models and redirects them toward unexplored areas.

**2. Mass-Driven Ownership Inference: replacing $O(NK^2)$ pairwise queries with a shared classifier**

Checking directly whether any higher-ranked model covers a terminal via Monte Carlo evaluation of forward and backward policies requires $O(NK^2)$ cross-model queries per iteration and puts inter-model communication directly on the local gradient path. HCG amortizes this check into a centralized ownership classifier $C_\phi(i \mid x)$ trained on samples reported by all components, decoupling local GFlowNet updates so they can run asynchronously or in parallel.

Proper sample weighting is essential for the classifier to reflect hierarchical coverage rather than raw sampling frequency. Unweighted training would favor narrow, high-concentration samplers over broad-coverage ones, so HCG weights each sample from $G_i$ by $Z_i a_i$: the learned normalizer $Z_i$ compensates for differences in sampling concentration, while strictly decreasing priority weights $a_0 > a_1 > \cdots > a_K > 0$ (with decay factor $a=0.5$ in experiments) break overlaps in favor of higher-ranked models. The classifier minimizes the weighted cross-entropy objective:

$$\mathcal{L}_{C}(\phi) = -\sum_{i=0}^{K} Z_i a_i \, \mathbb{E}_{X \sim P_{\top}^{i}} \left[\log C_{\phi}(i \mid X)\right]$$

Proposition 4.4 proves that whenever every model covering a terminal $x$ satisfies local Trajectory Balance, $Z_i P_\top^i(x) = R(x)$ holds across all covering models; the unknown reward $R(x)$ cancels out in the optimal posterior, leaving relative probabilities governed solely by $a_i$ so that $\arg\max_i C^\star(i \mid x)$ exactly recovers the hierarchical owner $o(x)$.

**3. Disallowed-Region Repelling TB Loss: pushing probability out of covered regions without breaking TB**

Standard GFlowNet balance losses require strictly positive rewards, so one cannot push a model away from a disallowed region $D$ simply by setting its target reward to zero inside a logarithm. HCG introduces a modified trajectory balance loss with an auxiliary positive reward $r(x) > 0$ on $D$:

$$\mathcal{L}(\tau; D, r) = \left[\log\left(\frac{Z P_F(\tau)}{\left[R(x)\mathbf{1}\{x \notin D\} + r(x)\mathbf{1}\{x \in D\}\right] P_B(\tau \mid x)} + \mathbf{1}\{x \in D\}\right)\right]^2$$

For terminals in the allowed region ($x \notin D$), the objective reduces identically to standard Trajectory Balance against $R(x)$. For terminals in the disallowed region ($x \in D$), the additive $+1$ inside the logarithm prevents zero loss as long as the forward policy assigns positive probability to trajectories ending in $D$, while replacing $R(x)$ with a constant auxiliary reward $r(x)=1$ decouples the lower-ranked sampler from the already discovered high-reward peaks. Propositions 4.1 and 4.3 show that whenever the allowed region is nonempty, the global optimum places zero mass on $D$ and recovers the restricted target with $Z^\star = \sum_{x \notin D} R(x)$; even if the entire space is temporarily disallowed, the fixed-$Z$ on-policy optimum is proportional to $r(x)=1$ (uniform over $D$), encouraging escape rather than mode retention.

**4. Normalizer-Weighted Ensemble: provably recovering the global target distribution**

Because each component learns a reward-proportional distribution restricted to its own region $O_i$, neither a single member nor a uniform mixture matches the global target when regions carry unequal reward mass. At sampling time, HCG selects component $G_i$ with probability $\omega_i = Z_i / \sum_{j=0}^K Z_j$ and draws a terminal from its forward policy.

Proposition 3.1 shows that under disjoint full coverage and local calibration, each $Z_i$ equals the total reward mass in $O_i$, so the factors $Z_i$ and $1/Z_i$ cancel and the mixture exactly satisfies $P_{\mathrm{ens}}(x) = R(x)/Z$. Even in the asymptotic limit where $G_0$ eventually covers the entire space, lower-ranked normalizers vanish ($Z_i \to 0$) and the ensemble smoothly collapses to $G_0$ without biasing the target.

### Loss & Training
Training follows a parallel coordinated loop (Algorithm 1): at each iteration, all $K+1$ GFlowNets sample batches $\mathcal{B}_i$ in parallel, query the current classifier to obtain predicted owners $o_\phi(x) = \arg\max_j C_\phi(j \mid x)$ and local disallowed sets $D_i = \{x : o_\phi(x) < i\}$, and perform local gradient updates under $\mathcal{L}(\tau; D_i, 1)$. Each component sends $(\mathcal{B}_i, i, Z_i)$ to the coordinator's per-component replay buffer, and every $T_C$ iterations the coordinator updates $C_\phi$ on class-balanced minibatches weighted by $Z_i a_i$. The default setup uses priority decay $a=0.5$ and $s=4$ classifier steps per update ($10$ on DiffGrid); notably, HCG trains strictly on-policy ($\epsilon=0$) on Quadratic Knapsack, Bit Sequences, and the cadence ablation while still sustaining strong mode discovery.

## Key Experimental Results

### Main Results
HCG is benchmarked against single-model Trajectory Balance (TB), Sibling-augmented GFlowNets (SA), and Adaptive Complementary Exploration (ACE) across four domains: DiffGrid ($81\times 81$ discrete 2D lattice with 4 reward landscapes, 5 seeds, 8 HCG components), NP-hard Quadratic Knapsack ($n \in \{256, 512\}$, 2 HCG components with matched total trajectory budget), multimodal Bit Sequences ($M \in \{32, 64\}$, 2 HCG components), and Antimicrobial Peptide (AMP) discovery ($\sim 10^{13}$ search space, 4 HCG components).

| Task / Dataset | Metric | HCG (Ours) | ACE (Strongest Baseline) | SA | TB |
|---|---|---|---|---|---|
| DiffGrid - 8 Gaussians | Final TV ($\downarrow$) | **0.3054 ± 0.1249** | 0.4946 ± 0.3282 | 0.8241 ± 0.0939 | 0.8750 ± 0.0000 |
| DiffGrid - Rings | Final TV ($\downarrow$) | **0.3324 ± 0.2637** | 0.5994 ± 0.3190 | 0.6894 ± 0.1492 | 0.6143 ± 0.2650 |
| DiffGrid - Moons | Final TV ($\downarrow$) | **0.1703 ± 0.1534** | 0.1795 ± 0.1855 | 0.5071 ± 0.2526 | 0.5590 ± 0.1027 |
| DiffGrid - Spiral | Final TV ($\downarrow$) | 0.1340 ± 0.0873 | **0.1057 ± 0.0635** | 0.3345 ± 0.1218 | 0.3446 ± 0.1217 |
| Bit Sequences ($M=64$) | Top-200 Mean Reward ($\uparrow$) | **> 6×10^7** | Plateaus (< 6×10^7) | < 10^7 | < 10^7 |
| Rings ($31\times 31$, 3-member control) | Exact TV ($\downarrow$) | **0.0816 ± 0.0243** | — | — | 0.7996 (3 independent TB) |

Across all four configurations of Quadratic Knapsack ($n=256, 512$) and Bit Sequences ($M=32, 64$), HCG attains the highest top-200 mean reward, with margins widening as problem dimensionality increases. On AMP discovery, HCG surpasses the final cumulative counts of TB and SA within the first 100 iterations and maintains steady discovery with much lower cross-seed variance than ACE, which progresses in erratic jumps. Under a matched wall-clock time budget on a 128-core CPU node (Appendix D), parallel 8-component HCG still achieves lower TV than all baselines on both 8 Gaussians and Rings.

### Ablation Study
Appendix C evaluates classifier update cadence $c$ and gradient steps per update $s$ on 128-bit sequences with 1024 modes (2 components, 2000 iterations, 3 seeds):

| Config (Cadence $c$ / Schedule) | Total Classifier Steps | Top-200 Mean Reward ($\times 10^6, \uparrow$) | $\Delta$ vs $c=1$ | Pooled TV ($\downarrow$) |
|---|---|---|---|---|
| TB Baseline ($\epsilon=0.1$) | 0 | 1.59 ± 0.03 | — | **0.1677 ± 0.0006** |
| HCG Default ($c=1, s=4$) | 8000 | 5.26 ± 1.14 | — | 0.1748 ± 0.0044 |
| HCG Fixed-Steps ($c=10, s=4$) | 800 | 5.93 ± 1.64 | +0.67 ± 0.54 | 0.1731 ± 0.0041 |
| HCG Fixed-Steps ($c=25, s=4$) | 320 | **8.01 ± 1.28** | **+2.75 ± 1.61** | 0.1715 ± 0.0047 |
| HCG Fixed-Steps ($c=100, s=4$) | 80 | 6.32 ± 2.44 | +1.06 ± 1.36 | 0.1726 ± 0.0048 |
| HCG Compute-Matched ($c=25, s=100$) | 8000 | 6.14 ± 0.91 | +0.88 ± 0.86 | 0.1783 ± 0.0051 |
| HCG Compute-Matched ($c=100, s=400$) | 8000 | 4.70 ± 0.79 | -0.56 ± 1.80 | 0.1850 ± 0.0239 |

### Key Findings
- **Gains are largest on isolated, sparse modes**: HCG delivers its widest improvements on disconnected landscapes (8 Gaussians, Rings, 64-bit sequences, AMP discovery), whereas on connected reward manifolds (Moons, Spiral) a single sampler can traverse most of the support and HCG matches ACE.
- **Scaling ensemble size directly expands mode coverage**: On 8 Gaussians, growing the ensemble from 1 to 2, 4, and 8 components monotonically increases discovered modes and lowers TV distance. By contrast, three independent TB models on $31\times 31$ Rings each assign $< 2.4\times 10^{-10}$ mass to the outer ring, proving that naive replication fails regardless of mixture weights.
- **Overfitting stale replay bursts hurts more than sparse updates**: At identical staleness ($c=100$), 80 spread-out updates ($6.32\times 10^6$ reward, 0.1726 TV) outperform 8000 updates concentrated in bursts of 400 ($4.70\times 10^6$ reward, 0.1850 TV), and $c=25, s=4$ achieves $8.01\times 10^6$ reward with $25\times$ fewer updates than the default $c=1$, confirming high tolerance to loose distributed synchronization.

## Highlights & Insights
- **Amortizing $O(NK^2)$ coverage checks into a mass-weighted classifier**: Weighting classifier samples by $Z_i a_i$ exploits local trajectory balance ($Z_i P_\top^i(x) = R(x)$) to cancel the unknown reward automatically, turning quadratic cross-model density comparisons into a single forward pass while provably recovering the priority partition.
- **Clean decoupling of repulsion and exploration inside the log-residual**: Because GFlowNet balance losses cannot accept zero rewards, adding $+1$ inside the logarithm enforces strict mass exclusion on disallowed states while setting $r(x)=1$ removes the gravitational pull of already-found high-reward peaks.
- **Distributed-ready cooperative sampling paradigm**: Because components interact solely through discrete ownership predictions from a loosely synchronized classifier, HCG scales across parallel workers with wall-clock cost close to a single GFlowNet; the same priority-hierarchy plus mass-weighted coordinator pattern could transfer to parallel MCMC, diffusion samplers, or multi-agent RL exploration.

## Limitations & Future Work
- **Passive escape from disallowed regions**: Setting $r(x)=1$ induces a uniform preference inside disallowed regions rather than actively guiding samplers toward the boundary of allowed regions; designing directional auxiliary rewards that accelerate escape is an open avenue noted by the authors.
- **Classifier inductive biases on structured domains**: Current experiments use standard MLPs over raw terminal vectors for $C_\phi$; scaling HCG to graphs, 3D molecules, or variable-length text will require domain-appropriate architectures (e.g., GNNs or Transformers) and analysis of how classifier misclassifications affect local calibration.
- **Early-training non-stationarity and large-$K$ weight scaling**: Theoretical guarantees assume local Trajectory Balance and accurate normalizers $Z_i$; noisy early $Z_i$ estimates can cause ownership boundaries to fluctuate, and exponentially decaying priority weights $a_i = a^i$ may cause vanishing classifier gradients for low-ranked members when $K$ grows large.

## Related Work & Insights
- **vs Boosted GFlowNets (Dall'Antonia et al., 2026b)**: Both methods use normalizer-weighted ensembles to recover the global target, but Boosted GFlowNets trains and freezes components sequentially so wall-clock time scales linearly with ensemble size; HCG trains all members concurrently via dynamic ownership partitioning, trading fixed residual targets for moving boundaries.
- **vs Adaptive Complementary Exploration (ACE, Dall'Antonia et al., 2026a) & Sibling-augmented GFlowNets (SA, Madan et al., 2025)**: ACE and SA pair one main GFlowNet with a single auxiliary explorer whose trajectories are fed back into the main model sequentially, preventing clean scaling beyond two samplers; HCG supports arbitrary parallel ensemble sizes and achieves stronger mode discovery and lower variance on sparse-mode tasks, though gains narrow on connected manifolds like Spiral.
- **vs Distributed/Decomposed GFlowNets (Silva et al., 2024; 2025)**: Prior distributed GFlowNets require known log-additive reward factorizations or hand-crafted state-graph partitions; HCG dynamically partitions the terminal space purely from empirical coverage without problem-specific decompositions.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Introduces a clean, theoretically grounded combination of hierarchical ownership, mass-weighted amortized coordination, and repelling trajectory balance for parallel GFlowNets.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers synthetic multimodal grids, NP-hard combinatorial optimization, bit sequences, and peptide design alongside cadence, wall-clock, and independent-ensemble controls, though several benchmarks report curves without summary tables.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear problem framing, tight coupling between theoretical propositions (target recovery, restricted optimum, auxiliary bias, ownership recovery) and algorithm design, and thorough appendices.
- Value: ⭐⭐⭐⭐☆ Provides a genuinely parallelizable exploration paradigm for GFlowNets that is directly useful for high-dimensional multimodal discovery tasks such as drug and biological sequence design.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] AlphaSAGE: Structure-Aware Alpha Mining via GFlowNets for Robust Exploration](../../ICLR2026/reinforcement_learning/alphasage_structure-aware_alpha_mining_via_gflownets_for_robust_exploration.md)
- [\[ICML 2025\] Hierarchical Reinforcement Learning with Targeted Causal Interventions](../../ICML2025/reinforcement_learning/hierarchical_reinforcement_learning_with_targeted_causal_interventions.md)
- [\[ICLR 2027\] Rethinking GFlowNet Training: Negative Reinforce Dynamics](rethinking_gflownet_training_negative_reinforce_dynamics.md)
- [\[NeurIPS 2025\] Structural Information-based Hierarchical Diffusion for Offline Reinforcement Learning](../../NeurIPS2025/reinforcement_learning/structural_information-based_hierarchical_diffusion_for_offline_reinforcement_le.md)
- [\[ICLR 2026\] When Is Diversity Rewarded in Cooperative Multi-Agent Learning?](../../ICLR2026/reinforcement_learning/when_is_diversity_rewarded_in_cooperative_multi-agent_learning.md)

</div>

<!-- RELATED:END -->
