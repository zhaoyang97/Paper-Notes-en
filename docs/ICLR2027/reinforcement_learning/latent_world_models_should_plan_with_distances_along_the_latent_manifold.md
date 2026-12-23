---
title: >-
  [Paper Note] Latent World Models Should Plan with Distances Along the Latent Manifold
description: >-
  [ICLR 2027][Reinforcement Learning][Latent World Models] Proposes Neighborhood Graph Cost (NGC), a training-free geodesic terminal cost on a mutual-kNN latent graph that boosts LeWM long-horizon planning from 27.3%/80.6% to 94.6%/100.0% on TwoRoom and Reacher.
tags:
  - ICLR 2027
  - Reinforcement Learning
  - Latent World Models
  - Latent Manifold
  - Goal-Conditioned Planning
date: 2026-12-19
content_hash: e600b9b9694e066c
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/reinforcement_learning/latent_world_models_should_plan_with_distances_along_the_latent_manifold/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/reinforcement_learning/latent_world_models_should_plan_with_distances_along_the_latent_manifold/) for clean math rendering, diagrams, and cross-venue search.

# Latent World Models Should Plan with Distances Along the Latent Manifold

**Conference**: ICLR 2027  
**arXiv**: [2610.25013](https://arxiv.org/abs/2610.25013)  
**OpenReview**: [https://openreview.net/forum?id=7Hj6NN2ymu](https://openreview.net/forum?id=7Hj6NN2ymu)  
**Code**: [https://github.com/youzunzhi/ngc-latent-manifold](https://github.com/youzunzhi/ngc-latent-manifold)  
**Area**: Reinforcement Learning  
**Keywords**: Latent World Models, Latent Manifold, Neighborhood Graph Cost, Goal-Conditioned Planning, CEM  
**Web**: [https://en.papernotes.org/ICLR2027/reinforcement_learning/latent_world_models_should_plan_with_distances_along_the_latent_manifold/](https://en.papernotes.org/ICLR2027/reinforcement_learning/latent_world_models_should_plan_with_distances_along_the_latent_manifold/)  

## TL;DR
To fix spurious low-cost basins created by ambient Euclidean terminal costs in latent world models, this paper introduces the training-free Neighborhood Graph Cost (NGC), which estimates geodesic distances along the latent manifold via shortest paths on a mutual-kNN graph and lifts LeWM's long-horizon success rates on TwoRoom and Reacher from 27.3%/80.6% to 94.6%/100.0%.

## Background & Motivation
In goal-conditioned planning with latent world models (such as DINO-WM, PLDM, V-JEPA 2, and LeWM), an agent rolls out candidate action sequences in a learned representation space and uses the cross-entropy method (CEM) to select the sequence whose predicted terminal latent is closest to the goal latent. Nearly all such systems default to an ambient norm—such as squared Euclidean distance $C_{\mathrm{L2}}(q, g) = \|q - g\|_2^2$ or L1 distance—as the sole planning signal, implicitly assuming that proximity in ambient latent space reflects physical proximity to the goal. Yet when diagnosing LeWM on TwoRoom, a simple 2D point-navigation task, the authors find that success plunges to 27.3% at a 75-step goal offset, with every failure trapping the agent far from the goal: the L2 cost tracks true shortest-path length only within roughly 12 px of the goal (Spearman 0.91), before flattening out and dropping to -0.17 overall while forming spurious low-cost basins elsewhere in the room.

The central tension is whether these planning failures stem from an encoder that fails to represent the physical state or from a cost function that misreads its geometry. Most follow-ups to LeWM assume the representation is at fault and retrain the encoder with trajectory straightening, state-distance calibration, reachability or value heads, hyperbolic geometry, or extra learned cost/subgoal modules. However, dimensionality-reduction diagnostics on TwoRoom grid latents reveal the opposite: neighborhood-based embeddings (Isomap, t-SNE, UMAP) cleanly unfold the two rooms into a faithful 2D physical map (Spearman 0.81–0.92), whereas global Euclidean projections (PCA, metric MDS) fold the space onto itself (Spearman 0.52 and 0.32). Predictive training alone already preserves the underlying physical state in local neighborhoods; the L2 cost fails because the latents lie near a curved, low-dimensional manifold embedded in a 192-dimensional ambient space, causing distant states along the manifold to curve back close to the goal in Euclidean distance.

Following this geometric diagnosis, the paper leaves the encoder, predictor, and planner completely untouched and changes only how distances are measured in latent space. **Core idea: construct a mutual nearest-neighbor graph over training observation latents and replace the ambient L2 terminal cost with the Neighborhood Graph Cost (NGC), which estimates geodesic distance along the curved latent manifold via graph shortest paths.**

## Method

### Overall Architecture
NGC keeps the trained LeWM encoder $E$, latent predictor $F$, and CEM planner completely frozen, swapping only the terminal cost function. The pipeline splits into a one-time offline graph construction stage and a lightweight online scoring stage: offline, a random subset of training frames is encoded into graph nodes, connected by mutual nearest-neighbor edges, and precomputed into an all-pairs shortest-path table; online, each CEM candidate rollout produces a terminal latent $q$ that is scored directly by Euclidean distance if $q$ and the goal latent $g$ fall inside each other's local neighborhood, and otherwise by anchoring both to their 4 nearest graph nodes and looking up the shortest path through the manifold graph.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Random training observations (N=5,000)<br/>Encoded by frozen encoder E"] --> B["Mutual-kNN Manifold Graph & Connectivity Repair<br/>Mutual 15-NN edges + inter-component bridging + Dijkstra APSP D"]
    C["CEM candidate terminal latent q<br/>and goal latent g"] --> D["Local Neighborhood Direct-Distance Fallback<br/>Compare ||q-g||₂ against min(ρ_q, ρ_g)"]
    D -->|Inside mutual local neighborhood| E["Return direct Euclidean distance ||q-g||₂"]
    D -->|Outside local neighborhood| F["4-NN Graph-Anchored Shortest-Path Estimation<br/>Lookup D_ij and take min over 16 anchor pairs"]
    B -.->|GPU-cached node latents & matrix D| F
    E --> G["CEM elite selection & action execution"]
    F --> G
```

### Key Designs

**1. Mutual-kNN Manifold Graph & Connectivity Repair: approximating curved manifold geodesics with strictly local edges**

Because the latent manifold $\mathcal{M}$ has no analytical parameterization, NGC follows the Isomap principle of approximating geodesics by shortest paths over short local segments. Offline, the method samples $N=5{,}000$ distinct non-evaluation training episodes, draws one random frame per episode, and encodes them with the frozen encoder into nodes $v_1, \dots, v_N \in \mathbb{R}^{192}$. An undirected edge weighted by $\|v_i - v_j\|_2$ joins nodes $i$ and $j$ only if each belongs to the other's 15 nearest neighbors (mutual 15-NN). Enforcing mutual rather than union connectivity preserves tighter locality—on TwoRoom, the longest union-rule edge spans 47 px in physical path length versus 29 px under the mutual rule—reducing the risk of cross-wall shortcut edges that distort manifold topology.

Because strict mutual neighborhoods can occasionally leave multiple connected components, the algorithm iteratively merges distinct components via the shortest inter-component Euclidean edge until the graph is single-component, leaving all other edges intact. Dijkstra's algorithm then precomputes the all-pairs shortest-path table $D_{ij}$ once per checkpoint. Stored in float32 on the planning GPU, the table (100 MB) and node latents (3.8 MB) occupy just 103.8 MB in total.

**2. Local Neighborhood Direct-Distance Fallback: preserving exact Euclidean precision where the manifold is locally flat**

Within a sufficiently small neighborhood, a smooth manifold is nearly flat and ambient Euclidean distance already tracks physical distance accurately (Spearman 0.91 within 12 px on TwoRoom). Routing nearby points through discrete graph nodes would instead introduce quantization error right when fine-grained convergence near the goal matters most. For each predicted terminal latent $q$ and goal latent $g$, NGC records their distances to their respective 15th-nearest graph nodes as local neighborhood radii $\rho_q$ and $\rho_g$. Whenever $\|q - g\|_2 \le \min\{\rho_q, \rho_g\}$, $q$ and $g$ lie inside each other's local neighborhood and NGC returns $\|q - g\|_2$ directly.

Matching the fallback radius to the $k=15$ graph scale ensures a smooth transition between local Euclidean geometry and global graph geodesics. Because the goal's nearest nodes and $\rho_g$ stay constant throughout an episode, they are computed only once per goal.

**3. 4-NN Graph-Anchored Shortest-Path Estimation: mapping arbitrary online rollouts onto the precomputed manifold table**

When $q$ and $g$ lie beyond their mutual local neighborhood, NGC estimates their geodesic separation by attaching $q$ and $g$ to their 4 nearest graph nodes, $\mathcal{N}_4(q)$ and $\mathcal{N}_4(g)$, and minimizing the total path length across all $4 \times 4 = 16$ anchor pairs. The complete piecewise terminal cost is:

$$
C(q, g) = \begin{cases}
\|q - g\|_2, & \|q - g\|_2 \le \min\{\rho_q, \rho_g\}, \\[4pt]
\displaystyle\min_{i \in \mathcal{N}_4(q),\; j \in \mathcal{N}_4(g)} \bigl[\|q - v_i\|_2 + D_{ij} + \|v_j - g\|_2\bigr], & \text{otherwise.}
\end{cases}
$$

Using 4 anchors instead of a single nearest neighbor smooths out boundary artifacts from finite node sampling. With $D_{ij}$ cached on GPU, scoring an entire pool of 300 CEM candidates requires only one batched nearest-neighbor lookup and a 16-pair minimum, taking 0.67 ms per pool.

### Loss & Training
NGC introduces no trainable parameters and requires zero retraining. The underlying world models follow the official LeWM recipe: a from-scratch ViT-tiny encoder (patch size 14, 224×224 input, 192-D latents) and a 6-layer Transformer predictor (16 heads, MLP width 2048, 3-frame history, frameskip 5), trained for 10 epochs with AdamW (learning rate $5\times 10^{-5}$, batch size 128, bf16) under next-latent prediction plus SIGReg regularization (weight 0.09). Online CEM planning uses identical settings across all tasks: horizon $H=5$ predictor steps (25 primitive actions), 30 iterations, 300 candidates and 30 elites per iteration, executing all 5 blocks of the final elite mean before replanning.

## Key Experimental Results

### Main Results
Evaluated across all four LeWM tasks (TwoRoom, Reacher, Cube, PushT) on 300 fixed start–goal pairs per offset (3 pair seeds × 100 pairs, each averaged over 3 planner seeds, with 95% paired bootstrap confidence intervals).

| Task | Goal Offset (steps) | L2 Success (%) | NGC Success (%) | Gain Δ [95% CI] |
|------|---------------------|----------------|-----------------|-----------------|
| TwoRoom | 25 | 91.4 | **99.8** | +8.3 [+5.8, +11.0] |
| TwoRoom | 50 | 65.9 | **100.0** | +34.1 [+29.2, +39.2] |
| TwoRoom | 75 | 27.3 | **94.6** | +67.2 [+62.2, +72.1] |
| Reacher | 25 | **99.6** | 99.4 | -0.1 [-0.8, +0.6] |
| Reacher | 50 | 95.6 | **100.0** | +4.4 [+2.3, +6.9] |
| Reacher | 100 | 80.6 | **100.0** | +19.4 [+15.2, +23.8] |
| Cube | 25 | 47.6 | **57.9** | +10.3 [+6.3, +14.4] |
| Cube | 50 | 42.7 | **53.1** | +10.4 [+6.8, +14.2] |
| Cube | 100 | 34.8 | **50.6** | +15.8 [+11.6, +20.0] |
| PushT | 25 | 90.6 | **91.2** | +0.7 [-1.0, +2.4] |
| PushT | 50 | 43.3 | **63.1** | +19.8 [+15.1, +24.4] |
| PushT | 100 | 12.8 | **27.9** | +15.1 [+11.6, +18.8] |

### Ablation Study
To rule out the alternative hypothesis that NGC merely penalizes out-of-distribution (OOD) predicted latents via $\|q-v_i\|_2$, the authors test $\text{NGC}_{\text{Euc}}$, which keeps the exact same graph nodes and anchor penalty but replaces shortest-path distances $D_{ij}$ with direct Euclidean node distances $\|v_i - v_j\|_2$ (longest-offset results below). They also swap in a simulator oracle predictor (100 pairs, 1 planner seed) to decouple cost errors from predictor errors.

| Config / Comparison | TwoRoom (75) | Reacher (100) | Cube (100) | PushT (100) | Note |
|---------------------|--------------|---------------|------------|-------------|------|
| L2 | 27.3% | 80.6% | 34.8% | 12.8% | Ambient squared Euclidean terminal cost |
| $\text{NGC}_{\text{Euc}}$ | 41.3% | 82.2% | 33.0% | 9.8% | Same OOD anchor penalty, no shortest paths |
| **NGC (full)** | **94.6%** | **100.0%** | **50.6%** | **27.9%** | +17.6 to +53.2 pp over $\text{NGC}_{\text{Euc}}$ |
| L2 + Oracle Predictor | 19% | — | 38% | 13% | Exact rollouts still fail under L2 cost |
| **NGC + Oracle Predictor** | **100%** | — | **74%** | **36%** | NGC still leads L2 by +23 to +81 pp |

### Key Findings
- **Gains stem from manifold shortest paths, not OOD anchor regularization**: $\text{NGC}_{\text{Euc}}$ actually trails L2 on Cube and PushT (-1.8 to -3.0 pp), whereas restoring $D_{ij}$ yields +17.6 to +53.2 pp gains across all tasks, confirming that geodesic distance along the graph drives the improvement.
- **Cost geometry—not predictor compensation—explains the gap**: Under an oracle simulator predictor, NGC still beats L2 by 16–81 percentage points in 8 of 9 settings and reaches 100% on TwoRoom across all offsets. Notably, oracle predictions actually *lower* L2 success on TwoRoom by 5–8 pp because exact rollouts remove favorable prediction noise that occasionally pushed CEM out of spurious L2 local minima.
- **Largest gains appear on physically distant goals, and extra search compute cannot save L2**: Binned into physical-distance quintiles, L2 collapses to 7.6% in the farthest TwoRoom quintile while NGC stays at 91%. Scaling L2's CEM candidate budget 4× adds far more compute than NGC's overhead yet lifts L2 success by at most 3.2 pp.
- **Minimal runtime overhead, with shortcut sensitivity on sparse/over-connected graphs**: On an RTX 4090, one CEM optimization with NGC takes at most 7% longer than L2, and full evaluation wall-clock time is 0.86×–1.13× of L2 (faster on TwoRoom due to early termination on success). While Reacher, Cube, and PushT are insensitive to $N$ and $k$, reducing $N \le 2500$ or raising $k \ge 30$ on TwoRoom introduces cross-wall shortcut edges that drop offset-75 success by 22–51 pp.

## Highlights & Insights
- **Sharp "representation vs. readout" diagnosis**: Rather than blindly modifying the encoder, the authors combine 2D cost landscapes, local-versus-global Spearman correlations, and five dimensionality-reduction comparisons (Isomap/t-SNE/UMAP vs. PCA/MDS) to prove that predictive world models already encode physical state in local neighborhoods and fail because planners read a curved manifold with an ambient Euclidean norm.
- **Minimal, training-free, broadly transferable fix**: Requiring only 103.8 MB of GPU memory, under 7% per-step planning overhead, and no actions, rewards, or trajectory ordering, NGC drops directly into frozen latent world models and can transfer naturally to other Euclidean/L1-cost planners such as DINO-WM and V-JEPA 2.
- **Counterintuitive oracle-predictor analysis**: Beyond isolating terminal-cost errors from model rollout errors, the oracle study uncovers how imperfect predictors can accidentally mask bad cost geometry via ranking noise—a valuable diagnostic lesson for world-model evaluation.

## Limitations & Future Work
- **Contact-rich discontinuities and undirected edges**: Even with an oracle predictor, NGC reaches only 74% on Cube and 36% on PushT. Near contact boundaries, physically close states (e.g., gripper millimeters from a cube vs. grasping it) react very differently to the same action and may share a latent neighborhood; moreover, contact introduces asymmetric, irreversible transitions that an undirected graph cannot represent.
- **In-distribution evaluation and graph coverage**: Following LeWM, start–goal pairs are drawn from the training distribution (with evaluated episodes excluded from graph construction); generalization to unseen environments or goals outside the graph's coverage remains untested.
- **Scalability and future directions**: Storing an $O(N^2)$ all-pairs shortest-path table may bottleneck much larger state spaces. Promising next steps include hierarchical landmark graphs, directed or action-conditioned edges for contact dynamics, and constructing NGC from autonomous exploration data rather than demonstration datasets.

## Related Work & Insights
- **vs. Encoder-retraining LeWM follow-ups (Temporal Straightening, SCALE, ProWorld)**: These methods reshape the latent space via trajectory straightening, state-distance alignment, or hyperbolic embeddings so global distances become plannable; NGC keeps the encoder frozen and fixes the readout geometry instead, making the two approaches complementary.
- **vs. Learned parametric costs and subgoals on frozen LeWM (TRM, FF-JEPA, SAGE, INTACT)**: These train additional temporal-distance regressors, value functions, subgoal generators, or actors using ordered trajectories or actions; NGC is completely non-parametric and needs only unordered frames at zero training cost, though it cannot exploit temporal directionality for asymmetric contact.
- **vs. Experience-graph waypoint planners (SPTM, SoRB, Plan2Vec)**: Those methods build graphs from demonstrated transitions or learned reachability and search the graph directly for waypoints; NGC's edges encode only latent Euclidean proximity and serve purely as a terminal cost inside continuous CEM planning.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Brings classic manifold geodesic estimation to modern latent world-model planning with a pinpoint diagnosis and an elegant, training-free remedy.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Covers multi-offset benchmarks, physical-distance quintiles, OOD-anchor ablations, oracle-predictor disentanglement, multiple training seeds, official checkpoints, and compute profiling with paired bootstrap CIs.
- Writing Quality: ⭐⭐⭐⭐⭐ Builds cleanly from TwoRoom diagnostics to the manifold hypothesis, algorithm, and controlled tests, while candidly analyzing contact-rich failure modes.
- Value: ⭐⭐⭐⭐☆ High practical and conceptual impact for the JEPA / latent world-model community, challenging the default ambient Euclidean planning cost.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[AAAI 2027\] Zero-Shot Control from Latent World Models via Compiled Transition Memory](../../AAAI2027/reinforcement_learning/zero-shot_control_from_latent_world_models_via_compiled_transition_memory.md)
- [\[NeurIPS 2026\] Predictive but Not Plannable: RC-aux for Latent World Models](../../NeurIPS2026/reinforcement_learning/predictive_but_not_plannable_rc-aux_for_latent_world_models.md)
- [\[ICLR 2027\] Factorization Regret mediates compositional generalization in latent space](factorization_regret_mediates_compositional_generalization_in_latent_space.md)
- [\[ICLR 2027\] Learning Commute-Time-Preserving World Models for Planning](learning_commute-time-preserving_world_models_for_planning.md)
- [\[NeurIPS 2026\] Self-Improving World Modelling with Latent Actions](../../NeurIPS2026/reinforcement_learning/self-improving_world_modelling_with_latent_actions.md)

</div>

<!-- RELATED:END -->
