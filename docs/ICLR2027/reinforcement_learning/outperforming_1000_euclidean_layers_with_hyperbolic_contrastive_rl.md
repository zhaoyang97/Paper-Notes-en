---
title: >-
  [Paper Note] Outperforming 1000 Euclidean Layers With Hyperbolic Contrastive RL
description: >-
  [ICLR 2027][Reinforcement Learning][Contrastive RL] Replaces Euclidean distance in contrastive RL critics with hyperbolic geodesic distance so 64-layer agents beat 1024-layer Euclidean networks on hard humanoid mazes at 12x faster training and 13x fewer parameters.
tags:
  - ICLR 2027
  - Reinforcement Learning
  - Contrastive RL
  - Hyperbolic Representation Learning
  - Goal-Conditioned RL
date: 2026-12-19
content_hash: a074387b9277fd8b
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/reinforcement_learning/outperforming_1000_euclidean_layers_with_hyperbolic_contrastive_rl/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/reinforcement_learning/outperforming_1000_euclidean_layers_with_hyperbolic_contrastive_rl/) for clean math rendering, diagrams, and cross-venue search.

# Outperforming 1000 Euclidean Layers With Hyperbolic Contrastive RL

**Conference**: ICLR 2027  
**arXiv**: [2610.20009](https://arxiv.org/abs/2610.20009)  
**OpenReview**: [https://openreview.net/forum?id=ldn229Iy07](https://openreview.net/forum?id=ldn229Iy07)  
**Code**: [https://github.com/Probabilistic-and-Interactive-ML/HypGCRL](https://github.com/Probabilistic-and-Interactive-ML/HypGCRL)  
**Area**: Reinforcement Learning  
**Keywords**: goal-conditioned reinforcement learning, contrastive RL, hyperbolic representation learning, maze navigation, trajectory stitching  
**Web**: [https://en.papernotes.org/ICLR2027/reinforcement_learning/outperforming_1000_euclidean_layers_with_hyperbolic_contrastive_rl/](https://en.papernotes.org/ICLR2027/reinforcement_learning/outperforming_1000_euclidean_layers_with_hyperbolic_contrastive_rl/)  

## TL;DR
Hyperbolic CRL replaces the Euclidean distance in contrastive reinforcement learning critics with geodesic distance on a Lorentz hyperboloid, allowing depth-64 agents to outperform 1024-layer Euclidean networks on hard humanoid mazes while training over 12x faster with roughly 13x fewer parameters.

## Background & Motivation
Self-supervised contrastive reinforcement learning (CRL) reframes goal-conditioned reinforcement learning (GCRL) as an InfoNCE classification problem, estimating a policy's discounted goal visitation density from the negative Euclidean distance between state-action and goal embeddings. Coupled with GPU-accelerated simulation (JaxGCRL) and regularized residual blocks, recent work scaled Euclidean CRL up to 1024 layers and unlocked strong long-horizon goal-reaching behavior. Yet scaling depth comes at a steep computational cost: wall-clock training time grows roughly linearly with depth while compilation time and host memory balloon, forcing prior work to evaluate 1024-layer networks on only a single task (Humanoid U-Maze).

In complex navigation environments with obstacles, the underlying bottleneck is geometric mismatch. Euclidean embeddings naturally encode straight-line proximity, which works at short range but breaks down when walls make the true route distance diverge sharply from straight-line distance. Through a case study on Ant U5-Maze, the authors show that as the task horizon grows, the maze's route-distance metric becomes progressively more tree-like (decreasing relative Gromov $\delta$-hyperbolicity), whereas straight-line distances exhibit the opposite trend. Shallow Euclidean critics therefore suffer from a straight-line bias that pushes agents toward walls, requiring extreme depth just to "unroll" the maze. Prior hyperbolic RL methods assign no direct metric meaning to embedding distances, while quasimetric approaches introduce asymmetry yet remain tied to flat Euclidean coordinates and struggle in mazes.

Hyperbolic space resolves this mismatch naturally: below its curvature radius $1/\sqrt{c}$ it behaves like flat Euclidean space, and at global scales it expands exponentially like a tree, embedding tree structures with arbitrarily low distortion. **Core idea: keep the CRL InfoNCE objective and Euclidean residual backbone intact, project encoder outputs onto a Lorentz hyperboloid via the origin exponential map and a single hyperbolic linear layer, and replace Euclidean distance with hyperbolic geodesic distance so geometric inductive bias substitutes for massive network depth.**

## Method

### Overall Architecture
Hyperbolic CRL is a drop-in geometric modification to standard actor-critic CRL that preserves the self-supervised InfoNCE pipeline while changing the critic's representation manifold and similarity function (and extending to the actor in offline GCRL). Euclidean residual encoders first map state-action pairs and goals into feature vectors; these vectors are then mapped onto a constant negative curvature $-c$ Lorentz hyperboloid via the exponential map at the origin followed by a single hyperbolic linear transformation (HTC). The critic computes energy as the negative geodesic distance (online) or Minkowski inner product (offline) between the two hyperbolic embeddings, driving both InfoNCE critic training and policy optimization.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: state-action (s, a) and goal g"] --> B["Euclidean Residual Encoders<br/>extract feature vectors"]
    B --> C["Hyperbolic Manifold Projection & Single HTC Layer<br/>origin exp map + hyperbolic linear layer"]
    C --> D["Hyperbolic Geodesic Energy Function<br/>online negative geodesic / offline Minkowski inner product"]
    D -->|InfoNCE contrastive loss| E["Critic Update"]
    D -->|maximize goal reachability| F["Policy (Actor) Optimization"]
```

### Key Designs

**1. Hyperbolic Manifold Projection & Single HTC Layer: injecting tree-like geometry into Euclidean backbones at negligible cost**

Replacing an entire deep residual network with fully hyperbolic layers complicates implementation, slows throughput, and risks unstable Riemannian optimization. Hyperbolic CRL instead retains the standard Euclidean ResNet backbone and applies hyperbolic geometry only at the representation head. Each Euclidean encoder output $\bm{u}\in\mathbb{R}^{n}$ is treated as a tangent vector $(0,\bm{u})$ at the origin $\bar{\bm{0}}=(1/\sqrt{c},\bm{0})$ of the Lorentz hyperboloid $\mathbb{H}^{n}_{c}$ and projected onto the manifold via the closed-form exponential map:

$$\operatorname{exp}_{\bar{\bm{0}}}(0,\bm{u})=\left(\frac{1}{\sqrt{c}}\cosh(\sqrt{c}\|\bm{u}\|),\ \frac{\sinh(\sqrt{c}\|\bm{u}\|)}{\sqrt{c}\|\bm{u}\|}\bm{u}\right)$$

A single hyperbolic linear layer (HTC) then transforms the resulting hyperboloid point directly on the manifold: it applies a Euclidean affine map to the full coordinate vector (including the time-like component) to produce the output space-like components, and recovers the time-like component analytically from the hyperboloid constraint $\langle\bm{y},\bm{y}\rangle_{L}=-1/c$. This avoids repeated tangent-space projections and eliminates the need for specialized Riemannian optimizers. Across all depths, the hyperbolic head adds only 8,448 parameters (about 0.26% at depth 16) and virtually zero host memory overhead.

**2. Hyperbolic Geodesic Energy Function: aligning critic geometry with maze route distances and removing straight-line bias**

Online Euclidean CRL defines critic energy as the negative Euclidean distance between state-action and goal embeddings. When walls separate geometrically close coordinates, flat embeddings pull cross-wall positions together, producing inflated Q-values across barriers and spatial gradients pointing into walls. Hyperbolic CRL replaces this similarity with the negative geodesic distance on the hyperboloid:

$$e(s,a,g)=-\frac{d_{\mathbb{H}^{n}_{c}}\big(\phi(s,a),\psi(g)\big)}{\tau},\quad d_{\mathbb{H}^{n}_{c}}(\bm{x},\bm{y})=\frac{1}{\sqrt{c}}\operatorname{arcosh}\big(-c\langle\bm{x},\bm{y}\rangle_{L}\big)$$

where $\langle\bm{x},\bm{y}\rangle_{L}=-x_{0}y_{0}+\sum_{i=1}^{n}x_{i}y_{i}$ is the Minkowski inner product. Like Euclidean and quasimetric distances, the hyperbolic geodesic obeys the triangle inequality; unlike quasimetrics, which break symmetry while staying flat, hyperbolic geodesics preserve symmetry while introducing negative curvature. Locally (below scale $1/\sqrt{c}$), distances remain approximately Euclidean for free local motion, whereas globally, exponential volume growth cleanly separates locations across walls so critic gradients guide the agent along corridors.

**3. Offline Hyperbolic Adaptation & Hyper++ Actor Regularization: stabilizing offline GCRL without online interaction**

In offline GCRL on OGBench, scaling Euclidean depth from 4 to 64 layers actually degrades navigation performance, and dot-product energies empirically outperform distance energies in offline CRL. The authors introduce two targeted offline adaptations. First, the critic energy switches from negative geodesic distance to the Minkowski inner product $\langle\phi,\psi\rangle_{L}/\tau$. Because geodesic distance on $\mathbb{H}^{n}_{c}$ is strictly decreasing in the Minkowski inner product, both energies induce identical goal rankings while preserving hyperbolic geometry and improving offline optimization stability. Second, because offline datasets lack the input nonstationarity of online exploration, the actor is also upgraded to a hybrid hyperbolic network (one HTC layer of width 64 with curvature $c_{\pi}=0.5$) stabilized by Hyper++ regularization, yielding further gains on seven of eight offline benchmarks.

### Loss & Training
Online experiments use JaxGCRL with 512 parallel environments, batch size 512, discount $\gamma=0.99$, UTD ratio 1:40, and Adam at learning rate $3\times 10^{-4}$ for both actor and critic. Critics optimize a symmetric InfoNCE loss with a 0.1 logsumexp penalty, pairing each state-action with a future achieved goal from the same trajectory sampled at offset $k\sim\mathrm{Geom}(1-\gamma)$ and treating goals from other trajectories in the minibatch as negatives. Online networks use width 256, representation dimension 64, default depth 16 (scaled to 64 for the hard humanoid mazes), and fixed curvature $c=0.5$. Offline experiments follow OGBench for 1M gradient steps with batch size 1,024, a 2-critic ensemble (minimum taken in the actor loss), binary NCE critic loss, DDPG+BC ($\alpha=0.1$) actor loss, representation dimension 512, and critic curvature $c=0.1$.

## Key Experimental Results

### Main Results
On the hardest online navigation benchmarks, depth-64 Hyperbolic CRL is compared against depth-512 and depth-1024 Euclidean CRL (Wang et al., 2025) on a single H100 GPU (400M step budget on Humanoid U-Maze):

| Task & Method | Actor / Critic Depth | Params (M) | Steps at Goal (↑) | Median SPS (↑) | Est. Compile (min, ↓) | Peak Host RSS (GB, ↓) |
|--------|------|------|------|------|------|------|
| Humanoid U-Maze · Euclidean CRL | 64 / 64 | 12.9 | collapses (rarely stays) | 3,788 | 1.54 | 7.6 |
| Humanoid U-Maze · Euclidean CRL | 512 / 512 | 102.0 | — | 512 | 32.52 | 83.2 |
| Humanoid U-Maze · Euclidean CRL | 512 / 1024 | 169.9 | ~100 | 303 | 92.79 | 299.4 |
| **Humanoid U-Maze · Hyperbolic CRL** | **64 / 64** | **12.9** | **~240** | **3,722** | **1.62** | **7.6** |
| Humanoid Big-Maze · Euclidean CRL | 512 / 512 | 102.0 | — | 510 | 32.44 | 83.1 |
| **Humanoid Big-Maze · Hyperbolic CRL** | **64 / 64** | **12.9** | **clearly beats 512-layer Euclidean** | **3,635** | **1.64** | **7.6** |

Note: Across the full 10-task online suite at depth 16 (10 seeds), Hyperbolic CRL outperforms fixed-depth Euclidean CRL on most maze and navigation tasks (Humanoid U-Maze, Humanoid Big Maze, Ant U4/U5-Maze, Ant Hardest Maze, and Ant Ball). It trails only on open-arena Humanoid under the default curvature $c=0.5$, where lowering curvature to $c=0.01$ recovers Euclidean performance.

### Ablation Study
On 8 OGBench offline navigation and stitching tasks, the table compares Euclidean CRL, a hyperbolic critic with a Euclidean actor, and the full offline hyperbolic agent (hyperbolic critic + Hyper++ regularized hyperbolic actor) in mean success rate (%, 8 seeds ± std):

| Task | Euclidean CRL | Hyperbolic Critic (Euclidean Actor) | Full Hyperbolic Agent (Hyperbolic Actor) | Rel. Gain vs Euclidean |
|------|---------|---------|---------|---------|
| AntMaze · Giant navigate | 16.9 ± 4.8 | 28.0 ± 2.3 | **38.7 ± 4.6** | +129.0% |
| AntMaze · Medium stitch | 43.7 ± 8.7 | **80.2 ± 6.8** | 77.2 ± 7.4 | +76.7% |
| AntMaze · Large stitch | 17.6 ± 3.2 | 21.2 ± 6.6 | **22.6 ± 7.5** | +28.4% |
| HumanoidMaze · Medium navigate | 60.2 ± 3.0 | 66.1 ± 4.2 | **68.2 ± 3.9** | +13.3% |
| HumanoidMaze · Large navigate | 23.5 ± 6.0 | 20.5 ± 5.4 | **24.9 ± 6.9** | +6.0% |
| HumanoidMaze · Giant navigate | 5.9 ± 2.1 | 10.7 ± 2.6 | **16.8 ± 2.9** | +184.7% |
| HumanoidMaze · Medium stitch | 56.0 ± 3.2 | 63.9 ± 3.6 | **68.0 ± 2.2** | +21.4% |
| HumanoidMaze · Large stitch | 8.9 ± 4.2 | 14.4 ± 1.4 | **17.7 ± 2.0** | +98.9% |

### Key Findings
- **Geometric alignment drives the gains**: On Ant U5-Maze, hyperbolic embedding distances achieve significantly higher Spearman rank correlation with true route distance than Euclidean embeddings. On hard pairs with matched straight-line distance but route lengths differing by at least 10 world units, hyperbolic critics order the longer route farther apart more reliably, and their spatial gradients $\nabla_{x,y}Q$ avoid pointing into walls.
- **Qualitative behavioral shift**: On Humanoid U-Maze, Euclidean agents act on their straight-line bias by running into walls and attempting to vault over them, often falling upon landing (even 1024-layer Euclidean agents average only ~100 steps at goal). Depth-64 hyperbolic agents instead walk around corridors and stand stably at the goal (~240 steps). On open-arena Ant Ball, hyperbolic agents also reposition around the ball along curved paths to push it back into the goal region.
- **Stronger trajectory stitching**: On Ant U-Maze stitching—where training pairs are at most 3 units apart and evaluation requires composing trajectories across the corridor—hyperbolic agents outperform Euclidean agents at every depth, with the largest gap at depth 4 and depth-16 hyperbolic agents exceeding the depth-64 Euclidean mean.
- **Curvature and depth sensitivity**: Optimal curvature tracks environment geometry. Mazes favor intermediate curvature ($c=0.5$; dropping to $c=0.01$ reverts to Euclidean performance, while $c=1$ hurts all tasks), whereas open-arena Humanoid improves monotonically as $c\to 0$ ($c=0.01$ matches Euclidean) and Arm Push Easy prefers $c=0.1$. At depth 16, the hyperbolic head incurs only a 6.27% SPS overhead, compared to a >12x throughput drop and ~60x compile-time increase when scaling Euclidean networks from depth 64 to 1024.

## Highlights & Insights
- **Inductive bias beats brute-force depth**: At a time when deep RL scaling relies on thousand-layer networks, swapping only the critic's representation geometry with 0.26% extra parameters saves an order of magnitude in parameters, memory, and wall-clock time on hard long-horizon navigation.
- **Direct geometric diagnosis of the environment itself**: Rather than measuring $\delta$-hyperbolicity only on learned latent states, the paper quantifies the relative $\delta$-hyperbolicity of the maze's shortest-path metric across horizons and connects it end-to-end with value maps, cross-wall gradient cosine alignment, and observed locomotion behavior.
- **Drop-in simplicity with broad transferability**: Keeping the InfoNCE loss, optimizer, and Euclidean ResNet intact while appending only an origin exponential map and a single HTC layer makes this geometric head directly reusable in other distance-based contrastive RL, world-model, or offline goal-retrieval systems.

## Limitations & Future Work
- **Environment-dependent curvature selection**: A fixed curvature of $c=0.5$ degrades performance in flat open arenas like Humanoid. The authors report that dynamically learning curvature during RL training is unstable due to high RL gradient noise and variance, leaving adaptive or geometry-aware curvature selection as an open problem.
- **Symmetry of geodesic distance**: Because hyperbolic geodesic distance is symmetric, the critic cannot natively model directed or irreversible transitions (such as one-way doors or cliff drops). Combining hyperbolic curvature with quasimetric structure is a natural next step.
- **Online actor remains Euclidean and giant mazes remain hard**: In online tasks only the critic uses hyperbolic geometry, as hybrid hyperbolic actors were stabilized only in the stationary offline setting. Moreover, despite >100% relative gains on OGBench Giant Mazes, absolute success rates (38.7% and 16.8%) still leave substantial headroom.

## Related Work & Insights
- **vs 1000-Layer Euclidean CRL (Wang et al., 2025)**: Prior work relies on regularized residual depth up to 1024 layers to unlock maze navigation in Euclidean CRL, incurring heavy compute costs and suffering performance drops when scaled on offline navigation tasks. Hyperbolic CRL is orthogonal and complementary, replacing flat distance with hyperbolic curvature so 64 layers outperform 1024 Euclidean layers online and improve all evaluated offline tasks.
- **vs Quasimetric CRL (Myers et al., 2024; Wang et al., 2023)**: Quasimetric methods enforce the triangle inequality with asymmetric distances to capture directed temporal reachability, but remain grounded in flat Euclidean coordinates and perform poorly in mazes. Hyperbolic CRL takes a complementary geometric departure—preserving symmetry while curving the space—suggesting clear value in future hyperbolic-quasimetric hybrids.
- **vs Prior Hyperbolic RL (Cetin et al., 2023; Klein et al., 2026)**: Earlier hyperbolic RL works apply hyperbolic layers to standard reward-driven RL (Atari, ProcGen), relying on standard RL objectives to learn hierarchy implicitly without giving embedding distance a direct metric role. This paper is the first to bring hyperbolic geometry into goal-conditioned contrastive RL, tying geodesic distance directly to goal reachability.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First to introduce hyperbolic geodesic distance into contrastive goal-conditioned RL, addressing Euclidean straight-line bias with a clean geometric drop-in.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Covers 10 online benchmarks, 8 OGBench offline tasks, trajectory stitching, curvature and depth ablations, geometric diagnostics, and H100 wall-clock timings.
- Writing Quality: ⭐⭐⭐⭐⭐ Grounded by the Ant U5-Maze geometric case study, clearly structured, and transparent about open-arena tradeoffs and Brax timestep differences.
- Value: ⭐⭐⭐⭐⭐ Delivers an order-of-magnitude reduction in depth, parameters, and training time with minimal code changes, offering immediate practical and conceptual value for long-horizon RL.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Three Steps at a Time: Learning Representations from Action Sequences in Contrastive RL](three_steps_at_a_time_learning_representations_from_action_sequences_in_contrast.md)
- [\[ICLR 2027\] Hyperbolic Inverse Reinforcement Learning](hyperbolic_inverse_reinforcement_learning.md)
- [\[ICLR 2027\] PlatoLTL: Scaling LTL-Guided Multi-Task RL](platoltl_scaling_ltl-guided_multi-task_rl.md)
- [\[ICLR 2027\] Taylor Representations for Model-Free RL in Networked MDPs](taylor_representations_for_model-free_rl_in_networked_mdps.md)
- [\[ICLR 2026\] Understanding and Improving Hyperbolic Deep Reinforcement Learning](../../ICLR2026/reinforcement_learning/understanding_and_improving_hyperbolic_deep_reinforcement_learning.md)

</div>

<!-- RELATED:END -->
