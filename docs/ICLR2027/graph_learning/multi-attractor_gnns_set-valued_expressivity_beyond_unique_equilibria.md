---
title: >-
  [Paper Note] Multi-Attractor GNNs: Set-Valued Expressivity Beyond Unique Equilibria
description: >-
  [ICLR 2027][Graph Learning][Multi-Attractor GNNs] Proves that one weight-tied recurrent MP-GNN can represent set-valued equivariant maps via multiple attractors while contractive unique-equilibrium GNNs miss all valid solutions with positive probability, validated on Ising, protein module detection, and chemical multistationarity.
tags:
  - ICLR 2027
  - Graph Learning
  - Multi-Attractor Dynamics
  - Set-Valued Expressivity
  - Recurrent GNNs
date: 2026-12-19
content_hash: a68d1ee7bcaedc2f
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/graph_learning/multi-attractor_gnns_set-valued_expressivity_beyond_unique_equilibria/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/graph_learning/multi-attractor_gnns_set-valued_expressivity_beyond_unique_equilibria/) for clean math rendering, diagrams, and cross-venue search.

# Multi-Attractor GNNs: Set-Valued Expressivity Beyond Unique Equilibria

**Conference**: ICLR 2027  
**arXiv**: [2609.35274](https://arxiv.org/abs/2609.35274)  
**OpenReview**: [https://openreview.net/forum?id=qbVaigPfEP](https://openreview.net/forum?id=qbVaigPfEP)  
**Area**: Graph Learning  
**Keywords**: Graph Neural Networks, Multi-Attractor Dynamics, Set-Valued Expressivity, Permutation Equivariance, Implicit GNNs  
**Web**: [https://en.papernotes.org/ICLR2027/graph_learning/multi-attractor_gnns_set-valued_expressivity_beyond_unique_equilibria/](https://en.papernotes.org/ICLR2027/graph_learning/multi-attractor_gnns_set-valued_expressivity_beyond_unique_equilibria/)  

## TL;DR
This paper proves that a single weight-tied recurrent message-passing GNN (MP-GNN) can represent permutation-equivariant set-valued solution maps through its multi-attractor landscape, shows that globally contractive unique-equilibrium GNNs miss all valid solutions with positive probability, and demonstrates label-free energy/residual training across Ising ground states, protein graph module detection, and chemical reaction network multistationarity.

## Background & Motivation
Recurrent graph neural networks (GNNs) and implicit GNNs (such as IGNN and EIGNN) repeatedly apply a shared message-passing update $y_{t+1}=\mathrm{GNN}_\theta(G,y_t)$ to deepen computation and capture long-range dependencies without adding parameters. To guarantee forward convergence and well-posed implicit differentiation, existing equilibrium GNNs typically enforce global contraction or strong monotonicity so that each input graph admits a unique fixed point; even without contraction, standard supervised pipelines usually assign one designated target per graph. Yet many combinatorial and scientific graph problems are inherently set-valued: multiple valid solutions coexist for the same input, including the two symmetric two-colorings $(0,1,0,1)$ and $(1,0,1,0)$ of an unattributed 4-cycle, degenerate ground states of antiferromagnetic Ising lattices, and multiple positive steady states of chemical reaction networks such as the Schlögl model.

This creates a fundamental structural tension: the solution set itself is permutation equivariant, $\mathcal{S}(\pi G)=\pi\mathcal{S}(G)$, whereas individual solution branches often break graph symmetry and are not equivariant maps. Forcing a unique equilibrium or single-target objective onto such tasks does not merely reduce diversity—on symmetric graphs, equivariance forces the unique fixed point to remain symmetric and therefore invalid, and continuity spreads this failure to a positive-probability neighborhood of asymmetric graphs. At the same time, standard message-passing GNNs cannot distinguish symmetric nodes without auxiliary identifiers; even if a random initial state $y_0$ breaks symmetry at step 0, subsequent states become strongly coupled through the graph, leaving open whether recurrent MP-GNNs can preserve node distinguishability across iterations and realize set-valued dynamics.

Instead of treating multiple fixed points as a pathology, this paper recasts them as an expressive resource. **Core idea: represent set-valued equivariant maps with a single weight-tied recurrent MP-GNN whose multi-attractor landscape routes different random initializations $y_0$ to different valid solutions, using the evolving state itself to keep nodes distinguishable at every finite step and learning the update without solution labels via problem-specific energies or residuals.**

## Method

### Overall Architecture
The paper establishes set-valued expressivity for recurrent MP-GNNs in two theoretical steps, pairs them with an obstruction theorem for unique-equilibrium models, and validates the framework through label-free energy/residual training. Given a graph $G=(A,X)$ and an initial node state $y_0\in\mathbb{R}^{n\times q}$ drawn from a full-support continuous distribution $\mu_n$, it first constructs a globally Lipschitz, permutation-equivariant ideal multi-attractor operator $T_G$ on regular stable graphs whose trajectories converge almost surely to valid solutions while visiting every branch with positive probability. It then proves that for $q\ge 2$, the ideal trajectories keep all node states pairwise distinct at every finite step, supplying evolving node addresses that allow one shared continuous MP-GNN block to approximate $T_G$ with arbitrarily small error and high probability. In contrast to globally contractive updates that erase initial symmetry breaking and miss all solutions with positive probability, practical models are trained by unrolling a lightweight shared GNN for a few steps from multiple random starts to minimize task energy or equation residuals, then rolling out for hundreds of steps at test time to discover multiple converged solutions.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input graph G + multiple random starts y0"] --> B["Equivariant Multi-Attractor Ideal Operator<br/>Voronoi basins + damped switching set"]
    B --> C["State-Based Symmetry Breaking & MP-GNN Realization<br/>Finite-time node separation + address encoding"]
    C -->|Contrasted with unique equilibrium| D["Contractive Unique-Equilibrium Obstruction<br/>Symmetric failure spreads with positive prob."]
    C --> E["Label-Free Energy & Residual Training<br/>Short unrolls at train + long rollouts at test"]
    E --> F["Multiple valid solutions for the same graph"]
```

### Key Designs

**1. Equivariant Multi-Attractor Ideal Operator: Constructing multi-solution basins under global Lipschitzness and permutation equivariance**

A direct nearest-solution selector $P_G(y)=\arg\min_{s\in\mathcal{S}(G)}\|y-s\|$ jumps discontinuously across the equidistant switching set $\Sigma_G^\circ$, making it impossible to approximate directly with a continuous neural network. Theorem 1 resolves this on the regular stable graph domain $\mathcal{G}_\star$ (where branches are locally Lipschitz and their coincidence pattern is locally stable) by defining a closed, permutation-invariant bad set $B$ containing singular/unstable graphs and the closure of the switching sets, and multiplying the displacement by a smooth permutation-invariant damping factor $\beta(G,y)\in(0,1)$ derived from the distance to $B$:

$$T_G(y) = \begin{cases} (1 - \beta(G,y))\,y + \beta(G,y)\,P_G(y), & (G,y)\notin B, \\ y, & (G,y)\in B. \end{cases}$$

This construction freezes all discontinuities on the measure-zero switching set $\Sigma_G^\circ$ while contracting linearly toward the unique nearest solution inside each strict Voronoi basin. The resulting operator $T_G$ is jointly globally Lipschitz in $(G,y)$ and strictly permutation equivariant, $T_{\pi G}(\pi y)=\pi T_G(y)$. From any full-support continuous initialization distribution $\mu_n$, iterates converge almost surely to $\mathcal{S}(G)$ and hit every solution branch with strictly positive probability—showing that discontinuous branch selection at the limit can emerge from iterating a smooth single-step map.

**2. State-Based Symmetry Breaking & MP-GNN Realization: Global graph-and-state reconstruction without auxiliary node identifiers**

Even given an ideal operator $T_G$, standard MP-GNNs are bounded by 1-WL and cannot distinguish symmetric nodes. Prior universality constructions append independent random node features at the input, whereas a recurrent GNN carries only the output-dimensional state $y_t$, whose entries become graph-dependent and coupled after step 0. Theorem 2 and Appendix B overcome this by proving that whenever $q\ge 2$, the ideal trajectories $z_t=T_G^t(y_0)$ from $\mu_n$ preserve pairwise distinct node states at every finite time with probability 1: $\mathbb{P}(z_{t,i}\neq z_{t,j}\ \forall i\neq j,\forall t\in\mathbb{N}_0)=1$.

This "robust state-based node symmetry breaking" places the node states of any compact permutation-invariant family into finitely many separated compact address regions $\mathcal{A}_1,\dots,\mathcal{A}_J$, which a continuous map $c(y_i)$ encodes as distinct standard basis vectors $c_i$. A single message-passing layer then forms node tensors $c_i\otimes(1,X_i,y_i)$ (with the constant $1$ acting as an occupancy bit so zero-feature nodes remain identifiable) and edge messages $c_i\otimes c_j\otimes A_{ji}$, whose final global sum $(\mathcal{R}_{\rm node},\mathcal{R}_{\rm edge})$ reconstructs $(G,y,i)$ uniquely up to simultaneous node relabeling. Extending the target map via the Tietze extension theorem yields a single fixed-width, weight-tied MP-GNN that, with probability at least $1-\delta$ over $(G,y_0)$, satisfies $\sup_{t\ge 0}\|\mathrm{GNN}_\theta(G,y_t)-T_G(y_t)\|<\rho$ and $\operatorname{dist}(y_\infty,\mathcal{S}(G))<\varepsilon$, while reaching every solution branch $f_a(G)$ within $\varepsilon$ with positive joint probability.

**3. Contractive Unique-Equilibrium Obstruction: Proving global contraction breaks validity, not just diversity**

A natural question is whether a unique equilibrium suffices when only a single valid solution is needed. Theorem 3 proves that it does not. On the family of independently weighted three-node triangles from the single-source diffusion task, any jointly continuous, permutation-equivariant operator $F$ satisfying a global contraction $\|F_G(y)-F_G(z)\|_*\le \kappa\|y-z\|_*$ with $\kappa<1$ (including any finite-depth, finite-width contractive MP-GNN) converges to a limit $Y_\infty$ obeying:

$$\mathbb{P}\!\left(\operatorname{dist}(Y_\infty, \mathcal{S}(G)) > \varepsilon\right) \ge \delta_{F,\varepsilon} > 0, \qquad \forall\, 0 < \varepsilon < \sqrt{2/3}.$$

Although random initialization temporarily separates nodes in early iterations, contraction exponentially erases initial differences and collapses every trajectory to the same fixed point. On the symmetric equal-weight triangle, equivariance forces that unique equilibrium to assign identical values to all three nodes, preventing single-source selection; continuous dependence of the unique fixed point on edge weights then propagates this separation from $\mathcal{S}(G)$ to a positive-probability neighborhood of asymmetric weighted graphs.

**4. Label-Free Energy & Residual Training: Shaping multi-attractor landscapes without branch supervision**

Because supervised training against a single designated solution forces all initializations toward an arbitrary branch, the paper trains its recurrent GNNs purely from problem-specific energies or equation residuals without solution labels. During training, each graph is paired with multiple independent random starts $y_0$, unrolled for a short horizon $T$ ($T=5$ or $10$, or randomized $T\le 32$ for chemistry) through a small weight-tied GNN block, and optimized to minimize expected terminal energy $\mathbb{E}_{G,y_0}[E_G(y_T)]$ or residual $\mathbb{E}[E_{\rm res}(c_T)]$. Since the objective treats all valid solutions symmetrically, gradient descent naturally partitions state space into multiple basins of attraction; at inference time, the frozen update is simply iterated for $T=200$ (and up to thousands of steps for dynamics checks) to collect multiple converged candidates.

### A Worked Example
In the §2.2 single-source graph diffusion toy problem, the input is a 3-node undirected graph with independent edge weights $w_{12},w_{23},w_{31}\sim\mathrm{Unif}[0.5,1.5]$ and no static node features. Defining $H_G=I_3+L_G$, the task seeks a one-hot source indicator $b\in\{0,1\}^3$ ($\mathbf{1}^\top b=1$) together with its diffusion field $u=H_G^{-1}b$, yielding exactly three valid solutions $\mathcal{S}(G)=\{[H_G^{-1}e_k,\ e_k]: k=1,2,3\}\subset\mathbb{R}^{3\times 2}$. Starting from 6 i.i.d. standard Gaussian entries for $y_0=[u_0,b_0]$, a shared 2-layer MP-GNN is unrolled for $T=10$ steps over 8 random starts per graph to minimize

$$E_G(u,b)=\frac{1}{3}\|H_G u-b\|_2^2 + \sum_{i=1}^3 b_i(1-b_i) + (\mathbf{1}^\top b-1)^2, \qquad b\in[0,1]^3,$$

which vanishes exactly on $\mathcal{S}(G)$. Tracking 128 shared random initializations on a held-out test graph over 8 recurrent steps, the multi-attractor GNN splits cleanly into three tight clusters around $e_1,e_2,e_3$ (with matching diffusion fields $u_t$). In contrast, both the contractive control ($\mathrm{Lip}_y\le 0.9$) and the single-target MSE-supervised control collapse all 128 trajectories onto a single point visibly separated from all three valid solutions, directly illustrating Theorems 1–3.

### Loss & Training
- **Ising Models**: Open triangular lattices with antiferromagnetic couplings ($J_{ij}<0$), scalar spin state $y_t\in\mathbb{R}^n$ initialized from $\mathcal{N}(0,I)$, width $H=16$, 3 message-passing layers (3,153 parameters). Trained for 200 epochs ($\text{lr}=10^{-3}$) with $T=10$ unrolled steps minimizing continuous Ising energy $\mathbb{E}[E_G(y_T)]$; evaluated at $T=200$ via $\mathrm{sign}_+(y_T)$ with 20 candidates per graph.
- **Protein Structural Module Detection**: Instance-wise modularity maximization ($K=4$ modules) on 1,113 PROTEINS graphs using a width-$32$, 3-layer shared GNN (35,784 parameters, augmented with random-walk positional encodings). Trained for 3,500 updates ($\text{lr}=3\times 10^{-4}$) with $T=5$ steps minimizing a differentiable soft-partition modularity energy $\mathbb{E}[e_G(P_T)]$; evaluated at $T=200$ via $\arg\max_k(P_{T,i})_k$.
- **Chemical Reaction-Network Multistationarity**: Bipartite species-reaction graphs encoding stoichiometric matrices $(\alpha,\beta)$ and $\log\kappa_r$, updating log concentrations $z_t$ with a width-$32$, 3-block GATv2+GRU cell (35,716 parameters) and outputting $c_T=\exp(z_T)$. Trained for 50 epochs ($\text{lr}=2\times 10^{-3}$) with randomized unrolls ($T\le 32$) minimizing a Huber penalty on mass-action residuals $f_G(c)=Nv(c)$; evaluated at $T=200$ using normalized physical residual threshold $R\le 10^{-3}$.

## Key Experimental Results

### Main Results
Main comparison across the three scientific benchmarks (20 candidates per test graph, mean $\pm$ standard deviation over 3 training seeds; 500 Ising, 111 PROTEINS, and 236 Chemistry test graphs):

| Task & Metric | Ours (Multi-Attractor) | Single-target Superv. | IGNN (H64 Unique Eq.) | Feedforward (Deepest Untied) | DIFUSCO / DDPM (large) |
|---|---|---|---|---|---|
| **Ising** $\bar{e}\downarrow$ | **$-1.0794\pm 0.0028$** | $0.2077\pm 0.5878$ | $-0.7954\pm 0.0143$ | $-1.0538\pm 0.0012$ ($\times 10$) | $-1.0362\pm 0.0024$ (606× params) |
| **Ising** Hit10 (%) $\uparrow$ | **$83.98\pm 0.93$** | $9.45\pm 4.37$ | $13.20\pm 2.14$ | $70.93\pm 1.52$ ($\times 10$) | $69.82\pm 1.64$ |
| **Ising** $D_{20}$ / $G_{20}$ (%) $\uparrow$ | $2.16$ / **$68.73$** | $0.10$ / $0.80$ | $0.08$ / $0.00$ | $0.28$ / $0.00$ ($\times 10$) | **$2.60$** / $68.00$ |
| **PROTEINS** $\overline{Q}_G\uparrow$ | **$0.5560\pm 0.0024$** | $0.4911\pm 0.0114$ | $0.4235\pm 0.0121$ | $0.5305\pm 0.0044$ ($\times 5$) | $0.5515\pm 0.0014$ (155× params) |
| **PROTEINS** Hit10 (%) $\uparrow$ | **$77.49\pm 2.06$** | $41.28\pm 7.16$ | $8.41\pm 2.36$ | $54.97\pm 3.59$ ($\times 5$) | $74.49\pm 1.66$ |
| **PROTEINS** $D_{20}^{.10}$ / $G_{20}^{.10}$ (%) $\uparrow$ | $5.83$ / $80.78$ | $1.11$ / $33.03$ | $0.22$ / $0.00$ | $4.32$ / $78.68$ ($\times 5$) | **$11.02$** / **$97.00$** |
| **Chemistry** $\overline{E}_{\rm res}\downarrow$ | **$0.0188\pm 0.0046$** | $0.0373\pm 0.0059$ | $0.0960\pm 0.0056$ | $0.0255\pm 0.0022$ ($\times 5$) | $0.1197\pm 0.0040$ (DDPM-L) |
| **Chemistry** $\mathrm{Hit}_{10^{-3}}$ (%) $\uparrow$ | **$83.77\pm 3.44$** | $18.78\pm 3.88$ | $0.00\pm 0.00$ | $0.58\pm 0.41$ ($\times 5$) | $0.01\pm 0.01$ (DIS-L: $0.02$) |
| **Chemistry** $D_{20}^{\rm raw}$ / $G_{20}^{\rm raw}$ (%) $\uparrow$ | **$3.506$** / **$41.67$** | $1.371$ / $11.30$ | $0.000$ / $0.00$ | $0.110$ / $0.71$ ($\times 5$) | $0.003$ / $0.00$ (DIS-L: $0.004$) |

### Ablation Study
Controlled comparisons on weight tying vs. untied depth, unique-equilibrium capacity scaling, larger-graph Ising scaling at fixed capacity (3,153 parameters), and long-horizon test-time settling (Tables 1, 6, 7, 10, and 13):

| Config / Analysis | Params | Quality Metric | Diversity / Settling | Note |
|---|---|---|---|---|
| Ising Ours (weight-tied) | 3,153 | Hit10 = **83.98%** ($\bar{e}=-1.0794$) | $D_{20}=2.16$, $C_{200}=99.96\%$ | Reaches $C_{500}=100.00\%$ by $t=500$ |
| Ising Feedforward ($\times 1$) | 3,153 | Hit10 = 36.13% ($\bar{e}=-0.9720$) | $D_{20}=1.31$, $G_{20}=36.67\%$ | Single block lacks iterative refinement |
| Ising Feedforward ($\times 3$) | 9,459 | Hit10 = 69.07% ($\bar{e}=-1.0515$) | $D_{20}=0.95$, $G_{20}=22.40\%$ | 3× parameters still lag weight-tied recurrence |
| Ising Feedforward ($\times 10$) | 31,530 | Hit10 = 70.93% ($\bar{e}=-1.0538$) | $D_{20}=0.28$, $G_{20}=0.00\%$ | 10× parameters collapse diversity to zero |
| Ising IGNN (H16→H32→H64) | 2.8k→42.1k | Hit10 = 5.20%→8.00%→13.20% | $G_{20}=0.00\%$ ($C_{200}=100\%$) | Scaling width cannot bypass unique-equilibrium limit |
| Ising Scaling (Ours, Med/L/XL) | 3,153 | Hit10 = **96.88% / 99.96% / 100.00%** | $V_{20}^{10\%}$ = **19.38 / 19.99 / 20.00** | Outperforms 1.9M-param DIFUSCO-L at every scale |
| PROTEINS Rollout ($t=200\to 5000$) | 35,784 | — | $C_t$: $88.05\%\to 99.58\%$ | Remaining $0.42\%$ are periodic; zero divergence |
| Chemistry Rollout ($t=200\to 5000$) | 35,716 | — | $C_t$: $91.99\%\to 96.15\%$ | At $t=20{,}000$: $2.77\%$ oscillatory, $1.11\%$ unresolved |

### Key Findings
- **Unique equilibria and single-target supervision fail systematically**: IGNN achieves 100% hidden-state convergence across all three benchmarks yet yields $G_{20}=0\%$ everywhere and $0.00\%$ $\mathrm{Hit}_{10^{-3}}$ on chemistry, empirically underscoring that convergence alone does not imply validity; single-target MSE supervision similarly degrades both quality and diversity.
- **Weight-tied recurrence beats deep untied feedforward stacks**: Stacking 10 independent blocks on Ising (10× parameters) improves mean energy over 1 block but collapses $G_{20}$ to 0%, showing that an autonomous weight-tied dynamical system preserves multi-attractor structure far better than untied depth.
- **Strong parameter efficiency and size generalization**: Ours surpasses DIFUSCO (large) in mean solution quality and Hit10 on Ising and PROTEINS with roughly 606× and 155× fewer parameters, respectively; on larger Ising lattices, the same 3,153-parameter model reaches 100% Hit10 and 20.00/20 distinct near-optimal configurations while large VAG runs out of memory.
- **Short-horizon training extrapolates smoothly to long test rollouts**: Although trained with only $T=5$–$32$ steps, frozen models remain stable up to $t=2{,}000$–$20{,}000$, reaching 100% numerical convergence on Ising by $t=500$ and 99.58% on PROTEINS by $t=5{,}000$ without divergence.

## Highlights & Insights
- **Reframing multiple equilibria as an expressive resource**: Rather than constraining implicit GNNs to unique fixed points, the paper formalizes how multi-attractor landscapes naturally encode permutation-equivariant set-valued solution maps.
- **Evolving state as a self-sustaining node identifier**: Proving that ideal trajectories with $q\ge 2$ keep nodes pairwise distinct at every finite step allows the initial random state $y_0$ to serve dual duty—breaking symmetry and selecting a solution branch—without auxiliary static node features.
- **Continuity-based impossibility for contractive equivariant GNNs**: Theorem 3 shows that contraction does not fail only on a measure-zero set of symmetric graphs; continuous dependence spreads the invalid symmetric fixed point into a positive-probability neighborhood of asymmetric graphs.
- **Transferable recipe for scientific and combinatorial solvers**: Any graph task with a differentiable energy or physical/constraint residual (such as combinatorial relaxations, steady-state PDE/ODE solvers, or multi-conformer molecular optimization) can adopt this lightweight short-unroll, label-free multi-attractor recurrent GNN paradigm.

## Limitations & Future Work
- **Representational theory vs. optimization and scalar-state gaps**: Theorems 1–2 allow arbitrary continuous component maps (not specific MLP parameterizations) and do not guarantee that gradient descent learns complete branch coverage without spurious attractors; moreover, Theorem 2 requires $q\ge 2$, whereas the Ising and chemistry experiments operate on scalar node states ($q=1$).
- **Numerical settling vs. certified distinct roots**: Reported $C_t$ metrics test one-step numerical stationarity rather than asymptotic attraction; chemistry still leaves 2.77% oscillatory and 1.11% unresolved trajectories at $t=20{,}000$, and $D_{20}^{\rm raw}$ counts separated accepted prediction clusters rather than mathematically certified distinct roots.
- **Diversity gap on small graphs and unmatched inference compute**: On small Ising and PROTEINS graphs, much larger diffusion solvers (DIFUSCO large) find more distinct qualified solutions ($D_{20}=2.60$ vs. $2.16$; $D_{20}^{.10}=11.02$ vs. $5.83$), and the authors explicitly note that inference compute budgets are not matched across baseline families.
- **Future directions**: Introducing basin-balancing or repulsion regularizers to improve coverage of rare solution branches, extending the theory to combine multi-attractor dynamics with positional/random encodings, and analyzing training dynamics and implicit differentiation for non-contractive equilibria.

## Related Work & Insights
- **vs Implicit / Equilibrium GNNs (IGNN, EIGNN, Monotone DEQ)**: Prior equilibrium models enforce contraction or strong monotonicity for uniqueness and path independence; this paper proves that uniqueness obstructs validity on set-valued tasks and embraces non-contractive multi-attractor dynamics.
- **vs Random-Feature GNNs (RNI / Abboud et al., Sato et al.)**: Random node features restore universality for single-valued targets by breaking 1-WL symmetry at the input; here, randomness enters once through $y_0$ to both select a branch and maintain node distinguishability along the recurrent trajectory.
- **vs Distributional Graph Solvers (DIFUSCO, VAG, Mean-field GNN, DIS)**: Generative and diffusion solvers sample multiple solutions via time-inhomogeneous reverse processes with high parameter counts; this work learns a single autonomous update with orders-of-magnitude fewer parameters, label-free training, and extendable test-time rollouts, trading off some small-graph diversity against much larger diffusion models.
- **vs Bifurcation Models (Jore & Liu, 2026)**: Builds on the set-valued dynamical viewpoint of bifurcation models and extends it to graphs, resolving three graph-specific challenges: set-valued permutation equivariance without branch equivariance, state-driven MP-GNN realization without auxiliary IDs, and the contractive equivariant obstruction.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Introduces a cohesive theoretical trilogy—existence, MP-GNN realization via evolving-state symmetry breaking, and contractive impossibility—for set-valued recurrent GNNs.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers a diagnostic toy task and three diverse scientific domains with size-scaling and long-horizon dynamics studies, though inference compute is not matched across baselines and branch-coverage ablations are limited.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear and disciplined exposition, with transparent caveats distinguishing representational guarantees, numerical settling, and exact root certification.
- Value: ⭐⭐⭐⭐⭐ Challenges the default unique-equilibrium paradigm in implicit GNNs and offers a compact, practical label-free solver template for multi-solution graph problems.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2025\] What Expressivity Theory Misses: Message Passing Complexity for GNNs](../../NeurIPS2025/graph_learning/what_expressivity_theory_misses_message_passing_complexity_for_gnns.md)
- [\[ICLR 2027\] Constant-Depth Rational-Weight GNNs and their Connection to Schanuel's Conjecture](constant-depth_rational-weight_gnns_and_their_connection_to_schanuels_conjecture.md)
- [\[ICLR 2026\] Dynamic Multi-sample Mixup with Gradient Exploration for Open-set Graph Anomaly Detection](../../ICLR2026/graph_learning/dynamic_multi-sample_mixup_with_gradient_exploration_for_open-set_graph_anomaly_.md)
- [\[ICLR 2026\] Beyond Simple Graphs: Neural Multi-Objective Routing on Multigraphs](../../ICLR2026/graph_learning/beyond_simple_graphs_neural_multi-objective_routing_on_multigraphs.md)
- [\[ICLR 2026\] On the Trade-off Between Expressivity and Privacy in Graph Representation Learning](../../ICLR2026/graph_learning/on_the_trade-off_between_expressivity_and_privacy_in_graph_representation_learni.md)

</div>

<!-- RELATED:END -->
