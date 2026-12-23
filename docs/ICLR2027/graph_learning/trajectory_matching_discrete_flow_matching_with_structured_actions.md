---
title: >-
  [Paper Note] Trajectory Matching: Discrete Flow Matching with Structured Actions
description: >-
  [ICLR 2027][Graph Learning][Discrete Flow Matching] Introduces trajectory matching to condition discrete flow matching on full action trajectories, enabling variable-size, multi-component, and prerequisite-constrained actions with 100% tree validity and 99.2% MOSES validity.
tags:
  - ICLR 2027
  - Graph Learning
  - Discrete Flow Matching
  - Structured Actions
  - Molecular Generation
date: 2026-12-18
content_hash: d23a8a51a4062790
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/graph_learning/trajectory_matching_discrete_flow_matching_with_structured_actions/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/graph_learning/trajectory_matching_discrete_flow_matching_with_structured_actions/) for clean math rendering, diagrams, and cross-venue search.

# Trajectory Matching: Discrete Flow Matching with Structured Actions

**Conference**: ICLR 2027  
**arXiv**: [2610.32602](https://arxiv.org/abs/2610.32602)  
**Area**: Graph Learning  
**Keywords**: Discrete Flow Matching, Structured Action Spaces, Trajectory Matching, Graph Generation, Molecular Generation  
**Web**: [https://en.papernotes.org/ICLR2027/graph_learning/trajectory_matching_discrete_flow_matching_with_structured_actions/](https://en.papernotes.org/ICLR2027/graph_learning/trajectory_matching_discrete_flow_matching_with_structured_actions/)  

## TL;DR
This paper introduces Trajectory Matching, a discrete flow matching framework that conditions training on full action trajectories rather than endpoint pairs alone, enabling simulation-free learning over variable-size, multi-component, and prerequisite-constrained action spaces and lifting MOSES molecular validity from 92.8% to 99.2% while guaranteeing 100% validity on trees.

## Background & Motivation
In structured discrete domains such as molecular graphs, parse trees, and source code, the natural units of generation are rarely independent single-component edits. Instead, generation is better expressed through structured domain operations—attaching a ring fragment to a partial molecule, inserting an atom together with an incident bond, or growing a hierarchy by attaching a child node. Such actions alter state size, modify multiple components simultaneously, and obey explicit prerequisite dependencies (for instance, a bond can only be inserted once both endpoint atoms exist). Autoregressive models such as Junction Tree VAE and GraphRNN have long capitalized on domain-aligned action vocabularies, yet they remain tied to fixed generation orders and strictly sequential decoding.

By contrast, existing discrete flow matching (DFM, such as DeFoG) and discrete diffusion models (such as DiGress) struggle to express structured actions. The root bottleneck is endpoint conditioning: standard DFM defines a conditional continuous-time Markov chain (CTMC) given only a sampled source-target endpoint pair. To keep conditional transition rates tractable over combinatorially large state spaces, prior work factorizes rates across components, committing the model to fixed-size states, single-component updates, and component-wise independence. Recent variable-size extensions such as Edit Flows and GrIDDD relax the fixed-size assumption, but they do so by lifting edits into an augmented alignment space or adding an auxiliary size predictor so that updates again reduce to factorized single-component transitions—leaving multi-component actions and general prerequisites out of reach.

Rather than attempting to specify complex conditional rates directly from endpoints, the authors condition the conditional flow on a concrete action trajectory connecting the source to the target: the trajectory fixes which actions occur and in what order, leaving the CTMC to randomize only their execution times. **Core idea: formulate Trajectory Matching to obtain tractable, simulation-free CTMC rate targets over arbitrary user-defined action spaces, paired with Rao-Blackwellized variance reduction and dependency-DAG instantiations that turn the action vocabulary itself into a first-class modeling choice.**

## Method

### Overall Architecture
Trajectory Matching models discrete generation as an action-parameterized CTMC over general discrete states, where a neural network predicts a non-negative rate $u_t^\theta(s, a)$ for every available action $a \in A(s)$ at state $s$ and time $t$. During training, the pipeline samples an endpoint pair $(s_I, s_F)$ from a coupling $\gamma$, draws a valid action trajectory $\tau$ from a domain-specific trajectory distribution $q(\tau \mid s_I, s_F)$, jumps directly to an intermediate state $s_t$ via a binomial action count, and supervises a graph transformer against either the single-trajectory rate or its Rao-Blackwellized posterior expectation using a decomposed Bregman objective. At inference time, standard Euler integration starts from the source distribution and samples multiple compatible actions in parallel at each step.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Source s_I & Target s_F"] --> B["Dependency DAG & Action Hierarchy<br/>Define action space A and trajectory law q(τ|s_I, s_F)"]
    B --> C["Trajectory-Conditioned Flow<br/>Sample trajectory τ and count K_t~Bin(n,t) for state s_t"]
    C --> D["Rao-Blackwellized Target Rates<br/>Average rates over posterior trajectories passing s_t"]
    D --> E["Decomposed Rate Head & Parallel Euler Sampling<br/>Positivity + log-rate heads; parallel multi-action steps"]
    E --> F["Generated Structured Object (Tree / Molecular Graph)"]
```

### Key Designs

**1. Dependency DAG & Action Hierarchy: unifying factorized edits and prerequisite-constrained actions**

To cover domains ranging from fully unordered edits to richly structured assembly, the paper organizes the trajectory distribution $q(\tau \mid s_I, s_F)$ into three levels of generality. At the base level, an independent fixed-action distribution uses a fixed set of pairwise-commuting actions ordered uniformly at random; Theorem 4.4 proves that this case yields the exact same gradients and minimizers as standard factorized DFM, strictly subsuming existing product-space methods.

Moving beyond independence, a dependent fixed-action distribution equips the required action set with a directed acyclic graph (DAG) encoding prerequisites and samples uniformly over its topological orderings. This spectrum continuously interpolates between edgeless DAGs (standard DFM) and linear chains (fixed-order autoregressive supervision). When the DAG is a forest—as in tree generation (`GrowHierarchy`) and fragment-based molecule generation (`FragGrow`, where SSSR rings are merged into a unique structural action tree)—both trajectory sampling and exact Rao-Blackwellized rates run in linear time. For domains where multiple decompositions connect the same endpoints (such as ring bonds created either by atom insertion or cycle closure), the framework introduces a latent decomposition variable $z$ (e.g., a random spanning tree or sequence alignment) via $q(\tau \mid s_I, s_F) = \mathbb{E}_z[q(\tau \mid z, s_I, s_F)]$. For the resulting forest-plus-sink DAGs in `AtomGrow` and `MolEdit`, where multi-parent sinks like `AddBond` and `DelAtom` have no successors, the authors derive an exact conditional path that evolves the forest independently and schedules each sink uniformly over the remaining interval after its prerequisites complete.

**2. Trajectory-Conditioned Flow: achieving simulation-free training via full action sequences**

Direct endpoint conditioning fails on general action spaces because many interacting action sequences can link $s_I$ to $s_F$. Conditioning instead on a concrete trajectory $\tau: s_0 \xrightarrow{a_1} s_1 \xrightarrow{a_2} \cdots \xrightarrow{a_n} s_n$ with action execution times drawn as order statistics of $n$ i.i.d. uniform variables on $[0,1]$ yields a closed-form conditional rate that places mass solely on the next action along $\tau$:

$$u_t(s, a \mid \tau) = \sum_{i=0}^{n-1} \mathbf{1}[s = s_i \land a = a_{i+1}] \cdot \frac{n - i}{1 - t}$$

Under this rate, the number of completed actions at time $t$ follows $K_t \sim \mathrm{Bin}(n, t)$ (Proposition 3.1), so intermediate states $s_{K_t}$ can be sampled directly without simulating the CTMC. Via the Kolmogorov forward equations, Theorem 3.2, Proposition 3.3, and Corollary 3.4 establish that regressing an unconditional rate model $u_t^\theta(s, \cdot)$ against $u_t(s, \cdot \mid \tau)$ under any Bregman divergence yields exact marginal gradients and recovers the data-generating marginal flow at the optimum.

**3. Rao-Blackwellized Target Rates: supervising all consistent next actions simultaneously**

Because $u_t(s, a \mid \tau)$ is non-zero only for the single next action of the sampled trajectory, naive trajectory matching produces sparse supervision and elevated gradient variance. Observing that multiple trajectories in $q(\cdot \mid s_I, s_F)$ pass through the same intermediate state $s$ at time $t$ with different valid next actions, the authors replace $u_t(s, a \mid \tau)$ with its expectation under the trajectory posterior $p_t(\tau \mid s, s_I, s_F)$: $\bar{u}_t(s, a \mid s_I, s_F) = \mathbb{E}_{\tau \sim p_t(\cdot \mid s, s_I, s_F)}[u_t(s, a \mid \tau)]$.

Exploiting the linearity of Bregman gradients in their first argument and the law of total variance, Propositions B.2 and B.3 prove that this Rao-Blackwellized target preserves the expected gradient and optimum while strictly reducing component-wise gradient variance. For forest-structured dependency DAGs, the target simplifies to a closed-form subtree-weighted rate:

$$\bar{u}_t(s, a \mid s_I, s_F) = \mathbf{1}[a \in \textup{roots}(\alpha(s, s_F))] \cdot \textup{desc}_{\alpha(s, s_F)}(a) \cdot \frac{1}{1 - t}$$

Actions supporting larger remaining subtrees receive proportionally higher rates, encouraging the model to establish structural backbones before peripheral branches, while independent actions ($\textup{desc} = 1$) recover the uniform factorized rate $1/(1-t)$.

**4. Decomposed Rate Head & Parallel Euler Sampling: handling extreme sparsity without losing parallelism**

Even after Rao-Blackwellization, the vast majority of candidate actions at a given graph state have zero target rate. To stabilize training, the model uses a permutation-equivariant DiGress/DeFoG graph transformer backbone augmented with an RBF embedding of the current node count $|V(s)|$, and follows OneFlow by factoring the predicted rate into a sigmoid positivity probability head and an exponential log-rate head: $u_t^\theta(s, a) = h_t^\theta(s, a) \cdot \exp(g_t^\theta(s, a))$. Proposition G.1 proves that training $h_t^\theta$ with binary cross-entropy and $g_t^\theta$ with a masked Bregman loss on positive targets retains exact population consistency with the marginal rate $u_t(s, a)$.

During generation, Euler integration with step size $h$ independently triggers each available action $a$ with probability $h \cdot u_t^\theta(s, a)$ and applies compatible sampled actions together. Because the learned model approximates the marginal rate averaged across all valid trajectories, it assigns positive mass to multiple concurrent actions at once, preserving non-autoregressive parallel generation even when trained on single-action trajectory targets.

### Loss & Training
Denoting the training rate target by $R$ (either $u_t$ or $\bar{u}_t$), the positivity indicator by $Y = \mathbf{1}[R > 0]$, and the magnitude head by $m^\theta = \exp(g_t^\theta(s, a))$, the per-action decomposed loss is:

$$\ell_{\mathrm{dec}}(\theta) = \mathbb{E}\!\left[\operatorname{BCE}(Y, h^\theta) + Y \cdot D(R, m^\theta) \mid t, s, a\right]$$

All instantiations share the same training and sampling pipeline on a single NVIDIA A100 GPU: Adam with a fixed learning rate of $2 \times 10^{-4}$, no weight decay, gradient $L_2$-norm clipping at 1.0, EMA decay of 0.9999, uniform time sampling $t \sim \mathrm{Uniform}(0,1)$, and either linear or DeFoG's `polydec` time schedule. Models train for 5,000 steps on Tree (<1 h), 200,000 steps on QM9 (~8 h) and ZINC (~24 h), and 500,000 steps on MOSES (~48 h), with default Euler budgets of 1,000 steps (Tree) and 500 steps (molecules) and no sampling-time heuristics such as target guidance or time distortion. Node and edge attributes use dedicated feature-edit actions (Strategy B) by default so earlier attribute assignments remain editable throughout generation.

## Key Experimental Results

### Main Results
The authors evaluate Trajectory Matching on rooted tree generation (Tree) and molecular graph generation (QM9, ZINC250K, MOSES), instantiating four distinct molecular action spaces (`BondEdit`, `MolEdit`, `AtomGrow`, `FragGrow`) on the same backbone.

| Dataset / Model | Class | V.U.N. / Val. ↑ | Uniq. ↑ | FCD ↓ | Ratio / NSPDK ↓ | Note |
|------|------|------|------|------|------|------|
| **Tree** - DiGress | Fixed-size Diffusion | 90.0% | 100.0% | — | 1.6 | Ratio metric |
| **Tree** - DeFoG | Fixed-size Flow | 96.5±2.6% | 100.0% | — | **1.6±0.4** | Drops to ~8% validity at 10 steps |
| **Tree** - HSpectre | AR + Diffusion | 100.0% | 100.0% | — | 4.0 | No validity by construction |
| **Tree** - **GrowHierarchy (Ours)** | Variable-size TM | **100.0±0.0%** | **100.0%** | — | 2.5±0.6 | 100% valid across 10–1000 steps |
| **ZINC** - DeFoG | Fixed-size Flow | **99.2±0.1%** | 99.99% | 1.43±0.02 | 0.8±0.1 | NSPDK ($\times 10^3$) |
| **ZINC** - GrIDDD | Variable-size Diffusion | 85.3% | 99.95% | 4.30 | 2.3 | Auxiliary size head |
| **ZINC** - **BondEdit (Ours)** | Fixed-size TM | 98.8±0.1% | 99.98% | 1.41±0.02 | 0.5±0.0 | Factorized DFM instantiation |
| **ZINC** - **AtomGrow (Ours)** | Variable-size TM | 98.2±0.1% | **100.00%** | 1.24±0.03 | 0.6±0.1 | Atom & bond insertion |
| **ZINC** - **FragGrow (Ours)** | Variable-size TM | 98.9±0.0% | **100.00%** | **1.22±0.03** | **0.4±0.0** | Ring fragment actions |
| **MOSES** - DiGress | Fixed-size Diffusion | 85.7% | 100.0% | 1.19 | — | Filters 97.1% |
| **MOSES** - Cometh | Fixed-size Diffusion | 90.5% | 99.9% | 1.27 | — | Filters 99.1% |
| **MOSES** - DeFoG | Fixed-size Flow | 92.8% | 99.9% | 1.95 | — | Filters 98.9% |
| **MOSES** - GraphINVENT | Autoregressive | 96.4% | 99.8% | 1.22 | — | Filters 95.0% |
| **MOSES** - GrIDDD | Variable-size Diffusion | 79.6% | 99.9% | 1.67 | — | Filters 84.7% |
| **MOSES** - **AtomGrow (Ours)** | Variable-size TM | 82.0% | **100.0%** | **0.94** | — | Filters 98.1%, best FCD |
| **MOSES** - **FragGrow (Ours)** | Variable-size TM | **99.2%** | 99.9% | 1.21 | — | Filters **99.3%**, +6.4% Val. |

For zero-shot structured downstream tasks on ZINC, a single frozen `AtomGrow` checkpoint trained with 1 or 2 random root atoms handles both substructure extension and linking directly by setting $s_I$ to the conditioning fragment(s), substantially outperforming `BondEdit` (which requires pre-sampling a target size and freezing the seed):

| Downstream Task (ZINC Zero-Shot) | Evaluation Scope | BondEdit (Baseline) | AtomGrow (Ours) | Gain |
|------|------|------|------|------|
| Substructure Extension (Valid & Connected ↑) | 11 seed substructures (incl. OOD) | 33.8% | **94.6%** | +60.8% |
| Substructure Linking (Valid & Connected ↑) | 6 disjoint fragment pairs | 57.0% | **78.8%** | +21.8% |

### Ablation Study

| Experiment | Config | Key Metrics | Note |
|------|------|------|------|
| Objective Ablation (Tree, GrowHierarchy) | Decomposed Loss (default) | Deg 0.0006 / Spec 0.0072 / Val 100.0% | Slightly stronger than direct Bregman |
| Objective Ablation (Tree, GrowHierarchy) | Direct Bregman Loss | Deg 0.0008 / Spec 0.0085 / Val 100.0% | Confirms objective consistency |
| Trajectory Policy (QM9, AtomGrow) | Random order | Val 98.8% / Uniq 97.0% / FCD 0.096 | Robust under single-trajectory target |
| Trajectory Policy (QM9, AtomGrow) | BFS order | Val 98.9% / Uniq 96.6% / FCD 0.092 | Slightly best FCD |
| Trajectory Policy (QM9, AtomGrow) | DFS order | Val 98.8% / Uniq 96.8% / FCD 0.098 | Comparable to Random |
| Low-Budget Sampling (ZINC, 5 Euler steps) | BondEdit vs. FragGrow | 48% vs. **78%** Validity | Fragment actions reduce required steps |
| Variance Reduction (ZINC, AtomGrow) | Single-trajectory $u_t$ vs. RB $\bar{u}_t$ | ~2× fewer epochs to reach ≥95% Val. | Same final validity (~97–99%), smoother |

### Key Findings
- **Domain-aligned actions pay off most sharply under low step budgets and complex distributions**: `GrowHierarchy` guarantees 100% tree validity even at 10 Euler steps where DeFoG collapses to ~8%. On MOSES, treating ring systems as atomic actions in `FragGrow` raises validity from 92.8% to 99.2%, and at 5 Euler steps on ZINC it outperforms `BondEdit` by roughly 30 percentage points (78% vs. 48%).
- **No performance penalty in the factorized regime**: `BondEdit` matches or betters DeFoG on ZINC FCD (1.41 vs. 1.43) and QM9 FCD (0.085 vs. 0.12) without sampling-time heuristics, empirically validating Theorem 4.4.
- **Valid intermediate states unlock training-free conditional control**: Because `AtomGrow` traverses chemically meaningful partial molecules, starting Euler integration from a partial seed (or two disjoint seeds) at $t \in \{0.2, 0.4, 0.6, 0.8\}$ smoothly controls decoration extent or linker length without fine-tuning.
- **Moderate per-step overhead, offset by stronger inductive bias**: Parallel CPU dataloaders keep loader wait below 1 ms/step on QM9; end-to-end training throughput is 10–14% lower and 500-step sampling throughput is 22–25% lower than DeFoG, yet structured actions permit smaller models and fewer steps (e.g., <1 h vs. ~8 h training on Tree).

## Highlights & Insights
- **Conditioning on full trajectories turns the action vocabulary into a free modeling choice**: Fixing action order in $\tau$ and randomizing only firing times preserves simulation-free training and exact marginal recovery while unlocking variable-size, multi-component, and prerequisite-constrained discrete flows.
- **Dependency DAGs unify parallel and autoregressive discrete generation**: Edgeless DAGs recover factorized DFM, chains recover fixed-order autoregressive supervision, and forests yield closed-form subtree-weighted rates that prioritize structural backbones before leaves.
- **Aligning intermediate flow states with downstream conditioning is a reusable design principle**: Rather than treating intermediate states as arbitrary noise, choosing trajectories that pass through valid partial structures lets a single unconditional model transfer zero-shot to extension and linking—an idea directly transferable to AST code completion, 3D molecular scaffold growth, and hierarchical planning.

## Limitations & Future Work
- **Requires domain-specific action and trajectory engineering outside simple DAGs**: While independent and forest-structured distributions admit linear-time sampling and closed-form Rao-Blackwellized rates, richer action systems (e.g., general cyclic dependencies or bidirectional edits) require custom latent decompositions or alternative conditional paths such as the forest-plus-sink construction; when independent edits already suffice, structured actions offer little gain.
- **Empirical scope is currently limited to 2D graphs**: Evaluation covers synthetic trees and 2D molecular graphs (Tree, QM9, ZINC, MOSES), leaving text, code ASTs, proteins, and 3D molecular conformations for future work; moreover, molecular action spaces do not yet enforce valence constraints by construction.
- **Trajectory distribution $q$ is hand-specified rather than learned**: Jointly learning $q(\tau \mid s_I, s_F)$ (akin to learnable order dynamics in LoFlexMDM) and designing higher-order discrete samplers or conflict-resolution rules for multi-action steps remain open directions.

## Related Work & Insights
- **vs. DeFoG / DiGress (fixed-size factorized graph flows and diffusion)**: Both rely on endpoint conditioning and factorize rates across fixed-size node/edge slots, preventing size-changing or prerequisite-constrained updates. Trajectory Matching strictly subsumes this regime (`BondEdit`) while demonstrating clear gains from fragment actions (`FragGrow`) on MOSES and low-step sampling, at a 10–25% per-step throughput cost.
- **vs. Edit Flows (variable-length sequence flows)**: Edit Flows supports single-token insertions, substitutions, and deletions by lifting sequences into an aligned padded space where rates again factorize component-wise. Appendix F.1 proves Edit Flows is a special case of Trajectory Matching with a latent alignment and uniform ordering, while Trajectory Matching generalizes to multi-component actions and explicit prerequisites.
- **vs. GrIDDD (variable-size graph diffusion)**: GrIDDD bolts an auxiliary size-prediction model onto fixed-size graph diffusion. Trajectory Matching integrates insertions, deletions, and fragment additions directly into one unified CTMC rate model, substantially outperforming GrIDDD on ZINC (98.9% vs. 85.3% validity) and MOSES (99.2% vs. 79.6%).
- **vs. GFlowNets & Autoregressive Graph Models (GraphINVENT, Junction Tree VAE)**: GFlowNets also operate over action DAGs but target reward-proportional sampling via flow-balance losses, whereas autoregressive models handle structured actions only under fixed sequential decoding. Trajectory Matching combines exact data-distribution matching with parallel non-autoregressive sampling.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elevating discrete flow matching from endpoint conditioning to full-trajectory conditioning cleanly unifies factorized DFM, Edit Flows, and prerequisite-constrained structured generation.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Thoroughly evaluated across Tree and three molecular benchmarks (QM9, ZINC, MOSES), four action spaces, zero-shot downstream tasks, and ablations on throughput, step budgets, and variance reduction, though limited to 2D graphs.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous theoretical development (Kolmogorov forward equations, Rao-Blackwell variance reduction, forest-plus-sink paths), clear figures, and candid discussion of trade-offs and overhead.
- Value: ⭐⭐⭐⭐⭐ Substantially broadens the design space of discrete flow matching and offers a practical blueprint for structured discrete domains requiring validity constraints and partial-state conditioning.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Topological Flow Matching](../../ICLR2026/graph_learning/topological_flow_matching.md)
- [\[ICLR 2026\] Bures-Wasserstein Flow Matching for Graph Generation](../../ICLR2026/graph_learning/bures-wasserstein_flow_matching_for_graph_generation.md)
- [\[NeurIPS 2026\] DisRFM: Polar Riemannian Flow Matching for Structure-Preserving Graph Domain Adaptation](../../NeurIPS2026/graph_learning/disrfm_polar_riemannian_flow_matching_for_structure-preserving_graph_domain_adap.md)
- [\[ICLR 2027\] Multi-Attractor GNNs: Set-Valued Expressivity Beyond Unique Equilibria](multi-attractor_gnns_set-valued_expressivity_beyond_unique_equilibria.md)
- [\[ICLR 2027\] Constant-Depth Rational-Weight GNNs and their Connection to Schanuel's Conjecture](constant-depth_rational-weight_gnns_and_their_connection_to_schanuels_conjecture.md)

</div>

<!-- RELATED:END -->
