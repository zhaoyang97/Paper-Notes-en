---
title: "Generating from Discrete Distributions Using Diffusions: Insights from Random Constraint Satisfaction Problems"
description: "Grounding discrete generative modeling in random CSP theory and statistical physics phase transitions, this paper evaluates continuous and masked discrete diffusions for sampling uniform solutions of k-SAT and k-XORSAT. Continuous diffusion systematically outperforms discrete masked diffusion, learned neural denoisers match theoretical Belief Propagation bounds, and topological variable orderings overcome standard dynamical phase transition barriers."
tags: [diffusion-models, discrete-diffusion, random-csp, belief-propagation, phase-transitions, k-sat, xorsat]
date: 2026-10-30
content_hash: f86f808f0e8ff57a
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/learning_theory/generating_from_discrete_distributions_using_diffusions_insights_from_random_con/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/learning_theory/generating_from_discrete_distributions_using_diffusions_insights_from_random_con/) for clean math rendering, diagrams, and cross-venue search.

# Generating from Discrete Distributions Using Diffusions: Insights from Random Constraint Satisfaction Problems

**Conference**: NeurIPS 2026  
**arXiv**: [2603.20589](https://arxiv.org/abs/2603.20589)  
**OpenReview**: [https://openreview.net/forum?id=iGHKaEN77P](https://openreview.net/forum?id=iGHKaEN77P)  
**Area**: Learning Theory  
**Keywords**: discrete generative models, diffusion models, random constraint satisfaction problems, belief propagation, phase transitions  
**Web**: [https://en.papernotes.org/NeurIPS2026/learning_theory/generating_from_discrete_distributions_using_diffusions_insights_from_random_con/](https://en.papernotes.org/NeurIPS2026/learning_theory/generating_from_discrete_distributions_using_diffusions_insights_from_random_con/)  

## TL;DR
Grounding discrete data generation in random CSP theory and statistical physics phase transitions, this paper proves and empirically demonstrates that continuous Gaussian diffusions systematically outperform masked discrete diffusions on discrete solution generation, shows that learned neural denoisers can match ideal belief propagation limits, and establishes that topological variable ordering pushes sampling capacity to optimal dynamical phase transitions.

## Background & Motivation
Generating data from discrete distributions represents a foundational challenge across domains spanning natural language, tabular synthesis, and computational genomics. While denoising diffusions achieved breakthrough success in continuous spaces (image and audio synthesis), an array of discrete diffusion variants has emerged, predominantly categorical masked discrete diffusions (MDM). However, evaluating discrete generative models has suffered from a lack of principled synthetic benchmarks: while several recent works adopted random $k$-satisfiability ($k$-SAT) as a testbed, their experimental configurations and evaluation metrics remain ad-hoc, offering neither an established theoretical ceiling for target accuracy nor guidance on how formula complexity governs generative tractability.

The core tension underlying this confusion lies in intuitive expectation versus high-dimensional geometry: naively, discrete masked diffusions seem better suited to discrete combinatorial spaces because they sidestep the discretization and rounding errors inherent in continuous relaxations. Yet, twenty years of interdisciplinary statistical physics and random constraint satisfaction problem (CSP) theory show that Gibbs measures on sparse graphs undergo profound geometric phase transitions. Under random constraints, the hard absorption states in discrete masked diffusion trigger early correlation shattering and reconstruction phase transitions, causing iterative decoding to fail far earlier than continuous Gaussian relaxation.

This paper tackles this gap by anchoring the benchmarking of diffusion samplers in the rigorous mathematics of random CSPs, specifically random $k$-SAT, $k$-XORSAT, $k$-NAESAT, and hypergraph bicoloring. **Core idea: by establishing uniform solution generation on random CSPs as a principled benchmark, this work proves an exact duality between local belief propagation (BP) and neural network denoisers, explaining why continuous diffusions outperform discrete diffusions and using topological variable ordering to reach theoretical dynamical phase transition thresholds.**

## Method

### Overall Architecture
The core problem is to generate samples from the uniform distribution $\mu_G(\boldsymbol{x}) = \frac{1}{Z_G}\prod_{a \in F}\psi_a(\boldsymbol{x}_{\partial a})$ over satisfying assignments $\boldsymbol{x} \in \{+1, -1\}^N$ of a random CSP instance encoded by a bipartite factor graph $G=(V, F, E)$. The framework systematically studies two diffusion processes—continuous denoising diffusion (DDPM) in $\mathbb{R}^N$ and masked discrete diffusion (MDM) on $\{+1, -1, *\}^N$—paired with two families of $r$-local denoisers: analytic loopy Belief Propagation (BP) message-passing and permutation-equivariant recursive neural networks.

In continuous diffusion, the process proceeds via discrete-time Euler reverse stochastic differential updates, using a denoiser to estimate the posterior mean spin (magnetization $\boldsymbol{m}$) under a Gaussian-tilted Gibbs measure before final hard sign rounding. In masked discrete diffusion, coordinates are sequentially unmasked along a permutation $\sigma$, sampling from the estimated single-variable conditional marginal at each step.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input CSP Factor Graph G<br/>and Noisy/Masked State Y"] --> B["Continuous and Discrete Diffusion Schemes<br/>DDPM Gaussian SDE or MDM Sequential Unmasking"]
    B --> C["Local Denoising Engines<br/>Analytic BP or Equivariant Recursive NN"]
    C --> D["Optimal Cavity Initialization<br/>Population Dynamics on Fixed-Point Distribution Q"]
    D --> E["Topological Variable Scheduling<br/>Reversed-Leaf or Reversed-Degree Ordering"]
    E --> F["Output: Uniform Satisfying Assignment x"]
```

### Key Designs

**1. Unified Duality of Continuous and Discrete Diffusions: Geometry over Discretization**

Prior discrete generation literature widely adopted masked discrete diffusions under the premise that avoiding Euclidean rounding preserves combinatorial fidelity. This paper demonstrates mathematically that both paradigms fundamentally reduce to estimating marginals of tilted probability distributions factorized over the exact same graph $G$:
For continuous diffusion, the reverse update follows:
$$
\boldsymbol{Y}_{\ell+1} = \gamma_\ell \boldsymbol{Y}_\ell + \delta_\ell \boldsymbol{W}\boldsymbol{m}(\boldsymbol{Y}_\ell; t_\ell) + \sqrt{\beta_\ell}\boldsymbol{g}_\ell
$$
where the ideal denoiser $\boldsymbol{m}(\boldsymbol{y}; t)$ is precisely the posterior mean under the tilted measure $\mu_G^{\boldsymbol{y}, t}(\boldsymbol{x}) \propto \prod_{a}\psi_a(\boldsymbol{x}_{\partial a}) \exp(\frac{\sqrt{t}}{1-t}\langle \boldsymbol{y}, \boldsymbol{W}\boldsymbol{x}\rangle)$; in discrete masked diffusion, conditioning on partially revealed coordinates similarly yields a sub-CSP measure on surviving unmasked nodes. Statistical physics reconstruction analysis reveals that hard-clamping revealed variables induces premature correlation decay, resulting in a theoretical reconstruction threshold $\alpha_{\mathrm{mask}}$ strictly below the continuous threshold $\alpha_{\mathrm{diff}}$.

**2. Recursive Permutation-Equivariant Neural Denoisers: Matching BP Limits**

To test whether black-box deep networks can discover optimal physics-based estimators without hardcoded message-passing rules, the authors design a recursive graph neural architecture. For a target variable $i$, the network processes only the $r$-hop neighborhood $\mathsf{B}_G(i, r)$ on the factor graph:
At radius $r=1$, `ClauseMLP` maps literal inputs (noisy real values in continuous diffusion or one-hot vectors in discrete diffusion) and signs into embedding vectors; `WeightMLP` computes normalized clause attention weights $w(a \mid i) = \mathrm{softmax}(s_i(a))$ to form an intermediate local context $\widetilde{h}^{(1)}_i$. For radius $r \ge 2$, `ClauseFF1` and `ClauseFF2` recursively inject the radius-$(r-1)$ variable representations into clause literals, enabling differentiable message propagation. The total parameter count depends solely on clause length $k$ and hidden dimension $d$ ($\approx 329\text{K}$ parameters for $k=4, d=128$), guaranteeing size-agnostic inference across arbitrary $N$.

**3. Optimal Cavity Message Initialization: Overcoming Boundary Distortion**

On finite-radius local subgraphs, standard BP denoisers initialize messages to uniform distributions (zero fields), which introduces severe free-boundary truncation artifacts. The authors formulate a cavity initialization $\mathrm{BP}_{\mathrm{c}}(r)$ derived via population dynamics: initial messages are sampled i.i.d. from the asymptotic root marginal distribution $Q(h)$ of the free-boundary Gibbs measure on the limiting infinite Poisson tree.
Theorem 1 proves that under local weak convergence for any clause density below the condensation phase transition $\alpha \in [0, \alpha_{\mathrm{c}})$, the cavity-initialized denoiser minimizes the mean-squared-error score matching objective over the entire class of $r$-local estimators in the large-system limit:
$$
\mathbb{E}\left\{\left(x_I - \hat{m}_{\mathrm{BP}_{\mathrm{c}}(r)}(\boldsymbol{Y}_{\mathsf{B}_G(I, r)})\right)^2\right\} \le \inf_{\hat{m}(\cdot)}\mathbb{E}\left\{\left(x_I - \hat{m}(\boldsymbol{Y}_{\mathsf{B}_G(I, r)})\right)^2\right\} + o_N(1)
$$
Empirically, this matches or exceeds warm-started non-local BP denoisers at small radii ($r=1, 2$).

**4. Topological Reversed-Leaf and Reversed-Degree Variable Ordering: Pushing Phase Transitions**

Standard diffusion models perturb or unmask variables symmetrically or in uniformly random order. This paper proves a negative result: confidence-based decoding heuristics popular in language generation cannot outperform purely random ordering on symmetric CSPs like XORSAT (Proposition 3.1). Instead, the authors introduce topological ordering based on hypergraph 2-core decomposition:
- **Reversed-Leaf Ordering**: For $k$-XORSAT, recursively strip degree-1 variable nodes and their incident clauses; variables are then decoded in the exact reverse sequence of elimination. Theorem 2 proves that whenever leaf removal successfully reduces the formula to an empty graph, discrete diffusion with BP generates exact satisfying solutions with probability 1 as $N \to \infty$, pushing the algorithmic threshold from $\alpha_{\mathrm{mask}}(k)$ all the way to the dynamical phase transition $\alpha_{\mathrm{d}}(k)$.
- **Reversed-Degree Scheduling**: In continuous diffusion, a non-uniform diagonal noise matrix $\boldsymbol{W}$ with entries $W_{ii} = 1 + c_0(S_i - \bar{S})/\mathrm{std}(S)$ injects stronger signal early to variables that are deeply constrained in the core. For $k$-SAT, dynamic reverse minimum-degree ordering ($\mathrm{deg}_{\min}(i; \ell)$ computed over unsatisfied clauses) similarly achieves dramatic performance gains on NP-complete instances.

### Loss & Training
The neural denoisers are trained via empirical risk minimization on synthetic instance-solution pairs:
- Continuous diffusion minimizes mean squared error: $\mathcal{L}_{\mathrm{cont}}(\boldsymbol{x}, f) = (x_i - \tanh(f(\boldsymbol{Y}_{\mathsf{B}_G(i, r)}; \boldsymbol{\theta})/2))^2$.
- Discrete diffusion minimizes cross-entropy: $\mathcal{L}_{\mathrm{disc}}(x, f) = -x f/2 + \log\cosh(f/2)$.
To avoid vanishing gradients caused by parity symmetry in discrete $k$-XORSAT, a curriculum strategy trains on biased solutions (free variables fixed to $+1$) for the first 50% of epochs before fine-tuning on uniform solutions; $k$-SAT models are trained on planted solutions and transfer zero-shot to random test formulas without degradation.

## Key Experimental Results

### Main Results
All models are evaluated on generating valid solutions across 500 randomly generated formulas per density $\alpha$, measuring strict Success Rate (the exact probability of satisfying 100% of clauses).

The table below contrasts the theoretical phase transition thresholds for continuous versus discrete diffusions across different CSP families at $k=4$:

| CSP Family ($k=4$) | Discrete Masking Threshold $\alpha_{\mathrm{mask}}$ | Continuous Diffusion Threshold $\alpha_{\mathrm{diff}}$ | Dynamical Phase Transition $\alpha_{\mathrm{d}}$ | Observed Experimental Behavior |
|---|---|---|---|---|
| **4-XORSAT** | 0.5625 | 0.6320 | 0.7723 | Continuous diffusion frontier shifts rightward, beating discrete masking |
| **4-SAT** | 8.05 | > 8.05 | 9.38 | Continuous diffusion curve strictly envelopes discrete diffusion |
| **4-NAE-SAT** | Lower than continuous | Higher than discrete | ~ 2.1 | Continuous diffusion achieves substantially higher success rate across all $r$ |
| **4-Hypergraph Bicoloring** | Lower than continuous | Higher than discrete | ~ 1.05 | Continuous diffusion dominates with stable monotonic convergence in $r$ |

The table below details the theoretical thresholds across varying clause degrees $k$ for $k$-XORSAT (from Table 1 in the paper):

| $k$ (Clause Size) | Random Discrete Masking Threshold $\alpha_{\mathrm{mask}}$ | Isotropic Continuous Diffusion Threshold $\alpha_{\mathrm{diff}}$ | Dynamical Phase Transition $\alpha_{\mathrm{d}}$ (Reversed-Leaf Limit) |
|---|---|---|---|
| 3 | 0.666667 | 0.736 | 0.818469 |
| 4 | 0.562500 | 0.632 | 0.772280 |
| 5 | 0.474074 | 0.531 | 0.701780 |
| 6 | 0.406901 | 0.511 | 0.637081 |
| 8 | 0.315203 | 0.384 | 0.534997 |
| 10 | 0.256578 | 0.350 | 0.461197 |

### Ablation Study
The paper conducts extensive ablations dissecting diffusion space, denoiser family, initialization schemes, and variable orderings:

| Configuration ($N=300, 4\text{-SAT}$) | Mechanism | Key Metric & Performance | Relative Comparison |
|---|---|---|---|
| **Continuous Gaussian + NN Denoiser** ($r=3$) | Euler SDE, MSE score matching | ~90% success rate at high density $\alpha=8.0$ | Virtually identical to analytic BP denoiser curve |
| **Discrete Masked + NN Denoiser** ($r=3$) | Autoregressive unmasking | Success rate collapses to 0% at $\alpha=7.5$ | Severely underperforms continuous diffusion, matching $\alpha_{\mathrm{mask}}$ |
| **BP Zero Initialization** ($r=1, 2$) | Uniform prior messages | Underfits local marginals, failing early at $\alpha=7.0$ | Baseline local heuristic |
| **BP Cavity Initialization** ($\mathrm{BP}_{\mathrm{c}}$, $r=1, 2$) | Asymptotic tree law $Q$ initialization | Boosts success rate substantially at low radii | Provably matches minimal MSE score matching bound |
| **Random Ordering** ($4\text{-XORSAT}, r=300$) | Uniform random coordinate unmasking | Drops sharply to 0% at $\alpha \approx 0.56$ | Strictly bounded by theoretical $\alpha_{\mathrm{mask}}$ |
| **Reversed-Leaf Ordering** ($4\text{-XORSAT}, r=300$) | Topological 2-core pruning reversal | Success rate extends all the way to $\alpha_{\mathrm{d}} \approx 0.772$ | Eliminates ordering bottleneck, reaching optimal limit |
| **Dynamic Reverse-Min-Degree** ($4\text{-SAT}$) | Priority to highest-constrained unassigned literals | Doubles success rate at dense regimes on $N=1000$ | Demonstrates power of topological priors on NP-complete instances |

### Key Findings
1. **Systematic Dominance of Continuous Diffusions**: Across all problem sizes ($N=50$ to $5000$), locality radii ($r \in \{2, 3, 6, 9\}$), and denoiser implementations (BP vs. learned NN), continuous diffusion consistently outperforms masked discrete diffusion. This refutes the conventional assumption that discrete spaces necessitate discrete state transitions.
2. **Learned Networks Match Theoretical BP Bounds**: Parameterized recursive networks trained on synthetic instances accurately match the performance of exact physics-derived Belief Propagation, demonstrating that gradient descent can recover optimal message-passing estimators under structural equivariance.
3. **Failure of Confidence-Based Decoding vs. Triumph of Core Topology**: Heuristic confidence-based unmasking fails to provide any advantage over random ordering on symmetric CSPs (proven in Proposition 3.1). In contrast, graph-theoretic core decomposition (reversed-leaf) elevates the operational threshold from the low reconstruction boundary $\alpha_{\mathrm{mask}}$ directly to the fundamental clustering boundary $\alpha_{\mathrm{d}}$.
4. **Uniformity of Generated Solutions**: Information-theoretic KL divergence evaluations demonstrate that the empirical negative log-likelihood of sampled solutions closely tracks the theoretical free energy bound $\phi(\alpha) = \log 2 + \alpha \log(1-2^{-k})$ and concentrates as $N$ grows, confirming that the sampler uniformly covers the solution manifold rather than collapsing into isolated modes.

## Highlights & Insights
- **Grounding Generative Benchmarks in Exact Physics**: Provides the discrete generative modeling community with a mathematically rigorous testbed with known structural phase transitions and analytic score bounds, eliminating ambiguities common in natural language or tabular benchmarks.
- **Continuous Latents Smooth Combinatorial Landscapes**: Continuous Gaussian noise establishes smooth energy interpolation paths between discrete hypercube vertices, allowing gradient-like diffusion trajectories to circumvent the sharp barriers of combinatorial constraints.
- **Topological Inversion as Optimal Decoding**: Connects hypergraph peeling algorithms directly to reverse diffusion schedules, establishing a formal principle for variable scheduling that can inspire structured non-autoregressive decoding in language and graph modeling.

## Limitations & Future Work
- **Computational Scaling of Local Radii**: Achieving near-100% success on dense formulas requires scaling the locality radius $r$ and diffusion steps $L=500$, which increases message-passing depth and inference latency.
- **Exact Optimality Gap on General $k$-SAT**: While reversed-leaf ordering is proven optimal for linear-algebraic CSPs ($k$-XORSAT), general $k$-SAT lacks single-clause unique invertibility, leaving dynamic degree ordering as a heuristic without a closed theoretical proof.
- **Real-World Non-Tree Topologies**: Random CSPs benefit from locally tree-like factor graphs with vanishing short cycles; extending these cavity insights to real-world tabular data and dense Transformer architectures remains an open frontier.

## Related Work & Insights
- **vs. Austin et al. (D3PM / Discrete Diffusion)**: While D3PM emphasized constructing Markov chains on discrete spaces to preserve categorical boundaries, this work proves that discrete masking induces severe correlation bottlenecks in constraint satisfaction compared to continuous diffusion.
- **vs. Ghio et al. / Montanari et al. (Spin Glass Localization)**: Extends prior asymptotic physics analyses of algorithmic stochastic localization on spin glasses to end-to-end deep neural network implementations, bridging analytic algorithms and empirical deep learning.
- **vs. Mask-Predict / Non-Autoregressive Generation**: Demonstrates that model-confidence ordering is mathematically unhelpful under parity constraints, suggesting that future discrete generative decoders should prioritize structural degree constraints over local output logits.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes a rigorous statistical physics and phase transition foundation for evaluating discrete diffusion models on combinatorial solution spaces.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluations across four CSP families ($k$-SAT, $k$-XORSAT, $k$-NAESAT, bicoloring), problem sizes up to $N=5000$, and multiple locality radii.
- Writing Quality: ⭐⭐⭐⭐⭐ Lucid theoretical derivations, clear mapping between theorems and empirical phenomena, and compelling counter-intuitive insights.
- Value: ⭐⭐⭐⭐⭐ Delivers critical structural guidelines for designing discrete diffusion architectures, variable schedules, and evaluation benchmarks.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Computational Bottlenecks for Denoising Diffusions](../../ICLR2026/learning_theory/computational_bottlenecks_for_denoising_diffusions.md)
- [\[NeurIPS 2026\] Constraint-Aware Influence Estimation in Deep Constrained Learning](https://en.papernotes.org/NeurIPS2026/learning_theory/constraint_aware_influence_estimation_in_deep_constrained_learning/)
- [\[NeurIPS 2026\] Learning Distributions from Multiple Data Providers](https://en.papernotes.org/NeurIPS2026/learning_theory/learning_distributions_from_multiple_data_providers/)
- [\[NeurIPS 2026\] Exact Topological Compliance: Generating Persistence-Equivalent Graphs](https://en.papernotes.org/NeurIPS2026/learning_theory/exact_topological_compliance_generating_persistence_equivalent_graphs/)
- [\[NeurIPS 2026\] Ambient Discrete Diffusion: Using the Wrong Data at the Right Time for Data Efficient Learning](https://en.papernotes.org/NeurIPS2026/learning_theory/ambient_discrete_diffusion_using_the_wrong_data_at_the_right_time_for_data_/)

</div>

<!-- RELATED:END -->
