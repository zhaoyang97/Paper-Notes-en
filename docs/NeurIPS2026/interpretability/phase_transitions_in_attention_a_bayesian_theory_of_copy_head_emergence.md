---
title: >-
  [Paper Note] Phase Transitions in Attention: A Bayesian Theory of Copy Head Emergence
description: >-
  [NeurIPS 2026][Others][Attention Mechanism] A Bayesian field-theoretic framework reducing single-layer attention feature learning to order parameters, proving a first-order phase transition in softmax attention versus a second-order transition and crossover in linear attention.
tags:
  - NeurIPS 2026
  - Others
  - Attention Mechanism
  - Induction Heads
  - Phase Transition
date: 2026-10-31
content_hash: 260612058phase01
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/interpretability/phase_transitions_in_attention_a_bayesian_theory_of_copy_head_emergence/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/interpretability/phase_transitions_in_attention_a_bayesian_theory_of_copy_head_emergence/) for clean math rendering, diagrams, and cross-venue search.

# Phase Transitions in Attention: A Bayesian Theory of Copy Head Emergence

**Conference**: NeurIPS 2026  
**arXiv**: [2606.12058](https://arxiv.org/abs/2606.12058)  
**OpenReview**: [https://openreview.net/forum?id=vB716nAsNr](https://openreview.net/forum?id=vB716nAsNr)  
**Paper**: [https://arxiv.org/abs/2606.12058](https://arxiv.org/abs/2606.12058)  
**Area**: Others  
**Keywords**: Attention Mechanism, Induction Heads, Phase Transitions, Bayesian Feature Learning, Interpretability  
**Web**: [https://en.papernotes.org/NeurIPS2026/interpretability/phase_transitions_in_attention_a_bayesian_theory_of_copy_head_emergence/](https://en.papernotes.org/NeurIPS2026/interpretability/phase_transitions_in_attention_a_bayesian_theory_of_copy_head_emergence/)  

## TL;DR
This paper develops a statistical field theory of Bayesian feature learning in attention networks that reduces the attention posterior to a low-dimensional order parameter space, demonstrating from first principles that softmax attention undergoes a first-order phase transition leading to copy head emergence, while linear attention exhibits a second-order phase transition followed by a smooth crossover.

## Background & Motivation
In-context learning (ICL) represents a foundational capability of modern large language models (LLMs) and autonomous agents, allowing them to rapidly adapt to unfamiliar tasks at inference time without gradient updates. Mechanistic interpretability studies have shown that ICL capabilities are intimately tied to the formation of specialized circuits known as induction heads. Empirically, the acquisition of induction heads and downstream in-context reasoning during pretraining has been observed to occur abruptly, characterized by sharp drops in validation loss. However, whether this phenomenon represents an intrinsic physical phase transition or an evaluation metric artifact remains hotly debated. If capabilities truly emerge discontinuously without precursor signals, model transitions across safety risk tiers could occur without warning, posing fundamental challenges to risk governance and capability monitoring.

At the circuit level, the foundational component of an induction head is its first-layer copy subcircuit, which attends back to the previous occurrence of a token. Existing theoretical inquiries into this mechanism face significant limitations: infinite-width limits such as the Neural Network Gaussian Process (NNGP) or Neural Tangent Kernel (NTK) operate in the lazy training regime where attention matrices remain frozen, failing to describe data-driven feature learning; conversely, dynamical analyses of simplified linear transformers typically deliver asymptotic runtime bounds that cannot distinguish genuine thermodynamic singularities from smooth crossovers, nor do they elucidate why non-linear softmax attention behaves so differently from linear attention.

This paper tackles the challenge by synthesizing Landau phase transition theory from statistical physics with Bayesian field-theoretic inference. By marginalizing over microscopic weight degrees of freedom in the infinite model dimension limit, the authors construct an effective field action over macroscopic attention patterns. **Core idea: formulate attention feature learning as Bayesian field inference, project the high-dimensional attention posterior onto a two-dimensional order parameter space of uniform pooling versus shift-by-one copying via permutation symmetry, and prove from first principles that softmax row normalization creates competing minima inducing a discontinuous first-order phase transition, whereas linear attention follows a continuous second-order symmetry breaking and smooth crossover.**

## Method

### Overall Architecture
The framework investigates a minimal, self-contained synthetic copy task capturing the essence of induction head formation. The input sequences consist of length-$L$ tokens independently and identically drawn from a vocabulary of size $V$, represented as one-hot vectors $x_j^a \in \{0, 1\}^V$ ($1 \le a \le L$). The target labels require shifting each token to reproduce its previous neighbor under periodic boundary conditions: $y_i^a(x) = x_i^{a-1}$. A single-layer, single-head attention network receives token embeddings and positional encodings, parameterizing the interaction through fused key-query weights $W^G = W^{Q\top} W^K$ and readout weights $W^O$. Mathematically, this setup constitutes a teacher-student model with an optimal ground-truth copy pattern $G^*_{ab} = \delta^{a-1, b}$.

The analytical derivation proceeds across three modular stages: first, applying $\mu\text{P}$ parameter scaling and the equivalent-kernel (EK) approximation, the microscopic weights (embeddings, position encodings, key-query projections, and output matrices) are integrated out analytically to obtain the effective negative log-posterior action $\mathcal{S}(G)$ over attention configurations; second, exploiting the cyclic permutation equivariance of the data distribution, the infinite-dimensional attention matrix space is projected without information loss onto a two-dimensional order parameter subspace representing uniform context pooling versus shift-by-one copying; finally, the pushforward measure under the respective attention activation map (linear vs. softmax) is evaluated to determine the effective potential landscape topology and phase boundaries.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    In["Input sequence x and copy target y<br/>Single-layer self-attention network"] --> D1["Bayesian feature learning & posterior action<br/>Marginalize microscopic weights into effective action"]
    D1 --> D2["Symmetry group representation & order parameters<br/>Reduce to pooling c1 and copy cG subspace"]
    D2 --> D3["Activation pushforward & transition classification<br/>Linear 2nd-order transition vs. Softmax 1st-order jump"]
    D3 --> Out["Theoretical predictions & empirical validation<br/>Adam/SGLD phase boundaries and predictability"]
```

### Key Designs

**1. Bayesian feature learning & posterior action: transforming discrete weight learning into a continuous attention field action**

To circumvent the non-convex optimization barriers of gradient descent trajectories, this design abstracts the learning process into a data-conditioned Bayesian posterior. In the infinite model dimension limit $d_{\text{model}} \to \infty$, token embeddings $h_{\alpha}^a$ conditioned on input covariance $C^{(xx)}$ concentrate into zero-mean Gaussian processes. Marginalizing out the fused key-query projection matrix $W^G$ equips the pre-activation attention scores with a continuous Gaussian prior governed by the NNGP kernel. Integrating out the linear readout weights $W^O$ under Gaussian observation noise yields the closed-form negative log-posterior action $\mathcal{S}(G)$:

$$\mathcal{S}(G) = \frac{1}{2} y^\top \left[ g_O G^\top C^{(xx)} G + \sigma^2 I \right]^{-1} y + \frac{1}{2} G \left[ \frac{g_W}{L^2} C^{(xx)} C^{(xx)} \right]^{-1} G + \text{Tr-log terms}$$

This action cleanly formalizes the thermodynamic tension between the data-fitting term (first two components) and the network prior regularization term (last two components). In the asymptotic scaling limit $\chi L \gg 1$, the posterior distribution exponentially concentrates around the global minima of $\mathcal{S}(G)$, establishing that maximum a-posteriori (MAP) configurations dictate macroscopic attention behavior.

**2. Symmetry group representation & order parameters: dimensional reduction to uniform pooling and shift-by-one copying**

Direct functional optimization over the $L \times L$ matrix degrees of freedom is intractable. Recognizing that the cyclic token permutation symmetry isolates two irreducible representations of the symmetric group, the attention matrix is parameterized via a normalized orthogonal two-mode ansatz:

$$G = \hat{c}_1 \frac{\mathbf{1}_L}{L} + \hat{c}_G \frac{G^*}{\sqrt{L}}$$

where $\mathbf{1}_L$ is the all-ones matrix and $G^*_{ab} = \delta^{a-1, b}$ is the true copy operator. The scalar coordinates $(\hat{c}_1, \hat{c}_G)$ act as low-dimensional collective order parameters: $\hat{c}_1$ quantifies uniform context pooling (learning in-context unigram frequencies), whereas $\hat{c}_G$ quantifies selective attention to the predecessor token (learning in-context bigram statistics). By constructing an adapted discrete Fourier basis over sequence positions and vocabulary dimensions, the high-dimensional operator inverses are resolved in closed form via the Sherman-Morrison formula, yielding an exact scalar action landscape over $(\hat{c}_1, \hat{c}_G)$.

**3. Activation pushforward & transition classification: row-wise non-linearity dictates first-order discontinuity vs. smooth crossover**

Under linear attention, the reduced action exhibits an exact diagonal sign symmetry $(\hat{c}_1, \hat{c}_G) \to (-\hat{c}_1, -\hat{c}_G)$. When the training dataset size $P$ surpasses the first critical threshold $P^*_{\hat{c}_1} \sim V^2$, the curvature at the origin vanishes, triggering a continuous second-order phase transition into the uniform pooling phase. As $P$ further increases toward $P^*_{\hat{c}_G} \sim L^{3/2} V^{1/2}$, the already broken symmetry prevents any secondary thermodynamic singularity; instead, the attention pattern smoothly crosses over into the copy phase via an avoided phase transition.

Conversely, softmax attention imposes an intrinsic row-wise normalization constraint, eliminating the uniform offset degree of freedom and fixing $\hat{a}_1 = 1 - \hat{a}_G / \sqrt{L}$ at the saddle point. Computing the pushforward density under the softmax mapping introduces logarithmic barrier terms, generating the non-linear effective action:

$$\mathcal{S}_{\text{softmax}}(\hat{a}_G) = \frac{\chi L}{2} \left[ \frac{1}{\bar{g}_W} \ln^2\left(\frac{1+\sqrt{L}\hat{a}_G}{1-\hat{a}_G/\sqrt{L}}\right) - \frac{P}{\bar{\sigma}^2 L} \frac{V-1}{V} \frac{(\hat{a}_G + 1/\sqrt{L})^2 \bar{g}_O}{(\hat{a}_G^2 + 1)\bar{g}_O + \frac{\bar{\sigma}^2 L}{P}V} \right]$$

This potential landscape features two competing local minima (a weak-copy metastable state and a strong-copy global state). At the critical dataset size $P^*_{\hat{a}_G} \sim L \ln^2(L)$, both minima achieve equal energy, and the global optimizer jumps discontinuously, manifesting an abrupt first-order phase transition without precursor fluctuations. Furthermore, softmax attention reduces the sample complexity required for copying by an asymptotic factor of $O(\sqrt{LV})$ relative to linear attention.

### Loss & Training
The objective minimized during empirical validation is the standard mean squared error (MSE) across sequence tokens: $\mathcal{L}(\Theta) = \frac{1}{2} \sum_{\alpha=1}^P \| f_\alpha(\Theta) - y_\alpha \|_2^2$. To rigorously test whether empirical optimization tracks the derived theoretical MAP solutions, the experimental protocol uses a two-stage training procedure:
1. **Adam Warmup & Local Minima Filtering**: Models are initially trained with Adam for 2,000 warmup epochs (learning rate $10^{-5}$, with a 10% step linear warmup for softmax models) and early stopping (patience=100). Because the linear attention optimization landscape contains suboptimal local minima, 10 seeds are trained per condition, and converged trajectories reaching the global loss basin are tracked (for softmax models, 100% of seeds converge directly to the global optimum).
2. **Stochastic Gradient Langevin Dynamics (SGLD)**: Warm-started from the Adam checkpoints, networks undergo Langevin sampling (learning rate $5 \times 10^{-10}$, observation noise $\sigma^2 = 30$, batch size 1,000) for up to 15,000 epochs, ensuring ergodic sampling from the true Bayesian posterior measure.

## Key Experimental Results

### Main Results
The theoretical framework was evaluated against empirical training across varying training dataset sizes $P$ on the synthetic copy task (baseline setup: sequence length $L=25$, vocabulary size $V=5$, model dimension $d_{\text{model}} = 10,000$, noise parameter $\sigma^2=30, \chi=30$). Analytical predictions quantitatively match the empirical solutions across all stages:

| Attention Mechanism | Critical Threshold $P^*$ Scaling | Observed Empirical Threshold $P$ | Transition Type & Physics | Loss Trajectory Profile | Emergence Predictability |
|---|---|---|---|---|---|
| Linear Attention | $P^*_{\hat{c}_1} \sim V^2$ (to pooling)<br/>$P^*_{\hat{c}_G} \sim L^{3/2} V^{1/2}$ (to copying) | $P \approx 23$ (1st transition)<br/>$P \approx 322$ (crossover scale) | 2nd-order transition + smooth crossover | Rapid continuous drop $\to$ plateau $\to$ slow decay | High (diverging order-parameter fluctuations) |
| Softmax Attention | $P^*_{\hat{a}_G} \sim L \ln^2(L)$ | $P \approx 300$ | 1st-order phase transition | Discontinuous cliff-like drop | Low (metastable coexistence without precursors) |

### Ablation Study
To confirm the completeness of the two-parameter reduction and test the phase diagram boundaries against problem dimensions $(L, V)$, extensive ablation and projection coverage audits were conducted:

| Experimental Setting | Sweep Conditions | Subspace Coverage (Cosine Sim / Norm Ratio) | Phase Boundary Agreement | Key Observation & Takeaway |
|---|---|---|---|---|
| Softmax Attention Full Sweep | $P \in [1, 800], L=25, V=5$ | $> 99.8\%$ (Adam & SGLD overlap) | Relative error $< 2\%$ | The single order parameter $\hat{a}_G$ exhaustively captures learned attention |
| Linear Attention (Pure Phases) | $P \le 100$ or $P \ge 600$ | $> 98.5\%$ | Relative error $< 3\%$ | $(\hat{c}_1, \hat{c}_G)$ span nearly 100% of empirical attention norm |
| Linear Attention (Crossover Regime) | $300 \le P \le 600$ (SGLD) | $82.4\% \sim 91.0\%$ | Matches theory centerline | Softening of effective potential induces transient high-dimensional fluctuations |
| Sequence Length Scaling | $L \in [10, 60]$, fixed $V=5$ | Consistently $> 95\%$ | Follows $L^{3/2}$ and $L\ln^2 L$ curves | Validates the derived sample complexity bounds across sequence lengths |
| Vocabulary Size Scaling | $V \in [2, 12]$, fixed $L=25$ | Consistently $> 95\%$ | Follows $V^2$ and $V^{1/2}$ curves | Larger vocabularies delay the initial symmetry breaking into unigram pooling |

### Key Findings
- **Attention Activation Governs Transition Order**: Softmax row-wise competition breaks continuous relaxation pathways, generating a non-convex landscape with dual competing minima that produce a sudden jump; linear attention displays continuous potential shifts and gradual crossover.
- **Superior Sample Complexity in Softmax Transformers**: Softmax attention establishes a functional copy subcircuit with sample complexity $O(L \ln^2 L)$, saving an asymptotic factor of $O(\sqrt{LV})$ over linear attention's $O(L^{3/2} V^{1/2})$, explaining the efficiency of softmax mechanisms in language modeling.
- **Intrinsic Predictability Limits of Emergence**: In softmax attention, because the pre-transition state remains a local minimum until the moment the global minimum switches, observable loss and attention statistics provide no early warning before the transition; in linear attention, second-order symmetry breaking produces diverging fluctuations that can be detected beforehand.

## Highlights & Insights
- **Lossless Projection via Task Symmetries**: By identifying irreducible representations under permutation symmetry, an infinite-dimensional field theory over $L \times L$ attention matrices is reduced to an analytically solvable two-dimensional action landscape.
- **Field-Theoretic Resolution of Avoided Phase Transitions**: A coupled two-scalar toy model demonstrates why linear attention exhibits only one true thermodynamic phase transition: once the initial symmetry is broken, the secondary copy component is explicitly sourced by the existing condensate rather than an independent singularity.
- **Bridging Bayesian Posteriors and Gradient Flow**: In the scaling limit with weight decay, gradient flow trajectories converge directly to the minima of the negative log-posterior action, reconciling Bayesian statistical mechanics with empirical deep learning optimization.

## Limitations & Future Work
- **Restriction to Single-Layer Copy Subcircuits**: While the copy operation represents the foundational core of induction heads, the model does not yet include causal masking or multi-layer interactions required to study the second-layer prefix-matching head.
- **Uniform I.I.D. Data Assumption**: The synthetic task assumes uniformly distributed tokens, whereas real-world natural language features non-trivial Markovian transitions, burstiness, and power-law distributions that could shift critical thresholds.
- **Infinite-Dimension and Equivalent-Kernel Approximations**: The derivations rely on $d_{\text{model}} \to \infty$ and strong regularization regimes; exploring finite-width corrections and small regularization dynamics remains an important theoretical frontier.

## Related Work & Insights
- **vs. Lazy Training & NTK (Hron et al., Lavie et al.)**: Infinite-width kernel limits freeze attention patterns and eliminate feature learning; this paper establishes a non-Gaussian field theory that explicitly models the data-driven evolution of attention matrices.
- **vs. Emergence as an Evaluation Mirage (Schaeffer et al.)**: Rather than attributing sudden capability jumps to non-linear evaluation metrics, this work proves from first principles that the underlying physical potential of softmax attention undergoes a true first-order thermodynamic phase transition under quadratic loss.
- **vs. Markov Transformer Dynamics (Edelman et al., Musat et al.)**: Prior works identified three learning stages (no context $\to$ unigram pooling $\to$ bigram copying) empirically or via asymptotic runtimes; this work establishes the statistical mechanics underlying these stages, proving that linear attention undergoes a second-order transition and crossover while softmax undergoes a direct first-order jump.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant integration of Landau phase transition theory and Bayesian field inference applied to transformer circuit emergence.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous alignment across theoretical MAP predictions, SGLD equilibrium sampling, and Adam empirical trajectories.
- Writing Quality: ⭐⭐⭐⭐⭐ Lucid narrative structure, seamless conceptual progression from statistical mechanics to deep learning, and exhaustive mathematical appendices.
- Value: ⭐⭐⭐⭐⭐ Delivers fundamental theoretical clarity on the predictability and mechanistic origins of emergent capabilities in attention architectures.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] From Density Matrices to Phase Transitions in Deep Learning: Spectral Early Warnings and Interpretability](https://en.papernotes.org/NeurIPS2026/interpretability/from_density_matrices_to_phase_transitions_in_deep_learning_spectral_early_warni/)
- [\[NeurIPS 2026\] Positional versus Symbolic Attention Heads: Learning Dynamics, RoPE Geometry, and Length Generalization](https://en.papernotes.org/NeurIPS2026/interpretability/positional_versus_symbolic_attention_heads_learning_dynamics_rope_geometry_and_l/)
- [\[ICLR 2026\] Localizing Task Recognition and Task Learning in In-Context Learning via Attention Head Analysis](../../ICLR2026/interpretability/localizing_task_recognition_and_task_learning_in_in-context_learning_via_attenti.md)
- [\[ICML 2026\] Where Computation Lives Inside TabPFN: Causal Localisation of Attention Head Function](../../ICML2026/interpretability/where_computation_lives_inside_tabpfn_causal_localisation_of_attention_head_func.md)
- [\[ICLR 2026\] An Information-Theoretic Parameter-Free Bayesian Framework for Probing Labeled Dependency Trees from Attention Score](../../ICLR2026/interpretability/an_information-theoretic_parameter-free_bayesian_framework_for_probing_labeled_d.md)

</div>

<!-- RELATED:END -->
