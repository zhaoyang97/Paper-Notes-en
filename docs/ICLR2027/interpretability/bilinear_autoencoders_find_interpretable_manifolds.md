---
title: >-
  [Paper Note] Bilinear autoencoders find interpretable manifolds
description: >-
  [ICLR 2027][Interpretability][Bilinear Autoencoder] Bilinear autoencoders decompose neural activations into low-rank quadratic latents with closed-form spectral geometry, capturing multi-dimensional concept manifolds with lower reconstruction error than linear SAEs.
tags:
  - ICLR 2027
  - Interpretability
  - Bilinear Autoencoder
  - Mechanistic Interpretability
  - Concept Manifolds
date: 2026-12-19
content_hash: 6d4ae718c425180a
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/interpretability/bilinear_autoencoders_find_interpretable_manifolds/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/interpretability/bilinear_autoencoders_find_interpretable_manifolds/) for clean math rendering, diagrams, and cross-venue search.

# Bilinear autoencoders find interpretable manifolds

**Conference**: ICLR 2027  
**arXiv**: [2605.08891](https://arxiv.org/abs/2605.08891)  
**OpenReview**: [https://openreview.net/forum?id=8DjmmLUDAy](https://openreview.net/forum?id=8DjmmLUDAy)  
**Code**: [https://github.com/tdooms/bae](https://github.com/tdooms/bae)  
**Area**: Interpretability  
**Keywords**: Bilinear Autoencoder, Mechanistic Interpretability, Concept Manifolds, Quadratic Representation Hypothesis, Dictionary Learning  
**Web**: [https://en.papernotes.org/ICLR2027/interpretability/bilinear_autoencoders_find_interpretable_manifolds/](https://en.papernotes.org/ICLR2027/interpretability/bilinear_autoencoders_find_interpretable_manifolds/)  

## TL;DR
This paper introduces bilinear autoencoders that learn low-rank quadratic latents in the lifted product space of activations, enabling unsupervised discovery of multi-dimensional interpretable concept manifolds directly from weight eigendecomposition while systematically reducing reconstruction error over linear sparse autoencoders.

## Background & Motivation
Sparse autoencoders (SAEs) have become the default tool in mechanistic interpretability for decomposing neural activations into monosemantic bases. They operationalize the linear representation hypothesis, modeling concepts as 1D directions whose receptive fields are directed half-spaces. Yet mounting empirical evidence shows that salient concepts in large language models—such as numerical years, semantic clusters, and smooth semantic interpolations—often inhabit multi-dimensional manifolds. Because summing linear atoms merely yields another reoriented half-space, linear SAEs can only tile manifolds with fragmented atoms (triggering feature splitting and absorption), leaving each latent's meaning context-dependent and forcing researchers to rely on input-dependent, post-hoc co-activation analysis to reconstruct the underlying geometry.

Simply replacing the linear encoder with an arbitrary nonlinear network does not resolve this impasse, because unbounded expressivity collapses to trivial solutions and severs the analytical link between learned geometry and model parameters. Without weight-space tractability, one cannot analyze feature composition without running data through the network, nor define an input-independent description length for the learned feature class. Interpretability therefore needs nonlinear primitives that are individually simple yet compose within a closed, analytically transparent algebraic family.

Polynomials—specifically quadratics—offer exactly this bridge: they are nonlinear in input activations $\mathbf{x}$ while remaining strictly linear in weight space and in the lifted product space $X = \mathbf{x}\mathbf{x}^\top$. **Core idea: generalize sparse autoencoders into bilinear autoencoders built from ungated GLUs, using structured sparsity priors on a mixing matrix to learn low-rank quadratic latents whose receptive fields form analytically inspectable quadric manifolds.**

## Method

### Overall Architecture
A bilinear autoencoder takes an activation vector $\mathbf{x} \in \mathbb{R}^d$, implicitly lifts it into the $d \times d$ symmetric product space (the Veronese variety) $X = \mathbf{x}\mathbf{x}^\top$, and linearly reconstructs it through a weight-tied symmetric bottleneck $\hat{X} = \mathcal{W}^\top \mathcal{W} X$. The encoder removes the gating nonlinearity $\sigma$ from a gated linear unit to produce $k$ quadratic latent activations $z_i = \mathbf{x}^\top W_i \mathbf{x}$. By varying structural constraints on the mixing matrix $C$, the model interpolates across three nested representation hypotheses (atomic, composite, quadratic), while a kernel trick avoids materializing $O(d^2)$ tensors during training and a scale- and translation-invariant Hoyer penalty enforces selective firing.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input activation x ∈ R^d"] --> B["Bilinear Lifting & Weight-Space Composition<br/>L, R projections multiplied and mixed via C"]
    B --> C["Three Nested Structural Priors on C<br/>Atomic (C=I) / Composite (Top-K) / Quadratic"]
    C --> D["Quadratic latents z_i = x^T W_i x"]
    D -->|Reconstruction branch| E["Kernel Trick for Tractable Product-Space Training<br/>Gram matrix K evaluates NMSE implicitly"]
    D -->|Sparsity branch| F["Scale- & Translation-Invariant Hoyer Sparsity<br/>Batch-wise relative firing concentration"]
    E --> G["Joint Optimization & Weight Eigendecomposition<br/>W_i = U_i Λ_i U_i^T reveals manifold axes"]
    F --> G
```

### Key Designs

**1. Bilinear Lifting & Weight-Space Composition: Keeping nonlinear manifolds analytically tractable**

Standard SAEs compute $\mathrm{ReLU}(\mathbf{w}_i^\top \mathbf{x})$, so linear combinations of atoms cannot escape flat half-space geometry. Starting from a gated linear unit $\mathrm{GLU}(\mathbf{x}) = C(\sigma(L\mathbf{x}) \odot R\mathbf{x})$ with $L, R \in \mathbb{R}^{h \times d}$ and $C \in \mathbb{R}^{k \times h}$, the authors drop the gating activation $\sigma$—a simplification known to have negligible accuracy cost. Each latent activation becomes a quadratic form of $\mathbf{x}$, equivalently a linear functional on the lifted outer product $X = \mathbf{x}\mathbf{x}^\top$:

$$z_i = \mathbf{x}^\top L^\top \operatorname{diag}(\mathbf{c}_i) R \mathbf{x} = \langle W_i, X \rangle_F, \qquad W_i = \sum_{j \in \operatorname{supp}(\mathbf{c}_i)} C_{ij} \mathbf{l}_j \mathbf{r}_j^\top$$

Because only the symmetric part of a matrix contributes to $\mathbf{x}^\top A \mathbf{x}$, each dictionary atom $W_i$ is taken symmetric without loss of generality and admits input-independent spectral analysis $W_i = U_i \Lambda_i U_i^\top$ directly from weights. Targeting $X = \mathbf{x}\mathbf{x}^\top$ introduces two structural properties: second-order sufficiency (atoms must explain both diagonal energy $x_i^2$ and pairwise co-activations $x_i x_j$, preventing trivial identity collapse) and antipodal symmetry ($(-\mathbf{x})(-\mathbf{x})^\top = \mathbf{x}\mathbf{x}^\top$, collapsing antipodal $\pm \mathbf{w}$ superposition into a single atom instead of two).

**2. Three Nested Structural Priors on $C$: A geometric hierarchy from slabs to quadrics**

Because autoencoder priors dictate the geometry of extracted concepts, the paper formalizes three nested representation hypotheses by progressively relaxing constraints on the mixing matrix $C$:

- **Atomic hypothesis ($C = I$)**: Each atom is rank-1 ($W_i = \mathbf{w}_i \mathbf{w}_i^\top$), producing squared projections $z_i^{\mathrm{atom}} = (\mathbf{w}_i^\top \mathbf{x})^2$ whose receptive field is a symmetric slab around $\mathbf{w}_i^\perp$ (energy separability). Theorem 1 proves that on the unit sphere $S^{d-1}$, quadratic slabs shrink exponentially faster with dimension than linear half-spaces:

$$\frac{\mathbb{P}\bigl((\mathbf{w}^\top \mathbf{x})^2 > \tau\bigr)}{\mathbb{P}\bigl(\mathbf{w}^\top \mathbf{x} > \tau\bigr)} = \Theta\!\left(e^{-d\tau(1-\tau)/2}\right)$$

At $\tau = 1/2$ and $d = 1024$, this ratio is $\approx 10^{-56}$, granting quadratic atoms strong intrinsic activation sparsity.

- **Composite hypothesis (global Top-$K$ on $C$, keeping $0.1\%$ non-zeros)**: Each atom is a sparse mixture of rank-1 primitives over a shared base dictionary. Semidefinite mixtures form ellipsoidal receptive fields (conjunction detectors for $\mathbf{w}_1$ and $\mathbf{w}_2$), while indefinite mixtures form hyperboloidal receptive fields (contrast detectors for $\mathbf{w}_1$ and not $\mathbf{w}_2$). A single global Top-$K$ penalty lets the optimizer allocate rank unevenly across concepts, baking circles (rank 2), spheres (rank 3), and other low-rank manifolds into the dictionary during training rather than recovering them post hoc.

- **Quadratic hypothesis (unconstrained $C$)**: Frees latents to reach arbitrary rank (approximated at scale via a rank-$h$ polyadic decomposition), maximizing reconstruction capacity at the expense of low-rank interpretability.

**3. Kernel Trick for Tractable Product-Space Training: Bypassing $O(d^2)$ materialization**

Although the input $X = \mathbf{x}\mathbf{x}^\top$ is rank-1, its reconstruction $\hat{X} = \mathcal{W}^\top \mathcal{W} X$ does not factor as $\hat{\mathbf{x}}\hat{\mathbf{x}}^\top$, making naive product-space loss evaluation intractable at scale. Expanding the normalized mean squared error (NMSE) with $\mathbf{z} = \mathcal{W} X$ eliminates $\hat{X}$ completely:

$$\mathrm{NMSE}(\hat{X}, X) = \frac{\|\hat{X} - X\|_F^2}{\|X\|_F^2} = \frac{\mathbf{z}^\top K \mathbf{z} - 2\|\mathbf{z}\|^2 + \|X\|_F^2}{\|X\|_F^2}, \qquad K = \mathcal{W}\mathcal{W}^\top = C^\top (L L^\top \odot R R^\top) C$$

Every term reduces to inner products of $\mathbf{x}$, $\mathbf{z}$, and the learned Gram matrix $K \in \mathbb{R}^{k \times k}$, avoiding any $d \times d$ or third-order tensor materialization. To prevent $K$ itself from exhausting memory, $\mathbf{z}^\top K \mathbf{z}$ is evaluated in blocks $\sum_{s_a, s_b} \mathbf{z}_{s_a} K_{s_a s_b} \mathbf{z}_{s_b}$ while exploiting the symmetry of $K$ (computing only one triangle for a $2\times$ speedup). Memory usage therefore matches standard SAEs, while compute scales quadratically with latent count $k$.

**4. Scale- & Translation-Invariant Hoyer Sparsity: Preventing shrinkage and dead latents**

Standard $L_p$ ($0 < p \le 1$) penalties shrink activation magnitudes uniformly and destabilize training via dead latents. Instead, the authors encourage relative firing prominence across the effective sample dimension ($n = \text{samples} \times \text{sequence length}$) using a Hoyer density penalty with a learnable per-latent offset $b_i$:

$$\mathrm{Hoyer}_{\text{density}}(\mathbf{z}_i - b_i) = \frac{\|\mathbf{z}_i - b_i\|_1 / \|\mathbf{z}_i - b_i\|_2 - 1}{\sqrt{n} - 1}$$

Bounded in $[0, 1]$ (0 for one-hot, 1 for uniform), the penalty is scale-invariant by construction and translation-invariant via $b_i$. Activations concentrate around arbitrary level sets $z_i = b_i$, pressuring latents to align with data manifolds without collapsing toward zero.

### Loss & Training
The total objective combines product-space reconstruction and average Hoyer density: $\mathcal{L} = \mathrm{NMSE}(\hat{X}, X) + \alpha \cdot \frac{1}{k}\sum_{i=1}^k \mathrm{Hoyer}_{\text{density}}(\mathbf{z}_i - b_i)$, with default $\alpha = 0.3$ linearly warmed up over 256 steps to prioritize reconstruction early. Models are trained with the Muon optimizer (momentum 0.95, constant learning rate 0.03), which converges up to $5\times$ faster than Adam. Factor matrices $L, R$ use orthogonal initialization (favoring sparser solutions than Xavier) with tied encoder-decoder weights. For composite models, global Top-$K$ annealing decays active entries in $C$ to $0.1\%$ over the first half of training and freezes the sparsity mask for the final $20\%$ to stabilize convergence. Default experiments run on Qwen3.5-0.8B-Base ($d=1024$) with FineWeb data, $k=8{,}192$ latents, $h=16{,}384$ hidden units, batch size 32, sequence length 256, and $2^{11}$ steps ($\approx 8\mathrm{M}$ tokens, $\sim 15$ minutes on an RTX 4080); the layer-18 composite model powering the interactive viewer is trained $8\times$ longer ($\approx 64\mathrm{M}$ tokens).

## Key Experimental Results

### Main Results
Across even layers of Qwen3.5-0.8B, the paper compares a linear TopK SAE baseline ($K=32$, evaluated with an exact product-space error correction $S \approx 2s$ derived in Appendix F) against all three bilinear priors (reported as layer-wise curves and spectral histograms in the paper; the table below summarizes the comparative regimes and findings):

| Method / Structural Prior | Constraint on $C$ | Receptive-Field Geometry | Product-Space Reconstruction Ordering | Spectral Rank & Manifold Capture |
|---|---|---|---|---|
| TopK SAE ($K=32$) | Linear basis (non-bilinear) | Directed half-space | Worse than bilinear variants on most layers | 1D directions only; fragments manifolds across atoms |
| Atomic BAE | $C = I$ (rank-1 atoms) | Symmetric slab | Highest error among BAE regimes | Strictly 1D energy projections; misses multi-dim structure |
| Composite BAE (default) | Global Top-$K$ ($0.1\%$ non-zeros) | Ellipsoid / hyperboloid | Consistently better than Atomic & TopK SAE | Most latents well-captured by top 5 eigenvectors, with a higher-dim tail |
| Quadratic BAE | Unconstrained (rank-$h$ polyadic) | Arbitrary quadric | Lowest error (reconstruction floor) | Majority of latents collapse to full-rank; low interpretability |

### Ablation Study
Using the weight-only Gram matrix $K = \mathcal{W}\mathcal{W}^\top$, the paper evaluates cross-run and cross-prior stability via global Frobenius similarity ($\mathrm{Sim}_F$) and Hungarian-matched per-latent similarity ($\mathrm{Sim}_H$), alongside scaling sweeps on Gemma-3-1B and Llama-3.2-1B:

| Analysis Dimension / Config | Metric | Note & Quantitative Finding |
|---|---|---|
| Varying sparsity $\alpha \in [0, 1]$ (same prior) | Global $\mathrm{Sim}_F$ vs. Per-latent $\mathrm{Sim}_H$ | Global subspace agrees $>90\%$ at similar $\alpha$, whereas individual latents agree only $15\text{--}50\%$ |
| Cross-prior comparison ($\alpha = 0.3$) | Global $\mathrm{Sim}_F$ vs. Per-latent $\mathrm{Sim}_H$ | Per-latent agreement drops further across architectures, yet global subspace similarity stays high |
| Gemma-3-1B ($d=1152, k=16\mathrm{k}$) | Layer-wise reconstruction ordering | Mirrors Qwen3.5-0.8B (`quadratic < composite < atomic`), confirming transfer across model families |
| Llama-3.2-1B ($d=2048$, fixed $k, h$) | Layer-wise reconstruction error | Both TopK baseline and BAEs degrade substantially because doubling $d$ quadruples the $d \times d$ product space |
| Layer-18 Composite Viewer ($64\mathrm{M}$ tokens) | Density & qualitative manifold types | $\sim 10\%$ of latents are dense/uninteresting; remaining latents exhibit cones, clusters, interpolations, and signed subsets |

### Key Findings
- **Multi-dimensional geometry is prevalent but requires sparsity priors to surface cleanly**: On layer 18 of Qwen3.5-0.8B, composite latents concentrate variance in the top 1–5 dimensions while exhibiting a clear long tail of higher-dimensional manifolds. Removing sparsity on $C$ (quadratic prior) drives most latents to full rank, showing that low-dimensional manifolds do not emerge automatically without structural pressure.
- **Four recurring nonlinear manifold patterns**: Inspecting top-3 eigenvector projections in the interactive viewer (`https://bae-9xf.pages.dev/`) reveals four qualitative geometries: cones/lines in non-orthogonal superposition (e.g., latent 6885 on years), discrete clusters (e.g., 1972 grouping U.S.-related tokens), smooth semantic interpolations (e.g., 2753 placing `drug` between coffee, smoking, and alcohol; 384 spanning `de` in names between `of` and other `de` tokens), and signed subsets (e.g., 190 separating `for instance/example` from other `for` uses; 3021 separating temporal vs. spatial `in`).
- **Stable subspaces despite disjoint dictionaries**: The stark gap between $>90\%$ global subspace similarity and $15\text{--}50\%$ per-latent agreement challenges the search for unique "canonical" features—suggesting interpretability should prioritize decompositions that are most human-understandable at competitive reconstruction.

## Highlights & Insights
- **Input-independent geometric analysis from weights alone**: Unlike UMAP or post-hoc co-activation clustering, bilinear autoencoders encode manifold structure directly in symmetric weight matrices $W_i$, turning manifold inspection into exact spectral analysis (principal axes, effective rank, and spectral energy) with zero forward passes.
- **Learned kernel trick makes product-space dictionary learning practical**: Expanding NMSE through the factored Gram matrix $K = C^\top (LL^\top \odot RR^\top) C$ eliminates $O(d^2)$ reconstruction tensors, and block-triangular evaluation keeps memory parity with linear SAEs so models train in $\sim 15$ minutes on a single RTX 4080.
- **Theoretical justification for intrinsic quadratic sparsity**: Theorem 1 establishes an exponential $\Theta(e^{-d\tau(1-\tau)/2})$ receptive-field gap between quadratic slabs and linear half-spaces, explaining why quadratic latents fire far more selectively in high dimensions while naturally absorbing antipodal $\pm \mathbf{w}$ superposition.
- **Transferable paradigm**: Combining low-rank polynomial lifting, implicit Gram-matrix losses, and global Top-$K$ mixing can transfer directly to nonlinear concept discovery in vision backbones (e.g., ViT/DINO) and to manifold-constrained activation steering using the learned eigenspaces.

## Limitations & Future Work
- **No causal intervention or downstream probing yet**: The paper scopes itself to unsupervised geometry discovery and leaves causal ablation, manifold-constrained steering, and probing on quadratic latents to future work.
- **Quadratic compute in $k$ and sensitivity to model width $d$**: Although memory matches standard SAEs, evaluating $\mathbf{z}^\top K \mathbf{z}$ scales as $O(k^2)$ in compute; furthermore, doubling model width on Llama-3.2-1B ($d=2048$) quadruples the product space and degrades reconstruction when $k, h$ are held fixed.
- **Limited prior sweep and automated interpretability benchmarking**: Composite hyperparameters ($K=0.1\%$, $\alpha=0.3$) serve as a proof-of-concept rather than an exhaustive sweep, and the paper omits automated interpretability scoring (e.g., LLM-as-a-judge against TopK/JumpReLU SAEs) as well as tabulated per-layer numerical metrics.
- **Concrete next steps**: Leverage the top eigenvectors of $W_i$ to design on-manifold steering operators, approximate $K$ via sparse/low-rank sketches to scale past tens of thousands of latents, and establish scaling laws for dictionary capacity relative to $d^2$.

## Related Work & Insights
- **vs. TopK / JumpReLU SAEs (Gao et al., 2024; Rajamanoharan et al., 2024)**: Linear SAEs enforce half-space receptive fields and fragment multi-dimensional concepts into split/absorbed atoms; bilinear autoencoders capture ellipsoidal and hyperboloidal manifolds with lower product-space error and weight-space composition, at the cost of antipodal sign blindness and $O(k^2)$ training compute.
- **vs. Post-hoc Manifold & Hierarchical Dictionary Methods (Engels et al., 2025; Bhalla et al., 2026; Luo et al., 2026)**: Prior manifold analyses recover multi-dimensional structures post hoc from co-activations or nonlinear projections, decoupling geometry from parameters, while hierarchical SAEs add explicit grouping losses. Composite BAEs discover variable-rank subspaces end-to-end via a single global Top-$K$ constraint on $C$ while preserving closed-form spectral geometry.
- **vs. Bilinear MLPs for Weight-Based Interpretability (Pearce et al., 2025)**: Pearce et al. embed ungated bilinear layers inside the language model's own MLPs for weight-level circuit tracing; this work repurposes the same bilinear algebra as an external dictionary-learning lens applicable to standard pretrained transformers.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegantly combines ungated GLUs, Veronese product-space lifting, and a learned kernel trick to formalize nested quadratic representation hypotheses beyond linear SAEs.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Validates reconstruction ordering, spectral rank, and weight-space stability across three open-weight LLMs with a public 8,192-latent interactive viewer, though causal interventions and automated interpretability benchmarks remain open.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear mathematical exposition with crisp geometric intuition (slabs, ellipsoids, hyperboloids) and well-organized notation.
- Value: ⭐⭐⭐⭐⭐ Opens a mathematically tractable path toward nonlinear, compositional interpretability, backed by clean open-source code and an accessible manifold viewer.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Causal and Interpretable Structures in LLM Compositional Tasks](causal_and_interpretable_structures_in_llm_compositional_tasks.md)
- [\[ICLR 2026\] On The Geometry and Topology of Representations: the Manifolds of Modular Addition](../../ICLR2026/interpretability/on_the_geometry_and_topology_of_representations_the_manifolds_of_modular_additio.md)
- [\[ICLR 2027\] D-Scope: Decomposing and Steering Diffusion Transformers with Sparse Autoencoders](d-scope_decomposing_and_steering_diffusion_transformers_with_sparse_autoencoders.md)
- [\[ACL 2026\] AdaptiveK: Complexity-Driven Sparse Autoencoders for Interpretable Language Model Representations](../../ACL2026/interpretability/adaptivek_complexity-driven_sparse_autoencoders_for_interpretable_language_model.md)
- [\[NeurIPS 2025\] Transformer Key-Value Memories Are Nearly as Interpretable as Sparse Autoencoders](../../NeurIPS2025/interpretability/transformer_key-value_memories_are_nearly_as_interpretable_as_sparse_autoencoder.md)

</div>

<!-- RELATED:END -->
