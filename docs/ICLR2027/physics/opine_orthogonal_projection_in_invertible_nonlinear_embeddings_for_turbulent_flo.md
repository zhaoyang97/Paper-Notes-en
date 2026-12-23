---
title: >-
  [Paper Note] OPINE: Orthogonal Projection in Invertible Nonlinear Embeddings for Turbulent Flows
description: >-
  [ICLR 2027][Physics & Scientific Computing][Proper Orthogonal Decomposition] OPINE combines an invertible nonlinear coordinate map with an explicit POD bottleneck trained via damped Procrustes-aligned orthogonal iteration, outperforming POD at all retained dimensions above one across turbulent flows.
tags:
  - ICLR 2027
  - Physics & Scientific Computing
  - Proper Orthogonal Decomposition
  - Invertible Neural Networks
  - Turbulent Flow Reduction
date: 2026-12-19
content_hash: 03b8e10b021850da
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/physics/opine_orthogonal_projection_in_invertible_nonlinear_embeddings_for_turbulent_flo/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/physics/opine_orthogonal_projection_in_invertible_nonlinear_embeddings_for_turbulent_flo/) for clean math rendering, diagrams, and cross-venue search.

# OPINE: Orthogonal Projection in Invertible Nonlinear Embeddings for Turbulent Flows

**Conference**: ICLR 2027  
**arXiv**: [2611.00216](https://arxiv.org/abs/2611.00216)  
**OpenReview**: [https://openreview.net/forum?id=sgtpPybHlA](https://openreview.net/forum?id=sgtpPybHlA)  
**Area**: Physics & Scientific Computing  
**Keywords**: turbulent flow reduction, proper orthogonal decomposition, invertible neural networks, nonlinear coordinate transformation, subspace tracking  
**Web**: [https://en.papernotes.org/ICLR2027/physics/opine_orthogonal_projection_in_invertible_nonlinear_embeddings_for_turbulent_flo/](https://en.papernotes.org/ICLR2027/physics/opine_orthogonal_projection_in_invertible_nonlinear_embeddings_for_turbulent_flo/)  

## TL;DR
To resolve the trade-off between linear proper orthogonal decomposition (POD) needing many modes on curved transport-dominated flows and nonlinear autoencoders lacking orthogonal, ordered, nested coordinates, this paper introduces OPINE—an invertible nonlinear coordinate map paired with an explicit POD bottleneck trained via damped Procrustes-aligned orthogonal iteration—outperforming POD at every retained dimension above one across synthetic manifolds, 1D chaotic dynamics, and 2D/3D turbulence, and beating autoencoders by over two orders of magnitude at large retained dimensions on 1D dynamics.

## Background & Motivation
A single snapshot of a turbulent flow contains thousands to millions of degrees of freedom, yet its dominant dynamics typically evolve near a much lower-dimensional set. Extracting reduced coordinates for this set underpins data compression, modal analysis, and reduced-order modeling (ROM). Proper orthogonal decomposition (POD, equivalent to principal component analysis) is the classical standard: its modes are mutually orthogonal and ordered by variance, so a single decomposition yields optimal $r$-dimensional linear subspaces for every $r$ with clear physical interpretation. However, this optimality is restricted to linear subspaces; curved and transport-dominated solution manifolds—such as traveling waves, shocks, and turbulent attractors—often require a large number of linear modes even when they admit compact nonlinear parametrizations.

Nonlinear autoencoders (CNN or MLP) overcome the linear bottleneck and outperform POD on fluid fields, yet standard autoencoders lack orthogonality and mode ordering, can collapse distinct physical states to the same latent vector, and cannot be truncated to smaller reduced dimensions once trained at a fixed latent size. Nested dropout, Matryoshka representations, and hierarchical autoencoders impose an ordering on latent variables, but truncation still occurs inside a non-invertible nonlinear encoder where information loss is entangled with the representation map. Kernel PCA performs linear projection in a nonlinear feature space, but because its feature map is non-invertible, reconstructing physical fields triggers a difficult pre-image problem.

This paper instead searches for an invertible nonlinear observable that flattens curved flow data toward a linear subspace so that POD remains the sole information bottleneck. **Core idea: factor nonlinear dimensionality reduction into a dimension-preserving invertible coordinate map, an explicit rank-$r$ POD projection in transformed coordinates, and the exact inverse map back to physical space (OPINE), trained by alternating gradient updates of the map with damped, Procrustes-aligned orthogonal iteration to track the evolving POD subspace without differentiating through an eigendecomposition.**

## Method

### Overall Architecture
Given a discretized physical field $x \in \mathbb{R}^{n_c \times N_1 \times \cdots \times N_d}$ with $N = n_c \prod_j N_j$ degrees of freedom, OPINE inserts an explicit orthogonal projection $\Pi_r$ between a bijective neural network $f_\theta$ and its exact inverse $f_\theta^{-1}$ sharing parameters $\theta$:

$$x \xrightarrow{f_\theta} z \xrightarrow{\Pi_r} \hat{z}_r \xrightarrow{f_\theta^{-1}} \hat{x}_r$$

At inference time, $f_\theta$ maps the field losslessly into an equal-dimensional vector $z = \operatorname{vec} f_\theta(x)$, $\Pi_r$ projects $z$ onto the leading $r$ variance-ordered orthonormal POD basis vectors $Q_r$ to produce reduced coordinates $\eta_r$ and truncated transformed state $\hat{z}_r$, and $f_\theta^{-1}$ maps $\hat{z}_r$ back to physical space. During training, OPINE alternates minibatch gradient updates of $f_\theta$ (with $Q_K$ fixed) and damped, aligned orthogonal iteration updates of $Q_K$ (with $f_\theta$ fixed), followed by a single post-training diagonalization of the $K\times K$ projected covariance to order modes by variance.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input discretized field x"] --> B["Invertible Nonlinear Coordinate Map<br/>Channel mixing + affine coupling f_θ"]
    B --> C["Explicit POD Orthogonal Bottleneck<br/>Projection onto leading r basis Q_r"]
    C --> D["Exact Inverse Map f_θ^-1<br/>Reconstructed physical field x_hat_r"]
    D -->|Reconstruction MSE gradient updates θ| B
    B -.->|Fix θ, accumulate C_z Q_K| E["Damped Aligned Orthogonal Iteration<br/>Procrustes alignment + damped Q_K update"]
    E -.->|Update subspace basis and mean μ_z| C
```

### Key Designs

**1. Invertible Nonlinear Coordinate Map: Dimension-Preserving Bijection Isolates All Information Loss**

To prevent uncontrolled compression and many-to-one collapse inside a nonlinear encoder, OPINE builds its observable using a bijective network $f_\theta$ that preserves the full field dimension $N$. The core stack $G_\theta = B_L \circ \cdots \circ B_1$ consists of $L$ invertible blocks, each combining an invertible $1\times 1$ channel mixing layer $W_i$ with an affine coupling layer $A_i$. Splitting channels into $(a, b)$, the coupling layer leaves $a$ unchanged and transforms $b$ using scale and shift outputs $(\sigma_i, \tau_i)$ from a conditioner network $\mathcal{C}_i(a)$:

$$(a, b) \mapsto \bigl(a,\; b \odot \exp(\sigma_i) + \tau_i\bigr), \qquad (\sigma_i, \tau_i) = \mathcal{C}_i(a)$$

Log-scales are bounded via $2\tanh(\cdot/2)$ for numerical conditioning, and the exact inverse is available in closed form for any convolutional conditioner. Multi-component fields (such as 3D channel velocity) directly use physical components as channels ($f_\theta = G_\theta$), whereas scalar fields (1D dynamics and 2D vorticity) wrap $G_\theta$ in an invertible space-to-depth rearrangement $\mathcal{S}$ and its inverse $\mathcal{S}^{-1}$ to fold neighboring grid points into channels. Compared against invertible residual networks (limited by Lipschitz constraints and slow fixed-point inversion), monotone spline/piecewise-quadratic maps (requiring deep stacks prone to vanishing gradients), and a translation-equivariant 1D spectral-split coupling variant (OPINE-spectral), spatial affine coupling delivers the highest accuracy on turbulent dynamics and the fastest exact inversion.

**2. Explicit POD Orthogonal Bottleneck: Orthogonal, Ordered, and Nested Reduced Coordinates from One Model**

In transformed coordinates $z \in \mathbb{R}^N$, OPINE restricts dimensionality reduction to a centered rank-$K$ POD orthogonal projection. Letting $\mu_z$ and $C_z$ denote the training mean and covariance of $z$, and $Q_K = [q_1, \ldots, q_K]$ the learned orthonormal basis, any prefix $Q_r$ ($r \le K$) defines the reduced coordinates and reconstruction:

$$\eta_r = Q_r^\top (z - \mu_z) \in \mathbb{R}^r, \qquad \hat{z}_r = \mu_z + Q_r \eta_r, \qquad \hat{x}_r = f_\theta^{-1}(\operatorname{unvec} \hat{z}_r)$$

Because $f_\theta$ is bijective and $\Pi_r$ is an orthogonal projection, $x \mapsto \hat{x}_r$ acts as a nonlinear projection onto an $r$-dimensional trial manifold and collapses to the exact identity when $r = K = N$. Unlike nested-dropout flows that simply zero trailing coordinates of an invertible network, finite stacks of local coupling layers cannot cheaply absorb a global rotation, making an explicit data-adaptive POD subspace essential. After training, diagonalizing the small $K\times K$ matrix $Q_K^\top C_z Q_K = E \Lambda_Q E^\top$ and setting $Q_K \leftarrow Q_K E$ preserves the $K$-dimensional projection while ordering the basis strictly by variance. One model trained at the largest $K$ therefore produces nested reduced coordinates for every $r \le K$, and the transformed training MSE of any prefix is known analytically from the trailing eigenvalue sum $\operatorname{tr} C_z - \sum_{j \le r} (\Lambda_Q)_{jj}$.

**3. Damped Aligned Orthogonal Iteration: Stable Subspace Tracking Without Eigendecomposition Backpropagation**

Jointly optimizing $f_\theta$ and $Q_K$ is tightly coupled because every update to $\theta$ shifts the dominant eigenspace of $C_z$. Backpropagating through a full eigendecomposition at every step requires forming an $N \times N$ covariance matrix—infeasible at $N \approx 2\times 10^5$ for 3D channel flow—and fails numerically near repeated eigenvalues of paired Fourier modes in homogeneous directions. Conversely, abruptly replacing $Q_K$ with a fresh POD basis introduces arbitrary in-subspace rotations or sign flips that jolt the reconstruction loss.

OPINE avoids both pitfalls by alternating two updates. First, with $Q_K$ and $\mu_z$ held fixed, $\theta$ is updated via gradient steps on the physical-space reconstruction MSE. Second, with $f_\theta$ fixed, $\mu_z$ is recomputed and $Q_K$ takes one damped, Procrustes-aligned orthogonal iteration step:

$$\widetilde{Q}_K = \operatorname{qf}(C_z Q_K), \qquad R = \arg\min_{R^\top R = I_K} \|\widetilde{Q}_K R - Q_K\|_F = U_R V_R^\top$$

$$Q_K \leftarrow \operatorname{qf}\bigl[(1 - \alpha) Q_K + \alpha \widetilde{Q}_K R\bigr]$$

where $\operatorname{qf}$ denotes the orthonormal factor of a thin QR factorization, $\widetilde{Q}_K^\top Q_K = U_R \Sigma V_R^\top$ is an SVD, and $C_z Q_K$ is accumulated over centered minibatches without forming $C_z$. Procrustes alignment ensures $Q_K^\top \widetilde{Q}_K R \succeq 0$, keeping the interpolation well-defined for all $\alpha \in [0, 1]$ (without alignment, a sign flip yields a rank-deficient zero matrix at $\alpha = 0.5$). Appendix A proves that for a fixed map with spectral gap $\lambda_K > \lambda_{K+1}$, this update converges locally to the exact POD subspace at rate $\rho(\alpha) = 1 - \alpha(1 - \lambda_{K+1}/\lambda_K)$ (Theorem 1), and under bounded covariance drift $\|C_{t+1} - C_t\| \le \delta$, the principal angle to the moving exact POD subspace remains bounded by $\limsup_t \vartheta_t \lesssim 2\delta / [g \alpha (1 - \lambda_{K+1}/\lambda_K)]$ (Proposition 2).

### Loss & Training
OPINE is trained purely for physical-space field reconstruction without log-determinant likelihood terms:

$$\mathcal{L}_{\mathcal{B}}(\theta) = \frac{1}{|\mathcal{B}|} \sum_{x \in \mathcal{B}} \bigl\|\hat{x}_K(x; \theta) - x\bigr\|_2^2$$

For 1D benchmarks, OPINE uses $L=4, w=32$ (3-layer circularly padded convolutional conditioners, kernel size 5), trained for 20 rounds of 150 AdamW steps (learning rate $10^{-3}$, cosine schedule, gradient norm clipping at 1) alternating with $\alpha=0.03$ subspace updates. For 2D Kolmogorov flow and 3D minimal channel flow, OPINE uses $L=8, w=64$ over 25 rounds (1 epoch per round plus $\alpha=0.03$ subspace update) in single precision with double-precision invertibility verification. Across 2D/3D turbulence, OPINE requires only 61.8k and 96.2k parameters—20x to 300x fewer than the CNN autoencoder baselines (1.3M–19.1M parameters).

## Key Experimental Results

### Main Results
All methods store the same number $D$ of real coefficients per snapshot ($r=D$) and are evaluated by held-out test normalized mean squared error (NMSE): $\sum_{i\in\mathcal{T}}\|x_i-\hat{x}_i\|_2^2 / \sum_{i\in\mathcal{T}}\|x_i\|_2^2$. The table below summarizes test NMSE across representative dimensions (3-seed median for 1D dynamics; single seed for 2D/3D turbulence).

| Dataset | Retained $D$ | POD | CNN AE | MLP AE | OPINE (Ours) | Gain vs. POD / AE |
|---------|--------------|-----|--------|--------|--------------|-------------------|
| 1D Kuramoto–Sivashinsky | 8 | $3.1\times 10^{-2}$ | $1.1\times 10^{-3}$ | $1.6\times 10^{-4}$ | **$3.8\times 10^{-5}$** | 816x below POD, 4.2x below MLP |
| 1D Kuramoto–Sivashinsky | 16 | $1.2\times 10^{-4}$ | $9.7\times 10^{-4}$ | $1.5\times 10^{-4}$ | **$1.7\times 10^{-7}$** | 706x below POD, >880x below AEs |
| 1D Forced Burgers | 16 | $1.2\times 10^{-2}$ | $8.0\times 10^{-4}$ | $2.9\times 10^{-3}$ | **$6.8\times 10^{-5}$** | 176x below POD, 11.8x below CNN |
| 1D Forced Burgers | 32 | $1.2\times 10^{-3}$ | $7.5\times 10^{-4}$ | $2.5\times 10^{-3}$ | **$2.2\times 10^{-6}$** | 545x below POD, 341x below CNN |
| 2D Kolmogorov Flow | 64 | $0.195$ | — (better than OPINE) | — | $0.108$ | 44.6% lower than POD |
| 2D Kolmogorov Flow | 512 | $0.00610$ | — (worse than OPINE) | — | **$0.00152$** | 75.1% lower than POD, beats CNN |
| 3D Minimal Channel | 512 | $0.397$ | — (plateaued) | — | **$0.356$** | 10.3% lower than POD, 20–200x fewer params |
| 3D Minimal Channel | 2048 | $0.236$ | — (stalled from $D=256$) | — | **$0.204$** | 13.6% lower than POD, nested prefixes |

On the analytic low-rank synthetic manifold $x_\phi(s)=\tanh[\sin(s+\phi)]$ ($D=2$, 32 training samples, 10 seeds), OPINE captures 99.99% of transformed variance in two POD modes and achieves test NMSE $1.74\times 10^{-4}\pm 1.40\times 10^{-4}$—28x lower than POD ($4.93\times 10^{-3}\pm 0.39\times 10^{-3}$) on average—while the CNN autoencoder severely overfits (test NMSE spanning $3.9\times 10^{-4}$ to $2.5\times 10^{-1}$ across seeds).

### Ablation Study
The tables below summarize the bottleneck-projection ablation (same spatial invertible map at $D=4$, median test NMSE) and the subspace-update ablation.

| Config (Bottleneck Ablation at $D=4$) | Torus | Front | Pulse | Pulse width | Note |
|---------------------------------------|-------|-------|-------|-------------|------|
| Raw-space POD | $4.8\times 10^{-3}$ | $1.0\times 10^{-2}$ | $3.8\times 10^{-1}$ | $2.5\times 10^{-1}$ | linear baseline |
| Invertible map + first $D$ entries | $5.3\times 10^{-1}$ | $2.4\times 10^{-1}$ | $3.4\times 10^{-1}$ | $5.6\times 10^{-1}$ | nested-dropout-style truncation fails |
| Invertible map + fixed Fourier basis | $7.1\times 10^{-3}$ | $3.9\times 10^{-5}$ | $4.1\times 10^{-4}$ | $9.6\times 10^{-4}$ | competitive only when modes align |
| **OPINE (adaptive POD subspace)** | **$1.9\times 10^{-5}$** | **$6.0\times 10^{-6}$** | **$1.3\times 10^{-4}$** | **$6.8\times 10^{-4}$** | best across all four families |

| Subspace Update Variant | Torus ($D=3$) | Pulse ($D=2$) | Note |
|-------------------------|---------------|---------------|------|
| Frozen initial POD | $6.1\times 10^{-3}$ | $1.7\times 10^{-3}$ | ~3x worse than default on Pulse |
| Damped tracking $\alpha=0.03$ (default) | $6.0\times 10^{-3}$ | $6.1\times 10^{-4}$ | conservative, matches exact recomputation |
| Weaker damping $\alpha=0.3$ | $5.7\times 10^{-3}$ | $1.5\times 10^{-4}$ | tighter tracking, 4x lower error on Pulse |
| Exact POD every round | $5.8\times 10^{-3}$ | $6.2\times 10^{-4}$ | comparable to $\alpha=0.03$ |
| Eigendecomposition backprop (CPU only) | **$4.7\times 10^{-3}$** | **$3.7\times 10^{-5}$** | all 6 GPU runs failed; unscalable to large $N$ |

### Key Findings
- **Adaptive POD projection drives the gain**: Retaining the first $D$ transformed coordinates (as in nested-dropout flows) performs no better than or worse than plain POD across all four synthetic manifolds, demonstrating that local coupling stacks cannot cheaply emulate a global orthogonal rotation.
- **No error plateau at large retained dimensions**: While CNN and MLP autoencoders level off at moderate $D$ on KS, Burgers, and 3D minimal channel flow (where the CNN stalls from $D=256$ onward), OPINE's error decreases steadily with $D$, surpassing autoencoders by over two orders of magnitude at the largest $D$ on KS and Burgers and better preserving near-wall streaks and $Q$-criterion vortices with 20–200x fewer parameters.
- **Accurate nested prefixes from a single model**: Truncating one OPINE model trained at $D=2048$ on 3D minimal channel flow replaces seven separately trained models ($D=32$ to $2048$), outperforming POD at every $D$ and staying within 4% of separately trained OPINE models from $D=512$ onward.
- **Topological and small-$D$ trade-offs**: At $D=1$ on closed-loop synthetic manifolds, bijectivity prevents continuously embedding a circle into a line, so OPINE improves only modestly over POD while unconstrained autoencoders fold the manifold to reach 2%–7% error; on 2D Kolmogorov flow at small $D$, the much larger CNN autoencoder is also more accurate.
- **Preserved physical interpretability**: Decoding individual OPINE coordinates on 2D Kolmogorov flow recovers phase-shifted spatial mode pairs just like POD (reflecting homogeneous translation symmetry), but with noticeably sharper vortex structures, whereas CNN latent coordinates lack ordering or pairing.

## Highlights & Insights
- **Clean factorization into lossless bijection plus a single linear bottleneck**: Separating nonlinear manifold flattening from orthogonal truncation guarantees exact identity recovery at $r=N$ and inherits POD's orthogonality, variance ordering, and nested multi-resolution coordinates at no extra cost.
- **Procrustes-aligned damped orthogonal iteration with convergence guarantees**: Replacing fragile eigendecomposition backpropagation with minibatch $C_z Q_K$ products avoids GPU eigensolver failures and $O(N^2)$ memory blowup, backed by explicit local contraction and drift bounds (Theorem 1 and Proposition 2).
- **Parameter efficiency and structural fidelity**: With fewer than $10^5$ parameters on 2D/3D turbulent flows, OPINE preserves sharp shocks, vortex cores, and near-wall streaks without the massive parameter overhead or high-$D$ saturation of strided convolutional autoencoders.
- **Broad transferability across scientific computing**: The invertible-observable plus tracked-POD primitive can drop into any domain relying on POD—such as geophysical wavefields, plasma physics, molecular conformations, or data assimilation—whenever ordered nested nonlinear coordinates are needed.

## Limitations & Future Work
- **No closed-loop dynamical ROM yet**: This study evaluates field reconstruction only; advancing reduced dynamics in OPINE coordinates (e.g., via manifold Galerkin or LSPG) will require hyper-reduction because $f_\theta$ and $f_\theta^{-1}$ operate on the full grid.
- **Local theoretical analysis only**: Appendix A proves convergence and tracking bounds for fixed or slowly drifting maps, leaving the joint nonconvex optimization of $(f_\theta, Q_K)$ unanalyzed; direct optimization on the Grassmann manifold is also noted as an alternative.
- **Topological constraints and moderate Reynolds numbers**: Bijectivity limits extreme low-dimensional compression (e.g., $D=1$ on periodic loops), and all turbulence tests are conducted at moderate Reynolds numbers ($\mathrm{Re}=100$, $\mathrm{Re}_\tau=180$), leaving high-Reynolds-number broadband turbulence as future work.
- **Symmetry-constrained 2D/3D projections**: Incorporating Fourier-block POD along homogeneous directions or scalable multi-dimensional translation-equivariant coupling layers remains open.

## Related Work & Insights
- **vs. CNN / MLP Autoencoders (Lee & Carlberg 2020; Murata et al. 2020)**: Standard autoencoders are more flexible at very small latent dimensions or when topological folding helps, but lack orthogonal ordered modes, cannot be nested, and plateau at larger $D$ despite 20–300x more parameters; OPINE trades unconstrained encoding for a single explicit POD bottleneck with nested, interpretable coordinates.
- **vs. Nested-Dropout Flows & Neural-PCA (Bekasov & Murray 2020; Li & Hooi 2022)**: Nested-dropout flows truncate trailing coordinates directly, which ablations show is far less accurate than an adaptive POD subspace under local coupling layers; Neural-PCA targets likelihood-based representation learning, whereas OPINE optimizes physical field reconstruction with closed-form damped subspace tracking.
- **vs. Shifted POD & Quadratic Manifolds (Reiss et al. 2018; Geelen et al. 2023)**: Shifted POD and quadratic manifolds rely on fixed transport registrations or polynomial corrections; OPINE learns a general invertible neural coordinate change that handles traveling waves, shocks, and 3D wall-bounded turbulence in one unified framework.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegantly couples invertible neural coordinate maps with an explicit POD bottleneck and solves coupled subspace training via provably convergent Procrustes-aligned damped orthogonal iteration.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Spans analytic manifolds, 1D chaotic PDEs, and 2D/3D turbulence with thorough bottleneck, subspace-update, capacity, and nested-prefix ablations; adding online ROM rollouts and higher-Reynolds-number flows would further strengthen it.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear, disciplined, and mathematically rigorous, with candid discussion of where unconstrained autoencoders still win.
- Value: ⭐⭐⭐⭐⭐ Provides a practical, interpretable, parameter-efficient nonlinear drop-in replacement for POD across fluid mechanics and scientific computing.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2025\] Exoplanet Formation Inference Using Conditional Invertible Neural Networks](../../NeurIPS2025/physics/exoplanet_formation_inference_using_conditional_invertible_neural_networks.md)
- [\[ICLR 2026\] OrthoSolver: A Neural Proper Orthogonal Decomposition Solver For PDEs](../../ICLR2026/physics/orthosolver_a_neural_proper_orthogonal_decomposition_solver_for_pdes.md)
- [\[ICLR 2026\] Efficient Regression-based Training of Normalizing Flows for Boltzmann Generators](../../ICLR2026/physics/efficient_regression-based_training_of_normalizing_flows_for_boltzmann_generator.md)
- [\[NeurIPS 2025\] A Variational Manifold Embedding Framework for Nonlinear Dimensionality Reduction](../../NeurIPS2025/physics/a_variational_manifold_embedding_framework_for_nonlinear_dimensionality_reductio.md)
- [\[NeurIPS 2025\] AstroCo: Self-Supervised Conformer-Style Transformers for Light-Curve Embeddings](../../NeurIPS2025/physics/astroco_self-supervised_conformer-style_transformers_for_light-curve_embeddings.md)

</div>

<!-- RELATED:END -->
