---
title: >-
  [Paper Note] Scaling Density Functional Theory with Gaussian Splatting
description: >-
  [ICLR 2027][Physics & Scientific Computing][Density Functional Theory] GS-DFT replaces fixed atom-centered basis sets with floating anisotropic 3D Gaussians, adaptive density fitting, and regularized orthogonalization to achieve 2.3x sharper accuracy scaling and O(M^2) memory up to 2,742 atoms on a single 4-GPU node.
tags:
  - ICLR 2027
  - Physics & Scientific Computing
  - Density Functional Theory
  - 3D Gaussian Splatting
  - Differentiable Quantum Chemistry
date: 2026-12-19
content_hash: b319baf8bb7ac846
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/physics/scaling_density_functional_theory_with_gaussian_splatting/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/physics/scaling_density_functional_theory_with_gaussian_splatting/) for clean math rendering, diagrams, and cross-venue search.

# Scaling Density Functional Theory with Gaussian Splatting

**Conference**: ICLR 2027  
**arXiv**: [2609.31483](https://arxiv.org/abs/2609.31483)  
**OpenReview**: [https://openreview.net/forum?id=WJmxx7weU2](https://openreview.net/forum?id=WJmxx7weU2)  
**Code**: [https://github.com/andresguzco/gs-dft](https://github.com/andresguzco/gs-dft)  
**Area**: Physics & Scientific Computing  
**Keywords**: Density Functional Theory, 3D Gaussian Splatting, Floating Gaussian Basis, Adaptive Density Fitting, Differentiable Quantum Chemistry  
**Web**: [https://en.papernotes.org/ICLR2027/physics/scaling_density_functional_theory_with_gaussian_splatting/](https://en.papernotes.org/ICLR2027/physics/scaling_density_functional_theory_with_gaussian_splatting/)  

## TL;DR
This paper introduces GS-DFT, a data-free variational Kohn-Sham DFT solver that represents occupied molecular orbitals as a learnable cloud of floating anisotropic 3D Gaussians (splats) with adaptive density fitting and regularized orthogonalization, achieving 2.3x sharper accuracy scaling and $\mathcal{O}(M^2)$ peak memory to simulate protein-scale systems of up to 2,742 atoms (10,406 electrons) on a single four-H100 node.

## Background & Motivation
Kohn-Sham density functional theory (KS-DFT) is the workhorse connecting first-principles quantum mechanics to computational chemistry and materials science, powering high-throughput screening, machine-learned force field dataset generation, conformational ranking in drug discovery, and catalysis modeling. Yet standard molecular DFT solvers expand electronic orbitals in fixed, atom-centered Gaussian-type orbital (GTO) basis sets and solve the problem through self-consistent field (SCF) fixed-point diagonalization. This fixed-basis paradigm creates three coupled bottlenecks: scalability is constrained by electron-repulsion integral (ERI) tensors whose naive cost scales as $\mathcal{O}(B^4)$ and whose conventional density-fitted implementations still often exhibit $\mathcal{O}(B^3)$ memory growth; physical fidelity is capped by static tabulated shapes, requiring manual expert augmentation (such as `aug-cc-pVXZ`) whenever diffuse tails appear in bare anions or stretched bonds; and downstream observables like nuclear forces are first-order sensitive to basis errors while requiring expensive Pulay correction terms because basis functions move with the nuclei.

Floating Gaussian orbital models were explored as early as Frost (1967) (FSGO) to escape atom-centered constraints and eliminate Pulay forces, yet they never became competitive for general chemistry. The core tension is numerical: once basis functions move freely, every optimization step alters all integrals, turning two-electron evaluation into a per-step $\mathcal{O}(M^4)$ bottleneck, requiring gradients over thousands of nonlinear parameters without automatic differentiation, defeating second-order optimizers at scale, and triggering singular overlap matrices or exploding eigendecomposition gradients whenever Gaussians coalesce. Earlier floating models were therefore stuck in the minimal regime ($M = N_{\mathrm{occ}}$), far less accurate than mature GTO families.

This paper observes that variational DFT over floating anisotropic Gaussians shares the exact parameterization structure of 3D Gaussian Splatting (3DGS) in computer vision, except that the data-driven photometric rendering loss is replaced by the data-free Kohn-Sham total energy functional. **Core idea: parameterize occupied Kohn-Sham orbitals as signed linear mixtures of floating anisotropic 3D Gaussians, pair them with screened adaptive density fitting built from splat products to reduce peak memory to $\mathcal{O}(M^2)$, and minimize the total variational energy end-to-end via regularized Löwdin orthonormalization and reverse-mode autodiff—achieving sharper accuracy scaling, Pulay-free forces, and protein-scale GPU execution without manual basis augmentation.**

## Method

### Overall Architecture
Given nuclear coordinates and charges $\{{\bm{R}}_a, Z_a\}$, a cloud size $M$, an exchange-correlation functional $E_{\text{xc}}$, a refresh period $K$, and a screening threshold $\tau$, GS-DFT optimizes the Gaussian geometry $\Theta$ and orbital mixing coefficients $\bm{C}$ via unconstrained gradient descent to produce the ground-state energy $E$, electronic density $\rho$, and nuclear forces $\bm{F}_a$. Rather than running an SCF diagonalization loop, GS-DFT starts from a chemically informed cloud initialization and executes an outer refresh loop every $K$ steps: at each refresh, it screens significant Gaussian overlap pairs, builds a detached adaptive auxiliary basis from those pair products, and computes one Cholesky factorization of the auxiliary Coulomb metric. Inside each inner block of $K$ steps, the solver applies a regularized Löwdin orthonormalization to obtain an orthonormal density matrix $\bm{P}$, evaluates the kinetic, nuclear attraction, density-fitted Hartree, and grid-based exchange-correlation energies, and updates $(\Theta, \bm{C})$ jointly with Adam. Upon convergence, a single reverse-mode pass with respect to nuclear positions directly yields Pulay-free Hellmann-Feynman forces.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Nuclei {R_a, Z_a}<br/>Chemically Informed Init (Θ, C)"] --> B["Floating Anisotropic 3D Gaussian Orbitals<br/>(m, l, q) & Signed Coefficients C"]
    B --> C["Adaptive Density Fitting with Screening<br/>Refresh Auxiliary Basis & Cholesky Every K Steps"]
    C --> D["Regularized Löwdin Orthonormalization<br/>Eigenvalue Floor & Stable Backward -> Density P"]
    D --> E["End-to-End Differentiable Variational Optimization<br/>Evaluate Total Energy E & Adam Step on (Θ, C)"]
    E -->|Not Converged / Refresh Every K Steps| C
    E -->|Converged: Single Reverse Pass| F["Output: Energy E, Density ρ<br/>& Pulay-Free Forces F_a"]
```

### Key Designs

**1. Floating Anisotropic 3D Gaussian Orbitals: Breaking Atom-Centered Constraints with $O(3)$ Equivariance**

Conventional GTOs pin basis functions to nuclei and rely on high-angular-momentum spherical harmonics ($p, d, f$ shells) to represent nodal surfaces. GS-DFT instead represents all $N_{\mathrm{occ}}$ occupied orbitals using a shared cloud of $M$ normalized anisotropic 3D Gaussian primitives (splats), each specified by a center $\bm{m} \in \mathbb{R}^3$ and a symmetric positive-definite precision matrix $\bm{A} \in \mathbb{R}^{3\times 3}$:

$$g_{\theta}({\bm{r}}) = \det\!\left(\frac{\bm{A}}{\pi}\right)^{1/4} \exp\!\left\{-\frac{1}{2}({\bm{r}}-{\bm{m}})^{\top}\bm{A}({\bm{r}}-{\bm{m}})\right\}, \quad \bm{A} = \bm{U}(\bm{q})\,\mathrm{diag}(e^{\bm{l}})\,\bm{U}(\bm{q})^{\top}$$

Following 3DGS, the precision matrix is parameterized via a unit quaternion $\bm{q}$ and log-eigenvalues $\bm{l} \in \mathbb{R}^3$, giving nine unconstrained parameters per splat while keeping determinants, inverses, and normalizations closed-form without matrix decomposition. Unlike 3DGS, which composites nonnegative opacities, GS-DFT forms orbitals through signed linear combinations $\psi_k(\bm{r}) = \sum_\mu \bm{C}_{\mu k} g_\mu(\bm{r})$. Propositions B.2 and B.5 prove that signed combinations of displaced positive splats recover arbitrary angular-momentum nodal structure in the limit, while Proposition A.1 guarantees full $O(3)$ equivariance so rigid rotations, translations, and reflections leave every energy term invariant. To stabilize optimization, the authors also introduce a chemically informed initialization placing one quarter of the splats at covalent bond midpoints elongated along the bond axis and allocating the rest to atoms in proportion to nuclear charge with exponents spanning the element's `def2-SVP` range.

**2. Adaptive Density Fitting with Screening: Cutting Two-Electron Memory and Step Cost from $\mathcal{O}(M^4)$ to $\mathcal{O}(M^2)$**

In a floating basis, a static atom-centered auxiliary basis loses accuracy as splats move away from nuclei, while exact evaluation of the four-index Hartree integral scales as $\mathcal{O}(M^4)$ per step. GS-DFT exploits the Gaussian product theorem—every product of two splats is another closed-form Gaussian $g_\mu(\bm{r})g_\nu(\bm{r}) = \bm{K}_{\mu\nu} h_{\mu\nu}(\bm{r})$—to construct an adaptive auxiliary basis $\{h_a\}_{a=1}^{N_{\mathrm{aux}}}$ directly from the cloud's own pair products. Because the overlap matrix entry $\bm{S}_{\mu\nu}$ tracks the weight of each pair, screening out pairs with $|\bm{S}_{\mu\nu}| \le \tau$ (default $\tau = 10^{-7}$) leaves $k = \mathcal{O}(1)$ neighbors per splat in practice, shrinking the auxiliary basis to $N_{\mathrm{aux}} = \mathcal{O}(M)$.

Every $K$ optimization steps (default $K=10$), the auxiliary basis and its Coulomb Gram matrix $\bm{Q}_{ab} = (h_a | h_b)$ are rebuilt, detached from the computation graph, and factorized once via Cholesky decomposition $\bm{L} = \mathrm{chol}(\bm{Q} + \lambda\mathbb{I})$ ($\lambda = 10^{-8}$). Over the next $K$ steps, each iteration performs triangular solves $\bm{d} = \bm{Q}^{-1}\bm{t}$ to evaluate the density-fitted Hartree energy:

$$\tilde{E}_H = \frac{1}{2}\bm{t}^{\top}\bm{Q}^{-1}\bm{t}, \quad \text{where } \bm{t}_a = \sum_{\mu\nu}\bm{P}_{\mu\nu}(g_\mu g_\nu | h_a)$$

Propositions A.4 and A.5 establish that this Dunlap robust fit is a strict lower bound on the exact Hartree energy for semilocal functionals, with its error reset at every refresh to the negligible discarded pairs (vanishing as $\tau \to 0$) and bounded between refreshes by density drift—preventing the optimizer from exploiting surrogate error. Peak memory drops to $\mathcal{O}(M^2)$, and the lone cubic step (Cholesky factorization of $\bm{Q}$) is amortized to $\mathcal{O}(N_{\mathrm{aux}}^3 / K)$.

**3. Regularized Löwdin Orthonormalization: Eliminating Gradient Singularities at Eigenvalue Degeneracies**

Kohn-Sham orbitals must satisfy the orthonormality constraint $\bm{C}^{\top}\bm{S}(\Theta)\bm{C} = \bm{I}$. GS-DFT enforces this identically inside the forward pass through Löwdin orthonormalization, $\bar{\bm{C}} = \bm{C}\bm{G}^{-1/2}$ with occupied Gram matrix $\bm{G} = \bm{C}^{\top}\bm{S}(\Theta)\bm{C}$, turning the constrained variational problem into unconstrained optimization over $(\Theta, \bm{C})$ whose backward pass automatically propagates orthonormality into the splat geometry.

However, floating Gaussians expose two severe numerical failure modes: near-collinear columns or coalescing splats drive $\lambda_{\min}(\bm{G}) \to 0$ in the forward pass, and standard eigendecomposition differentiation contains $(\lambda_i - \lambda_j)^{-1}$ factors that divide by zero at degenerate eigenvalues (including symmetric molecules and orthonormal initializations where $\bm{G} = \bm{I}$). GS-DFT resolves both by flooring eigenvalues in the forward pass via $f(\lambda) = \max(\lambda, \varepsilon\lambda_{\max})^{-1/2}$ ($\varepsilon = 10^{-4}$) and implementing a regularized Fréchet-derivative backward kernel that replaces singular divided differences whenever $|\lambda_i - \lambda_j| \le \delta\lambda_{\max}$ ($\delta = 10^{-4}$) with the average derivative $\frac{1}{2}(f'(\lambda_i) + f'(\lambda_j))$, while zeroing gradients for floored pairs. Proposition A.6 shows this leaves non-degenerate converged solutions untouched while eliminating stalling on symmetric molecules.

**4. End-to-End Differentiable Variational Optimization and Pulay-Free Forces**

Because overlap, kinetic, and anisotropic Coulomb integrals (evaluated via 1D Gauss-Legendre quadrature) are all analytically differentiable—with only $E_{\text{xc}}$ computed on a chunked Becke grid—GS-DFT replaces SCF with direct Adam optimization on $(\Theta, \bm{C})$. On multi-GPU nodes, parameters are replicated while expensive index sets (matrix rows, retained pairs, auxiliary rows, and grid points) and Adam moments are sharded across devices with single all-reduces.

Native differentiability yields an important physical advantage for nuclear forces. In atom-centered bases, basis functions move with the nuclei, so differentiating the converged energy requires nuclear derivatives of every one- and two-electron integral (the Pulay force). Because splat centers are variationally optimized inner variables ($\partial_\Theta E = 0$ at convergence), the envelope theorem eliminates all basis-motion terms, leaving only the explicit electrostatic Hellmann-Feynman derivative $\bm{F}_a = -\partial E / \partial \bm{R}_a$ computed in one reverse pass through $E_{\text{ext}}$ and $E_{\text{BG}}$ (Proposition A.3). Moreover, Proposition A.3 proves that at any imperfectly converged point, the net computed force equals the sum of splat-center gradients ($\sum_a \tilde{\bm{F}}_a = \sum_\mu \partial E / \partial \bm{m}_\mu$), supplying a zero-cost, reference-free convergence check.

### Loss & Training
The training objective is the Kohn-Sham total energy functional $E[\Theta, \bm{C}] = T_s[\bm{P}] + E_{\text{ext}}[\bm{P}] + \tilde{E}_H[\bm{d}] + E_{\text{xc}}[\bm{P}] + E_{\text{BG}}$, optimized in `float64` precision using Adam without weight decay and global gradient norm clipping at 1. The learning rate follows a linear warmup ($T_w = \min(\lfloor T/10 \rfloor, 200)$) to peak $10^{-2}$ and cosine decay to $10^{-4}$. Default solver hyperparameters are $\tau = 10^{-7}$, $K = 10$ ($K = 50$ in several smaller basis-ladder runs), $\lambda = 10^{-8}$, and $\varepsilon = \delta = 10^{-4}$. Training uses level-3 Becke grids for small/medium molecules (evaluated on level-5 grids) and level-2 grids for protein-scale systems. All reported energies on small and medium benchmarks are re-evaluated with exact full four-index ERIs to remove density-fitting error; checkpoints used for force evaluation undergo a three-stage low-learning-rate polish (2,000 steps each at $10^{-3}$, $3\times 10^{-4}$, $10^{-4}$), a frozen-cloud SCF check for $\bm{C}$, and 1,000 final steps at $10^{-4}$.

## Key Experimental Results

### Main Results
The paper evaluates GS-DFT across exchange-correlation rungs, Hartree-Fock ionization potentials, diffuse anions and bond dissociation, accuracy scaling laws, and protein-scale multi-GPU runs. Table 1 compares ethanol energy residuals against the complete basis set (CBS) limit across four XC rungs at matched function count ($M = n_{\mathrm{ao}} = 174$ of `cc-pVTZ`). Table 2 reports peak GPU memory and total energies on five Fragment Molecular Orbital (FMO) protein systems up to 2,742 atoms (10,406 electrons) on a single 4×H100 node (320 GB total memory).

| Functional Rung | Functional | GS-DFT $\Delta_{\text{CBS}}$ (mHa) ↓ | cc-pVTZ $\Delta_{\text{CBS}}$ (mHa) ↓ | % of GTO Functions Used (%M) |
|-----------------|------------|--------------------------------------|---------------------------------------|------------------------------|
| GGA | PBE | **2.3** | 22.8 | <29% |
| Meta-GGA | r2SCAN | **1.8** | 19.9 | <29% |
| Global Hybrid | B3LYP | **16.9** | 21.3 | 77% |
| Range-Separated Hybrid | $\omega$B97M-V | **10.2** | 19.8 | 61% |

| Protein System (FMO) | Atoms | Splats $M$ | GS-DFT Peak Mem. (GB) | Est. DF-GTO Mem. (GB)* | GS-DFT Energy (PBE, Ha) | FMO Ref. Energy (HF/6-31G(d), Ha) |
|----------------------|-------|------------|-----------------------|------------------------|-------------------------|-----------------------------------|
| Trp-cage | 304 | 6,720 | **9.5** | 640 | -7,478.3 | -7,439.0 |
| Defensin | 465 | 10,390 | **16.7** | 1,060 | -13,685.4 | -13,624.0 |
| Insulin | 947 | 21,026 | **40.1** | 2,400 | -25,523.2 | -25,404.2 |
| $\beta$-spectrin CH | 1,755 | 38,794 | **104.2** | 4,850 | -44,255.4 | -44,045.7 |
| 3IFU (chain A) | 2,742 | 60,308 | **229.0** | 8,070 | -69,823.2 | -69,631.4 |

*Note: GTO peak memory is extrapolated from measured density-fitted `cc-pVTZ` runs. All five systems fit on a single 4×H100 node (320 GB) with GS-DFT, whereas all five exceed single-node memory for DF-GTO.

On GW100 Hartree-Fock ionization potentials ($-\varepsilon_{\mathrm{HOMO}}$) at matched `def2-QZVPP` function count, GS-DFT matches GTO references to within 0.008 eV across all four molecules (e.g., 4.950 vs 4.950 eV on $\text{Li}_2$, 9.148 vs 9.149 eV on $\text{C}_6\text{H}_6$). On bare anions ($\text{F}^-$, $\text{OH}^-$) and stretched bonds (LiH, LiF dissociation), GS-DFT uses only the unaugmented `cc-pVXZ` function budget yet achieves lower energies than manually augmented `aug-cc-pVXZ` from TZ onward (and beats `aug-cc-pV5Z` already at QZ). Across systems from 7 to 196 atoms, GS-DFT's energy error decays with power-law exponent $\alpha \in [3.9, 4.6]$ versus $[1.4, 1.7]$ for GTOs—**2.3x steeper on average**, cutting the basis functions needed for 1 mHa error by 5–11x on C/H/N/O molecules.

### Ablation Study
Appendix E ablates the regularized eigensolve, chemically informed initialization, refresh period $K$, and screening threshold $\tau$ (summarized in Tables 3 and 4).

| Config / Ablation | System | Metric (Total Energy Ha / Diff mHa) | Note |
|-------------------|--------|-------------------------------------|------|
| Regularized eigensolve (Full) | $\text{CH}_4$ ($M=86$) | **-40.51841** | stable convergence |
| Plain eigendecomposition | $\text{CH}_4$ ($M=86$) | -40.47054 (**+47.9 mHa**) | stalls due to degenerate eigenvalue gradients |
| Regularized eigensolve (Full) | $\text{C}_6\text{H}_6$ ($M=264$) | **-232.09545** | stable convergence |
| Plain eigendecomposition | $\text{C}_6\text{H}_6$ ($M=264$) | -232.05306 (**+42.4 mHa**) | stalls >40 mHa above regularized run |
| Init S0 (random atom-centered) | Ethanol ($M=144$) | -154.87106 (seed spread 4.6 mHa) | baseline initialization |
| + S1 (element exponent ranges) | Ethanol ($M=144$) | -154.89223 (spread 1.9 mHa) | -21.2 mHa gain, largest single jump |
| + S2/S3 (bond centers & anisotropy) | Ethanol ($M=144$) | -154.89656 (spread 1.7 mHa) | additional -4.3 mHa gain |
| + S4 (charge-proportional, Full) | Ethanol ($M=144$) | **-154.90574** (spread **0.1 mHa**) | -34.7 mHa total gain, near-zero variance |

| Screening Threshold $\tau$ (Alanine Dipeptide, $M=468, K=10$) | Retained Pairs (of 203,560) | Energy (Ha) | 12k-Step Wall Time (s) |
|---------------------------------------------------------------|-----------------------------|-------------|------------------------|
| $\tau = 0$ (unscreened) | 203,560 (100%) | -495.61730 | 11,025 |
| $\tau = 10^{-8}$ | 102,450 (50%) | -495.59341 | 6,310 |
| $\tau = 10^{-7}$ (default) | 94,658 (47%) | -495.63820 | 5,878 |
| $\tau = 10^{-6}$ | 86,488 (42%) | -495.65585 | 5,503 |
| $\tau = 10^{-5}$ | 76,734 (38%) | -495.61626 | 5,019 |

### Key Findings
- **Regularized eigensolve and chemical initialization are critical for reliable optimization**: Removing eigenvalue regularization degrades symmetric molecules like $\text{CH}_4$ and $\text{C}_6\text{H}_6$ by 47.9 mHa and 42.4 mHa respectively. Among initialization components, element-specific `def2-SVP` exponent ranges (S1) and charge-proportional splat allocation (S4) provide the bulk of the 34.7 mHa improvement on ethanol while shrinking seed spread from 4.6 mHa to 0.1 mHa.
- **Refresh period and screening threshold show clear efficiency knees**: On alanine dipeptide, increasing the refresh period from $K=1$ to $K=10$ cuts wall-clock time from 9,629 s to 5,878 s (within 8% of $K=200$ at 5,462 s) without degrading energy. Setting $\tau = 10^{-7}$ prunes 53% of overlap pairs and nearly halves runtime relative to unscreened evaluation.
- **Strong multi-GPU scaling, with clear small-basis crossover boundaries**: Across four H100 GPUs on one node, step-time speedup reaches 3.90–3.95x on larger systems with a 2.7–2.9x per-GPU memory reduction. However, at very small basis counts (e.g., water at $M=24$ matching `cc-pVDZ`), GS-DFT sits below the scaling crossover (+66.6 mHa above PySCF); on C/H/N/O molecules, splats overtake GTOs at $13.3 \pm 2.5$ basis functions per atom, with heavier-element systems like $\text{SF}_6$ crossing over later.

## Highlights & Insights
- **Disciplined cross-domain transfer from 3DGS to quantum mechanics**: Rather than forcing a superficial analogy, the paper cleanly maps out where 3DGS carries over (unconstrained quaternion/log-scale Gaussian parameterization and Adam) and where quantum physics diverges (signed mixing coefficients, non-local $1/r$ Coulomb coupling, and data-free variational bounds in Appendix B.4).
- **Self-consistent adaptive auxiliary basis from splat products**: Exploiting Gaussian product closure to build and screen the auxiliary basis directly from the moving splat cloud—backed by Dunlap's robust fitting error bounds—cleanly resolves the decades-old $\mathcal{O}(M^4)$ barrier that kept floating-orbital methods unscalable since 1967.
- **Theoretical rigor paired with frontier engineering**: Complete proofs for $O(3)$ equivariance, Pulay-free forces, net-force residual diagnostics, and fitting bounds are paired with a sharded JAX solver that pushes differentiable DFT at `cc-pVTZ` scale from 9 atoms (DQC/D4FT/MESS) to 2,742 atoms on a single node.
- **Transferable algorithmic ideas**: Periodically refreshed, overlap-screened auxiliary bases with amortized Cholesky solves can transfer to other long-range $1/r$ particle/field optimization problems (electrostatics, inverse Kohn-Sham, explicitly correlated Gaussians), and the compact floating-Gaussian state is a natural target for amortized neural initialization.

## Limitations & Future Work
- **High iteration count and slower wall-clock convergence than mature SCF**: Jointly optimizing non-convex Gaussian geometry and coefficients with first-order Adam requires thousands of steps, making small- and medium-molecule wall-clock times much slower than fixed-basis SCF codes (e.g., 154 s / 12,000 steps vs PySCF's 1.9 s / 7 cycles on water `cc-pVDZ`). Physics-informed natural gradients or neural amortized initializers are promising next steps.
- **Hybrid functional overhead and protein-scale evaluation caveats**: Exact exchange in hybrid functionals (B3LYP, $\omega$B97M-V) requires per-orbital-pair metric solves scaling with $N_{\mathrm{occ}}^2$ at every step, restricting hybrids to smaller systems. On the protein-scale FMO benchmarks (Table 3), exact $\mathcal{O}(M^4)$ re-evaluation is infeasible, so reported energies retain density-fitting error and are compared against a different level of theory (PBE vs HF/6-31G(d)) rather than an identical-functional reference.
- **Fixed cloud size and small-basis / cusp limitations**: Unlike 3DGS, GS-DFT keeps $M$ fixed without adaptive densification or pruning during optimization. At minimal/DZ basis sizes and for heavier-element systems like $\text{SF}_6$, fixed GTOs still win before the scaling crossover, and Gaussians still lack an exact nuclear cusp.

## Related Work & Insights
- **vs D4FT / DQC / MESS (differentiable DFT frameworks)**: Prior differentiable DFT engines differentiate through fixed or lightly relaxed atom-centered GTOs and hit OOM or single-device limits by ethanol (9 atoms) at `cc-pVTZ`. GS-DFT optimizes floating bases with adaptive density fitting and multi-GPU sharding up to 2,742 atoms with Pulay-free forces, trading off longer wall-clock convergence on small molecules.
- **vs FSGO and early floating-Gaussian models (Frost 1967; Pederson et al. 1988)**: Proposition B.4 proves that classical FSGO is simply the minimal $M = N_{\mathrm{occ}}$ corner of GS-DFT. By removing the four numerical blockers (integral scaling, gradients, optimization at scale, and linear-dependence singularities), GS-DFT unlocks the $M > N_{\mathrm{occ}}$ regime where floating Gaussians surpass standard GTOs.
- **vs ELECTRA and machine-learned electronic structure models**: Data-driven models like ELECTRA predict floating-Gaussian densities from training sets to warm-start conventional solvers, whereas GS-DFT is a purely data-free first-principles solver. The two are naturally complementary: learned predictors could initialize GS-DFT clouds to cut variational optimization steps dramatically.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Unifies 3DGS parameterization, screened adaptive density fitting, and regularized Löwdin orthogonalization to revive and scale floating-Gaussian DFT.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Covers four XC rungs, GW100 ionization potentials, anions, bond dissociation, scaling laws, 2,742-atom multi-GPU proteins, and thorough ablations, though wall-clock parity with SCF and same-functional protein references remain open.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear physical intuition paired with rigorous, transparent appendices on equivariance, Pulay-free forces, fitting bounds, and exact 3DGS distinctions.
- Value: ⭐⭐⭐⭐⭐ Establishes a compelling GPU-native, differentiable, and expert-free basis paradigm for scaling first-principles quantum chemistry.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Towards a Transferable Acceleration Method for Density Functional Theory](../../ICLR2026/physics/towards_a_transferable_acceleration_method_for_density_functional_theory.md)
- [\[ICLR 2026\] Orbital Transformers for Predicting Wavefunctions in Time-Dependent Density Functional Theory](../../ICLR2026/physics/orbital_transformers_for_predicting_wavefunctions_in_time-dependent_density_func.md)
- [\[ICLR 2027\] Learning to Outgrow a Theory: Experimental Discovery Beyond the Initial Hypothesis Space](learning_to_outgrow_a_theory_experimental_discovery_beyond_the_initial_hypothesi.md)
- [\[NeurIPS 2025\] High-order Equivariant Flow Matching for Density Functional Theory Hamiltonian Prediction](../../NeurIPS2025/physics/high-order_equivariant_flow_matching_for_density_functional_theory_hamiltonian_p.md)
- [\[ICLR 2027\] Scale-Split Neural Operator for Memory- and Data-Efficient 3D Turbulence Prediction](scale-split_neural_operator_for_memory-_and_data-efficient_3d_turbulence_predict.md)

</div>

<!-- RELATED:END -->
