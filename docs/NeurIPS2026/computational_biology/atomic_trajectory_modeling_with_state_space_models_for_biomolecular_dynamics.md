---
title: >-
  [Paper Note] Atomic Trajectory Modeling with State Space Models for Biomolecular Dynamics
description: >-
  [NeurIPS 2026][Computational Biology][Molecular Dynamics] ATMOS introduces an all-atom biomolecular dynamics generative framework based on State Space Models (SSM) with a bidirectional Pairformer transition kernel and diffusion decoding, achieving linear temporal complexity and state-of-the-art accuracy on both protein monomers and protein-ligand systems.
tags:
  - Computational Biology
  - "Computational Biology"
  - "molecular dynamics"
  - "state space models"
  - "conformation generation"
  - "diffusion models"
date: 2026-10-27
content_hash: 1d65d0531ecc5ab8
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/computational_biology/atomic_trajectory_modeling_with_state_space_models_for_biomolecular_dynamics/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/computational_biology/atomic_trajectory_modeling_with_state_space_models_for_biomolecular_dynamics/) for clean math rendering, diagrams, and cross-venue search.

# Atomic Trajectory Modeling with State Space Models for Biomolecular Dynamics

**Conference**: NeurIPS 2026  
**arXiv**: [2603.17633](https://arxiv.org/abs/2603.17633)  
**OpenReview**: [https://openreview.net/forum?id=L0wTe8olZP](https://openreview.net/forum?id=L0wTe8olZP)  
**Area**: Computational Biology  
**Keywords**: biomolecular dynamics, molecular dynamics simulation, state space models, conformation generation, diffusion models  
**Web**: [https://en.papernotes.org/NeurIPS2026/computational_biology/atomic_trajectory_modeling_with_state_space_models_for_biomolecular_dynamics/](https://en.papernotes.org/NeurIPS2026/computational_biology/atomic_trajectory_modeling_with_state_space_models_for_biomolecular_dynamics/)  

## TL;DR
ATMOS is the first all-atom biomolecular dynamics generation framework powered by State Space Models (SSMs), coupling a bidirectional Pairformer latent propagator with conditional diffusion decoding to achieve linear computational complexity and superior fidelity across both protein monomers and protein-ligand complexes.

## Background & Motivation
Elucidating the functional mechanisms of biomacromolecules and facilitating structure-based drug discovery fundamentally require understanding dynamic conformational transitions rather than merely analyzing static crystal structures. While classical Molecular Dynamics (MD) simulations remain the gold standard by integrating physical equations of motion, their reliance on femtosecond integration steps makes them computationally prohibitive on biological timescales, frequently failing to sample rare conformational transitions and long-horizon kinetics.

To alleviate this computational burden, deep generative models have emerged along two main paradigms. The first paradigm focuses on thermodynamic ensemble generation (e.g., AlphaFlow, BioEmu), sampling discrete conformations i.i.d. to match the equilibrium Boltzmann distribution; however, these models discard temporal correlations and cannot recover transition pathways. The second paradigm attempts generative trajectory modeling (e.g., MDGen, ConfRover, TEMPO); yet existing architectures either suffer from quadratic attention complexity and autoregressive drift or rely on coarse-grained backbone representations that fail on complex multi-molecular systems such as protein-ligand complexes.

The core tension lies in preserving all-atom geometric precision while maintaining physical consistency and temporal coherence over long horizons at manageable computational cost. Existing sequence models scale poorly with trajectory length and struggle to accommodate heterogeneous molecular entities. **Core idea: formulate biomolecular dynamics as a State Space Model (SSM) sequence generation task, leveraging a recurrent latent phase-space representation to attain linear temporal complexity, an adapted bidirectional Pairformer transition kernel, and an all-atom diffusion decoder for unified monomer and complex trajectory modeling.**

## Method

### Overall Architecture
ATMOS casts biomolecular trajectory generation as conditional autoregressive sequence modeling. Given static chemical context $\mathbf{a}$ (atom types, residue types, and entity flags distinguishing protein from ligand) and initial Cartesian coordinates $\mathbf{x}_1 \in \mathbb{R}^{N \times 3}$, the model autoregressively factorizes the joint trajectory distribution $p_\theta(\mathbf{X} \mid \mathbf{x}_1, \mathbf{a}) = \prod_{t=1}^{T-1} p_\theta(\mathbf{x}_{t+1} \mid \mathbf{x}_{1:t}, \mathbf{a})$.

The architecture integrates three core components: a geometric encoder that maps the instantaneous coordinates into a coupled latent forcing term, a state transition kernel parameterized by an adapted Pairformer that propagates recurrent phase-space memory in $O(1)$ per step, and an EDM-style diffusion decoder that reconstructs the next all-atom coordinates from the evolved latents. A bi-level hierarchical sampling protocol decouples collective conformational transitions from local fluctuations during inference.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Initial Conformation & Context<br/>x_1 in R^{N×3}, a in R^{N×da}"] --> B["Coupled Latent & Geometric Encoding<br/>Atom local attention + distograms"]
    B --> C["Bidirectional Pairformer State Transition<br/>Latent phase-space propagation"]
    C --> D["All-Atom Structure Diffusion Decoding<br/>EDM reverse denoising for x_{t+1}"]
    D --> E["Bi-Level Sampling Protocol<br/>Coarse keyframes + parallel interpolation"]
    E --> F["Output: All-Atom Dynamic Trajectory<br/>X in R^{T×N×3}"]
```

### Key Designs

**1. Compact Coupled Latent & Geometric Encoding: Balancing All-Atom Precision with Sequence Efficiency**

Directly operating at all-atom pairwise resolution across long trajectories incurs prohibitive memory overhead, whereas coarse-graining solely to $C_\alpha$ backbones destroys critical side-chain orientations and ligand-pocket interactions. ATMOS reconciles this trade-off via a coupled latent state $\mathbf{h}_t = (\mathbf{s}_t, \mathbf{z}_t)$ defined over a tokenized sequence of length $L \le N$. Protein atoms are grouped into residue-level single latents $\mathbf{s}_t \in \mathbb{R}^{L \times d_s}$, while ligand atoms retain individual atomic resolution; pair interactions are tracked via $\mathbf{z}_t \in \mathbb{R}^{L \times L \times d_z}$.

At each time step $t$, geometric encoder $\mathcal{E}_\theta$ computes an instantaneous forcing term $\mathbf{v}_t = (\mathbf{v}_t^s, \mathbf{v}_t^z)$. Pair forcing features $\mathbf{v}_t^z[i,j]$ concatenate distance histograms and local frame unit displacement vectors between token centers ($C_\beta$ or ligand atoms). Single forcing features $\mathbf{v}_t^s$ are extracted by an AtomAttentionEncoder operating on atomic charges, elements, and names before mean-pooling to token resolution, injecting current coordinate updates into the recurrent state.

**2. Bidirectional Pairformer State Transition: Parameterizing Neural Phase-Space Dynamics**

Classical SSMs rely on linear time-invariant differential equations that cannot express multi-body nonlinear molecular interactions, whereas causal Transformer attention must attend over the full history with quadratic cost. ATMOS parameterizes transition kernel $\mathcal{T}_\theta$ via an adapted Pairformer $\Phi_\theta$, achieving constant $O(1)$ inference per time step and strict $O(T)$ linear trajectory scaling.

Physically, recurrent latent $\mathbf{h}_t$ acts as a Markovian phase-space representation encoding implicit momentum, inter-atomic forces, and thermostat thermal memory. The kernel evolves the state via current memory, geometric forcing, and time step embeddings:
$$(\mathbf{s}_{t+1}, \mathbf{z}_{t+1}) = \Phi_\theta\bigl(\mathbf{s}_t + \mathbf{v}_t^s + \tau_\theta(\Delta t), \; \mathbf{z}_t + \mathbf{v}_t^z + \tau_\theta(\Delta t)\bigr)$$
The adapted Pairformer consists of 4 blocks incorporating an outer-sum bidirectional information flow ($\mathbf{z}_{ij} \leftarrow \mathbf{z}_{ij} + \mathbf{s}_i + \mathbf{s}_j$) alongside triangle multiplication, triangle attention, and pair-biased self-attention, fully modeling high-order geometric message passing.

**3. Bi-Level Sampling Protocol: Decoupling Collective Motions from High-Frequency Fluctuations**

Autoregressively rolling out coordinates step-by-step in high-dimensional conformational space inevitably accumulates drift and risks structural collapse. Inspired by the separation of slow collective motions from fast thermal fluctuations in biophysics, ATMOS introduces a hierarchical coarse-to-fine sampling strategy comprising a keyframe generator $\mathcal{G}$ and a conditioned interpolator $\mathcal{I}$.

The keyframe generator operates with a coarse stride $\Delta t^{\text{kf}} = u \cdot \Delta t$ ($u > 1$) to establish stable anchor conformations across the energy landscape. Subsequently, conditioned interpolator $\mathcal{I}$ bridges endpoints $(\mathbf{x}_t, \mathbf{x}_{t+\Delta t^{\text{kf}}})$ under remaining time condition $t_{\text{rem}}$, filling all fine-grained frames (e.g., $1\text{ ns}$ steps) in parallel. This protocol eliminates cumulative error cascade while transforming fine trajectory generation into batched GPU execution for massive throughput gains.

### Loss & Training
ATMOS is trained on sub-trajectory windows via Teacher-Forcing with a joint loss:
$$\mathcal{L} = \lambda_{\text{recon}} \mathcal{L}_{\text{recon}} + \lambda_{\text{disto}} \mathcal{L}_{\text{disto}}$$
where latent fidelity loss $\mathcal{L}_{\text{disto}}$ computes cross-entropy over a 64-bin pair distance prediction head ($\lambda_{\text{disto}} = 0.03$), and reconstruction loss $\mathcal{L}_{\text{recon}}$ optimizes an EDM-style diffusion decoder under Kabsch rigid alignment ($\lambda_{\text{recon}} = 4.0$, with ligand atom weight $w_{\text{entity}} = 11.0$ and protein weight $1.0$). Context embedder and diffusion decoder inherit pre-trained weights from Protenix (open-source AlphaFold3 reproduction), while encoder and Pairformer transition kernel are trained from scratch.

## Key Experimental Results

### Main Results
On mdCATH (5,398 protein domains; test sequence similarity to training set averaging only 18.93%), ATMOS was evaluated over 400-frame (1 ns interval) rollouts against equilibrium ensemble models (AlphaFlow-MD, ESMFlow-MD) and trajectory models (MDGen, TEMPO, ConfRover). On MISATO, ATMOS was benchmarked on ligand-in-pocket and full protein-ligand coupled dynamics.

| Dataset | Metric | ATMOS (Ours) | Best Trajectory Baseline | Gain / Advantage |
|---------|--------|--------------|--------------------------|------------------|
| mdCATH | Pairwise RMSD Pearson $r$ ↑ | **0.92** | 0.73 (TEMPO) | +0.19 correlation surge |
| mdCATH | Global RMSF Pearson $r$ ↑ | **0.90** | 0.67 (MDGen) | +0.23 superior fluctuation fidelity |
| mdCATH | Root mean $\mathcal{W}_2$-dist. ↓ | **2.70 Å** | 3.86 Å (MDGen) | 30.1% error reduction |
| mdCATH | t-RMSD Error ↓ | **1.79 Å** | 2.42 Å (TEMPO) | -0.63 Å temporal trajectory fidelity |
| mdCATH | Weak contacts Jaccard $J$ ↑ | **0.65** | 0.57 (MDGen) | +0.08 functional contact capture |
| MISATO (Ligand) | Ligand RMSF Pearson $r$ ↑ | **0.746** | 0.678 (DynamicBind) | Outperforms specialized binding models |
| MISATO (Ligand) | Steric clashes ↓ | **0.030** | 1.825 (DenoisingLD) | Outstanding physical validity |
| MISATO (Complex) | Full $\mathcal{W}_2$-dist. ↓ | **1.567 Å** | 1.992 Å (Boltz-2*) | Superior to full-data trained baseline |

*Note: Boltz-2 was trained on the entire MISATO dataset (potential leakage) and only produces time-independent ensembles (no trajectory t-RMSD).*

### Ablation Study
Systematic ablations were conducted on mdCATH regarding hierarchical sampling and diffusion stochasticity. Efficiency and memory footprints were measured on protein 1gnla01 (139 residues, 400 ns rollout).

| Config | Pairwise RMSD $r$ ↑ | Root mean $\mathcal{W}_2$ ↓ | t-RMSD Error ↓ | Note |
|--------|---------------------|-----------------------------|----------------|------|
| ATMOS Full Model | **0.92** | **2.70** | **1.79** | Bi-level sampling + stochastic SDE |
| w/o bi-level sampling | 0.88 | 3.06 | 2.03 | Direct autoregression accumulates drift |
| Deterministic ODE flow | 0.73 | 3.89 | 3.22 | Deterministic ODE collapses thermal diversity |

In hardware benchmarking for 400 ns all-atom simulation, classical GPU MD (Amber24) required >>10 hours; causal Transformer ConfRover required 0.467 hours with 22.53 GB peak memory; sequential ATMOS required 0.174 hours with 3.445 GB peak memory (2.7× faster, 85% less memory); ATMOS-Parallel compressed runtime to **0.044 hours (~2.6 minutes)**, delivering over 200× speedup compared to standard MD.

### Key Findings
- **Stochastic diffusion is critical for conformational thermal ensembles**: Switching the diffusion SDE to a deterministic ODE caused severe performance collapse (weak contact Jaccard fell from 0.65 to 0.26), proving that molecular dynamics fundamentally requires stochasticity to capture Langevin thermal fluctuations.
- **Bi-level sampling curbs long-range drift**: Removing endpoint-conditioned interpolation degraded t-RMSD error from 1.79 Å to 2.03 Å, confirming coarse keyframes serve as vital conformational anchors over long horizons.
- **SSM unlocks extreme inference scalability**: Maintaining constant per-step memory and compute complexity eliminates quadratic self-attention bottlenecks, enabling scalable long-horizon sampling on commodity hardware (RTX 4090).

## Highlights & Insights
- **Mapping physical phase space to neural state space**: By embedding momentum and thermodynamic force memories into a recurrent latent state, ATMOS aligns neural architectures with Markovian molecular physics under strict linear computational scaling.
- **Hierarchical tokenization preserves all-atom fidelity**: Decoupling residue-level single latents from all-atom coordinate decoding permits fine-grained ligand and side-chain modeling without quadratic memory explosion.
- **Multi-scale temporal decoupling**: The bi-level protocol mirrors natural protein biophysics—slow collective rearrangements dictate global function, while fast local fluctuations sample harmonic basins.

## Limitations & Future Work
- **Author-admitted limitations**: The current implementation trains distinct models for coarse/fine scales across mdCATH and MISATO; a unified foundation model spanning arbitrary timescales remains future work.
- **Observed limitations**: Fixed temporal stride training may introduce sampling biases under non-equilibrium thermodynamic conditions or varying temperatures; extremely rare unbinding or large-scale folding events require further validation on microsecond-scale trajectories.
- **Future directions**: Incorporating continuous-time adaptive step integrators and physics-informed energy conservation losses toward general biomolecular dynamics foundation models.

## Related Work & Insights
- **vs AlphaFlow / BioEmu**: AlphaFlow generates time-independent equilibrium ensembles without temporal ordering; ATMOS formulates sequential trajectories, capturing authentic kinetic paths.
- **vs MDGen / TEMPO**: Prior trajectory generators operate primarily on coarse-grained protein backbones; ATMOS maintains all-atom coordinates and extends naturally to protein-ligand complexes.
- **vs ConfRover**: ConfRover relies on a causal Transformer with quadratic computational scaling; ATMOS leverages State Space Models with constant step complexity, executing 2.7× to 10× faster with 85% less peak memory.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering adoption of State Space Models and bidirectional Pairformers for all-atom biomolecular dynamics.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous validation across equilibrium distributions, trajectory time errors, and hardware throughput on monomer and complex datasets.
- Writing Quality: ⭐⭐⭐⭐⭐ Elegant mathematical formulation, clear biophysical intuition, and clean experimental exposition.
- Value: ⭐⭐⭐⭐⭐ Establishes an essential stepping stone from static structural modeling toward biomolecular dynamics foundation models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] MarS-FM: Generative Modeling of Molecular Dynamics via Markov State Models](../../ICLR2026/computational_biology/mars-fm_generative_modeling_of_molecular_dynamics_via_markov_state_models.md)
- [\[ICLR 2026\] Unified Biomolecular Trajectory Generation via Pretrained Variational Bridge](../../ICLR2026/computational_biology/unified_biomolecular_trajectory_generation_via_pretrained_variational_bridge.md)
- [\[ICLR 2026\] BioMD: All-atom Generative Model for Biomolecular Dynamics Simulation](../../ICLR2026/computational_biology/biomd_all-atom_generative_model_for_biomolecular_dynamics_simulation.md)
- [\[NeurIPS 2025\] BarcodeMamba+: Advancing State-Space Models for Fungal Biodiversity Research](../../NeurIPS2025/computational_biology/barcodemamba_advancing_state-space_models_for_fungal_biodiversity_research.md)
- [\[NeurIPS 2026\] Learning Implicit Bias in Generative Spaces for Accelerating Protein Dynamics Emulation](https://en.papernotes.org/NeurIPS2026/computational_biology/learning_implicit_bias_in_generative_spaces_for_accelerating_protein_dynamics_em/)

</div>

<!-- RELATED:END -->
