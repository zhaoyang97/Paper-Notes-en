---
title: >-
  [Paper Note] Scale-Split Neural Operator for Memory- and Data-Efficient 3D Turbulence Prediction
description: >-
  [ICLR 2027][Physics & Scientific Computing][Neural Operator] ScaleSplit-NO decouples 3D turbulence forecasting into a coarse-grid Parent and a zero-initialized local Child, cutting 256^3 NMSE by 53% and training memory by 79%.
tags:
  - ICLR 2027
  - Physics & Scientific Computing
  - 3D Turbulence Prediction
  - Neural Operator
  - Multiscale Modeling
date: 2026-12-19
content_hash: 95f5208af4e923b9
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/physics/scale-split_neural_operator_for_memory-_and_data-efficient_3d_turbulence_predict/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/physics/scale-split_neural_operator_for_memory-_and_data-efficient_3d_turbulence_predict/) for clean math rendering, diagrams, and cross-venue search.

# Scale-Split Neural Operator for Memory- and Data-Efficient 3D Turbulence Prediction

**Conference**: ICLR 2027  
**arXiv**: [2609.38977](https://arxiv.org/abs/2609.38977)  
**OpenReview**: [https://openreview.net/forum?id=PWAAPtzrmu](https://openreview.net/forum?id=PWAAPtzrmu)  
**Area**: Physics & Scientific Computing  
**Keywords**: 3D turbulence prediction, neural operator, multiscale decomposition, memory-efficient training, data-efficient learning  
**Web**: [https://en.papernotes.org/ICLR2027/physics/scale-split_neural_operator_for_memory-_and_data-efficient_3d_turbulence_predict/](https://en.papernotes.org/ICLR2027/physics/scale-split_neural_operator_for_memory-_and_data-efficient_3d_turbulence_predict/)  

## TL;DR
This paper introduces ScaleSplit-NO, a scale-split neural operator that separates 3D turbulence forecasting into a coarse-grid global Parent and a local full-resolution Child trained under separate supervision, cutting prediction NMSE by 53% over the strongest baseline on $256^3$ turbulence while reducing peak training memory by 79% to 3.0 GiB.

## Background & Motivation
High-resolution 3D numerical simulation remains the backbone of turbulence research across fluid dynamics, astrophysics, and urban microclimates, yet simulating a single trajectory can take hours to days and must be rerun for every new initial condition. Learned neural surrogates such as U-Net, Fourier Neural Operator (FNO), MG-TFNO, EddyFormer, and P3D offer single-pass inference, but scaling them to high-resolution 3D fields runs directly into twin walls of memory and data scarcity. Full-field architectures store activations at every voxel—requiring multiple A100 GPUs for up to a day even at $96^3$–$128^3$—while a single $256^3$ snapshot contains tens of millions of values yet benchmark datasets typically contain only hundreds to thousands of frames due to steep simulation and storage costs.

Existing end-to-end multiscale surrogates remain trapped in a trade-off between accuracy and memory. Full-field models extract only one training sample per frame, making them both memory-hungry and prone to overfitting under limited data. Even patch-parallel models like MG-TFNO compute a single loss on the reassembled global field, so every gradient update still depends on the entire full-resolution volume. P3D introduces crop-based training, but to recover out-of-patch context it must either train a global context network over the whole domain or rely on large $128^3$ crops whose accuracy degrades sharply when shrunk.

This paper exploits the physical scale structure of turbulence to bypass this trade-off: large eddies vary slowly in space and exhibit long-range correlations well captured on a coarse grid, whereas small eddies require full resolution but depend mainly on their immediate neighborhood and the surrounding large-scale motion rather than distant fine structures. **Core idea: decouple 3D turbulence prediction into a coarse-grid Parent that forecasts the global next-step coarse field and a local full-resolution Child conditioned on that forecast via zero-initialized pathways, trained under separate supervision so neither model ever processes the full-resolution field, and assemble overlapping patch outputs with Hann windows.**

## Method

### Overall Architecture
Given a 3D field $u_t \in \mathbb{R}^{q \times N^3}$ with $q$ physical channels on an $N^3$ grid, ScaleSplit-NO predicts the next state $u_{t+1}$ by bridging an $R^3$ coarse grid and $p^3$ fine-grid patches through three linear operators: spectral truncation downsampling $D$, zero-padded spectral interpolation $I$, and patch extraction $T_j$. At inference, the Parent forecasts the next-step coarse field from $Du_t$, which is interpolated back to fine resolution and cropped to form the local condition $c_j$; the Child then combines the input patch $T_j u_t$ with $c_j$ to predict the complete target patch $\hat{y}_j$, and overlapping patch predictions are blended via Hann windows to form $\hat{u}_{t+1}$ (fed back autoregressively for multi-step rollouts).

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    U["Input 3D field u_t"] --> D["Spectral downsampling D to coarse input"]
    U --> T["Patch extractor T_j for local fine patch"]
    D --> P["Coarse-Grid Global Parent Forecast<br/>Predict coarse increment & add to input"]
    P --> C["Interpolate I + crop T_j to condition c_j"]
    T --> CH["Conditioned Complete-Patch Child Prediction<br/>Zero-init condition pathway injects context"]
    C --> CH
    CH --> A["Hann-Window Overlapping Patch Assembly<br/>Suppress patch-boundary periodic artifacts"]
    A --> OUT["Assembled full-field prediction u_{t+1}"]
```

### Key Designs

**1. Coarse-Grid Global Parent Forecast: capturing long-range dynamics at low memory**

Local patches lack visibility into surrounding large-scale flows, causing pure crop-based predictors to lose accuracy as patch size shrinks. ScaleSplit-NO assigns a compact FNO Parent to operate on an $R^3$ coarse grid (where $D$ retains only the low spatial frequencies representable on the coarse grid). Because large-scale structures evolve relatively slowly over one step, the Parent predicts the normalized increment $Du_{t+1} - Du_t$ and adds the rescaled change back to the coarse input:

$$P_\phi(z) = z + \mathsf{N}_\Delta^{-1}\!\big(G_\phi(\mathsf{N}_z z)\big), \qquad z = Du_t$$

When whole coarse frames are too few to learn large-scale dynamics (as on JHTDB256's $64^3$ coarse grid), the Parent can itself train on coarse-grid patches (e.g., $32^3$), assembling predicted coarse increments before adding them to $Du_t$. Each coarse patch still spans eight times the physical width of a $16^3$ Child patch along every axis, supplying nonlocal context inaccessible to the Child.

**2. Conditioned Complete-Patch Child Prediction: zero-initialized pathways for imperfect forecasts**

Coarsening removes small-scale eddies that feed back into large-scale evolution (the classic subgrid closure ambiguity in turbulence), so even an ideal coarse predictor cannot determine the exact coarse future from $Du_t$ alone. Rather than forcing the Child to predict a residual on top of the interpolated coarse forecast—which would lock coarse errors into the output—the Child treats the cropped condition $c_j = T_j I P_\phi(Du_t)$ as an auxiliary input alongside $T_j u_t$ and directly predicts the complete target patch $\hat{y}_j$, allowing fine-scale local information to correct Parent errors.

Training the Child from scratch with the imperfect condition doubles the input channels and encourages spurious correlations with Parent forecast errors. Inspired by ControlNet, ScaleSplit-NO first pretrains the Child unconditionally on local patches alone, then fine-tunes it with the condition injected at the lifting layer and after each Fourier block via pointwise linear maps $\beta_\ell$:

$$h_0 = A_x \bar{x} + A_c \bar{c} + b, \qquad h_\ell \leftarrow h_\ell + \beta_\ell(\bar{c})$$

Initializing $A_c$ and all $\beta_\ell$ (including biases) to zero guarantees exact function preservation at the start of fine-tuning, $C_{\theta,0}(x,c) = C_\theta^{\mathrm{pre}}(x)$. Crucially, fine-tuning computes $c_j$ from the frozen Parent's actual predictions rather than the ground-truth coarse target $Du_{t+1}$, aligning training and inference condition distributions.

**3. Separate Three-Stage Supervision & Plug-and-Play Parent Upgrade: matching asymmetric scale data density**

Under spatial homogeneity, a single frame provides only one coarse global sample for the Parent yet yields hundreds to thousands of local training patches for the Child. Joint end-to-end training fails to respect this data-volume asymmetry and degrades Parent accuracy when gradients flow through the Child loss. ScaleSplit-NO therefore trains sequentially in three stages on a single GPU: Parent training (augmented cheaply with all 48 cube rotations and reflections on the coarse grid), unconditional Child pretraining (with twice the depth and width of the Parent), and Child fine-tuning with the Parent frozen.

This decoupling yields two structural advantages. First, peak training memory depends solely on $R^3$, $p^3$, and batch size rather than the full resolution $N^3$ (at $256^3$, a batch of 16 patches of size $16^3$ holds just $1/256$ of one field). Second, because coarse fields require only $R^3/N^3$ of full-field storage (5.3% on MHD64, 1.6% on JHTDB256), one can store additional coarse fields cheaply, retrain a stronger Parent, and swap it into the fixed Child without retraining the Child—with bounded replacement stability established in Appendix Corollary E.4.

**4. Hann-Window Overlapping Patch Assembly: mitigating periodic boundary artifacts**

Because the Child uses FNO layers that implicitly assume periodic boundaries on each patch, non-periodic patches extracted from a larger flow suffer elevated errors near their boundaries—roughly $2\times$ the center error on faces and $4\times$ at corners. At inference, ScaleSplit-NO tiles overlapping patches across the domain (wrapping around on periodic domains, or ending flush at boundaries on non-periodic domains such as urban wind) and blends them with normalized 3D Hann windows $w_j(x)$ (omitting zero endpoints):

$$F(u_t)(x) = \sum_j a_j(x)\,\hat{y}_j(x), \qquad a_j(x) = \frac{w_j(x)}{\sum_k w_k(x)}$$

Because Hann weights peak at each patch interior and decay smoothly toward the faces, every voxel is dominated by patches containing it well inside their boundaries, suppressing boundary artifacts while preserving exact partition-of-unity reconstruction.

### Loss & Training
All three stages minimize the channel-averaged normalized root mean squared error (NRMSE) in normalized units, $\ell(\hat{v}, v) = \frac{1}{q}\sum_{k=1}^q \|\hat{v}_k - v_k\|_2 / \|v_k\|_2$, using AdamW (weight decay $10^{-4}$) and a cosine learning-rate schedule decaying to zero, selecting checkpoints by physical-unit validation MSE. The Parent uses 4 Fourier blocks with hidden width 32 ($24^3$ whole coarse field with 12 modes/axis on MHD64; $32^3$ coarse patches with 16 modes/axis on JHTDB256), while the Child uses 8 Fourier blocks, hidden width 64, 8 modes/axis, and $16^3$ patches (~134.3M parameters). Each epoch samples random patch locations uniformly per frame pair (64 Child patches on MHD64; 256 Child and 8 Parent patches on JHTDB256); neither the Child nor any baseline uses data augmentation, whereas the Parent applies the 48 cube symmetries.

## Key Experimental Results

### Main Results
Evaluation spans two high-fidelity 3D turbulence benchmarks: MHD64 (compressible magnetohydrodynamic turbulence from The Well, $64^3$, 7 coupled channels, testing generalization to an unseen initial condition with 2-step rollout) and JHTDB256 (forced isotropic DNS turbulence downsampled to $256^3$, 4 channels, testing future evolution with 15-step rollout), under both low-data (1/8) and full-data budgets. Metrics are full-field physical-unit NMSE and peak GPU training memory per update.

| Dataset | Method | Low Data (1/8) 1-Step NMSE ($\times 10^{-3}$) | Low Data (1/8) Rollout NMSE ($\times 10^{-2}$) | Full Data 1-Step NMSE ($\times 10^{-3}$) | Full Data Rollout NMSE ($\times 10^{-2}$) | Training Memory (GiB) |
|---------|--------|-----------------------------------------------|------------------------------------------------|------------------------------------------|-------------------------------------------|-----------------------|
| MHD64 | U-Net | 15.5 | 2.83 | 5.97 | 1.30 | 4.6 |
| MHD64 | FNO | 97.6 | 17.2 | 29.5 | 4.96 | 5.5 |
| MHD64 | MG-TFNO | 10.3 | 2.06 | 5.98 | 1.27 | 10.6 |
| MHD64 | EddyFormer | 8.83 | 1.99 | 5.88 | 1.32 | 17.0 |
| MHD64 | P3D | 14.5 | 2.60 | 6.00 | 1.23 | 16.3 |
| MHD64 | ReViT | 93.8 | 16.7 | 58.5 | 10.1 | 2.3 |
| MHD64 | **ScaleSplit-NO** | **6.20** | **1.43** | **4.52** | **1.05** | **2.2** |
| JHTDB256 | U-Net | 10.1 | 14.0 | 6.77 | 8.85 | 31.7 |
| JHTDB256 | FNO | 93.3 | 105 | 40.6 | 43.7 | 35.0 |
| JHTDB256 | MG-TFNO | 28.3 | 50.6 | 24.8 | 15.8 | 19.8 |
| JHTDB256 | EddyFormer | 40.3 | 10.3 | 37.3 | 7.49 | 26.4 |
| JHTDB256 | P3D | 2.65 | 1.64 | 2.20 | 1.48 | 25.6 |
| JHTDB256 | ReViT | 32.1 | 17.0 | 31.7 | 15.7 | 14.3 |
| JHTDB256 | **ScaleSplit-NO** | **1.25** | **1.47** | **1.03** | **0.959** | **3.0** |

On a real-world non-periodic urban wind flow in Montreal (CityFFD on a $500 \times 150 \times 500$ grid, with building signed-distance fields and absolute coordinates as static channels), ScaleSplit-NO lowers one-step fluid-region NMSE by 65.8% relative to U-Net ($1.87 \times 10^{-3}$ vs. $5.46 \times 10^{-3}$) while reducing training memory from 27.1 GiB to 2.8 GiB.

### Ablation Study
Ablations on MHD64 under the low-data (1/8) setting vary conditioning, training protocol, and grid sizes (default: $24^3$ global coarse grid, $16^3$ Child patches, 33% overlap):

| Config | 1-Step NMSE ($\times 10^{-3}$) | Change vs. Default | Note |
|--------|-------------------------------|--------------------|------|
| ScaleSplit-NO (full model) | 6.20 | baseline | 3-stage separate training + zero-init + frozen Parent condition |
| Fine-tuning with coarse target | 10.9 | +75.2% | Largest drop; train-inference condition mismatch |
| Joint Parent–Child training | 7.64 | +23.2% | Breaks independent scale supervision |
| w/o Child fine-tuning | 6.75 | +8.9% | Local patch predictor without global context |
| Residual correction | 6.68 | +7.9% | Struggles to undo imperfect coarse-forecast errors |
| w/o pretraining & zero init. | 6.50 | +5.0% | Training from scratch with noisy condition degrades accuracy |
| Global coarse grid $24^3 \to 16^3$ / $32^3$ | 6.20 / 6.42 | +0.1% / +3.5% | Finer coarse grid overfits more easily on few frames |
| Local Child grid $16^3 \to 12^3$ / $24^3$ | 6.30 / 7.06 | +1.6% / +13.9% | Larger patches yield fewer local samples and weaker locality bias |

### Key Findings
- **Condition-distribution alignment and separate supervision matter most**: Fine-tuning on ground-truth coarse targets (+75.2% error) and joint Parent–Child training (+23.2%) cause by far the largest degradations, confirming that adapting the Child to actual frozen-Parent forecasts while sizing each scale's training independently is essential.
- **Strong data efficiency and storage-efficient upgrades**: With just 1/8 of the data, ScaleSplit-NO comes within 6% of the best full-data baseline on MHD64 and beats the best full-data baseline (P3D) by 43% on JHTDB256. Keeping a 1-trajectory Child fixed and retraining the Parent on coarse fields from all 8 MHD64 trajectories adds only 4.6% full-data storage yet reduces error by 19.5%—surpassing every full-data baseline, whereas adding one full trajectory costs 12.5% storage for only a 10.7% gain.
- **Overlap trades accuracy against 3D inference speed**: On MHD64, increasing patch overlap from 0% to 20% cuts NMSE from $8.87 \times 10^{-3}$ to $6.44 \times 10^{-3}$ (~27% drop), while pushing to 33% (default) and 50% yields smaller gains (6.20 and 6.05) at rapidly rising inference time (26 ms → 81 ms → 182 ms; on JHTDB256, 27% default overlap takes 3.46 s vs. 0.31–0.71 s for scaled-down baselines).
- **Parent forecast value scales with global structure**: Replacing $P_\phi(Du_t)$ with the current coarse input $Du_t$ raises error by 14%–15% on MHD64 with 4–8 trajectories, whereas on isotropic JHTDB256 (which has weak global structure) swapping in stronger Parents gives a modest 1.9% gain and most of the advantage stems from the $512\times$ increase in local patch samples over $128^3$ crops.

## Highlights & Insights
- **Turning physical scale separation into simultaneous memory and sample-efficiency gains**: Instead of building yet another end-to-end multiscale block, ScaleSplit-NO decouples training across scales so coarse grids capture global coupling and small patches exploit local homogeneity. This breaks the resolution-memory bottleneck while multiplying effective training samples per frame by orders of magnitude.
- **ControlNet-style zero initialization to tame imperfect coarse forecasts**: Recognizing that turbulence coarse-graining incurs irreducible closure error, the authors avoid both residual addition and ground-truth teacher forcing, instead pretraining locally and attaching frozen Parent forecasts through zero-initialized layers. This recipe transfers cleanly to weather downscaling, physical super-resolution, and hierarchical spatiotemporal forecasting.
- **Storage-conscious modular upgrades**: In domains where high-resolution DNS archives reach terabytes, upgrading only the coarse Parent using fields that occupy 1%–5% of full storage—without touching the Child—offers a practical mechanism to improve deployed surrogates under tight storage budgets.

## Limitations & Future Work
- **Inference latency from 3D patch overlap**: While training memory is minimal, overlapping 3D patches multiply evaluated voxels ($2.6\times$–$3.4\times$ at default 27%–33% overlap), making JHTDB256 inference (3.46 s/field) noticeably slower than lightweight baselines (0.31–0.71 s). Replacing periodic FNO layers with non-periodic local backbones (e.g., localized convolutions or wavelet operators) could reduce required overlap.
- **Structured-grid and homogeneity assumptions**: Relying on FNO restricts the current method to regular Cartesian grids rather than unstructured meshes common in industrial CFD. Furthermore, weight-sharing across all Child patch positions assumes local statistical homogeneity; strongly inhomogeneous wall-bounded or geometry-dominated flows may need richer geometric conditioning.
- **Storage vs. simulation cost for extra coarse fields**: As noted in the appendix, additional coarse fields in the Parent-upgrade study are downsampled from high-resolution DNS, demonstrating storage efficiency rather than simulation savings. Extending Parent training to cheaper coarse numerical solvers (e.g., LES) while bridging solver-to-DNS domain shift is a natural next step.

## Related Work & Insights
- **vs P3D (Holzschuh et al., 2026)**: P3D combines local crops with a global context network fine-tuned on the full domain (or falls back to large $128^3$ crops on isotropic turbulence); ScaleSplit-NO supplies next-step global context from an independent coarse Parent, enabling $16^3$ patches that cut JHTDB256 NMSE by 53% and training memory from 25.6 to 3.0 GiB, at the cost of slower overlapped inference.
- **vs EddyFormer (Du & Krishnapriyan, 2025) & MG-TFNO (Kossaifi et al., 2024)**: Both incorporate multiscale or patch-based pathways inside an end-to-end full-field training loop, forcing smaller model widths/modes to fit into 40 GB at $256^3$. Separate supervision lets ScaleSplit-NO maintain full Child capacity with 3.0 GiB peak memory and superior low-data generalization.
- **vs U-Net / FNO (Ronneberger et al., 2015; Li et al., 2021)**: Full-field baselines offer fast inference at small resolutions but suffer cubic memory scaling and single-sample-per-frame data inefficiency; ScaleSplit-NO uses standard FNO blocks inside a decoupled multiscale paradigm, showing that training decomposition can unlock dramatic gains without exotic operator layers.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Cleanly unifies turbulence scale physics, decoupled two-operator supervision, and zero-initialized conditional fine-tuning to resolve high-resolution 3D training bottlenecks.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Covers MHD64, JHTDB256, and a real $500 \times 150 \times 500$ urban wind benchmark, backed by low/full-data regimes, energy spectra, multi-seed checks, storage analysis, and error-decomposition theory.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear, disciplined prose where physical intuition, mathematical analysis, and transparent limitations reinforce one another.
- Value: ⭐⭐⭐⭐⭐ Establishes a practical, low-memory, data-efficient, and modularly upgradable blueprint for single-GPU 3D scientific surrogate modeling.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2025\] EddyFormer: Accelerated Neural Simulations of Three-Dimensional Turbulence at Scale](../../NeurIPS2025/physics/eddyformer_accelerated_neural_simulations_of_three-dimensional_turbulence_at_sca.md)
- [\[ICLR 2027\] LunaTP: Enabling Efficient and Scalable Tensor Product for Equivariant MLIPs](lunatp_enabling_efficient_and_scalable_tensor_product_for_equivariant_mlips.md)
- [\[ICLR 2027\] Langevin Flow Maps: Efficient Molecular Dynamics and Transition Path Sampling](langevin_flow_maps_efficient_molecular_dynamics_and_transition_path_sampling.md)
- [\[AAAI 2027\] TIDE: Trajectory-Informed Distillation with Hierarchical Multi-Scale Alignment for Electrolyte Property Prediction](../../AAAI2027/physics/tide_trajectory-informed_distillation_with_hierarchical_multi-scale_alignment_fo.md)
- [\[ICLR 2027\] Walking the Score Manifold: Continuous-time Generative Dynamics on Learned Data Manifolds](walking_the_score_manifold_continuous-time_generative_dynamics_on_learned_data_m.md)

</div>

<!-- RELATED:END -->
