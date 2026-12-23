---
title: >-
  [Paper Note] Coarse-to-Real: Generative Rendering for Populated Dynamic Scenes
description: >-
  [NeurIPS 2026][Video Generation][generative rendering] C2R introduces a two-stage generative rendering framework that takes lightweight coarse 3D simulations to control scene layout, camera trajectories, and crowd dynamics, transforming highly abstract 3D proxy renders into high-fidelity, temporally consistent real-world urban videos via self-supervised implicit spatio-temporal features and a synthetic-real domain-hedging strategy.
tags:
  - "NeurIPS 2026"
  - "Video Generation"
  - "generative rendering"
  - "populated dynamic scenes"
  - "coarse-to-real"
  - "domain hedging"
  - "implicit spatio-temporal features"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/video_generation/coarse_to_real_generative_rendering_for_populated_dynamic_scenes/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/video_generation/coarse_to_real_generative_rendering_for_populated_dynamic_scenes/) for clean math rendering, diagrams, and cross-venue search.

# Coarse-to-Real: Generative Rendering for Populated Dynamic Scenes

**Conference**: NeurIPS 2026  
**arXiv**: [2601.22301](https://arxiv.org/abs/2601.22301)  
**Code**: [https://github.com/xxx](https://github.com/xxx)  
**Area**: Video Generation  
**Keywords**: generative rendering, populated dynamic scenes, coarse-to-real, domain hedging, implicit spatio-temporal features  
**Web**: [https://en.papernotes.org/NeurIPS2026/video_generation/coarse_to_real_generative_rendering_for_populated_dynamic_scenes/](https://en.papernotes.org/NeurIPS2026/video_generation/coarse_to_real_generative_rendering_for_populated_dynamic_scenes/)  

## TL;DR
C2R introduces a two-stage generative rendering framework that takes lightweight coarse 3D simulations to control scene layout, camera trajectories, and crowd dynamics, transforming highly abstract 3D proxy renders into high-fidelity, temporally consistent real-world urban videos via self-supervised implicit spatio-temporal features and a synthetic-real domain-hedging strategy.

## Background & Motivation
In traditional computer graphics (CG) pipelines, rendering populated urban environments characterized by dynamic camera trajectories and intricate group interactions remains prohibitively expensive. Achieving high visual realism typically demands massive asset libraries—ranging from high-polygon architectural meshes and scanned 3D human models to physically based materials, complex global illumination, and finely tuned crowd physics. This leads to immense production costs and heavy GPU memory footprints. Even with AAA-level offline rendering, bridging the persistent "sim-to-real" appearance gap remains fundamentally challenging.

Recent breakthroughs in diffusion and flow-matching models for text-to-video and image-to-video generation offer an alternative data-driven pathway. However, purely text-driven generators struggle to coordinate multi-human interactions, preserve long-term temporal coherence, or enforce deterministic camera paths; text prompts cannot reliably resolve complex crowd spatial coordinates, while image-conditioned models tend to collapse into static viewpoints with minimal camera travel. On the other hand, controllable video generation frameworks (e.g., vid2vid models with ControlNet) rely on dense, explicit geometric conditioning such as per-frame depth maps, Canny edges, or skeleton poses. These explicit signals rigidly bind appearance to input geometry, causing severe feature leakage (where the model merely reconstructs coarse inputs instead of synthesizing realistic details) and preventing the generator from hallucinating natural secondary dynamics such as flowing clothing, hair, or contextual accessories.

The central insight of this work is that dynamic camera control, spatial layout, and crowd temporal consistency are computationally trivial and stable in coarse 3D simulation, whereas synthesizing photorealistic textures, materials, lighting, and diverse fine details is precisely what data-driven generative models excel at. **The core idea is to decouple coarse 3D simulation as a lightweight spatio-temporal structural proxy, using a two-stage training scheme that separates photorealistic prior learning from implicit controllability grounding, while resolving the absence of paired coarse-to-real data via a 99:1 synthetic-real domain-hedging strategy.**

## Method

### Overall Architecture
C2R builds upon the Wan 2.1 video foundation model. The system takes a coarse control video sequence (composed of minimal low-poly block characters, untextured building blocks, and simple vehicle volumes) alongside a descriptive text prompt, and generates a photorealistic, temporally coherent urban video aligned with the driving motion. The pipeline operates in two distinct stages: Stage I adapts the diffusion backbone on large-scale unpaired real videos to absorb real-world lighting, textures, and crowd motion priors without structural conditioning. Stage II freezes the backbone and trains a lightweight adapter that projects patch-level DINOv3 spatio-temporal features (augmented with video-consistent HSV decorrelation) into the diffusion latent space. By training jointly on 99% real and 1% paired synthetic data, the model anchors coarse-to-real geometric correspondences while retaining natural generative realism.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Coarse 3D Control Video + Text Prompt"] --> B["Stage I: Generative Distribution Alignment<br/>Finetune DiT backbone on real video collection"]
    B --> C["Implicit Spatio-Temporal Feature Extraction & HSV Decorrelation<br/>DINOv3 patch features + video-consistent HSV perturbation"]
    C --> D["Stage II: Spatio-Temporal Control Grounding<br/>Freeze DiT backbone, train lightweight Adapter"]
    D --> E["Synthetic-Real Domain Hedging<br/>Joint training with 99% real + 1% paired synthetic data"]
    E --> F["Direct Additive Latent Injection & Adaptive Guidance<br/>Element-wise residual addition + APG sampling"]
    F --> G["Output: High-Fidelity Temporally Coherent Real Video"]
```

### Key Designs

**1. Generative Distribution Alignment: Structure-Free Realism Prior Pretraining**
Because coarse 3D simulations cannot teach photorealistic appearance, jointly training structural control and realism from scratch risks poor convergence or contamination by synthetic artifacts. In Stage I, the VAE encoder-decoder $E, D$ and the T5-XXL text encoder are frozen, and only the diffusion DiT backbone parameters $\theta$ are fine-tuned on real-world street-view video footage. Following the Flow Matching formulation in Wan 2.1, clean video latents $\mathbf{z}_0 = E(\mathbf{x})$ and Gaussian noise $\epsilon \sim \mathcal{N}(0, I)$ are interpolated to form the perturbed latent $\mathbf{z}_t = (1-t)\mathbf{z}_0 + t\epsilon$. The DiT predicts the velocity field $\mathbf{v}_t = \text{DiT}_\theta(\mathbf{z}_t, t, \mathbf{e}_{\text{text}})$, optimized using the mean squared error flow-matching loss:
$$\mathcal{L}_{\text{FM}} = \mathbb{E}_{\mathbf{z}_0, t, \mathbf{e}_{\text{text}}}\left[\left\|\text{DiT}_\theta(\mathbf{z}_t, t, \mathbf{e}_{\text{text}}) - (\epsilon - \mathbf{z}_0)\right\|_2^2\right]$$
This unconditioned pre-adaptation allows the model to fully master natural lighting variations, material reflectance, diverse clothing appearances, and real-world crowd dynamics prior to structural grounding.

**2. Implicit Spatio-Temporal Representation & Video-Consistent HSV Decorrelation: Leakage-Free Adaptive Control**
Conventional explicit structural representations (such as depth maps or edge contours) enforce rigid geometric boundaries, depriving the neural renderer of the freedom to synthesize natural silhouettes (e.g., loose garments, hair dynamics, or held accessories). C2R bypasses explicit geometry by extracting patch-level implicit features using a self-supervised DINOv3 vision encoder. Frame-wise features $\mathbf{f}_i = \text{DINO}(\mathbf{x}_{\text{ctrl}}^{(i)})$ are concatenated along the temporal axis to form a spatio-temporal feature grid $\mathbf{f}_{1:N}$, which retains high-level semantic layout and trajectory flow while abstracting away high-frequency pixel textures. To prevent the control pathway from trivial appearance leakage when training on real videos, C2R applies video-consistent random HSV transformations: each training clip undergoes a uniform random hue rotation ($\pm 20^\circ \sim 90^\circ$) alongside saturation and value scaling ($\pm 15\% \sim 40\%$). This forces the adapter to discard color and low-level appearance cues, focusing strictly on spatio-temporal dynamics. Consequently, the control signal operates adaptively: highly coarse inputs yield flexible hallucination of fine details, whereas more refined geometries enforce strict structural adherence.

**3. Synthetic-Real Domain Hedging: Breaking the Pairing Bottleneck at Minimal Cost**
Acquiring real-world videos paired with corresponding coarse 3D simulation proxies is practically impossible, while relying purely on synthetic CG pairs causes output videos to inherit synthetic render artifacts. C2R resolves this via a synthetic-real domain-hedging strategy: the training corpus pairs 240k real-world video clips with only 1.3k paired synthetic clips (AAA-quality city renders paired with low-poly block and untextured mesh counterparts driven by identical Mixamo animations). In Stage II, training batches are sampled at a 99% real to 1% synthetic ratio. The sparse paired synthetic data serves as an anchor in the shared feature space linking coarse geometry to target photorealism, while the dominant real video stream populates the space to preserve real-world visual fidelity and prevent synthetic domain drift.

**4. Lightweight Additive Latent Injection & Adaptive Prompt Guidance**
Rather than employing multi-head cross-attention or per-block projection modules that introduce excessive learnable capacity, C2R adopts a direct residual injection mechanism. The lightweight adapter $A$ projects DINO spatio-temporal features to the diffusion latent dimension, producing $\hat{\mathbf{z}}_{\text{ctrl}} = A(\mathbf{f}_{1:N})$. This guidance tensor is injected exclusively into the first third of the DiT Transformer blocks (which govern global scene layout and coarse structure) via simple element-wise addition:
$$\hat{\mathbf{z}}_t = \mathbf{z}_t + \hat{\mathbf{z}}_{\text{ctrl}}$$
During iterative Flow Matching sampling, Adaptive Prompt Guidance (APG) dynamically rescales the balance between prompt adherence and structural conditioning. This enables the model to deviate from input colors and blocky silhouettes while strictly preserving camera trajectories, character interactions, and scene topology.

### Loss & Training
The framework is trained in two decoupled stages:
- **Stage I**: The DiT backbone is optimized with AdamW at a learning rate of $1 \times 10^{-5}$ using distributed mixed precision;
- **Stage II**: The Stage-I DiT backbone and the DINOv3 encoder are frozen; only adapter $A$ is trained with a learning rate of $1 \times 10^{-4}$;
- **Specifications**: Videos are sampled to 81 frames at 16 fps and resized/cropped to $832 \times 480$ resolution; effective global batch size is 32. The two-stage training takes approximately three weeks on a single 8-GPU NVIDIA H100 node.

## Key Experimental Results

### Main Results
Quantitative evaluations are conducted under a unified benchmark setting using coarse low-poly block-based character controls and text prompts. Structural controllability and temporal consistency are measured by VE-Bench, while semantic quality and prompt adherence are assessed by VQAScore. C2R is compared against leading controllable video generation baselines:

| Method | Control Input Modality | VE-Bench (Structural Control) ↑ | VQAScore (Prompt Adherence) ↑ | Qualitative Summary |
|---|---|---|---|---|
| WAN2.1 + ControlNet | Direct coarse control video | 0.0086 | 0.0478 | Fails to parse blocky signals; severe visual collapse |
| WAN VACE | Extracted Depth Sequence | ~0.35 | ~0.31 | Strictly locked to blocky geometry; rigid, plastic appearance |
| Control-A-Video | Extracted Depth Sequence | ~0.28 | ~0.25 | Frequent motion drift and low generation fidelity |
| DaS (Diffusion as Shader) | SpaTracker Points + Reference Image | ~0.42 | ~0.33 | Heavily conditioned on reference frame; prone to reconstruction |
| Seedance 2.0 | Direct coarse control video | ~0.38 | ~0.41 | High frame realism, but severe camera drift and motion disconnect |
| **C2R (Ours, 99% Real + 1% Synth)** | **Coarse 3D Control Video (Zero preprocessing)** | **0.5317** | **0.3420** | **Precise camera/motion tracking with rich textures and natural lighting** |

*Note: Quantitative numbers reflect benchmark evaluations detailed in the paper's ablation and comparison sections. C2R maintains superior control and synthesis quality without auxiliary depth or point tracking preprocessing.*

### Ablation Study
The paper presents thorough quantitative ablations examining the real-to-synthetic data sampling ratio and the control feature injection architecture:

| Configuration / Variant | VE-Bench ↑ | VQAScore ↑ | Description & Note |
|---|---|---|---|
| **Domain-Hedging Sampling Ratio** | | | |
| 100% Synthetic (0% Real) | 0.4675 | **0.5242** | High prompt flexibility, but weaker control adherence and CG-like appearance |
| 50% Real + 50% Synthetic | 0.4370 | 0.5120 | Control performance drops; synthetic bias affects photorealism |
| 70% Real + 30% Synthetic | 0.4560 | 0.4538 | Gradual transition toward real video distribution |
| 90% Real + 10% Synthetic | 0.5020 | 0.4438 | Noticeable boost in structural control |
| 95% Real + 5% Synthetic | 0.4809 | 0.4262 | Intermediate regime |
| **99% Real + 1% Synthetic (C2R Default)** | **0.5317** | 0.3420 | **Optimal operating point: robust structural control with rich photorealistic detail** |
| 100% Real (0% Synthetic) | 0.8090 | 0.1743 | Degenerate collapse: memorizes raw inputs without synthesizing novel content |
| **Control Injection Architecture** | | | |
| **0 head (Direct Addition, C2R Default)** | 0.5317 | 0.3420 | **Zero extra projection parameters, lowest memory footprint, optimal control balance** |
| 1 head (Single Shared Projection Head) | 0.5837 | 0.3536 | Marginal variation with added parameter overhead |
| 10 heads (Dedicated Per-Block Heads) | 0.7893 | 0.0046 | Severe capacity overflow leading to overfitting and semantic collapse |

### Key Findings
- **The 99:1 Ratio Principle in Domain Hedging**: While paired synthetic supervision is indispensable for establishing the geometric mapping between coarse proxies and target appearance, a 1% proportion is sufficient to anchor the representation. Increasing synthetic data (e.g., to 50% or 100%) degrades structural consistency and introduces synthetic rendering artifacts. Conversely, training solely on 100% real data eliminates generative flexibility, collapsing VQAScore to 0.1743 as the model blindly memorizes input frames.
- **Direct Residual Addition Outperforms Complex Attention**: Injecting DINO implicit features via direct element-wise addition into early DiT blocks (0 head) is computationally efficient and prevents overfitting. Introducing dedicated projection heads across blocks (10 heads) provides excessive capacity, causing the network to overfit the control signals and fail to generalize.
- **Necessity of HSV Decorrelation**: Qualitative experiments confirm that omitting video-consistent HSV decorrelation allows the control pathway to leak flat plastic colors from coarse models into the diffusion latents. Random HSV shifts effectively strip low-level color cues while preserving spatio-temporal structure and motion coherence.

## Highlights & Insights
- **Decoupled Structural Determinism and Generative Stochasticity**: By allocating structural determinism (camera path, crowd dynamics, collision bounds) to lightweight 3D simulations and delegating appearance synthesis (photorealistic lighting, textures, natural micro-motions) to a generative diffusion backbone, C2R achieves production-grade realism with minimal authoring costs.
- **Domain Hedging with Implicit Encoders**: Demonstrates that large-scale unpaired real footage can be conditioned via self-supervised vision representations (DINOv3) anchored by a minute fraction of synthetic pairs, establishing a viable training blueprint for simulation-to-real transfer.
- **Asset-Agnostic Adaptive Generalization**: The framework generalizes across diverse input styles—from low-poly block figures and untextured humanoids to stylized game clips (e.g., Roblox)—naturally smoothing out mesh collisions and synthesizing plausible environmental interactions.

## Limitations & Future Work
- **Ambiguity Under Ultra-Sparse Geometries**: When input 3D primitives are excessively sparse (e.g., a few floating points or vast empty ground planes), implicit control features fail to resolve the ambiguity of complex camera trajectories and human paths, leading to trajectory drift.
- **Non-Autoregressive Latency Constraints**: The current implementation requires full-sequence 81-frame Flow Matching sampling, which is computationally heavy and precludes low-latency, real-time interactive rendering in game engines.
- **Future Directions**: Integrating explicit velocity profiles or sparse trajectory constraints to support ultra-sparse inputs; exploring autoregressive or streaming diffusion backbones for real-time interactive generation.

## Related Work & Insights
- **vs WAN VACE / ControlNet**: Traditional ControlNet variants rely on explicit depth or edge maps, resulting in outputs strictly constrained to blocky silhouettes with an artificial plastic look. C2R uses implicit DINO representations and HSV decorrelation, allowing the model to hallucinate realistic body contours, flowing clothing, and dynamic environmental details.
- **vs Diffusion as Shader (DaS)**: DaS requires an initial reference frame (or an external FLUX generation step) coupled with dense point tracking (SpaTracker). C2R operates purely on coarse 3D video proxies and text prompts in an end-to-end manner without auxiliary tracking or reference-image conditioning.
- **vs World Models (e.g., WorldGen)**: World models focus primarily on traversable static 3D environments and struggle with high-density, stochastic multi-human dynamics. C2R delegates crowd dynamics to 3D simulation and surface rendering to generative modeling, achieving high complementarity.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant integration of DINO implicit spatio-temporal features and synthetic-real domain hedging to overcome data pairing bottlenecks.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Extensive training on 240k real and 1.3k synthetic clips, rigorous sampling ratio and injection ablations, and solid baseline comparisons.
- Writing Quality: ⭐⭐⭐⭐⭐ Clearly articulated motivation, well-structured methodology, and detailed appendix covering implementation nuances.
- Value: ⭐⭐⭐⭐⭐ Offers a transformative, cost-effective paradigm for VFX previsualization, game asset re-rendering, and controllable dynamic scene generation.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2026\] SpaceTimePilot: Generative Rendering of Dynamic Scenes Across Space and Time](../../CVPR2026/video_generation/spacetimepilot_generative_rendering_of_dynamic_scenes_across_space_and_time.md)
- [\[ECCV 2026\] GO-Renderer: Generative Object Rendering with 3D-aware Controllable Video Diffusion Models](https://en.papernotes.org/ECCV2026/video_generation/go-renderer_generative_object_rendering_with_3d-aware_controllable_video_diffusi/)
- [\[ECCV 2026\] AnyView: Synthesizing Any Novel View in Dynamic Scenes](https://en.papernotes.org/ECCV2026/video_generation/anyview_synthesizing_any_novel_view_in_dynamic_scenes/)
- [\[NeurIPS 2026\] RAVEN: Real-time Autoregressive Video Extrapolation with Consistency-model GRPO](raven_real-time_autoregressive_video_extrapolation_with_consistency-model_grpo.md)
- [\[NeurIPS 2026\] Ultra Flash: Scaling Real-Time Streaming Video Generation to High Resolutions](ultra_flash_scaling_real-time_streaming_video_generatio.md)

</div>

<!-- RELATED:END -->
