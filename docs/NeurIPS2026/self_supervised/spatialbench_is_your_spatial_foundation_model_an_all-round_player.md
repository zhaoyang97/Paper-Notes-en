---
title: >-
  [Paper Note] SpatialBench: Is Your Spatial Foundation Model an All-Round Player
description: >-
  [NeurIPS 2026][3D Vision][Spatial Foundation Model] A comprehensive deterministic multi-density benchmark evaluating 41 spatial foundation models across 6 paradigms, introducing DA-Next and DA-Next-5M to close the embodied generalization gap.
tags:
  - NeurIPS 2026
  - 3D Vision
  - Spatial Foundation Model
  - 3D Reconstruction
  - Embodied AI
date: 2026-10-30
content_hash: 5f8b9e1a2c3d4e5f
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/self_supervised/spatialbench_is_your_spatial_foundation_model_an_all-round_player/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/self_supervised/spatialbench_is_your_spatial_foundation_model_an_all-round_player/) for clean math rendering, diagrams, and cross-venue search.

# SpatialBench: Is Your Spatial Foundation Model an All-Round Player

**Conference**: NeurIPS 2026  
**arXiv**: [2605.27367](https://arxiv.org/abs/2605.27367)  
**OpenReview**: [https://openreview.net/forum?id=5Fvw97JTqm](https://openreview.net/forum?id=5Fvw97JTqm)  
**Code**: [https://github.com/Ropedia/SpatialBench](https://github.com/Ropedia/SpatialBench)  
**Area**: 3D Vision  
**Keywords**: Spatial Foundation Models, 3D Geometry Reconstruction, Deterministic Multi-Density Benchmark, Embodied Domain Generalization, DA-Next  
**Web**: [https://en.papernotes.org/NeurIPS2026/self_supervised/spatialbench_is_your_spatial_foundation_model_an_all-round_player/](https://en.papernotes.org/NeurIPS2026/self_supervised/spatialbench_is_your_spatial_foundation_model_an_all-round_player/)  

## TL;DR
Addressing fragmented evaluation protocols and severe embodied out-of-distribution blind spots in spatial foundation models, this paper introduces SpatialBench—the first benchmark spanning 6 paradigms and 41 model variants across 19 datasets under deterministic multi-density sampling—reveals fundamental accuracy-scalability trade-offs, and presents the 5.5M-frame DA-Next-5M dataset alongside the DA-Next baseline.

## Background & Motivation
Spatial foundation models are rapidly becoming the foundational visual backbones for embodied AI, robotic manipulation, autonomous driving, and augmented reality, demonstrating an unprecedented ability to reconstruct dense 3D scene geometry and estimate camera poses directly from single-view or multi-view imagery. However, operating in wild, real-world deployment scenarios is fundamentally chaotic and far more demanding than standard static reconstruction benchmarks. Real-world applications require models to remain robust across unpredictable scene domain shifts, severe input density variations ranging from sparse wide-baseline viewpoints to dense continuous video streams, and strict hardware memory and latency limits on edge devices.

Despite rapid algorithmic progress, existing evaluation practices suffer from four critical shortcomings: model paradigm coverage is narrow, typically restricting benchmarks to feed-forward or optimization pipelines while ignoring online streaming, chunk-based, SLAM-based, and test-time training (TTT) architectures; benchmarking lacks standardization, with arbitrary train-test splits, undisclosed subsets, and variable temporal windows hindering reproducible cross-paradigm comparisons; evaluation protocols systematically ignore input sequence density scaling, masking the trade-offs between bounded-memory methods and globally coupled full-attention models; and evaluation domains remain heavily centered on conventional indoor and synthetic objects, neglecting critical embodied domains such as egocentric perception and robotic wrist-mounted views.

These gaps motivate a cross-paradigm, deterministic, density-aware, and domain-diverse benchmark to systematically diagnose and guide spatial foundation models toward becoming true all-round players. **Core idea: construct SpatialBench via 3D-voxel-coverage deterministic multi-density sampling across 6 paradigms to map out the fundamental boundaries between full-context accuracy and bounded-memory scalability, complemented by the 5.5M-frame DA-Next-5M dataset and the DA-Next architecture to eliminate catastrophic generalization failures in embodied viewpoints.**

## Method

### Overall Architecture
SpatialBench comprises a unified benchmarking engine and a domain-tailored baseline model (DA-Next). The benchmarking engine aggregates 19 heterogeneous 3D vision datasets spanning indoor/outdoor, static/dynamic, and third-person/egocentric/wrist-mounted perspectives. Following a five-stage geometric cleaning pipeline and a dedicated DROID bundle adjustment workflow with dynamic foreground masking, deterministic frame indices are generated via a 3D voxel set-cover formulation across four distinct density regimes: Single, Sparse, Medium, and Dense. Unified adapters then interface 31 state-of-the-art models (41 variants) to evaluate five geometric tasks. Building upon the benchmark findings, DA-Next introduces learnable scale tokens and camera conditioning to resolve absolute metric scale ambiguity and eliminate embodied domain collapse.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Heterogeneous 3D Vision Datasets<br/>19 Sources / 546 Scenes"] --> B["Five-Stage Cleaning & DROID Dynamic BA Pipeline"]
    B --> C["Voxel Set-Cover Deterministic Multi-Density Protocols"]
    C --> D["Cross-Paradigm Adapters & Multi-Task Geometry Evaluation"]
    D --> E["Embodied Domain Gap Diagnosis & DA-Next-5M Curation"]
    E --> F["DA-Next Scale-Decoupled Spatial Foundation Model"]
```

### Key Designs

**1. Geometric Cleaning and Dynamic-Decoupled Bundle Adjustment Pipeline: Ensuring Ground-Truth Consistency**
To eliminate measurement artifacts and boundary noise from heterogeneous sensors, all real-world scenes undergo a five-stage cleaning pipeline: valid depth range clipping, flying-point suppression via local spatial gradient thresholding, edge-preserving joint bilateral filtering, small connected-component noise removal, and semantic sky masking for outdoor trajectories. For real-world robot wrist sequences in DROID, a specialized stereo-photometric bundle adjustment pipeline is introduced: S2M2 computes initial metric depth, MapAnything estimates coarse camera poses, and SAM 3 segments dynamic robot grippers and manipulated objects across keyframes to propagate an exclusion mask. Dynamic foreground elements are strictly masked out from the static-world assumption, allowing joint depth-photometric bundle adjustment to resolve globally consistent, artifact-free camera trajectories and point cloud ground truth.

**2. Voxel Set-Cover Deterministic Multi-Density Regimes: Disentangling Sequence Density from Scene Difficulty**
To prevent evaluation bias caused by arbitrary frame picking or variable motion speeds, SpatialBench establishes four standardized density regimes derived deterministically from the same underlying scene. For the Sparse regime, frame selection is formulated as a greedy weighted set-cover problem over the scene's 3D voxel support $\mathcal{V}$: candidate frames $f \in \mathcal{F}$ covering voxel subsets $V_f \subseteq \mathcal{V}$ are selected greedily to maximize cumulative spatial coverage until a fixed frame budget is met, maximizing viewpoint diversity. The Medium regime coarse-grains the voxel grid to favor moderate temporal overlap typical of SLAM and SfM. The Dense regime digests uninterrupted, long-horizon trajectories to benchmark continuous mapping and drift accumulation, while the Single regime isolates single-frame monocular depth priors under a fixed seed index.

**3. Cross-Paradigm Unified Geometry Evaluation: Standardizing Across Six Model Architectures**
SpatialBench introduces unified interface adapters spanning all six modern visual geometry paradigms: optimization-based models (DUSt3R, MASt3R), end-to-end feed-forward transformers (VGGT, $\pi^3$, DA3), online streaming networks (StreamVGGT, InfiniteVGGT, LongStream), chunk-wise assemblers (VGGT-Long, DA3-Streaming), SLAM-hybrid systems (MASt3R-SLAM, VGGT-SLAM), and test-time training architectures (TTT3R, Scal3R, LoGeR). All paradigms are evaluated across five standardized geometric tasks: relative rotation/translation accuracy (RRA, RTA, and AUC curves), global trajectory metrics after Sim(3) alignment (ATE, RPE), single/multi-view depth absolute relative error (AbsRel) and inlier ratios, dense point cloud reconstruction completeness and F-score, as well as prior-conditioned geometric adherence when external depth or pose priors are provided.

**4. DA-Next Embodied Spatial Baseline: Decoupling Absolute Metric Scale with Scale Tokens**
To address the severe domain collapse identified in egocentric and robot-wrist perspectives, the authors curate DA-Next-5M, aggregating 5.5M high-fidelity frames across 22K scenes from simulation and real-world manipulation platforms with extensive domain randomization. DA-Next builds upon the ViT-Giant backbone of DA3, interleaving frame-wise local attention and sequence-wide global attention. Crucially, the model incorporates learnable camera tokens $\mathbf{e}_c$ and scale tokens $\mathbf{e}_s$ alongside image patch tokens $\mathbf{e}_f$. Patch and camera tokens pass through Dual-DPT heads to predict normalized depth maps $\hat{\mathbf{D}}$ and camera ray maps $\hat{\mathbf{R}}$, while the scale tokens feed into a lightweight 3-layer MLP to regress a global metric scale scalar $\hat{S}$, decoupling scale regression from scale-invariant relative structure.

### Loss & Training
DA-Next is trained end-to-end using a multi-task loss combining five objective terms:
$$\mathcal{L} = \mathcal{L}_{\text{depth}} + \alpha \mathcal{L}_{\text{grad}} + \mathcal{L}_{\text{ray}} + \mathcal{L}_{\text{pmap}} + \mathcal{L}_{\text{scale}}$$
with $\alpha = 1$. To remove metric scale ambiguity across heterogeneous sources during training, all ground-truth world points $\mathbf{P}$, depths $\mathbf{D}$, and camera translations $\mathbf{t}$ are canonicalized to the first camera frame and normalized by the average $\ell_2$ point norm:
$$S = \frac{1}{|\Omega|} \sum_{p \in \Omega} \|\mathbf{P}_p\|_2$$
The scalar $S$ serves as the regression target for the scale head. The scale loss is formulated in a log-compressed space to stabilize gradients across diverse scene dimensions:
$$\mathcal{L}_{\text{scale}} = \|f_{\log}(\hat{S}) - f_{\log}(S)\|_1, \quad \text{where} \quad f_{\log}(\mathbf{x}) = \frac{\mathbf{x}}{\|\mathbf{x}\|} \cdot \log(1 + \|\mathbf{x}\|)$$
Depth and ray losses use confidence-weighted $\ell_1$ objectives with logarithmic confidence regularizers ($\gamma = 1.0, \beta = 0.2$), while multi-scale gradient differences $\mathcal{L}_{\text{grad}}$ preserve sharp depth boundaries across $J=3$ scales, and 3D back-projected point-map loss $\mathcal{L}_{\text{pmap}}$ enforces explicit geometric consistency. Stochastic camera pose conditioning is applied during training with a probability $p=20\%$.

## Key Experimental Results

### Main Results
SpatialBench evaluates 41 model variants across 19 datasets under deterministic density settings. The table below presents representative models from each paradigm across single-frame, sparse, medium, and dense inputs.

| Paradigm | Model | #Params (M) | Single AbsRel↓ | Sparse AbsRel↓ | Sparse AUC@30↑ | Medium ATE↓ | Medium F-Score↑ | Dense ATE↓ | Dense F-Score↑ |
|---|---|---|---|---|---|---|---|---|---|
| Optimization | DUSt3R | 571.2 | 0.385 | 0.257 | 0.498 | 1.691 | 0.343 | OOM | OOM |
| Optimization | MASt3R | 688.6 | 0.456 | 0.209 | 0.568 | 1.911 | 0.370 | OOM | OOM |
| Feed-Forward | VGGT | 1256.5 | 0.184 | 0.105 | 0.700 | 0.727 | 0.661 | OOM | OOM |
| Feed-Forward | $\pi^3$ | 958.7 | 0.478 | 0.092 | 0.742 | 0.565 | 0.649 | 16.39 | 0.332 |
| Feed-Forward | DA3-Giant | 1355.7 | 0.368 | 0.095 | 0.785 | 1.161 | 0.742 | OOM | OOM |
| Online Streaming | StreamVGGT | 1256.5 | 0.219 | 0.154 | 0.598 | 4.940 | 0.397 | 26.90 | 0.251 |
| Online Streaming | InfiniteVGGT | 1256.5 | 0.217 | 0.154 | 0.596 | 4.964 | 0.402 | 27.01 | 0.254 |
| Online Streaming | LongStream-B | 1190.6 | 0.523 | 0.153 | 0.549 | 0.925 | 0.135 | 5.766 | 0.083 |
| Chunk-wise | VGGT-Long | 1256.5 | 0.184 | 0.105 | 0.700 | 0.512 | 0.633 | 8.467 | 0.467 |
| Chunk-wise | DA3-Streaming | 1355.7 | 0.368 | 0.095 | 0.785 | 0.563 | 0.725 | 8.575 | 0.516 |
| Test-Time Training | TTT3R | 793.3 | 0.247 | 0.202 | 0.469 | 2.343 | 0.294 | 21.07 | 0.173 |
| Test-Time Training | Scal3R | 1266.1 | 0.227 | 0.114 | 0.732 | 0.400 | 0.671 | 2.396 | 0.498 |
| Test-Time Training | LoGeR | 1254.6 | 0.251 | 0.095 | 0.687 | 0.591 | 0.504 | 5.217 | 0.335 |
| **Embodied (Ours)** | **DA-Next** | 1303.8 | **0.166** | **0.050** | **0.809** | 1.442 | 0.727 | OOM | OOM |

*Note: OOM denotes out-of-memory (>140GB VRAM). Compared with DA3-Giant, DA-Next achieves a 47.4% and 59.3% reduction in depth AbsRel on sparse and medium regimes, alongside a +3.1% and +5.5% improvement in pose AUC@30.*

### Ablation Study
To investigate the true performance dynamics of test-time training (TTT) across varying sequence densities, the table below contrasts three base feed-forward architectures against their TTT descendants:

| Input Density Setting | Model Pair (Base → TTT) | Pose AUC@30 ↑ | Trajectory ATE ↓ | Empirical Observation & Mechanism Analysis |
|---|---|---|---|---|
| **Sparse (4–15 frames)** | CUT3R → TTT3R | 0.519 → 0.470 | — | Wide baselines lack continuity; TTT gradient updates degrade base geometry |
| Sparse (4–15 frames) | VGGT → Scal3R | 0.700 → 0.732 | — | Global Context Memory offers slight pose regularization on few keyframes |
| Sparse (4–15 frames) | $\pi^3$ → LoGeR | 0.742 → 0.708 | — | Sliding-window adaptation overfits without sufficient temporal overlap |
| **Medium (Moderate overlap)** | CUT3R → TTT3R | 0.469 → 0.493 | 2.68 → 2.34 | Moderate overlap stabilizes online updates, slightly reducing drift |
| Medium (Moderate overlap) | VGGT → Scal3R | 0.687 → 0.670 | 0.73 → 0.40 | ATE drops by 45.2% due to chunked context, while local pose AUC slightly regresses |
| Medium (Moderate overlap) | $\pi^3$ → LoGeR | 0.749 → 0.714 | 0.57 → 0.57 | Trajectory error plateaus as local window constraints counterbalance gains |
| **Dense (Continuous stream)** | CUT3R → TTT3R | 0.165 → 0.321 | 25.5 → 21.1 | AUC@30 nearly doubles (+94.5%) and ATE decreases by 17.5% |
| Dense (Continuous stream) | VGGT → Scal3R | N/A (OOM) → **0.480** | N/A (OOM) → **2.40** | Base VGGT crashes with OOM; TTT unlocks long-sequence feasibility |
| Dense (Continuous stream) | $\pi^3$ → LoGeR | 0.524 → 0.598 | 16.4 → **4.60** | Trajectory drift drops dramatically by 72.0%, successfully anchoring long sequences |

### Key Findings
- **Full-context attention defines accuracy; bounded memory unlocks scalability**: In memory-unconstrained and bounded-length settings ($N \le 800$), feed-forward architectures with global cross-attention (DA3-Giant, $\pi^3$) dominate the accuracy Pareto frontier. However, they catastrophically crash with OOM on dense long sequences, where bounded-memory streaming and chunked models remain functional at the expense of slightly degraded pairwise depth precision.
- **TTT is not a universal free lunch**: Test-time training exhibits an extreme density dichotomy: on dense video streams, LoGeR and Scal3R reduce drift by over 70% or enable inference where base models OOM. Conversely, on sparse wide-baseline inputs, the absence of continuous temporal overlap causes online test-time optimization to overfit, leading to performance regression.
- **Embodied wrist and egocentric views represent the primary failure mode**: Cross-model performance degrades sharply when transitioning from standard indoor rooms to egocentric and robot-wrist perspectives due to heavy occlusion, fast dynamic motions, and extreme close-ups. Incorporating targeted, high-quality in-domain data (DA-Next-5M) into DA-Next halves depth error, proving that targeted domain data curation outweighs raw volume scaling.

## Highlights & Insights
- **Deterministic Voxel Set-Cover Frame Sampling**: By formalizing frame selection as a 3D voxel set-cover optimization rather than relying on uniform time intervals, SpatialBench guarantees physical viewpoint diversity and eliminates benchmarking noise caused by camera trajectory speed variations.
- **Unified Cross-Paradigm Benchmark Taxonomy**: Unifying 6 paradigms under a single standardized API provides the visual geometry community with its first rigorous look at the trade-offs between memory footprint, inference latency, drift accumulation, and geometric precision.
- **Decoupled Scale Tokens for Metric Geometry**: Regressing a global metric scale factor via dedicated scale tokens supervised by a log-compressed $\ell_1$ loss allows the transformer backbone to preserve scale-invariant feature representations while simultaneously recovering metric scale for robotics applications.

## Limitations & Future Work
- **Dense Streaming Memory Bottleneck Remains**: Although DA-Next achieves state-of-the-art depth and camera pose precision on sparse and medium sequences, its full-attention backbone still OOMs on thousand-frame dense streams, necessitating future integration with streaming memory buffers.
- **Dependence on Multi-Stage Filtering for Data Curation**: Ground-truth curation for dynamic robot data currently chains multiple external foundation models (SAM 3, S2M2, MapAnything), forming a complex pipeline rather than an end-to-end self-supervised filter.
- **Depth Smoothing under Extreme Close-Up Manipulation**: In rapid manipulation with dynamic contact boundaries and hand occlusions, slight edge smoothing persists around object-gripper contact interfaces.

## Related Work & Insights
- **vs E3D-Bench**: While E3D-Bench evaluated multiple geometric tasks for feed-forward models, it omitted online streaming, chunk-based, and TTT paradigms. SpatialBench comprehensively covers all 6 paradigms and introduces standardized multi-density evaluation and embodied domains.
- **vs DUSt3R / MASt3R**: DUSt3R established pairwise pointmap representations but requires quadratic pairwise graph optimization, leading to prohibitive latency and OOM on dense inputs. In contrast, feed-forward architectures evaluated in SpatialBench operate at a fraction of the inference time while delivering superior global geometry.
- **vs Depth Anything 3 (DA3)**: DA3 delivers robust relative visual geometry but lacks explicit metric scale estimation and collapses in robotic wrist views. DA-Next resolves these limitations by introducing dedicated scale tokens and the DA-Next-5M dataset.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes the first standardized cross-paradigm, multi-density benchmark for spatial foundation models and reveals fundamental accuracy-scalability boundaries across sequence lengths.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates 41 model variants across 19 datasets, 546 scenes, 4 density regimes, and 5 downstream geometry tasks with exhaustive ablations and GT prior injection.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous methodology, comprehensive mathematical formulation, and exceptionally clear synthesis of empirical insights.
- Value: ⭐⭐⭐⭐⭐ Provides an indispensable, reproducible benchmark for the 3D vision community, while DA-Next-5M and DA-Next provide a vital stepping stone for embodied spatial intelligence.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] One Loss to Rule Them All: Marked Time-to-Event for Structured EHR Foundation Models](one_loss_to_rule_them_all_marked_time-to-event_for_structured_ehr_foundation_mod.md)
- [\[ICML 2026\] FLAG: Foundation Model Representation with Latent Diffusion Alignment via Graph for Spatial Gene Expression Prediction](../../ICML2026/self_supervised/flag_foundation_model_representation_with_latent_diffusion_alignment_via_graph_f.md)
- [\[NeurIPS 2026\] MONROE: A Molecular Foundation Model for In-Context Probabilistic Inference](https://en.papernotes.org/NeurIPS2026/self_supervised/monroe_a_molecular_foundation_model_for_in_context_probabilistic_inference/)
- [\[NeurIPS 2026\] Diffusion Meta-Prompting and Steering for Generalizable Foundation Model Adaptation](https://en.papernotes.org/NeurIPS2026/self_supervised/diffusion_meta_prompting_and_steering_for_generalizable_foundation_model_adaptat/)
- [\[NeurIPS 2026\] ScreenShot: A Foundation Model for Few-Shot Combination Drug Screening](https://en.papernotes.org/NeurIPS2026/self_supervised/screenshot_a_foundation_model_for_few-shot_combination_drug_screening/)

</div>

<!-- RELATED:END -->
