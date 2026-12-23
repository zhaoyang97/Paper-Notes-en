---
title: >-
  [Paper Note] CADBench: A Multimodal Benchmark for AI-Assisted CAD Program Generation
description: >-
  [ICLR 2027][3D Generation & Editing][CAD Program Generation] A unified 18,000-sample multimodal benchmark across six dataset families, five clean/shifted input modalities, and six metrics evaluating eleven CAD models over 1.4M+ programs.
tags:
  - ICLR 2027
  - 3D Generation & Editing
  - CAD Program Generation
  - Multimodal Benchmark
  - Modality Shift Robustness
date: 2026-12-19
content_hash: 62a3eed87bd39ffb
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/3d_generation/cadbench_a_multimodal_benchmark_for_ai-assisted_cad_program_generation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/3d_generation/cadbench_a_multimodal_benchmark_for_ai-assisted_cad_program_generation/) for clean math rendering, diagrams, and cross-venue search.

# CADBench: A Multimodal Benchmark for AI-Assisted CAD Program Generation

**Conference**: ICLR 2027  
**arXiv**: [2605.10873](https://arxiv.org/abs/2605.10873)  
**OpenReview**: [https://openreview.net/forum?id=sl18wlwHr6](https://openreview.net/forum?id=sl18wlwHr6)  
**Code**: [https://github.com/anniedoris/CADBench](https://github.com/anniedoris/CADBench)  
**Area**: 3D Generation & Editing  
**Keywords**: CAD program generation, multimodal benchmark, B-rep complexity stratification, modality shift robustness, geometric fidelity evaluation  
**Web**: [https://en.papernotes.org/ICLR2027/3d_generation/cadbench_a_multimodal_benchmark_for_ai-assisted_cad_program_generation/](https://en.papernotes.org/ICLR2027/3d_generation/cadbench_a_multimodal_benchmark_for_ai-assisted_cad_program_generation/)  

## TL;DR
CADBench introduces a unified multimodal benchmark for AI-assisted CAD program generation spanning six source families, 18,000 complexity-stratified and diversity-sampled parts, five clean and shifted 2D/3D input modalities, and six complementary metrics, benchmarking eleven specialized and general-purpose models across more than 1.4 million generated programs to expose failure modes in geometric complexity, modality shift, and metric-dependent rankings.

## Background & Motivation
Computer-aided design (CAD) encodes solid geometry as structured, parametric programs that allow engineers to edit, re-parameterize, and manufacture parts, yet authoring detailed models such as aerospace components often takes weeks of expert effort. Recent AI-assisted systems aim to generate executable CAD programs (e.g., CadQuery scripts or feature trees) directly from 2D images or 3D meshes, spanning CAD-specialized pipelines such as CADFit, CADEvolve, CAD-Recode, Cadrille, and CAD-Coder as well as general-purpose vision-language models (VLMs).

Evaluation, however, has remained fragmented and behind modeling progress. Existing methods are typically tested on single-source splits such as DeepCAD, Fusion 360 Gallery, or MCB, which restrict operations to sketch-and-extrude or fixed mechanical categories and rarely control for geometric complexity or shape redundancy, overestimating performance on simple, repetitive parts. Moreover, prior evaluations rely heavily on clean, idealized renders or exact meshes rather than noisy geometry, photorealistic lighting, or alternative view layouts, while reporting inconsistent point sampling counts, incompatible alignment schemes (bounding-box corners or centroids versus continuous Procrustes alignment), and narrow geometric metrics that omit surface fidelity, executability, or program compactness.

With DINOv3 visual embeddings capable of uniformly representing 3D assets across heterogeneous file formats (STEP, STL, GLB, OBJ), standardized continuous Procrustes alignment, and openly licensed multi-source 3D corpora (DeepCAD, Fusion 360, ABC, MCB, Objaverse), it is now feasible to build a reproducible, license-unencumbered diagnostic testbed. **Core idea: combine six cross-source benchmark families, B-rep face-count stratification with DINOv3 diversity sampling, five standardized clean and shifted 2D/3D input modalities, and a Procrustes-aligned six-metric suite covering geometric fidelity, executability, and compactness to diagnose where CAD program generators succeed and fail.**

## Method

### Overall Architecture
CADBench operates as an end-to-end curation, modality synthesis, and evaluation pipeline. Raw 3D and CAD assets from five public repositories (DeepCAD, Fusion 360, ABC, MCB, and Objaverse) are filtered into single-body parts, cleaned of pseudo-STEP wrappers or non-watertight defects, and organized into six benchmark families; B-rep face-count stratification and DINOv3 multi-view clustering then select 18,000 representative shapes. Each sample is synthesized into three 2D image modalities and two 3D mesh modalities, passed to evaluated mesh- or image-conditioned models to generate executable CAD programs, and finally executed in a CAD kernel and aligned via continuous Procrustes analysis to compute six metrics across geometric fidelity, executability, and program compactness.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Five Public 3D/CAD Sources<br/>DeepCAD / Fusion 360 / ABC / MCB / Objaverse"] --> B["Six Cross-Source Benchmark Families<br/>Single-body filter / Pseudo-STEP removal / Watertight repair"]
    B --> C["Complexity Stratification & Diversity Sampling<br/>B-rep face-count tiers + DINOv3 8-view k-means"]
    C --> D["Five Clean & Shifted Input Modalities<br/>SV / MV / PBR images + Clean / Noisy meshes"]
    D --> E["Model Inference<br/>Mesh-conditioned models / Image-conditioned VLMs & specialists"]
    E --> F["Three-Axis Six-Metric Evaluation Suite<br/>Procrustes alignment → IoU / SIoU / CD + VSR + Token / Op"]
```

### Key Designs

**1. Six Cross-Source Benchmark Families: Covering sketch-extrude baselines, full-operation CAD, and out-of-distribution geometry**

Single-dataset evaluations conflate operation coverage with domain generalization and leave out realistic mechanical and organic objects. CADBench curates 3,000 samples per family (18,000 total) across six complementary groups: CAD-Base (B) draws from the GenCAD DeepCAD test split (filtered to 6,210 deduplicated single-body parts) and CAD-Fusion (F) combines Fusion 360 Reconstruction and Segmentation (37,184 single-body parts) to maintain continuity with prior literature. CAD-Extrude (E) and CAD-All-Ops (A) are carved from the one-million-part ABC corpus after removing multi-body assemblies, stray surfaces, pseudo-STEP wrappers containing `TRIANGULATED_FACE`, and text/image sketch entities (`BTMSketchTextEntity`, `BTMSketchImageEntity`), then partitioned by original FeatureScript histories into pure sketch-and-extrude models (~126K) versus models using richer operations such as fillet, revolve, chamfer, loft, sweep, and internal/external threads (~62K). To bridge toward practical downstream geometry, CAD-Mechanical (M) repairs and deduplicates the MCB test set (7,106 single-body watertight parts, covering 67 of 68 mechanical classes), while CAD-Organic (O) filters Objaverse to five CAD-relevant categories (Furniture-Home, Science-Technology, Architecture, Cars-Vehicles, Electronics-Gadgets; 226,865 raw) and applies PyMeshLab manifold repair and deduplication to retain 20,148 single-body parts. CC3D is intentionally excluded from aggregate scoring because it requires separate institutional data-use agreements, preserving full artifact-level reproducibility.

**2. Complexity Stratification & Diversity Sampling: Eliminating easy-shape bias and visual redundancy**

Random test splits are dominated by simple primitives and near-duplicate shapes that mask degradation on hard geometries. For STEP-based families (B, F, E, A), CADBench stratifies parts into Low (L), Medium (M), and High (H) complexity tiers using B-rep face count, a geometry proxy shown to correlate strongly with expert-perceived CAD modeling difficulty. Thresholds start from three equal intervals in log face count and are iteratively adjusted for right-skewed distributions so each bin retains at least 1,000 candidates; mesh-only families (M, O) omit face-count stratification because triangle counts reflect tessellation density rather than semantic CAD complexity.

To ensure broad geometric coverage across heterogeneous 3D formats (STEP, STL, GLB, OBJ), every object is rendered into eight grayscale isometric views using pythonOCC and encoded with `dinov3-vitb16-pretrain-lvd1689m` to obtain averaged 768-dimensional feature vectors. CADBench runs $k$-means clustering ($k=1{,}000$ per complexity tier in B/F/E/A; $k=3{,}000$ across the full pool in M/O) and selects the nearest neighbor to each centroid. This two-stage pipeline raises average B-rep face count to 117.62 (versus 12.94 for DeepCAD and 25.97 for Omni-CAD) while reducing mean pairwise cosine similarity to 0.417–0.428 (below DeepCAD's 0.533 and Omni-CAD's 0.483), yielding a substantially harder and less redundant testbed.

**3. Five Clean & Shifted Input Modalities: Quantifying robustness under realistic downstream observations**

Idealized renders and exact meshes fail to capture sensor noise, material variation, and view-layout shifts encountered in practice. CADBench generates five standardized modalities per sample. On the 3D side, STEP files (tessellated via CadQuery) and OBJ/GLB files (converted via trimesh) are centered and normalized into $[-1,1]^3$ as clean STL meshes; noisy meshes are then synthesized through PyMeshLab isotropic remeshing, vertex Gaussian noise injection ($\sigma=0.005$), and Laplacian smoothing. On the 2D side, PyVista renders $1200\times 1200$ single-view (SV) isometric grayscale images with a matte neutral finish (`#BFBEBA`) under 50 jittered softbox lights, and stitches four distinct isometric views into a composite multi-view (MV) image; Pyrender additionally produces physically-based renders (PBR) with random RGB albedo, metallicity and roughness sampled from $U(0.05,0.95)$, textured ground planes (asphalt, grass, brick, concrete), three-point lighting, and a $60^\circ$ perspective FOV scaled to the bounding sphere to prevent cropping. All image-conditioned models are evaluated on these unified renders without tailoring image formats to any model's training-time convention.

**4. Three-Axis Six-Metric Evaluation Suite: Standardizing alignment and capturing fidelity-executability-compactness trade-offs**

Prior comparisons suffer from mismatched alignment protocols and incomplete geometric metrics. Before scoring, CADBench aligns each generated solid $\Omega_g$ to the ground-truth solid $\Omega_t$ via continuous Procrustes analysis: translating centroids, scaling by $\sqrt{\operatorname{tr}(\mathbf{I})/(2\mathrm{Vol})}$ from the inertia matrix and volume, and exhaustively selecting the optimal rotation $\mathbf{R}^\star$ among the four valid $SO(3)$ principal-axis alignments that maximizes volumetric IoU (ground-truth meshes are also scaled to unit max bounding-box length for Chamfer Distance consistency).

Scoring spans three axes and six primary metrics. For **geometric fidelity**, CADBench pairs Volumetric IoU (global voxel occupancy overlap) and symmetric Chamfer Distance (CD, local point-surface error) with bidirectional thresholded Surface IoU (SIoU):

$$\text{SIoU}=\frac{1}{2}\left(\frac{1}{|\hat{P}|}\sum_{x\in\hat{P}}\mathbb{I}\!\left[\min_{y\in P}\|x-y\|_{2}<\tau\right]+\frac{1}{|P|}\sum_{y\in P}\mathbb{I}\!\left[\min_{x\in\hat{P}}\|x-y\|_{2}<\tau\right]\right)$$

where $\tau$ is $1\%$ of the target bounding-box diagonal, separating cases where global volume matches but fine surface details are missing from cases where surfaces lie close but enclosed thickness is wrong. Split-level median IoU and SIoU count failed executions as zero, while median CD is computed over valid executions. **Executability** is measured by Valid Shape Rate ($\text{VSR}=1-\text{IR}$), the fraction of programs executing cleanly in the CAD kernel to produce a valid solid. **Program compactness** tracks generated Token Count and CAD Operation Count, and aggregate leaderboard scores weight each split by sample count.

## Key Experimental Results

The authors evaluate eleven systems—four mesh-conditioned specialists (CADFit, CAD-Recode, CADEvolve, Cadrille), six general-purpose VLMs (Claude Opus 4.7, Gemini 3.1 Pro, GPT-5.4, Kimi K2.6, Qwen 3.5 27B/9B), and one image-conditioned CAD specialist (CAD-Coder)—generating over 1.4 million CAD programs. Deterministic models (CADFit, CAD-Coder) run once per modality, while all stochastic models run three independent trials. General-purpose VLMs use a fixed CadQuery prompt (max 4,096 tokens, thinking disabled where applicable such as Qwen 3.5 and Kimi K2.6).

### Main Results

Aggregate CADBench performance under idealized inputs—clean meshes for mesh-to-CAD models and single-view grayscale renders (SV) for image-to-CAD models—along with median inference time (from Table 2 and Appendix C.1.2 Table 8):

| Model | Input Modality | IoU ↑ | SIoU ↑ | CD ↓ | VSR ↑ | Token Count | Op Count | Median Time (s) |
|-------|----------------|-------|--------|------|-------|-------------|----------|-----------------|
| CADFit | Clean Mesh | **0.859** | **0.679** | **0.038** | **0.981** | 552 | 42 | 291.8 |
| CADEvolve | Clean Mesh | 0.707 | 0.498 | 0.062 | 0.967 | 284 | 22 | 0.063 |
| Cadrille | Clean Mesh | 0.687 | 0.517 | 0.056 | 0.939 | 220 | 23 | 3.070 |
| CAD-Recode | Clean Mesh | 0.673 | 0.503 | 0.056 | 0.912 | 236 | 25 | 1.751 |
| Claude Opus 4.7 | SV Image | 0.412 | 0.108 | 0.101 | 0.798 | 186 | 14 | 5.743 |
| Gemini 3.1 Pro | SV Image | 0.382 | 0.106 | 0.087 | 0.729 | 182 | 13 | 21.264 |
| CAD-Coder | SV Image | 0.354 | 0.115 | 0.157 | 0.950* | 364 | 43 | 64.847 |
| Kimi K2.6 | SV Image | 0.224 | 0.042 | 0.111 | 0.616 | 219 | 18 | 17.620 |
| GPT-5.4 | SV Image | 0.158 | 0.029 | 0.109 | 0.513 | 216 | 15 | 6.006 |
| Qwen 3.5 27B | SV Image | 0.015 | 0.002 | 0.176 | 0.335 | 151 | 12 | 42.429 |
| Qwen 3.5 9B | SV Image | 0.000 | 0.000 | 0.195 | 0.099 | 141 | 13 | 19.067 |

(*Note: CAD-Coder aggregate VSR is reported as `0.950` in Table 2 and `0.946` in Appendix Table 6.)

### Ablation Study

Consolidated modality-shift robustness results (Appendix C.3 Tables 10–13) and diversity-sampling ablation (Table 9):

| Diagnostic Axis / Model | Baseline IoU | Shifted / Control IoU | $\Delta$ IoU | Baseline VSR → Shifted VSR | Note |
|-------------------------|--------------|-----------------------|--------------|----------------------------|------|
| **Mesh Noise**: CADFit | 0.859 | 0.808 | -0.051 | 0.981 → 0.998 | Hybrid optimization remains most resilient |
| **Mesh Noise**: Cadrille | 0.687 | 0.579 | -0.108 | 0.939 → 0.914 | Moderate geometric degradation |
| **Mesh Noise**: CAD-Recode | 0.673 | 0.511 | -0.162 | 0.912 → 0.868 | Sensitive to perturbed point samples |
| **Mesh Noise**: CADEvolve | 0.707 | 0.130 | **-0.577** | 0.967 → 0.991 | Internal multi-view rendering amplifies mesh noise |
| **Image Shift**: Claude Opus 4.7 | 0.412 (SV) | 0.409 (PBR) / 0.418 (MV) | -0.003 / +0.006 | 0.798 → 0.821 / 0.797 | General VLM highly stable across style and view |
| **Image Shift**: Gemini 3.1 Pro | 0.382 (SV) | 0.388 (PBR) / 0.374 (MV) | +0.006 / -0.008 | 0.729 → 0.759 / 0.740 | Minimal sensitivity to PBR or MV layout |
| **Image Shift**: CAD-Coder | 0.354 (SV) | 0.265 (PBR) / 0.159 (MV) | -0.089 / **-0.195** | 0.946 → 0.948 / 0.903 | View composition shift hurts more than lighting |
| **Modality Switch**: Cadrille (Mesh→SV) | 0.687 | 0.039 | **-0.648** | 0.939 → 0.788 | Unified SV format breaks training-time image assumptions |
| **Modality Switch**: CADEvolve (Mesh→SV) | 0.707 | 0.097 | **-0.610** | 0.967 → 0.960 | Valid code output but near-zero geometric fidelity |
| **Diversity Sampling**: CADEvolve (Extrude-M) | 0.618 (Random) | 0.548 (DINOv3) | **-11.33%** | — | DINOv3 clustering surfaces harder parts at equal face count |

### Key Findings
- **Specialized mesh-to-CAD models dominate under clean inputs, with a sharp speed-accuracy-compactness trade-off**: CADFit leads every accuracy and executability metric (0.859 IoU, 0.679 SIoU, 0.038 CD, 0.981 VSR), but requires a median 291.8 s per part (mean 453.1 s) and emits the longest programs (552 tokens, 42 ops). CADEvolve runs in a median 0.063 s at 0.707 IoU, whereas all image-conditioned models peak at 0.412 IoU (Claude Opus 4.7) with SIoU below 0.12, showing that image-to-CAD reconstruction remains far from reliable.
- **Geometric complexity systematically degrades reconstruction, while broader operation vocabularies break monotonicity**: Within pure sketch-and-extrude families (B and E), median IoU drops steeply as split face count increases—for instance, CAD-Recode falls from 0.963 on Base-Low to 0.424 on Extrude-Medium—and saturates between Extrude-Medium and Extrude-High for most models except CADFit. Including Fusion and All-Ops splits makes the face-count curve non-monotonic, demonstrating that operation diversity introduces difficulty independent of face count.
- **Sharp accuracy-versus-robustness trade-off between CAD specialists and general VLMs**: Under noisy meshes, CADEvolve plunges by 0.577 IoU (down to 0.130) even as its VSR climbs to 0.991, reflecting a compound modality shift where internal rendering amplifies surface perturbations before visual encoding. Similarly, switching Cadrille and CADEvolve from meshes to CADBench's standardized SV renders collapses their IoU to 0.039 and 0.097, and CAD-Coder drops 0.195 IoU on multi-view inputs. By contrast, Claude Opus 4.7 and Gemini 3.1 Pro vary by less than 0.01 IoU across SV, PBR, and MV modalities.
- **General coding fluency does not ensure CAD executability, and proprietary VLMs do not uniformly lead**: Qwen 3.5 9B and 27B achieve only 0.099 and 0.335 VSR, driving their median IoU nearly to zero. Meanwhile, open-weight Kimi K2.6 (0.224 IoU, 0.042 SIoU, 0.616 VSR) outperforms closed-source GPT-5.4 (0.158 IoU, 0.029 SIoU, 0.513 VSR) on two geometric fidelity metrics and executability.
- **Geometric fidelity metrics are complementary rather than redundant**: Across ~1M syntactically valid generated programs, sample-level Spearman correlations show only moderate agreement between IoU and SIoU ($\rho=0.57$), while CD correlates negatively with IoU ($\rho=-0.73$) and SIoU ($\rho=-0.87$). Consequently, image-to-CAD rankings flip by metric: Claude Opus 4.7 leads IoU (0.412), Gemini 3.1 Pro leads CD (0.087), and CAD-Coder leads SIoU (0.115) and VSR (0.950).

## Highlights & Insights
- **Format-agnostic 3D diversity sampling via 8-view DINOv3 embeddings**: Projecting STEP, STL, GLB, and OBJ assets into a shared 8-view grayscale DINOv3 embedding space bypasses native 3D representation mismatches and enables uniform $k$-means medoid sampling. Because this alone lowers CADEvolve's Extrude-Medium IoU by 11.33% within the same face-count range, the recipe transfers cleanly to deduplicating 3D generation and embodied-object benchmarks.
- **Diagnosing compound modality shifts and "high-VSR, zero-fidelity" failures**: Identifying that CADEvolve retains 0.991 VSR while losing 0.577 IoU on noisy meshes exposes a subtle hazard of render-in-the-loop 3D-to-code pipelines—small mesh perturbations can distort intermediate renders and derail downstream program synthesis without triggering syntax errors.
- **Continuous Procrustes alignment paired with thresholded Surface IoU**: Exhaustive $SO(3)$ principal-axis alignment removes coordinate-frame penalties against general VLMs that freely choose build orientations, while 1%-diagonal SIoU catches missing functional details (teeth, grooves, holes) or thickness errors that volumetric IoU alone obscures.

## Limitations & Future Work
- **Operational rather than design-intent notion of editability**: Because geometry-only families (MCB, Objaverse) lack human-authored feature histories, CADBench checks only kernel executability, geometric fidelity, and code compactness—it does not evaluate operation-level equivalence, sketch constraints, parameterization quality, or fidelity to a human designer's feature tree.
- **Direct single-turn VLM prompting without agentic feedback**: Frontier VLMs are tested with a fixed prompt and no multi-turn execution feedback, visual self-verification, or tool-assisted debugging, leaving the ceiling of iterative agentic CAD synthesis unmeasured.
- **Face-count stratification bias**: High-face-count splits can be dominated by repeated geometric arrays (e.g., hole patterns), and face count alone does not capture operation-vocabulary complexity across full-operation CAD parts.
- **Synthetic rather than physical sensor shifts**: Although noisy meshes and PBR renders probe modality shift cleanly and reproducibly (and CC3D is omitted for licensing reasons), the benchmark does not yet include real 3D scanner captures or real-world photographs.

## Related Work & Insights
- **vs DeepCAD / Fusion 360 Gallery**: These standard test splits are single-source, small-to-moderate in size (8,052 / 1,725 samples), low in complexity (13 / 16 mean faces), and restricted to sketch-and-extrude under clean inputs; CADBench expands to 18,000 parts across six families (118 mean faces), full CAD operations, and five clean/shifted modalities, though it trades away uniform ground-truth feature-tree supervision across all splits.
- **vs Omni-CAD**: Omni-CAD offers a larger test pool (~27K) with text, multi-view images, and degraded point clouds, but has lower geometric complexity (26 mean faces), higher redundancy (0.483 similarity), and no complexity stratification or diversity sampling; CADBench omits text-to-CAD in favor of objective visual/3D ground truth while providing controlled difficulty tiers and a 1.4M+ program cross-model study.
- **vs CC3D / MCB**: CC3D targets virtual scans but requires institutional licensing that hinders open reproduction, while MCB covers 68 mesh classes without native CAD reconstruction metrics; CADBench integrates MCB with watertight repair, five standardized modalities, and a unified six-metric suite while remaining fully reproducible from public artifacts.

## Rating
- Novelty: ⭐⭐⭐⭐ Thoughtful and cohesive benchmark design combining cross-source curation, complexity-diversity control, five-modality shifts, and complementary CAD metrics.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive empirical study spanning 11 specialized and frontier models, >1.4M generated programs, per-split breakdowns, inference latency, and 1M-sample metric correlation analysis.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear diagnostic framing with transparent, reproducible documentation of filtering pipelines, rendering setups, mathematical definitions, and inference settings.
- Value: ⭐⭐⭐⭐⭐ Establishes a much-needed unified yardstick for multimodal CAD program generation and pinpoints concrete gaps in complexity scaling and modality-shift robustness.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[AAAI 2027\] TraceCAD: Trace-Guided Repair for Agentic CAD Generation](../../AAAI2027/3d_generation/tracecad_trace-guided_repair_for_agentic_cad_generation.md)
- [\[ICLR 2027\] GAE: Learning a Geometry-Native Latent Space for 3D-Consistent World Generation](gae_learning_a_geometry-native_latent_space_for_3d-consistent_world_generation.md)
- [\[ICLR 2027\] WorldSculpt: Generating Compositional Worlds from Grounded Videos](worldsculpt_generating_compositional_worlds_from_grounded_videos.md)
- [\[ICLR 2027\] Procedura: Agentic 3D Modeling with Procedural Control](procedura_agentic_3d_modeling_with_procedural_control.md)
- [\[NeurIPS 2026\] MoCA: Mixture-of-Components Attention for Scalable Compositional 3D Generation](../../NeurIPS2026/3d_generation/moca_mixture-of-components_attention_for_scalable_compositional_3d_generation.md)

</div>

<!-- RELATED:END -->
