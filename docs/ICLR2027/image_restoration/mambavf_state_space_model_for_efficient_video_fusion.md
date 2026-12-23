---
title: >-
  [Paper Note] MambaVF: State Space Model for Efficient Video Fusion
description: >-
  [ICLR 2027][Image Restoration][Video Fusion] MambaVF replaces optical flow and feature warping with a dual-stream Mutual State Fusion Mamba encoder and 8-way spatio-temporal bidirectional scanning, matching or surpassing UniVF on VF-Bench with only 5.7% parameters, 13.4% FLOPs, and a 2.1x speedup.
tags:
  - ICLR 2027
  - Image Restoration
  - Video Fusion
  - State Space Model
  - Mamba
date: 2026-12-19
content_hash: 27a81f6fc6ba0496
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/image_restoration/mambavf_state_space_model_for_efficient_video_fusion/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/image_restoration/mambavf_state_space_model_for_efficient_video_fusion/) for clean math rendering, diagrams, and cross-venue search.

# MambaVF: State Space Model for Efficient Video Fusion

**Conference**: ICLR 2027  
**arXiv**: [2602.06017](https://arxiv.org/abs/2602.06017)  
**OpenReview**: [https://openreview.net/forum?id=QXTxI3zaeQ](https://openreview.net/forum?id=QXTxI3zaeQ)  
**Paper**: [Project Page](https://mambavf.github.io)  
**Area**: Image Restoration  
**Keywords**: Video Fusion, State Space Model, Mamba, Spatio-Temporal Modeling, Flow-Free Alignment  
**Web**: [https://en.papernotes.org/ICLR2027/image_restoration/mambavf_state_space_model_for_efficient_video_fusion/](https://en.papernotes.org/ICLR2027/image_restoration/mambavf_state_space_model_for_efficient_video_fusion/)  

## TL;DR
MambaVF introduces the first state space model (SSM) framework for unified, flow-free video fusion, combining a Mutual State Fusion encoder with eight-direction spatio-temporal bidirectional scanning to match or surpass UniVF across all four VF-Bench tasks using only 5.7% of the parameters, 13.4% of the FLOPs, and a 2.1× speedup.

## Background & Motivation
Video fusion combines complementary information from multiple sensors (such as infrared and visible cameras, or CT and MRI) or acquisition settings (multi-exposure and multi-focus) into a single, information-rich video sequence for computational imaging, autonomous driving, robotic perception, and clinical diagnosis. Unlike static image fusion, video fusion must simultaneously extract complementary spatial structures across sources and preserve temporal coherence across frames without introducing flicker or motion artifacts.

Existing video fusion pipelines, typified by the unified framework UniVF, rely heavily on explicit optical flow estimation followed by feature warping to align consecutive frames. This estimate-and-warp paradigm creates two fundamental bottlenecks. First, it dominates resource consumption: in UniVF, optical flow and warping modules account for roughly 92% of all parameters and about 80% of total FLOPs and runtime, making edge or near-real-time deployment impractical. Second, fusion quality is bounded by flow accuracy—occlusions, fast motion, or sudden illumination changes corrupt the estimated flow and directly manifest as blur and ghosting. Replacing optical flow with Transformer self-attention could model global spatio-temporal context without warping, but quadratic attention complexity imposes an even steeper computational barrier.

Meanwhile, selective state space models such as Mamba capture long-range dependencies in linear time, and their recurrent latent-state updates align naturally with temporally redundant video streams. Building on this observation, **the core idea of MambaVF is to cast multi-source video fusion as a coupled sequential state-update process: an eight-way spatio-temporal bidirectional (STB) scan traverses both intra-frame spatial neighborhoods and cross-frame temporal trajectories, while a Mutual State Fusion (MuFuse) module enables reciprocal hidden-state interaction between both streams—eliminating optical flow estimation and feature warping altogether.**

## Method

### Overall Architecture
Given synchronized source video windows $S_1, S_2 \in \mathbb{R}^{B \times T \times C \times H \times W}$, MambaVF reconstructs the fused center frame through a flow-free multiscale Mamba encoder-decoder. The pipeline operates in three stages: a shared patch embedding layer projects both source streams into a latent spatio-temporal feature space; a dual-stream MuFuse Mamba Encoder processes the embeddings through three Visual State Space (VSS) blocks interleaved with $2\times$ spatial average pooling, jointly capturing per-source temporal dynamics and cross-source context via STB Scanning and MuFuse state interaction; finally, the encoded streams are concatenated along the channel dimension and fed to a spatial Mamba Decoder with three stages of $2\times$ PixelShuffle upsampling and 2D residual blocks to restore fine textures in pixel space.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Synchronized Source Windows S1, S2<br/>B × T × C × H × W"] --> B["Shared Patch Embedding<br/>Latent Spatio-Temporal Features"]
    B --> C["Spatio-Temporal Bidirectional Scanning<br/>4 Spatial/Temporal Orders × Forward & Reverse"]
    C --> D["MuFuse Mamba Encoder<br/>Per-Source Recurrence + 2×2 Reciprocal Readout<br/>3 VSS Blocks + 2× Spatial AvgPool"]
    D --> E["Channel Concat + Spatial Mamba Decoder<br/>3× PixelShuffle + 4-Way Spatial Scan + 2D ResBlocks"]
    E --> F["Fused Center Frame"]
```

### Key Designs

**1. Spatio-Temporal Bidirectional (STB) Scanning: Capturing intra-frame geometry and inter-frame dynamics without optical flow**

Flattening a 3D feature volume $x^m \in \mathbb{R}^{d \times T \times H_\ell \times W_\ell}$ into a 1D sequence for Mamba involves an inherent trade-off: purely spatial traversal separates co-located pixels across consecutive frames by $H_\ell W_\ell$ steps, weakening temporal continuity, whereas purely temporal traversal breaks 2D spatial neighborhoods. STB Scanning resolves this by pairing four complementary forward traversal orders with their full reversals, yielding eight scanning directions.

Listing axes from fastest to slowest, two spatial-priority orders—$(W, H, T)$ and $(H, W, T)$—scan each frame row-by-row or column-by-column before advancing in time, keeping horizontal and vertical neighbors adjacent to preserve local textures and edges. Two temporal-priority orders—$(T, W, H)$ and $(T, H, W)$—visit all $T$ frames at each fixed spatial coordinate before stepping to the next pixel, shrinking the sequence distance between adjacent frames at the same location from $H_\ell W_\ell$ to 1 step and capturing temporal evolution without explicit motion tracking. Both sources follow identical paired STB paths so that their hidden states summarize aligned spatio-temporal histories before the eight directional outputs are reshaped and aggregated.

**2. MuFuse Mamba Encoder: Coupling source-specific state evolution with reciprocal state readout**

Effective video fusion must preserve modality-specific cues (e.g., thermal targets in infrared and fine textures in visible video) while exchanging complementary context across streams. Early concatenation risks cross-source interference, whereas late fusion misses deep spatio-temporal interaction. Within each encoder VSS block, MuFuse keeps two parallel streams that project inputs into scan and SiLU gating branches, and updates each source's selective state recurrence independently along every matched STB sequence: $h_t^m = \bar{A}_t^m h_{t-1}^m + \bar{B}_t^m x_t^m$ for $m \in \{1, 2\}$.

At each scan step $t$, the two hidden states are coupled through an input-dependent $2 \times 2$ block output projection $\mathcal{C}_t$:

$$
\begin{bmatrix} y_t^1 \\ y_t^2 \end{bmatrix} = \begin{bmatrix} C_{1,t} & C_{2,t} \\ C_{3,t} & C_{4,t} \end{bmatrix} \begin{bmatrix} h_t^1 \\ h_t^2 \end{bmatrix} + \begin{bmatrix} D_1 x_t^1 \\ D_2 x_t^2 \end{bmatrix}
$$

The diagonal blocks ($C_{1,t}, C_{4,t}$) perform source-specific state readout while the off-diagonal blocks ($C_{2,t}, C_{3,t}$) inject cross-source state context; four learned projections generate $C_{1,t}, C_{3,t}$ from $x_t^1$ and $C_{2,t}, C_{4,t}$ from $x_t^2$. Because both entries in each column of $\mathcal{C}_t$ act on the same source state, the authors extend Mamba's C++ interface and CUDA forward/backward kernels to reuse each source recurrence across both self and cross outputs, cutting four selective-scan calls down to two with mathematically equivalent FP32 accuracy. Each VSS block is followed by $2\times$ spatial average pooling, retaining full temporal length $T$ while quartering spatial token count per stage to keep encoding lightweight.

**3. Spatial Mamba Decoder for Center-Frame Reconstruction: Lightweight spatial refinement over 3D decoding**

After the encoder produces $F_1$ and $F_2$, channel-wise concatenation forms $F_{\text{fused}}$, which must be decoded back into a sharp center frame without eroding the encoder's efficiency gains. Applying heavy 3D convolutions or full spatio-temporal scans during decoding adds substantial latency without improving spatial fidelity.

MambaVF instead uses three stages of $2\times$ PixelShuffle upsampling interleaved with four-way spatial Mamba scanning to focus state-space modeling strictly on intra-frame structural refinement of the target frame, followed by 2D residual blocks to recover fine-grained textures and map features back to pixel space. Ablation results confirm that replacing these 2D residual blocks with 3D counterparts slightly degrades fusion metrics while increasing computational overhead, validating the division of labor between spatio-temporal encoding and spatial decoding.

### Loss & Training
Following UniVF, MambaVF is trained with a composite objective balancing spatial fidelity, edge sharpness, and temporal smoothness:

$$
\mathcal{L} = \mathcal{L}_{\text{spatial}} + \alpha_1 \mathcal{L}_{\text{grad}} + \alpha_2 \mathcal{L}_{\text{temp}}
$$

The spatial similarity term $\mathcal{L}_{\text{spatial}}$ adapts to each task: intensity saliency $\frac{1}{HW}\|I_t^F - \max(I_t^1, I_t^2)\|_1$ for IVF and MVF, mean intensity $\frac{1}{HW}\|I_t^F - \text{mean}(I_t^1, I_t^2)\|_1$ for MFF, and mean intensity combined with MEF-SSIM loss for MEF. The Sobel gradient loss $\mathcal{L}_{\text{grad}} = \frac{1}{HW}\||\nabla I_t^F| - \max(|\nabla I_t^1|, |\nabla I_t^2|)\|_1$ preserves high-frequency edges from both sources, while $\mathcal{L}_{\text{temp}}$ penalizes abrupt inter-frame intensity changes to maintain photometric continuity without explicit motion compensation.

The model is implemented in PyTorch and trained on 4× NVIDIA GH200 GPUs using Adam with an initial learning rate of $1 \times 10^{-4}$ under exponential decay for 20k iterations, with an effective batch size of 32 via gradient accumulation. The default encoder uses 3 VSS blocks with 32 channels per source.

## Key Experimental Results

### Main Results
Evaluated on VF-Bench across four video fusion scenarios—multi-exposure (MEF, 540p), multi-focus (MFF, 480p), infrared-visible (IVF), and medical video fusion (MVF, pairing MRI with CT, PET, or SPECT)—MambaVF is assessed on spatial quality (VIF, SSIM, MI, $Q^{AB/F}$; higher is better) and temporal stability (BiSWE, MS2R; lower is better):

| Task Branch | Method | VIF ↑ | SSIM ↑ | MI ↑ | $Q^{AB/F}$ ↑ | BiSWE ↓ | MS2R ↓ |
|---|---|---|---|---|---|---|---|
| MEF (540p) | FILM | 0.77 | 0.99 | 4.35 | 0.72 | 8.28 | 0.17 |
| MEF (540p) | UniVF | 0.79 | 0.99 | 4.38 | 0.73 | **6.96** | 0.16 |
| MEF (540p) | **MambaVF** | **0.82** | **0.99** | **4.45** | **0.75** | 7.47 | **0.15** |
| MFF (480p) | RFL / EPT | 0.77 / 0.76 | 0.90 / 0.90 | 6.31 / 6.33 | 0.78 / 0.78 | 8.46 / 8.50 | 0.28 / 0.29 |
| MFF (480p) | UniVF | **0.77** | 0.90 | **6.34** | 0.79 | 8.29 | 0.27 |
| MFF (480p) | **MambaVF** | 0.75 | **0.92** | 5.37 | **0.80** | **7.57** | **0.26** |
| IVF | DCEvo / SDMFusion | 0.43 / 0.43 | 0.64 / 0.61 | 2.44 / 1.94 | 0.66 / 0.65 | 4.57 / 4.49 | 0.37 / 0.37 |
| IVF | UniVF | 0.44 | 0.64 | 2.47 | 0.68 | 3.94 | 0.35 |
| IVF | **MambaVF** | **0.45** | **0.65** | **2.51** | **0.68** | **3.89** | **0.35** |
| MVF | C2RF / EMMA | 0.30 / 0.29 | 0.73 / 0.68 | 1.75 / 1.73 | 0.59 / 0.60 | 32.67 / 30.00 | 2.06 / 1.98 |
| MVF | UniVF | 0.35 | 0.76 | 2.00 | 0.68 | 29.61 | 1.30 |
| MVF | **MambaVF** | **0.37** | **0.78** | **2.00** | **0.69** | **29.51** | **1.26** |

Efficiency comparison against all video fusion baselines (Table 5) highlights the payoff of removing optical flow:

| Method | Task Coverage | Params (M) ↓ | FLOPs (G) ↓ | Latency (ms) ↓ |
|---|---|---|---|---|
| TemCoCo | IVF | 19.18 | 158.54 | **12.70** |
| VideoFusion | IVF | 6.74 | 85.69 | 18.93 |
| SDMFusion | IVF | 835.86 | 244.99 | 94.35 |
| DRFusion | IVF | 86.62 | 35299.93 | 1236.15 |
| UniVF | Unified (4 tasks) | 9.15 | 81.48 | 26.72 |
| **MambaVF** | **Unified (4 tasks)** | **0.52** | **10.92** | 12.91 |

### Ablation Study
Controlled ablations on the MEF branch isolate the contribution of scanning order, reciprocal state interaction, multi-frame input, and decoder blocks (Table 4):

| Config | Scan Type | 3D Decoder | Multi-frame | VIF ↑ | SSIM ↑ | MI ↑ | $Q^{AB/F}$ ↑ | BiSWE ↓ | MS2R ↓ |
|---|---|---|---|---|---|---|---|---|---|
| Exp. I: 2D spatial scan | 2D | ✗ | ✓ | 0.74 | 0.98 | 3.83 | 0.70 | 8.02 | 0.20 |
| Exp. II: 1D temporal scan | 1D | ✗ | ✓ | 0.62 | 0.95 | 2.97 | 0.58 | 8.35 | 0.17 |
| Exp. III: w/o state interaction | 3D (STB) | ✗ | ✓ | 0.79 | 0.99 | 4.16 | 0.73 | 7.87 | 0.16 |
| Exp. IV: Single-frame input | 2D | ✗ | ✗ | 0.68 | 0.98 | 3.49 | 0.70 | 7.94 | 0.18 |
| Exp. V: 3D Decoder ResBlocks | 3D (STB) | ✓ | ✓ | 0.79 | 0.99 | 3.86 | 0.73 | 7.68 | 0.16 |
| **MambaVF (Ours)** | **3D (STB)** | **✗** | **✓** | **0.82** | **0.99** | **4.45** | **0.75** | **7.47** | **0.15** |

### Key Findings
- **Both spatial and temporal scanning are indispensable**: Restricting to 1D temporal scanning (Exp. II) collapses VIF by 0.20 and MI by 1.48 due to lost intra-frame spatial context, whereas 2D spatial scanning (Exp. I) worsens BiSWE to 8.02 and MS2R to 0.20 with noticeable flicker. Eight-way STB scanning achieves the best balance across all six metrics.
- **Reciprocal state interaction and temporal context drive measurable gains**: Dropping the off-diagonal cross-source terms $C_{2,t} h_t^2$ and $C_{3,t} h_t^1$ (Exp. III) reduces VIF from 0.82 to 0.79 and worsens BiSWE from 7.47 to 7.87, confirming that mid-scan state exchange outperforms independent encoding. Collapsing to single-frame input (Exp. IV) drops VIF to 0.68, underscoring the value of multi-frame context.
- **Compact encoder depth hits the efficiency sweet spot**: Sensitivity sweeps (Fig. 8) show diminishing returns beyond 3 VSS blocks or 32 latent channels alongside rising latency; similarly, keeping 2D residual blocks in the decoder beats 3D residual blocks (Exp. V) in both accuracy and cost.
- **Minor trade-off on MFF information metrics**: On multi-focus fusion, MambaVF leads in SSIM (0.92), $Q^{AB/F}$ (0.80), BiSWE (7.57), and MS2R (0.26), but trails UniVF on VIF (0.75 vs. 0.77) and MI (5.37 vs. 6.34).

## Highlights & Insights
- **Eliminating the optical-flow tax with linear-time SSMs**: Because optical flow and warping consume 92% of parameters and 80% of compute in UniVF, replacing them with a 0.52M-parameter coupled SSM cuts parameters by 94.3% and FLOPs by 86.6% while doubling inference speed—making unified video fusion viable on edge hardware.
- **Kernel-level scan reuse turns algebraic structure into real speedup**: Exploiting the fact that each column of $\mathcal{C}_t$ reads the same source recurrence, the authors fuse the C++/CUDA selective-scan calls from four to two with exact FP32 equivalence, ensuring the architectural design translates into measured latency gains.
- **Transferable dual-stream spatio-temporal interaction pattern**: Pairing aligned eight-way STB paths with a dynamic $2 \times 2$ reciprocal state projection can be transferred directly to stereo video super-resolution, RGB-Depth/RGB-Event video enhancement, or synchronized audiovisual modeling as a drop-in replacement for flow warping or quadratic cross-attention.

## Limitations & Future Work
- **Assumes spatially registered and temporally synchronized inputs**: MambaVF operates on aligned windows $S_1, S_2$ and does not evaluate robustness under cross-sensor spatial misalignment or asynchronous frame rates, which frequently occur in real-world infrared-visible and clinical imaging setups.
- **Limited stress testing on high-resolution or extreme-motion sequences**: Benchmarks focus on VF-Bench resolutions (e.g., 480p/540p) with fixed temporal windows, leaving memory scaling and temporal stability under 1080p/4K video or large non-rigid camera motion untested.
- **Scaling beyond two source streams remains unverified**: Although the introduction notes extensibility to more than two sources, the $2 \times 2$ reciprocal projection and all experiments cover only dual-stream inputs; naive generalization to $M > 2$ sources scales quadratically as $O(M^2)$ and would benefit from shared state routing or low-rank aggregation.

## Related Work & Insights
- **vs UniVF (Zhao et al., 2025)**: The preceding unified video fusion framework relies on explicit optical flow estimation and feature warping; MambaVF retains the same VF-Bench evaluation protocol and loss formulation while replacing motion alignment with a flow-free SSM encoder, matching or improving fusion quality at 5.7% of the parameters, 13.4% of the FLOPs, and 2.1× the speed.
- **vs TemCoCo / VideoFusion / SDMFusion / DRFusion**: These recent video fusion methods target only infrared-visible (IVF) fusion, with diffusion-based baselines (SDMFusion, DRFusion) requiring 86M–835M parameters and 94–1236 ms latency. MambaVF covers four fusion modalities in a single unified architecture at 12.91 ms latency—matching the fastest specialist TemCoCo (12.70 ms) with roughly 1/37 the parameters and 1/14 the FLOPs.
- **vs Vim / VMamba / VideoMamba**: Prior vision Mamba architectures focus on single-stream recognition, restoration, or video understanding; MambaVF adapts selective scanning to dual-stream multi-source fusion by synchronizing eight-way STB traversals across streams and introducing dynamic reciprocal state readout inside each VSS block.

## Rating
- Novelty: ⭐⭐⭐⭐☆ First SSM-based flow-free unified video fusion framework, pairing eight-way STB scanning with reciprocal state readout and custom CUDA scan reuse.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers all four VF-Bench tasks, efficiency benchmarks, and thorough ablations, though misaligned-input robustness and high-resolution scaling are missing.
- Writing Quality: ⭐⭐⭐⭐☆ Clear motivation backed by profiling data and concise methodology, with only minor cross-reference typos (e.g., Table 2/3 and Fig. 1 citations in the text).
- Value: ⭐⭐⭐⭐⭐ Compresses unified video fusion to 0.52M parameters and 12.91 ms latency without sacrificing quality, establishing a strong practical baseline for real-time edge deployment.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2025\] Efficient Visual State Space Model for Image Deblurring](../../CVPR2025/image_restoration/efficient_visual_state_space_model_for_image_deblurring.md)
- [\[ICLR 2027\] RelayVSR: Large-Small Model Collaboration for Efficient Real-World Video Super-Resolution](relayvsr_large-small_model_collaboration_for_efficient_real-world_video_super-re.md)
- [\[ICCV 2025\] EAMamba: Efficient All-Around Vision State Space Model for Image Restoration](../../ICCV2025/image_restoration/eamamba_efficient_all-around_vision_state_space_model_for_image_restoration.md)
- [\[ICCV 2025\] PRE-Mamba: A 4D State Space Model for Ultra-High-Frequent Event Camera Deraining](../../ICCV2025/image_restoration/pre-mamba_a_4d_state_space_model_for_ultra-high-frequent_event_camera_deraining.md)
- [\[ECCV 2024\] MambaIR: A Simple Baseline for Image Restoration with State-Space Model](../../ECCV2024/image_restoration/mambair_a_simple_baseline_for_image_restoration_with_state-space_model.md)

</div>

<!-- RELATED:END -->
