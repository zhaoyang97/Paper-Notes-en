---
title: >-
  [Paper Note] MobileWan: Closing the Quality Gap for Mobile Video Diffusion
description: >-
  [NeurIPS 2026][video_understanding][Video Diffusion] Deploys a server-scale 5B video DiT on mobile hardware via noise-biased head pruning, recurrent distillation, and step distillation in 20s latency.
tags:
  - Video Understanding
  - video_understanding
  - Video Diffusion
  - On-Device AI
  - Recurrent Distillation
  - Model Compression
date: 2026-10-27
content_hash: 98e538fa8e6d3cbe
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/video_understanding/mobilewan_closing_the_quality_gap_for_mobile_video_diffusion/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/video_understanding/mobilewan_closing_the_quality_gap_for_mobile_video_diffusion/) for clean math rendering, diagrams, and cross-venue search.

# MobileWan: Closing the Quality Gap for Mobile Video Diffusion

**Conference**: NeurIPS 2026  
**arXiv**: [2607.06173](https://arxiv.org/abs/2607.06173)  
**Code**: [https://qualcomm-ai-research.github.io/MobileWan](https://qualcomm-ai-research.github.io/MobileWan)  
**Area**: Video Understanding
**Keywords**: Video Diffusion, On-Device AI, Recurrent Distillation, Head Pruning, Step Distillation  
**Web**: [https://en.papernotes.org/NeurIPS2026/video_understanding/mobilewan_closing_the_quality_gap_for_mobile_video_diffusion/](https://en.papernotes.org/NeurIPS2026/video_understanding/mobilewan_closing_the_quality_gap_for_mobile_video_diffusion/)  

## TL;DR
MobileWan deploys a server-scale 5-billion parameter video diffusion transformer (Wan2.2-5B) directly onto a commercial mobile NPU by combining noise-biased learnable head pruning, recurrent linear-softmax hybrid distillation, few-step sampling distillation, and a long-receptive-field VAE decoder, synthesizing 5-second 480×832 videos at 16 FPS in 20 seconds end-to-end latency.

## Background & Motivation
Recent breakthroughs in generative video diffusion have been primarily driven by scaling diffusion transformer (DiT) architectures across billions of parameters (e.g., Wan2.2, CogVideoX, HunyuanVideo), yielding dramatic gains in visual fidelity, complex scene dynamics, and temporal coherence. However, existing on-device video diffusion models remain restricted to compact backbones ranging from 0.4B to 1.8B parameters (e.g., Neodragon, SnapGen-V, MobileVD, MVDiT). This parameter cap is imposed by stringent edge hardware limitations: strict peak memory budgets, the quadratic memory/compute complexity of spatio-temporal self-attention, heavy 3D causal VAE decoding overhead, and aggressive latency requirements. Consequently, on-device video generation has suffered from an increasingly pronounced quality gap relative to server-scale models, manifesting in oversmoothed frames, rigid motions, and poor physical consistency.

Deploying a large-scale video DiT on edge devices is hindered by bottlenecks that span multiple network components. First, standard self-attention matrices scale quadratically with sequence length, causing 5B-scale models to trigger out-of-memory (OOM) faults during multi-frame generation. Second, while block-level pruning has been popular in mobile models, large-scale architectures like Wan2.2-5B are extremely fragile to structural block removal, resulting in severe degradation, whereas naive linear attention replacements incur a steep drop in expressive power. Finally, standard 3D causal VAE decoders exceed mobile memory limits, yet existing lightweight 2D alternatives with narrow temporal receptive fields produce severe flickering and motion stutter.

This work challenges the prevailing assumption that on-device video generation inherently demands compact models. The central insight is that server-scale models can run on edge hardware through fine-grained structured compression and recurrent reformulation. **Core idea: Starting from Wan2.2-5B, MobileWan introduces a noise-biased learnable head pruning scheme, distills the backbone into a causal hybrid linear-softmax recurrent architecture (RNN) with constant memory attention, applies decoupled distribution matching distillation (DMD2/D-DMD) down to 2–3 steps, and equips the model with an extended look-back causal VAE decoder, realizing the first natively deployable 5B-scale video diffusion system on a Qualcomm Snapdragon 8 Gen 5 mobile NPU.**

## Method

### Overall Architecture
MobileWan optimizes the video diffusion pipeline across four coordinated modules without altering the core latent generative diffusion formulation: (1) target spatiotemporal downsampling and fine-tuning to 81 frames at 480×832 (16 FPS); (2) learnable attention head pruning driven by continuous relaxation gates and high-noise-biased scheduling; (3) block-wise recurrence distillation that turns all 30 transformer layers into causal hybrid RNNs with constant-memory accumulators; (4) few-step distribution matching distillation; and (5) a memory-efficient VAE decoder conditioned on an extended 4-frame look-back window ($F_{t-4}$).

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Text Prompt + Latent Initial State<br/>81×480×832 Target Resolution"] --> B["Text Encoder & Resolution Fine-tuning"]
    B --> C["Noise-Biased Gated Head Pruning<br/>Prune 23% Self-Attention Heads (5.0B→4.7B)"]
    C --> D["Causal Hybrid Recurrent Distillation<br/>Intra-chunk Softmax + Cross-chunk Linear RNN Accumulator"]
    D --> E["Few-Step Distribution Matching Distillation<br/>2–3 Sampling Steps (DMD2 / D-DMD)"]
    E --> F["Extended Look-Back VAE Decoder<br/>MemBlock conditioned on F_{t-4} to curb flicker"]
    F --> G["Mobile NPU Deployment<br/>5s 16 FPS Video (20s End-to-End Latency)"]
```

### Key Designs

**1. Learnable Attention Head Pruning via High-Noise-Biased Gating: Avoiding Coarse Block-Removal Collapse**

Dense 5B video DiTs are excessively sensitive to whole-block removal—eliminating just 3 to 5 blocks induces catastrophic failure in temporal coherence and visual structure. MobileWan instead applies fine-grained pruning directly to multi-head self-attention (MHSA). For each attention head $i$ in block $b$, a continuous learnable gate is introduced:
$$g_{b,i} = \operatorname{sigmoid}\left(\frac{\alpha_{b,i}}{\eta}\right)$$
where $\alpha_{b,i}$ is initialized to $5.0$ (ensuring gates start near 1.0) and $\eta$ is temperature. The training objective supplements the flow-matching loss $\mathcal{L}_{\mathrm{FM}}$ with an $L_1$ sparsity penalty:
$$\mathcal{L}_{\mathrm{pruning}} = \mathcal{L}_{\mathrm{FM}} + \lambda \sum_{b,i} g_{b,i}$$
Optimization proceeds across three phases: free exploration at soft temperature $\eta=1.0$, exponential temperature annealing to $0.1$ to push values toward binary boundaries, and hard binarization with frozen gates. The critical insight lies in the **high-noise-biased scheduling**: during the first two phases, noise levels are drawn from $\sigma \sim \operatorname{LogitNormal}(1.5, 1)$. Because high-noise diffusion timesteps govern coarse global scene composition and dominant motion flows, this bias forces the network to retain heads that encode fundamental structural representations before returning to the standard $\operatorname{LogitNormal}(0, 1)$ distribution in the final tuning phase.

**2. Recurrence Distillation & Inference-Time RNN Reformulation: Eliminating Quadratic Memory Scaling**

Full self-attention across 81 frames ($N = T \times H \times W = 8190$ tokens) demands 15.7 GB of MHSA activation weights, immediately causing mobile out-of-memory errors. MobileWan divides the latent sequence into temporal chunks of size $T_c = 4$ with temporal overlap $T_o = 2$. For chunk $t$, intra-chunk tokens $\mathcal{T}_t^{\mathrm{S}}$ are handled by standard local Softmax attention to capture sharp high-frequency details. Cross-chunk past dependencies $\mathcal{T}_t^{\mathrm{L}} = \{j \mid j < \max(t N' - T_o HW, 0)\}$ are factorized via learnable polynomial feature maps $\phi_q, \phi_k$ into causal linear attention:
$$\hat{y}_t = \frac{\sum_{j \in \mathcal{T}_t^{\mathrm{S}}} \exp\left(Q_t k_j^{\top}/\sqrt{D} - c_t\right) v_j + \phi_q(Q_t) s_t}{\sum_{j \in \mathcal{T}_t^{\mathrm{S}}} \exp\left(Q_t k_j^{\top}/\sqrt{D} - c_t\right) + \phi_q(Q_t) z_t}$$
At inference time, past information is iteratively compressed into fixed-size matrix and vector running accumulators:
$$s_{t+1} = s_t + \sum_{j \in \mathcal{T}'^{\mathrm{S}}_t} \phi_k(k_j) v_j^{\top}, \qquad z_{t+1} = z_t + \sum_{j \in \mathcal{T}'^{\mathrm{S}}_t} \phi_k(k_j)$$
Converting all 30 transformer blocks into this recurrent layout reduces MHSA activation memory from 15.7 GB to 0.1 GB. The entire model operates with $\mathcal{O}(1)$ memory with respect to sequence length, keeping total edge RAM usage within 9.9 GB.

**3. Decoupled Distribution Matching Distillation: Mitigating Oversaturation and Motion Droop**

To avoid evaluating tens of diffusion steps on edge hardware, step distillation via Distribution Matching Distillation (DMD) aligns student outputs with the multi-step teacher. However, naive DMD leads to unnatural color oversaturation and drops the dynamic degree from 68.33 to 45.83. MobileWan disentangles the unnormalized core loss gradient into a distribution matching (DM) regularizer and a classifier-free guidance augmentation (CA) update:
$$\nabla_{\theta} L_{\mathrm{dmd}}^{\mathrm{core}} = \nabla_{\theta} L_{\mathrm{DM}}^{\mathrm{core}} + (c-1) \cdot \nabla_{\theta} L_{\mathrm{CA}}^{\mathrm{core}}$$
By sampling the noise level $\tau_{\mathrm{CA}}$ independently from the student input noise level, color tone distortion is effectively neutralized. Combining this with DMD2's lightweight feature discriminator recovers dynamic degree to 74.72, delivering competitive quality in just 2 to 3 sampling steps.

**4. Extended Temporal Look-Back VAE Decoder: Eliminating Sequential Frame Flicker**

Native causal Conv3D VAE decoders trigger OOM on mobile chips. While 2D-convolutional approximations like LightX2V run in 72.6 ms, conditioning each frame solely on $F_{t-1}$ produces severe temporal flickering. MobileWan preserves the frozen Wan2.2 encoder while widening the causal look-back window of each decoder layer up to 4 historical frames ($F_{t-4}$). Fine-tuning on 80K synthetic videos with $L_2$ reconstruction and perceptual losses increases reconstruction PSNR from 25.01 dB to 28.85 dB, executing in 501 ms on mobile NPU with negligible artifacts.

## Key Experimental Results

### Main Results

On the standard VBench evaluation suite, MobileWan achieves competitive generation performance against up-to-5B server models and establishes a new state of the art among mobile architectures:

| Category | Model | Params | VBench Total ↑ | Quality Score ↑ | Semantic Score ↑ |
|---|---|---|---|---|---|
| **Server Models (≤5B)** | Open-Sora Plan V1.3 | ~5B | 77.23 | 80.14 | 65.62 |
| | CogVideoX 5B | 5B | 81.91 | 83.05 | 77.33 |
| | CogVideoX1.5 5B | 5B | 82.01 | 82.72 | 79.17 |
| | LTX-Video | ~2B | 80.00 | 82.30 | 70.79 |
| | SANA-Video | ~2B | 83.71 | 84.35 | 81.35 |
| | Attention Surgery | ~5B | 83.21 | 85.19 | 75.25 |
| | Wan2.2 5B (Server Baseline) | 5.0B | 83.12 | 84.16 | 78.95 |
| **Mobile Models** | SnapGen-V | <2B | 81.14 | 83.47 | 71.84 |
| | Mobile Video DiT (Mobile) | <2B | 81.45 | 83.12 | 74.76 |
| | Neodragon (Prior SOTA) | <2B | 81.61 | 83.68 | 73.36 |
| | S2DiT - AR | <2B | 83.26 | 85.63 | 73.79 |
| **Proposed System** | **MobileWan (Ours)** | **4.7B** | **83.79** | **85.16** | **78.32** |

### Ablation Study

#### 1. Stepwise Optimization Impact on Efficiency and Quality (Table 5 & Table 8)
Measurements captured at target resolution 81×480×832 on a Snapdragon 8 Gen 5 NPU (1 NFE):

| Optimization Stage | TFLOPs | Params (B) | MHSA (GB) | Mobile RAM (GB) | Runtime (s) | VBench Total |
|---|---|---|---|---|---|---|
| Wan2.2 5B (Finetuned Baseline) | 98 | 5.0 | 15.7 | OOM | NA | 83.12 |
| + Head Pruning (23% Gated) | 88 | 4.7 | 12.1 | OOM | NA | 83.16 |
| + Recurrent Distillation (30 Blocks) | 73 | 4.8 | 0.1 | 9.9 | 6.6 | 82.75 |
| + Step Distillation (3 NFEs) | 73 | 4.8 | 0.1 | 9.9 | ~20 (E2E) | 84.03 |
| + Optimized Decoder (Full Pipeline) | 73 | 4.8 | 0.1 | 9.9 | 20.3 (Total) | 83.79 |

#### 2. VAE Reconstruction Quality and Edge Latency (Table 4)
Evaluated on DAVIS test videos and target 81×480×832 resolution:

| Decoder Configuration | Params (M) | PSNR (dB) ↑ | Mobile Latency (ms) | VBench Quality ↑ |
|---|---|---|---|---|
| Wan 2.2 Native 3D VAE | 555.04 | 32.69 | OOM | 84.16 |
| LightX2V VAE | 9.90 | 25.01 | 72.6 | 83.54 |
| Tiny VAE | 9.90 | 26.77 | 72.6 | 83.34 |
| **Ours (4-Frame Look-Back)** | **167.86** | **28.85** | **501.0** | **83.99** |

#### 3. Noise Distribution Scheduling in Gate Learning (Table 1)

| Gate Noise Distribution | VBench Quality | VBench Semantic | VBench Total |
|---|---|---|---|
| Low Noise Biased | 82.19 | 72.18 | 80.19 |
| Standard Distribution | 82.61 | 74.12 | 80.91 |
| **High Noise Biased** | **83.64** | **76.40** | **82.19** |

### Key Findings
- **Quality Dominance over Prior Mobile Baselines**: MobileWan achieves a VBench score of 83.79, outperforming previous edge SOTA Neodragon (81.61) by a wide margin. In a blind human evaluation over 361 video pairs, human raters favored MobileWan over Neodragon in 80% of cases.
- **Criticality of High-Noise Bias in Pruning**: Biasing gate training toward high-noise timesteps provides a +1.28 VBench boost over standard sampling, confirming that coarse structural and motion representations are paramount for deciding head importance.
- **Recurrence Eliminates System Memory Thrashing**: Full RNN conversion across all 30 transformer blocks slashes NPU Spill/Fill memory traffic from 313.2 GB to 87.6 GB, enabling complete graph execution without split-swapping overhead.

## Highlights & Insights
- **Noise-Biased Continuous Gating**: Rather than static gradient or magnitude heuristics, formulating attention head pruning with continuous relaxation and high-noise temporal sampling preserves critical global generative dynamics.
- **True Constant-Memory Video Diffusion**: Decoupling attention into a local temporal window (Softmax) and an infinite causal past (linear polynomial accumulator) turns video DiTs into full RNNs at inference time, neutralizing memory growth with duration.
- **Hardware-Algorithm Co-Design**: Combines algorithmic recurrence with Qualcomm NPU tightly coupled memory (TCM) execution profiling, resolving real-world hardware stalls.

## Limitations & Future Work
- **Author-Reported Limitations**: Suboptimal visual clarity on fine localized textures (e.g., human faces at mid-distance); slight color saturation and reduced dynamic amplitude under certain step distillation settings; rare temporal discontinuities caused by chunked recurrence.
- **Thermal and Energy Consumption**: Sustained NPU execution for 20 seconds per 5-second video presents real-world thermal throttling challenges on commercial smartphones under repeated generations.
- **Future Directions**: Exploring adaptive spatio-temporal super-resolution modules and continuous-time one-step consistency distillation.

## Related Work & Insights
- **vs Neodragon**: Neodragon aggressively pruned entire blocks to compress the backbone into a <2B pyramid network, sacrificing visual quality and temporal dynamics. MobileWan preserves 5B server capacity via head-level gating and recurrent reformulation.
- **vs SANA-Video / ReHyAt**: Builds on the linear/hybrid attention paradigm, extending it into a fully recurrent 30-block execution graph verified on commercial mobile hardware.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Proves server-scale 5B video DiTs can natively run on smartphones without catastrophic capacity reduction.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Exhaustive VBench benchmarks, hardware profiling, ablation studies, and user preference tests.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous mathematical formulation and lucid hardware-level system motivation.
- Value: ⭐⭐⭐⭐⭐ Establishes the new blueprint for high-capacity generative video modeling on mobile platforms.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICCV 2025\] MobileViCLIP: An Efficient Video-Text Model for Mobile Devices](../../ICCV2025/video_understanding/mobileviclip_an_efficient_video-text_model_for_mobile_devices.md)
- [\[ICLR 2026\] Point Prompting: Counterfactual Tracking with Video Diffusion Models](../../ICLR2026/video_understanding/point_prompting_counterfactual_tracking_with_video_diffusion_models.md)
- [\[CVPR 2026\] MDS-VQA: Model-Informed Data Selection for Video Quality Assessment](../../CVPR2026/video_understanding/mds-vqa_model-informed_data_selection_for_video_quality_assessment.md)
- [\[ECCV 2026\] PA-VAD: Pure Pseudo-Anomalous Video Anomaly Detection Based on Diffusion Models](https://en.papernotes.org/ECCV2026/video_understanding/pa-vad_diffusion-based_pseudo-only_video_anomaly_detection_via_domain-aligned_me/)
- [\[CVPR 2025\] Q-Bench-Video: Benchmark the Video Quality Understanding of LMMs](../../CVPR2025/video_understanding/q-bench-video_benchmark_the_video_quality_understanding_of_lmms.md)

</div>

<!-- RELATED:END -->
