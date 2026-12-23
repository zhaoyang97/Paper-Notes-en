---
title: >-
  [Paper Note] Déjà View: Looping Transformers for Multi-View 3D Reconstruction
distinctions: [Oral]
description: >-
  [NeurIPS 2026][3D Reconstruction & Rendering][Multi-View 3D Reconstruction] DéjàView introduces an explicit looping transformer architecture for multi-view 3D reconstruction that iteratively refines per-view representations using a single shared block; with only 117M parameters, it leads the listed larger models on mean IR and AUC@30 across five benchmarks while offering a choice of inference step count.
tags:
  - "NeurIPS 2026"
  - "3D Reconstruction & Rendering"
  - "Multi-View 3D Reconstruction"
  - "Looping Transformer"
  - "Weight Sharing"
  - "Inference-Time Compute Knob"
  - "Pose and Depth Estimation"
content_hash: 12be665f7fe4a7a6
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/3d_reconstruction/déjà_view_looping_transformers_for_multi-view_3d_reconstruction/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/3d_reconstruction/déjà_view_looping_transformers_for_multi-view_3d_reconstruction/) for clean math rendering, diagrams, and cross-venue search.

# Déjà View: Looping Transformers for Multi-View 3D Reconstruction

**Conference**: NeurIPS 2026  
**arXiv**: [2605.30215](https://arxiv.org/abs/2605.30215)  
**OpenReview**: [https://openreview.net/forum?id=Eidz3t6qmk](https://openreview.net/forum?id=Eidz3t6qmk)  
**Code**: [https://research.nvidia.com/labs/dvl/projects/dvlt/](https://research.nvidia.com/labs/dvl/projects/dvlt/)  
**Area**: 3D Reconstruction & Rendering
**Keywords**: Multi-View 3D Reconstruction, Looping Transformer, Weight Sharing, Inference-Time Compute Knob, Pose and Depth Estimation  
**Web**: [https://en.papernotes.org/NeurIPS2026/3d_reconstruction/déjà_view_looping_transformers_for_multi-view_3d_reconstruction/](https://en.papernotes.org/NeurIPS2026/3d_reconstruction/déjà_view_looping_transformers_for_multi-view_3d_reconstruction/)  

## TL;DR
DéjàView introduces an explicit looping transformer architecture for multi-view 3D reconstruction that iteratively refines per-view representations using a single shared block; with only 117M parameters, it leads the listed larger models on mean IR and AUC@30 across five benchmarks while offering a choice of inference step count.

## Background & Motivation
Recovering 3D scene geometry and camera poses from multiple uncalibrated images has traditionally relied on Structure-from-Motion (SfM) pipelines. By alternating between feature extraction, matching, pose estimation, triangulation, and global bundle adjustment, classical SfM is intrinsically iterative; however, it remains brittle in textureless regions, under wide baselines, or across complex in-the-wild environments. Recent feed-forward reconstruction architectures, notably DUSt3R, VGGT, Pi3, and Depth Anything 3, replace this pipeline with an end-to-end transformer that directly regresses 3D structure in a single forward pass. Their reconstruction gains have followed the general trend of computer vision: scaling model capacity through wider and deeper backbones, with parameter counts surging into the 1B+ regime.

Yet this iteration has not truly disappeared—it has merely been implicitly absorbed into network depth. Probing studies and mechanistic analyses (such as RAPTOR in vision transformers and layer-by-layer probing in DUSt3R) reveal that contiguous transformer layers execute remarkably similar transformations, while decoder depth progressively refines predicted pointmaps into sharper geometry. Relying on independently parameterized layers to achieve progressive refinement introduces severe parameter redundancy and permanently fixes the inference compute budget at deployment.

This paper's angle of attack is that if the primary benefit of depth in geometric transformers stems from iteration, that iteration should be made explicit in the architecture rather than simulated inefficiently with billions of unique parameters. **Core idea: recurrently apply a single shared transformer block conditioned on continuous time to DINOv2-initialized multi-view features, training with variable step counts to expose an inference-time compute knob and achieving higher mean IR and AUC@30 across five benchmarks than the listed larger models with 117M parameters, without leading on every dataset and metric.**

## Method

### Overall Architecture
DéjàView recovers scene geometry from multiple uncalibrated RGB images in the first view's coordinate frame. DINOv2 encodes each image as a separate token sequence, and the variable-step schedule sets the time grid along which a time-conditioned shared block repeatedly updates the same set of multi-view tokens. Dual-branch geometric decoding reads only the final state: depth and rays jointly determine the 3D points, and the ray maps are the default source of camera intrinsics and extrinsics.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multi-view RGB images"] --> B["DINOv2 patch encoding<br/>prepend register and camera tokens"]
    B --> C["Time-conditioned shared block<br/>frame attention → global attention"]
    K["Variable-step schedule<br/>sample per training batch<br/>set at inference"] -->|uniform time grid| C
    C -->|before endpoint: feed back updated state| C
    C -->|final state| D["Dual-branch geometric decoding<br/>depth and confidence / rays"]
    D --> E["3D point cloud and cameras<br/>in the first view's frame"]
    D -.->|training only| L["Final-step geometric supervision"]
```

### Key Designs

**1. Variable-step schedule: one checkpoint for multiple inference budgets**

The model does not need to be retrained for each compute budget. For every training batch, a sample from $\operatorname{Beta}(2,1)$ is scaled and rounded to an integer step count $K$ in $[8,16]$, so training sees longer runs more often. Each run traverses the same unit interval on a uniform grid, $t_k=k/K$. At inference, choosing $K_{\text{inf}}$ simply changes the grid. The main experiments use 16 steps, and the ablation compares 12 and 16 steps with the same checkpoint. This gives a compute–accuracy trade-off within the training range, not a guarantee of gains beyond it.

**2. Time-conditioned shared block: repeatedly exchanging cross-view information among the same tokens**

A pretrained DINOv2 ViT-B extracts patch tokens for each view. Four register tokens with parameters shared across views and one camera token are prepended to each sequence; the reference view has its own camera token parameters, while the other views share a second set. Frame attention uses 2D rotary positional encoding (2D RoPE) within each view, with special tokens assigned a position outside the patch grid. Global self-attention then lets tokens from all views exchange information directly. Every step runs these two pre-norm attention-and-MLP sub-blocks with LayerScale and feeds the updated token state, not a decoded point cloud, back into the same block.

Sharing parameters does not make the updates identical. The update $\mathbf{z}_{k+1}=f_\theta(\mathbf{z}_k,t_k,t_{k+1})$ reads both interval endpoints: their sinusoidal embeddings are concatenated, and a zero-initialized MLP produces offsets from one for three channel-wise scales broadcast over the token sequence. $\mathbf{s}_{\text{attn}}$ and $\mathbf{s}_{\text{mlp}}$ scale the attention and MLP residual branches after LayerScale, while $\mathbf{s}_{\text{out}}$ scales the entire state after residual addition. Unlike a discrete step index, this conditioning lets the same weights distinguish progress and step width on different grids.

**3. Dual-branch geometric decoding: combining depth and rays into a pointmap in one coordinate frame**

Two shallow pre-norm transformer decoders without LayerScale read the final state in parallel. The ray branch uses a linear pixel-shuffle head to predict a 3D origin and an unnormalized direction for each pixel. The depth branch uses a convolutional head to predict depth and confidence, reducing block artifacts at patch boundaries. The predictions give 3D points in the first view's frame via $\mathbf{X}_\theta = \mathbf{R}_\theta^o + \mathbf{D}_\theta \cdot \mathbf{R}_\theta^d$. By default, camera rotation, translation, and intrinsics are recovered from the ray maps. A separate MLP reads the camera tokens at the end of the ray branch and directly predicts translation, a unit rotation quaternion, and field of view as a faster alternative.

### A Worked Example

For a 16-step run on a set of images, ordinary inference decodes only step 16. Figure 3 instead probes the intermediate states of that same run, finding that pointmap and pose metrics improve step by step on average across the five benchmarks. The authors call the observed behavior directional refinement: the state norm keeps growing, but cosine similarity to the step-16 state approaches 1, and the relative update magnitude $\|\Delta \mathbf{z}_k\|/\|\mathbf{z}_k\|$ falls from about 0.5 to about 0.1. LayerNorm at the decoder input attenuates the effect of growth in the state direction. This is not convergence to a fixed point in feature space, and decoding step 12 of this run is not the same as rerunning the model with grid spacing $1/12$.

### Loss & Training

Training decodes and computes the loss only at the final step, avoiding $K-1$ decoder forward and backward passes compared with per-step supervision while still back-propagating through the loop. The first stage trains end-to-end for 200K iterations with a linear pixel-shuffle depth head and a DINOv2 learning-rate multiplier of 0.1. Predictions and ground truth are normalized separately by the inverse mean distance of valid 3D points from the origin, denoted $\hat{s}$ and $\bar{s}$. The five loss terms are $\ell_2$ regression for depth and pointmaps, $\ell_1$ regression for rays and camera parameters, and a multiscale $\ell_1$ depth-gradient loss used only on synthetic data. The pointmap term jointly constrains depth and rays through the analytically reconstructed points. Within the camera term, translation, rotation quaternion, and field of view have weights $(1,1,0.5)$.

The second stage replaces the depth head with the convolutional head and freezes everything outside the depth decoder, which is fine-tuned for 40K iterations. Ray and camera losses are disabled, the pointmap term keeps plain $\ell_2$ regression, and depth uses confidence-weighted regression $\mathcal{L}_{\text{unc}}(c, \mathbf{a}, \mathbf{b}) = c\|\mathbf{a}-\mathbf{b}\|_2 - \lambda_c \log c$, with $\lambda_c=0.2$.

## Key Experimental Results

### Main Results
The benchmarks are DTU, ETH3D, 7-Scenes, ScanNet++, and nuScenes. Pointmaps are first aligned to ground truth with Sim(3). Rel. L2 is the mean relative error over valid points, and IR is the fraction with relative error below 3%. Pose AUC uses the larger of the rotation and translation angle errors for each camera pair. FLOPs and peak memory refer to a forward pass on one A100 with 24 input views, not end-to-end latency.

| Dataset | Metric | Ours (DéjàView) | Pi3 (2025) | VGGT-Ω-1B (2026) | DA3-G (2025) | Note |
|---|---|---|---|---|---|---|
| **DTU** | Rel. L2 ↓<br/>IR (%) ↑<br/>AUC@3° ↑<br/>AUC@30° ↑ | **0.009**<br/>97.1<br/>83.2<br/>**98.8** | **0.009**<br/>**97.3**<br/>70.2<br/>97.3 | **0.009**<br/>97.2<br/>77.4<br/>98.1 | 0.010<br/>97.1<br/>74.9<br/>97.9 | Tied for lowest Rel. L2; AUC@30 is 98.8%, behind VGGT's 99.8% in the source table |
| **ETH3D** | Rel. L2 ↓<br/>IR (%) ↑<br/>AUC@3° ↑<br/>AUC@30° ↑ | 0.026<br/>78.3<br/>**66.0**<br/>**95.4** | 0.034<br/>66.8<br/>43.2<br/>84.9 | **0.024**<br/>**78.6**<br/>64.1<br/>**95.4** | 0.129<br/>64.7<br/>55.4<br/>82.4 | Outperforms all baselines in tight pose AUC@3 (66.0%) in outdoor environments |
| **7-Scenes** | Rel. L2 ↓<br/>IR (%) ↑<br/>AUC@3° ↑<br/>AUC@30° ↑ | 0.035<br/>74.2<br/>13.9<br/>81.7 | **0.032**<br/>**77.8**<br/>11.3<br/>81.3 | 0.039<br/>65.3<br/>**21.3**<br/>**87.0** | 0.037<br/>71.1<br/>12.0<br/>80.9 | High inlier ratio (74.2%), 8.9 percentage points above VGGT-Ω-1B |
| **ScanNet++** | Rel. L2 ↓<br/>IR (%) ↑<br/>AUC@3° ↑<br/>AUC@30° ↑ | 0.015<br/>93.3<br/>**79.4**<br/>**98.0** | **0.014**<br/>**94.3**<br/>76.5<br/>97.3 | 0.032<br/>70.6<br/>29.9<br/>87.3 | 0.041<br/>57.8<br/>26.4<br/>80.2 | AUC@3 reaches 79.4%, outperforming Pi3 and beating VGGT-Ω by 49.5 points |
| **nuScenes** | Rel. L2 ↓<br/>IR (%) ↑<br/>AUC@3° ↑<br/>AUC@30° ↑ | 0.067<br/>58.5<br/>**43.4**<br/>85.3 | 0.078<br/>51.0<br/>24.8<br/>82.4 | **0.055**<br/>**62.3**<br/>42.4<br/>**85.5** | 0.080<br/>42.0<br/>37.7<br/>82.0 | Best pose accuracy under surround-view driving cameras (AUC@3 = 43.4%) |
| **5-Benchmark Overall Efficiency** | Params (M) ↓<br/>Compute (TFLOPs) ↓<br/>Peak Mem (GiB) ↓<br/>Mean IR (%) ↑<br/>Mean AUC@30 ↑ | **117**<br/>**75.9**<br/>**4.9**<br/>**80.3**<br/>**91.8** | 959<br/>153.8<br/>6.6<br/>77.4<br/>88.6 | 1144<br/>99.8<br/>7.9<br/>74.8<br/>90.7 | 1201<br/>178.7<br/>13.0<br/>66.5<br/>84.7 | At 117M parameters (~1/10th of baselines), achieves highest average IR (80.3%) and AUC@30 (91.8%) |

### Ablation Study

**1. Looped block design components (averaged across 5 benchmarks):**

| Config | Weight sharing | Residual gates (s_attn, s_mlp) | State gate (s_out) | Rel. L2 ↓ | IR (%) ↑ | AUC@3° (%) ↑ | AUC@30° (%) ↑ | Note |
|---|---|---|---|---|---|---|---|---|
| **Decoupled** | ✗ | ✗ | ✗ | 0.056 | 61.1 | 23.0 | 82.0 | 16 independent unshared transformer blocks |
| **Shared** | ✓ | ✗ | ✗ | 0.045 | 66.4 | 30.2 | 84.8 | Rel. L2 falls about 20%; recurrent-block weights are shared across all 16 steps |
| **Shared + residual gates** | ✓ | ✓ | ✗ | 0.042 | 67.0 | 31.5 | 85.9 | Attention and MLP continuous-time modulation |
| **Shared + state gate (Full model)** | ✓ | ✓ | ✓ | **0.040** | **69.2** | **33.3** | **86.9** | Complete time-conditioned architecture achieves optimal metrics across the board |

**2. Step-count training strategies and inference compute knob:**

| Scheme | Training step sampler | Inference $K_{\text{inf}}$ | Rel. L2 ↓ | IR (%) ↑ | AUC@3° (%) ↑ | AUC@30° (%) ↑ | Observation |
|---|---|---|---|---|---|---|---|
| **Fixed $K=12$** | fixed 12 | 12 | 0.044 | 67.6 | 30.4 | 85.5 | Model trained exclusively for 12 steps |
| **Ours (Variable)** | Beta on [8, 16] | 12 | 0.043 | 66.7 | 29.6 | 85.4 | Within about 3% relative of the fixed 12-step model on each metric |
| **Fixed $K=16$** | fixed 16 | 16 | 0.041 | 69.6 | 33.8 | 86.8 | Model trained exclusively for 16 steps |
| **Ours (Variable)** | Beta on [8, 16] | 16 | 0.040 | 69.2 | 33.3 | 86.9 | Within about 2% relative of the fixed 16-step model on each metric |

### Key Findings
- **Weight sharing improves this controlled comparison**: In Table 4, both variants train for 100K iterations on the same data and execute 16 block applications. Replacing 16 independent blocks with one shared block reduces Rel. L2 from 0.056 to 0.045 and raises AUC@3 from 23.0% to 30.2%. The factor of 16 refers to distinct recurrent-block weights, not total model parameters or training time.
- **Average metrics improve across a fixed 16-step run**: Figure 3 decodes intermediate states and shows that pointmap and pose metrics improve on average across five benchmarks. This is not a per-scene monotonicity guarantee or evidence of convergence to an exact solution.
- **One checkpoint can skip four steps**: In Table 5, cutting the run from 16 to 12 steps reduces looped-block calls by 25%, while AUC@3 drops from 33.3% to 29.6% and AUC@30 from 86.9% to 85.4%. This is not a measured reduction in end-to-end latency and is distinct from comparing with a fixed-step model at the same budget.

## Highlights & Insights
- **Looping blocks as an alternative to parameter scaling**: Rather than chasing billion-parameter models, DéjàView shows that recurrently executing a single shared block across a residual stream achieves top-tier reconstruction quality with only 117M parameters and <5 GiB peak memory.
- **Continuous-time gating for seamless interpolation**: Modulating attention and MLP branches via sinusoidal interval embeddings $(\mathbf{s}_{\text{attn}}, \mathbf{s}_{\text{mlp}}, \mathbf{s}_{\text{out}})$ enables flexible step counts without learning rate decay or retraining.
- **Decoder-free intermediate training**: Unlike RAFT or recurrent flow models that compute intermediate losses at every recurrence step, DéjàView trains purely on the final step $\mathbf{z}_K$, saving substantial backward-pass computation.

## Limitations & Future Work
- **Metrics degrade at different points outside the training range**: In Appendix D, pose AUC@3 peaks near the training limit and then declines, whereas AUC@30 and pointmap Rel. L2 remain fairly stable until around 30 steps. The authors attribute eventual degradation to persistent growth in a few feature channels. This does not imply failure across all metrics at step 17.
- **Absence of dynamic object modeling**: The architecture assumes rigid multi-view static scenes; moving objects or dynamic elements in driving datasets can cause transient geometry artifacts.
- **Mixed results against fixed-step specialists**: At matched budgets, the variable-step model’s AUC@3 is 0.8 and 0.5 percentage points lower at 12 and 16 steps, respectively, but its Rel. L2 is lower at both budgets. The pose gap does not imply worse results on every metric.

## Related Work & Insights
- **vs VGGT / Pi3 / Depth Anything 3**: Modern SOTA baselines stack tens of independent transformer layers (900M–1.2B parameters) with fixed inference cost. DéjàView achieves superior average geometry with only 117M parameters while exposing an inference-time compute knob.
- **vs RAFT / Iterative MVS**: Classical iterative methods run lightweight recurrent units over precomputed correlation volumes and decode at each iteration. DéjàView interleaves cross-view attention and geometric refinement directly within the same repeated transformer block.
- **vs RAPTOR / ALBERT**: While ALBERT uses weight sharing in NLP and RAPTOR distills pretrained ViTs into looping blocks post-hoc, DéjàView trains a single looping block end-to-end directly on 3D reconstruction task loss without a teacher network.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Successfully applies continuous-time conditioned looping transformers to multi-view 3D reconstruction, challenging the feed-forward depth-scaling paradigm.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluations across five standard benchmarks, extensive ablations on recurrence components and step counts, and thorough residual stream probing.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear motivation, insightful mathematical and empirical analysis of directional refinement versus fixed-point convergence.
- Value: ⭐⭐⭐⭐⭐ Offers a highly practical, parameter-efficient paradigm for edge and mobile 3D reconstruction with adaptive test-time compute.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2026\] Scaling View Synthesis Transformers (SVSM)](https://en.papernotes.org/CVPR2026/3d_reconstruction/scaling_view_synthesis_transformers/)
- [\[NeurIPS 2026\] GenRecon: Bridging Generative Priors for Multi-View 3D Scene Reconstruction](genrecon_bridging_generative_priors_for_multi-view_3d_scene_reconstruction.md)
- [\[NeurIPS 2026\] MvFFN: Multi-view Floor-Plan Feed-Forward Network for Unposed Wide-Baseline Panorama Layout Reconstruction](https://en.papernotes.org/NeurIPS2026/3d_reconstruction/mvffn_multi-view_floor-plan_feed-forward_network_for_unposed_wide-baseline_panor/)
- [\[NeurIPS 2026\] PhyMo: Learning Physical Dynamics with Accurate and Continuous Motion from Multi-View Videos](https://en.papernotes.org/NeurIPS2026/3d_reconstruction/phymo_learning_physical_dynamics_with_accurate_and_continuous_motion_from_multi-/)
- [\[NeurIPS 2026\] No Pose, No Problem in 4D: Feed-Forward Dynamic Gaussians from Unposed Multi-View Videos](no_pose_no_problem_in_4d_feed-forward_dynamic_gaussians_from_unposed_multi-view_.md)

</div>

<!-- RELATED:END -->
