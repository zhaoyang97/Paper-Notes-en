---
title: >-
  [Paper Note] Seeing Together: Multi-Robot Cooperative Egocentric Spatial Reasoning with Multimodal Large Language Models
description: >-
  [NeurIPS 2026][Multimodal VLM][Multi-Robot Reasoning] Introducing CoopSR and SG-CoR for multi-robot cooperative dynamic spatial reasoning using spectral energy sampling and privileged pose distillation.
tags:
  - NeurIPS 2026
  - Multimodal VLM
  - Multi-Robot Reasoning
  - Spatial Reasoning
  - Egocentric Video
date: 2026-10-30
content_hash: 3af306753f7451ed
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/seeing_together_multi-robot_cooperative_egocentric_spatial_reasoning_with_multim/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/seeing_together_multi-robot_cooperative_egocentric_spatial_reasoning_with_multim/) for clean math rendering, diagrams, and cross-venue search.

# Seeing Together: Multi-Robot Cooperative Egocentric Spatial Reasoning with Multimodal Large Language Models

**Conference**: NeurIPS 2026  
**arXiv**: [2605.18431](https://arxiv.org/abs/2605.18431)  
**OpenReview**: [https://openreview.net/forum?id=9LAZdtxn3n](https://openreview.net/forum?id=9LAZdtxn3n)  
**Code**: [https://github.com/KPeng9510/seeing-together.git](https://github.com/KPeng9510/seeing-together.git)  
**Area**: Multimodal VLM  
**Keywords**: multi-robot cooperation, egocentric video understanding, multimodal large language models, spatial reasoning, privileged pose distillation  
**Web**: [https://en.papernotes.org/NeurIPS2026/vlm_reasoning/seeing_together_multi-robot_cooperative_egocentric_spatial_reasoning_with_multim/](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/seeing_together_multi-robot_cooperative_egocentric_spatial_reasoning_with_multim/)  

## TL;DR
Addressing the bottleneck of cooperative spatial reasoning across multi-robot first-person video streams, this paper introduces CoopSR (a benchmark of 114K QA pairs) and SG-CoR, an architecture combining temporal frequency energy frame sampling, uncertainty-aware multi-view fusion, and privileged pose prompt distillation to substantially boost multi-robot reasoning without test-time pose access.

## Background & Motivation
Embodied AI is rapidly transitioning from isolated individual agents to teams of robots operating within shared physical environments, such as warehouse fleets, disaster search-and-rescue units, inspection drone swarms, and collaborative domestic assistants. In these dynamic setups, no individual robot possesses an exhaustive view of the environment. Each agent perceives merely a partial, occluded, and often jittery slice of the physical scene through its onboard camera. When a human operator or high-level coordinator issues questions such as "Which robot is pushing the object?" or "Can any robot see the blocked doorway?", the underlying cognitive system must associate entities across distinct mobile viewpoints, interpret spatial relations, and maintain a unified team-level belief. However, existing multimodal large language models (MLLMs) are almost universally pre-trained and evaluated on single-view images or isolated video clips, treating visual inputs as flat sequence tokens without inductive biases for agent identities, mutual visibility, or inter-robot geometric constraints.

Faced with synchronized multi-robot video streams, a naive baseline would concatenate all video sequences into a single context prompt. However, this causes visual token counts to scale exponentially as $\mathcal{O}(NT)$ with team size $N$ and frame count $T$, flooding the transformer context with severe spatial and temporal redundancy. More critically, unstructured token concatenation fails to endow models with cooperative reasoning capabilities: the model cannot determine which robot maintains the clearest vantage point, reconcile conflicting visual observations, or synthesize distributed evidence into global scene layouts. Furthermore, existing benchmarks fail to evaluate this core competency: foundational egocentric VQA datasets such as Ego4D and EgoSchema evaluate a solitary human observer; EgoExo benchmarks pair a stationary exocentric camera with a single moving view; and recent multi-agent QA datasets like MA-EgoQA emphasize coarse long-term human behavior rather than fine-grained dynamic spatial interactions, mutual visibility, and collaborative physical reasoning.

To bridge this gap, this work formalizes multi-robot cooperative spatial reasoning, constructs the large-scale CoopSR benchmark spanning multiple reasoning tiers, and develops a dedicated framework tailored for cross-robot dynamics and geometric awareness. **Core idea: propose SG-CoR, integrating spectral energy-aware frame sampling, uncertainty-guided multi-view fusion, and prompt-space privileged pose distillation, using simulator ground-truth poses during training to ground physical representations while operating purely on multi-robot egocentric RGB videos at inference time.**

## Method

### Overall Architecture
SG-CoR processes synchronized egocentric video streams $\mathcal{V} = \{\mathcal{V}_r\}_{r=1}^N$ across $N$ mobile robots over $T$ timesteps (where $\mathcal{V}_r = \{\mathbf{x}_{r,t}\}_{t=1}^T$) along with a natural language query $\mathbf{q}$. During training, the framework leverages ground-truth robot pose trajectories $\hat{\mathbf{u}}_{r,t} = (\hat{\mathbf{p}}_{r,t}, \hat{\mathbf{e}}_{r,t}) \in \mathrm{SE}(3)$ from simulation or motion capture systems as privileged information. At inference time, no pose metadata is available, and the model relies exclusively on the raw egocentric RGB video streams to produce multiple-choice predictions $\mathbf{y} \in \{\text{A, B, C, D}\}$. The overall inference and training flow comprises three consecutive stages: first, the Spectral Energy-aware Multi-Robot Relevant Frame Sampler (SE-MR2FS) prunes spatiotemporal redundancy to extract informative keyframes balancing semantic query relevance and temporal motion dynamics; second, the Spectral and Geometry-Informed Multi-Robot Fusion (SGI-MRF) module calculates visual uncertainty and reliability weights to assemble a global team belief vector $\mathbf{z}$; finally, the Geometry- and Motion-Informed Prompt-Space Distillation (GMIPSD) aligns a vision-conditioned student prompt prefix with a pose-informed teacher prompt, conditioning the frozen MLLM backbone for precise spatial reasoning.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    In["Synchronized Multi-Robot Egocentric Videos + Query"] --> S1["Spectral Energy-aware Frame Sampler SE-MR2FS<br/>Semantic Top-M Retrieval + Temporal Feature rFFT Energy Top-K Selection"]
    S1 --> S2["Spectral & Geometry-Informed Multi-Robot Fusion SGI-MRF<br/>Cross-Attention with Role/Spectral Tokens + Uncertainty Reliability Weighting"]
    S2 --> S3["Global Team Belief Vector z & Visual States"]
    S3 --> S4["Geometry & Motion Prompt-Space Distillation GMIPSD<br/>Training-Time Privileged Pose Teacher Distillation + Test-Time Pure Vision Prefix"]
    S4 --> Out["Multimodal LLM Decoder Producing MC4 Answer Prediction"]
```

### Key Designs

**1. Spectral Energy-aware Multi-Robot Relevant Frame Sampler (SE-MR2FS): balancing query semantics with temporal motion dynamics**
Passing all raw video frames across all active robots creates severe computational bottlenecks and token redundancy, as adjacent frames from moving robots are near-duplicates. However, relying purely on static semantic similarity (such as CLIP feature matching with query text) disproportionately retrieves static object close-ups while missing fleeting dynamic events, such as when an object is pushed, when two robots cross paths, or when navigation phases transition. SE-MR2FS introduces an efficient, training-free two-stage selection mechanism. In the first stage, visual features $\mathbf{z}_{r,t}$ extracted from a frozen CLIP image encoder are compared with query embedding $\mathbf{q}$ via cosine similarity $\mathbf{s}_{r,t} = \langle \mathbf{z}_{r,t}, \mathbf{q} \rangle$ to retrieve a semantic candidate pool $\mathcal{C}_r = \mathrm{TopM}(\{\mathbf{s}_{r,t}\}_{t=1}^T; M)$ (with $M=32$). In the second stage, temporal dynamics are extracted directly in visual feature space: a sliding window $\mathcal{W}(t)$ of width $w=4$ gathers local CLIP features, subtracts the temporal mean, and computes a 1D real-valued fast Fourier transform (rFFT). By discarding the zero-frequency component (which reflects static background mean) and pooling high-frequency energy across frequency bands, a temporal variation score is derived:
$$\Phi_{r,t}[k] = \log\left(1 + \frac{1}{d_c} \left\|\mathcal{F}_w[\mathbf{Z}_{r,\mathcal{W}(t)}]_k\right\|_2^2\right), \quad \mathbf{e}_{r,t} = \sum_{k=1}^B \Phi_{r,t}[k]$$
Because this frequency analysis operates on high-level semantic embeddings rather than raw pixel intensities, $\mathbf{e}_{r,t}$ captures genuine physical motion and interaction while filtering out pixel-level sensor noise or slight camera vibrations. Combining normalized frequency energy $\tilde{\mathbf{e}}_{r,t}$ with normalized semantic scores $\tilde{\mathbf{s}}_{r,t}$ gives the composite ranking metric $\rho_{r,t} = \tilde{\mathbf{e}}_{r,t} + \tilde{\mathbf{s}}_{r,t}$, from which the top $K=8$ frames per robot are retained.

**2. Spectral and Geometry-Informed Multi-Robot Fusion (SGI-MRF): reliability-aware multi-view aggregation via visual uncertainty**
Standard fusion strategies such as simple feature averaging, concatenation, or vanilla self-attention treat all robot observations as equally valid and independent. When an individual robot faces an uninformative wall, suffers severe occlusion, or experiences motion blur, uniform pooling corrupts the shared representation. SGI-MRF explicitly models inter-agent co-visibility and observation reliability. For each robot $r$, a compact spectral summary token $\mathbf{F}_r \in \mathbb{R}^{d_F}$ is obtained by projecting the low-frequency magnitude spectrum of its $K$ sampled visual tokens. Combining this with robot motion command projections $\mathbf{W}_p \mathbf{P}_r$ and learned episode-local role embeddings $\mathbf{E}_r$ yields an auxiliary conditioning token $\mathbf{A}_r = \mathbf{W}_p \mathbf{P}_r + \mathbf{W}_f \mathbf{F}_r + \mathbf{E}_r$. Visual features attend to auxiliary tokens via cross-attention, updating viewpoints with motion and identity context. To evaluate observational certainty without requiring external ground truth, the module estimates sample-dependent uncertainty and temporal frame variance directly from visual features:
$$\boldsymbol{\mu}_r^{\mathrm{vis}} = \sum_{k=1}^K \mathbf{a}_{r,k} \mathbf{h}_{r,k}, \quad \mathbf{v}_r = \sum_{k=1}^K \mathbf{a}_{r,k} \left(\mathbf{h}_{r,k} - \boldsymbol{\mu}_r^{\mathrm{vis}}\right)^2$$
Passing the visual mean through an uncertainty MLP head with a stop-gradient temporal variance offset yields $\boldsymbol{\sigma}_r^{\mathrm{vis}} = \mathrm{Softplus}(\mathbf{g}_{\boldsymbol{\sigma}}(\boldsymbol{\mu}_r^{\mathrm{vis}})) + \mathrm{sg}(\sqrt{\mathbf{v}_r})$. After integrating a spectral norm offset, the final uncertainty is $\boldsymbol{\sigma}_r = \mathrm{Softplus}(\mathbf{W}_{\sigma} \boldsymbol{\sigma}_r^{\mathrm{vis}}) + 0.1 \tilde{\mathbf{e}}_r \mathbf{1}$. Viewpoints exhibiting higher variance and lower confidence yield larger $\|\boldsymbol{\sigma}_r\|_2$, automatically reducing their softmax reliability weights $\mathbf{w}_r = \frac{\exp(-\|\boldsymbol{\sigma}_r\|_2)}{\sum_{j=1}^N \exp(-\|\boldsymbol{\sigma}_j\|_2)}$ and forming a clean team belief vector $\mathbf{z} = \mathbf{W}_b \left(\sum_{r=1}^N \mathbf{w}_r \hat{\boldsymbol{\mu}}_r\right)$.

**3. Geometry- and Motion-Informed Prompt-Space Distillation (GMIPSD): transferring physical priors without test-time oracle dependencies**
Real-world robotic deployments rarely guarantee precise, millimeter-level external localization systems, whereas simulation platforms naturally provide ground-truth 6-DoF trajectory histories. GMIPSD exploits privileged information learning to resolve this disparity. During training, a teacher network ingests ground-truth pose embeddings $\bar{\mathbf{p}}^{\mathrm{emb}}$ alongside learnable teacher prefix tokens $\bar{\mathbf{C}}$ to produce physically grounded prompt tokens $\mathbf{P}_T = \mathbf{g}_T(\bar{\mathbf{p}}^{\mathrm{emb}}, \bar{\mathbf{C}}) \in \mathbb{R}^{L \times d}$. In parallel, a student network receives only the vision-derived global team belief $\mathbf{z}$ and learnable student tokens $\mathbf{C}$ to predict $\mathbf{P}_S = \mathrm{LayerNorm}(g_S^{\mathrm{raw}}(\mathbf{z}, \mathbf{C}) + \mathbf{C}_S)$. By minimizing the cosine distance distillation loss $\mathcal{L}_{\mathrm{distill}}$ between $\mathbf{P}_S$ and $\mathbf{P}_T$ in prompt space, the student learns to project pure visual observations into the latent manifold that best prepares the language model for spatial reasoning. At test time, the teacher is discarded entirely, and the vision-conditioned prefix $\mathbf{W}_P \mathbf{P}_S$ is concatenated with $\mathbf{W}_z \mathbf{z}$ to guide the LLM decoder.

### Loss & Training
The entire pipeline is optimized end-to-end using a joint objective function:
$$\mathcal{L} = \lambda_{\mathrm{LM}} \mathcal{L}_{\mathrm{LM}} + \lambda_d \mathcal{L}_{\mathrm{distill}}$$
where $\mathcal{L}_{\mathrm{LM}}$ is standard autoregressive cross-entropy on answer tokens $\mathbf{y}$, and $\mathcal{L}_{\mathrm{distill}}$ measures the prompt-space cosine distance. Hyperparameters selected via validation grid search are $\lambda_{\mathrm{LM}} = 1.0$ and $\lambda_d = 0.3$. Vision encoders (CLIP and MLLM backbone visual towers) are kept frozen, while the MLLM decoder is adapted using LoRA ($r=8, \alpha=16$, dropout 0.05). The prefix length is set to $L=8$, adding only 23.8M trainable parameters on top of Qwen2.5-VL-7B. Training runs for 10 epochs on 4 NVIDIA A100 GPUs using the AdamW optimizer with a learning rate of $1 \times 10^{-4}$ and an effective batch size of 64.

## Key Experimental Results

### Main Results
The CoopSR benchmark comprises 114,227 QA pairs evaluated across four distinct tiers: T1 (egocentric spatial QA), T2 (pairwise relationship and visibility reasoning), T3 (scene-level composition and robot action phases), and T4 (multi-robot dynamic spatial reasoning and belief updates). The table below reports multiple-choice accuracy across Habitat and iGibson test sets:

| Model Type | Backbone / Method | Habitat T1 | Habitat T2 | Habitat T3 | Habitat T4 | Habitat AVG | iGibson T1 | iGibson T2 | iGibson T3 | iGibson T4 | iGibson AVG |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Zero-shot | Qwen2.5-VL-7B-Instruct | 23.57 | 39.61 | 28.40 | 34.35 | 33.51 | 39.44 | 50.89 | 28.12 | 29.21 | 33.95 |
| Zero-shot | InternVL3-8B | 20.77 | 49.86 | 36.08 | 43.01 | 41.56 | 28.15 | 52.25 | 34.80 | 36.34 | 38.84 |
| Zero-shot | VideoLLaMA3-7B | 23.96 | 44.59 | 37.86 | 44.03 | 41.17 | 19.44 | 46.28 | 39.21 | 40.09 | 40.05 |
| SFT | Qwen2.5-VL-7B | 46.67 | 76.30 | 53.02 | 72.53 | 66.68 | 80.00 | 65.77 | 54.10 | 64.74 | 63.67 |
| SFT | InternVL3-8B | 39.03 | 75.51 | 47.60 | 68.97 | 63.12 | 79.44 | 69.35 | 47.60 | 68.97 | 59.38 |
| RAG | VideoRAG (Qwen2.5-VL-7B) | 39.13 | 76.52 | 51.08 | 71.37 | 65.25 | 67.78 | 70.68 | 51.82 | 57.86 | 59.80 |
| RAG | EgoRAG (Qwen2.5-VL-7B) | 48.31 | 74.93 | 51.80 | 71.36 | 65.63 | 77.78 | 68.15 | 54.41 | 64.02 | 63.70 |
| Keyframe | TSPO (Qwen2.5-VL-7B) | 37.97 | 75.80 | 46.68 | 68.55 | 62.72 | 86.11 | 67.56 | 45.29 | 56.47 | 58.11 |
| **Ours** | **SG-CoR (InternVL3-8B)** | 57.78 | 78.31 | 56.98 | 74.96 | 69.99 | 76.11 | 73.81 | 55.17 | 73.51 | 70.07 |
| **Ours** | **SG-CoR (Qwen2.5-VL-7B)** | **55.36** | **78.72** | **59.36** | **74.94** | **70.55** | **74.44** | **71.88** | **58.36** | **74.63** | **70.82** |

### Ablation Study
Component-wise ablations conducted on the Qwen2.5-VL-7B backbone across both Habitat and iGibson test sets:

| Config | Habitat N=2 | Habitat N=3 | Habitat N=4 | Habitat AVG | iGibson N=2 | iGibson N=3 | iGibson N=4 | iGibson AVG | Note |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Full model (SG-CoR)** | **78.26** | **67.34** | **66.60** | **70.55** | **72.74** | **69.92** | **69.85** | **70.82** | Best overall performance across all team sizes |
| w/o Spectral Energy Ranking (SE-MR2FS) | 77.63 | 65.52 | 64.55 | 69.03 | 67.80 | 69.73 | 67.85 | 68.44 | Lacks motion sensitivity (-1.52% / -2.38% AVG) |
| w/o Fourier Embeddings (SGI-MRF) | 73.95 | 64.65 | 62.57 | 66.88 | 59.93 | 61.39 | 60.03 | 60.43 | Discards temporal evolution summaries |
| w/o SE-MR2FS Sampler | 72.53 | 63.75 | 61.00 | 65.58 | 61.94 | 65.98 | 59.51 | 62.40 | Incurs spatiotemporal token clutter |
| w/o Multi-Robot Fusion (SGI-MRF) | 75.23 | 64.87 | 62.22 | 67.24 | 51.42 | 59.04 | 55.00 | 55.12 | Severe drop (-15.70% on iGibson) without reliability weighting |
| w/o Prompt Distillation (GMIPSD) | 73.89 | 63.69 | 61.70 | 66.24 | 60.57 | 63.26 | 61.60 | 61.79 | Lacks privileged physical pose guidance |

### Key Findings
- **Uncertainty-aware fusion is critical in cluttered interactive environments**: Eliminating SGI-MRF causes an acute 15.70% accuracy collapse on iGibson (dropping from 70.82% to 55.12%). In interactive environments with dense furniture and frequent occlusions, unweighted fusion contaminates representations with corrupted viewpoints, demonstrating that reliability weighting is essential.
- **Superior generalization to unseen team configurations**: In cross-team-size evaluation (trained on $N=\{2,3\}$, evaluated on $N=4$), conventional SFT drops to 52.30% on Habitat and 47.18% on iGibson. SG-CoR achieves 63.56% and 66.20% (Qwen2.5-VL) and 64.79% and 69.33% (InternVL3), confirming that explicit agent role embeddings and dynamic belief pooling effectively scale to larger fleets.
- **Strong Sim-to-Real transfer on physical quadruped platforms**: On a test set of 2,326 real-world QA pairs gathered via two Unitree quadruped robots with motion capture tracking, SG-CoR attains 64.32% accuracy, outperforming GPT-5 mini, SFT, EgoRAG, and TSPO, especially on mutual visibility and shared-object localization questions.

## Highlights & Insights
- **Feature-level temporal FFT for nuisance-invariant motion detection**: Rather than computing noisy pixel optical flow, applying a 1D Fourier transform on temporal sequences of high-level CLIP embeddings isolates genuine semantic changes (actions, transitions, object displacement) while ignoring camera jitters.
- **Prompt-space distillation eliminates physical oracle requirements**: Aligning student visual prefixes with teacher pose embeddings in continuous prompt space transfers complex spatial geometry into the language model's conditioning prefix, circumventing the need for expensive real-time localization hardware during deployment.
- **Training-free frontend can be transferred across multi-agent pipelines**: The SE-MR2FS sampling mechanism requires zero gradient training and can be readily inserted into multi-drone surveillance, cooperative SLAM, or multi-view video summarization tasks to slash token bandwidth.

## Limitations & Future Work
- **Author-admitted limitations**: Physical robot evaluation is currently restricted to two homogeneous quadruped platforms (Unitree Go2 / Go2-W) in controlled indoor rooms, lacking evaluation on heterogeneous teams (such as joint aerial-ground systems) or outdoor unstructured settings.
- **Assumptions and scope**: The pipeline presumes strictly time-synchronized video streams across all agents. In unreliable ad-hoc wireless networks with packet drops or variable latency, asynchronous streams could disrupt the temporal FFT sliding window calculations.
- **Future directions**: Incorporating asynchronous temporal alignment buffers for lossy networks, and expanding sensory inputs to onboard lightweight IMU or ultra-wideband (UWB) distance ranges for multimodal geometric fusion.

## Related Work & Insights
- **vs Ego4D / EgoSchema / EgoThink**: Prior first-person benchmarks focus on isolated single-person activities and solitary exploratory paths; CoopSR specifically targets distributed multi-view complementarity, mutual visibility, and cross-robot conflict resolution.
- **vs EgoExo4D / EgoExoBench**: Ego-Exo datasets anchor reasoning around stationary exocentric cameras paired with a moving first-person view, whereas CoopSR involves fully dynamic, symmetric, and mobile first-person robot viewpoints.
- **vs MA-EgoQA**: MA-EgoQA evaluates coarse, long-horizon multi-agent human lifestyle activities; CoopSR is engineered for fine-grained dynamic spatial relations, multi-robot action phases, and team belief updates.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates multi-robot egocentric cooperative spatial reasoning with a dedicated benchmark and a novel architecture fusing spectral dynamics with pose distillation.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates 22 MLLM baselines across 114K simulated QA pairs, conducts thorough ablations, and validates Sim-to-Real transfer on physical quadruped robots.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous methodology, lucid narrative flow, and precise mathematical and physical grounding throughout.
- Value: ⭐⭐⭐⭐⭐ Provides an impactful benchmark and architectural blueprint for multi-robot embodied intelligence and collaborative perception.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ACL 2026\] TRACE: Unleashing Spatial Reasoning in Multimodal Large Language Models via Textual Representation Guided Reasoning](../../ACL2026/vlm_reasoning/unleashing_spatial_reasoning_in_multimodal_large_language_models_via_textual_rep.md)
- [\[NeurIPS 2026\] SVoT: State-aware Visualization-of-Thought for Spatial Reasoning via Reinforcement Learning](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/svot_state-aware_visualization-of-thought_for_spatial_reasoning_via_reinforcemen/)
- [\[ICLR 2026\] LENS: Multi-level Evaluation of Multimodal Reasoning with Large Language Models](../../ICLR2026/vlm_reasoning/lens_multi-level_evaluation_of_multimodal_reasoning_with_large_language_models.md)
- [\[NeurIPS 2026\] Fill the GAP: A Granular Alignment Paradigm for Visual Reasoning in Multimodal Large Language Models](fill_the_gap_a_granular_alignment_paradigm_for_visual_reasoning_in_multimodal_la.md)
- [\[ICML 2026\] From Correspondence to Actions: Human-Like Multi-Image Spatial Reasoning in Multi-modal Large Language Models](../../ICML2026/vlm_reasoning/from_correspondence_to_actions_human-like_multi-image_spatial_reasoning_in_multi.md)

</div>

<!-- RELATED:END -->
