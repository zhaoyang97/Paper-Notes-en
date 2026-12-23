---
title: >-
  [Paper Note] SocialDirector: Training-Free Social Interaction Control for Multi-Person Video Generation
description: >-
  [NeurIPS 2026][Video Generation][multi-person video generation] Addressing actor-action mismatch and wrong action target issues in multi-person video generation, SocialDirector introduces a training-free controller that modulates cross-attention maps via spatiotemporal masking and directional reweighting, achieving high-fidelity social interaction control with less than 3% computational overhead.
tags:
  - "NeurIPS 2026"
  - "Video Generation"
  - "multi-person video generation"
  - "social interaction control"
  - "training-free attention modulation"
  - "cross-attention leakage"
  - "VLM-based evaluation"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/video_generation/socialdirector_training-free_social_interaction_control_for_multi-person_video_g/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/video_generation/socialdirector_training-free_social_interaction_control_for_multi-person_video_g/) for clean math rendering, diagrams, and cross-venue search.

# SocialDirector: Training-Free Social Interaction Control for Multi-Person Video Generation

**Conference**: NeurIPS 2026  
**arXiv**: [2605.10079](https://arxiv.org/abs/2605.10079)  
**OpenReview**: [https://openreview.net/forum?id=9HlJW88mEe](https://openreview.net/forum?id=9HlJW88mEe)  
**Area**: Video Generation  
**Keywords**: multi-person video generation, social interaction control, training-free attention modulation, cross-attention leakage, VLM-based evaluation  
**Web**: [https://en.papernotes.org/NeurIPS2026/video_generation/socialdirector_training-free_social_interaction_control_for_multi-person_video_g/](https://en.papernotes.org/NeurIPS2026/video_generation/socialdirector_training-free_social_interaction_control_for_multi-person_video_g/)  

## TL;DR
Addressing actor-action mismatch and wrong action target issues in multi-person video generation, SocialDirector introduces a training-free controller that modulates cross-attention maps via spatiotemporal masking and directional reweighting, achieving high-fidelity social interaction control with less than 3% computational overhead.

## Background & Motivation
Diffusion transformer (DiT) architectures have significantly advanced video synthesis, enabling photorealistic human character rendering and natural camera motions from text and image prompts. However, expanding video generation to complex multi-person scenarios—critical for film production, human-computer interaction, and social robotics—demands faithful coordination of intricate social interactions such as conversations, gestures, and cooperative activities. Existing generative backbones provide no explicit mechanisms to specify who performs which action, when it takes place, and toward whom it is directed. Consequently, synthesized videos frequently suffer from severe actor-action mismatches, disordered temporal dynamics, and mistargeted social actions.

The fundamental reason behind these failures is attention leakage in standard cross-modal attention layers. Within a standard DiT block, every visual token attends globally across the entire spatiotemporal canvas to all textual tokens in the prompt. Because standard attention models lack spatial, temporal, and relational constraints, an action description specified for one person is easily picked up by visual tokens belonging to others. This causes unintended actors to perform actions, leaves designated actors idle, or directs gestures toward arbitrary directions.

To eliminate attention leakage without demanding costly multi-person retraining or specialized multi-character datasets, this paper introduces inference-time cross-attention guidance. **Core idea: modulate cross-attention maps by restricting visual-textual attention to actor-specific spatiotemporal tubes using bounding-box masks, and inject directional bias into directional tokens, achieving precise, training-free binding of actors, timings, and interaction targets.**

## Method

### Overall Architecture
SocialDirector is a plug-and-play, training-free interaction controller applicable to any DiT-based image-to-video (I2V) backbone. The system takes as input a first-frame RGB image, initial bounding boxes for all $N$ persons, and a structured text prompt composed of a shared background description and $K$ timestamped social event clauses. During generation, SocialDirector retains all pretrained model parameters and instead applies two sequential attention modulations—Social Actor Masking and Directional Reweighting—directly to the cross-attention score matrices across all DiT layers.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["First-frame image + Bounding boxes + Structured timestamped prompt"] --> B["DiT visual & text token extraction<br/>Construct visual query V and text key L"]
    B --> C["Social Actor Masking<br/>Construct spatiotemporal mask M to prevent cross-person attention leakage"]
    C --> D["Directional Reweighting<br/>Inject directional tokens and add positive bias W toward target"]
    D --> E["Modulated softmax normalized attention generating faithful interactive video"]
```

### Key Designs

**1. Social Actor Masking: eliminating cross-actor attention leakage across space and time**

Standard cross-modal attention is computed as $\text{softmax}(VL^\top / \sqrt{d})$, where visual tokens $v \in \mathcal{V}$ freely attend to all text tokens $l \in \mathcal{L}$, resulting in identity and temporal confusion. Social Actor Masking partitions the text prompt into global background tokens $\mathcal{L}_{\text{bg}}$ and event-specific action tokens $\mathcal{L}_{s,k}$ corresponding to person $s$ in event $k$. Meanwhile, it uses the first-frame bounding box (expanded by 15% on each side to accommodate natural bodily movements) along with the temporal window $[t_1^k, t_2^k]$ to define an actor-specific spatiotemporal visual subset $\mathcal{V}_{s,k} \subset \mathcal{V}$. The attention mask $M$ is defined as:
$$M_{v,l} = \begin{cases} 0, & l \in \mathcal{L}_{\text{bg}}, \\ 0, & l \in \mathcal{L}_{s,k} \text{ and } v \in \mathcal{V}_{s,k}, \\ -\infty, & \text{otherwise.} \end{cases}$$
This formulation guarantees that general background semantics remain accessible to all visual tokens for visual consistency, while specific action tokens are strictly confined to the designated actor's spatiotemporal region during the active interval. The spatial gating resolves actor-action mismatches, while the temporal gating ensures correct sequential dynamics.

**2. Directional Reweighting: guiding actions toward intended targets via scaled attention bias**

While the spatiotemporal mask binds actions to actors, it does not explicitly guide the spatial orientation of an action (e.g., an actor raising a glass may still face forward or toward the wrong peer). Directional Reweighting computes the relative geometric displacement between the actor and the target from their initial bounding boxes, inserts explicit directional keywords (such as "leftward" or "right") into the text prompt, and forms a directional token set $\mathcal{L}_{\text{dir}}$. A positive bias matrix $W$ is then introduced:
$$W_{v,l} = \begin{cases} \gamma \cdot \sqrt{d}, & l \in \mathcal{L}_{s,k} \cap \mathcal{L}_{\text{dir}} \text{ and } v \in \mathcal{V}_{s,k}, \\ 0, & \text{otherwise.} \end{cases}$$
The final modulated attention map is computed as $\widehat{\text{Attn}} = \text{softmax}((VL^\top / \sqrt{d}) + M + W)$. Scaling the reweighting strength $\gamma$ by the square root of channel dimension $\sqrt{d}$ decouples the bias magnitude from the hidden feature dimensionality. With $\gamma > 0$, this mechanism sharpens the model's sensitivity to directional cues and steers facial and body orientations accurately toward the intended target.

### Loss & Training
SocialDirector is an entirely training-free, inference-time control framework that requires no parameter updates or loss optimization. In practice, the reweighting hyperparameter is set to $\gamma = 0.5$, and bounding boxes are expanded by 15% along each margin. Generation is evaluated on Wan2.2-I2V-A14B (40 denoising steps) and LTX-2.3-22B (30 denoising steps), applying attention modulations to all cross-attention layers across all transformer blocks.

## Key Experimental Results

### Main Results
To evaluate social interaction fidelity, the authors constructed a 149-clip multi-person benchmark from MELD, MMSI, and SocialGesture datasets, featuring 674 annotated characters and 479 interaction events. Evaluation was performed via an automated pipeline using three open-source VLMs (Qwen3-VL, InternVL3.5, MiniCPM-V 4.5) with majority voting on Action Accuracy, Target Accuracy, and Stillness Accuracy:

| Method | Bounding Box | Action Acc ↑ (%) | Target Acc ↑ (%) | Stillness Acc ↑ (%) | FVD ↓ | ViCLIP ↑ | Video Quality ↑ | ID Pres ↑ (%) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| GT Oracle (Real Video Upper Bound) | — | 75.9 | 72.6 | 90.8 | — | 15.6 | 39.0 | 88.8 |
| EchoMimic v3 | No | 60.1 | 65.5 | 98.0 | 5.26 | 14.4 | 35.9 | 90.8 |
| AnyTalker | No | 64.1 | 66.3 | 92.9 | 5.40 | 15.2 | 36.3 | 91.7 |
| Bind-Your-Avatar | Yes | 63.6 | 69.5 | 72.2 | 20.1 | 16.4 | 28.4 | 66.9 |
| MultiTalk | Yes | 68.1 | 68.6 | 94.1 | 11.2 | 15.0 | 41.7 | 89.9 |
| HunyuanVideoAvatar | No | 68.9 | 68.6 | 88.5 | 5.06 | 16.5 | 36.2 | 86.8 |
| LTX-2.3 (Base) | No | 71.6 | 69.4 | 87.6 | 5.77 | 15.9 | 31.8 | 87.0 |
| **LTX-2.3 + SocialDirector** | Yes | **74.3 (+2.7)** | **70.8 (+1.4)** | **88.3 (+0.7)** | 5.89 | 16.4 | 32.4 | 86.7 |
| Wan2.2 (Base) | No | 72.2 | 69.2 | 85.1 | 4.21 | 16.1 | 43.3 | 84.1 |
| **Wan2.2 + SocialDirector** | Yes | **76.1 (+3.9)** | **72.3 (+3.1)** | **88.2 (+3.1)** | 4.29 | 16.8 | 43.7 | 85.1 |

### Ablation Study
Ablations on Wan2.2 dissecting the module components and reweighting strengths are shown below:

| Configuration | Action Acc ↑ (%) | Target Acc ↑ (%) | Stillness Acc ↑ (%) | Note |
|---|:---:|:---:|:---:|---|
| Base Wan2.2 (No control) | 72.2 | 69.2 | 85.1 | Severe cross-person and temporal attention leakage |
| Mask $M$ only (Social Actor Masking) | 75.7 | 69.7 | 87.3 | Large gains in action and stillness; target accuracy remains limited |
| Bias $W$ only (Directional Reweighting) | 73.0 | 68.6 | 84.1 | Directional bias without identity binding yields no substantial gain |
| **Full Model ($M + W$, $\gamma=0.5$)** | **76.1** | **72.3** | **88.2** | Jointly resolves actor binding and steers actions to intended targets |
| Reweighting $\gamma=0.1$ | 75.8 | 70.6 | 86.9 | Insufficient directional guidance |
| Reweighting $\gamma=0.7$ | 75.6 | 69.4 | 88.5 | Over-amplification introduces visual artifacts, degrading metrics |
| Reweighting $\gamma=1.0$ | 72.6 | 67.9 | 90.9 | Excessive bias disrupts semantic synthesis (FVD degrades to 6.55) |

### Key Findings
- **Distinct and complementary roles**: Social Actor Masking $M$ drives improvements in Action Accuracy (+3.5%) and Stillness Accuracy (+2.2%) by eliminating cross-modal leakage, but barely affects Target Accuracy (+0.5%). Directional Reweighting $W$ specifically closes this gap, boosting Target Accuracy to 72.3% (+3.1%).
- **Reaching real-video upper bounds**: On Wan2.2, SocialDirector achieves 76.1% Action Accuracy and 72.3% Target Accuracy, matching the performance of GT Oracle evaluated on ground-truth video clips (75.9% and 72.6%), effectively hitting the empirical upper bound of natural interactions.
- **Negligible computational overhead**: Generating an 81-frame video at 832×480 on an NVIDIA L40S GPU takes 614.2s for Wan2.2 + SocialDirector compared to 604.0s for base Wan2.2—an increase of only 1.7% in latency with zero additional FLOPs or model parameters.

## Highlights & Insights
- **Plug-and-play attention gating via spatiotemporal geometric priors**: Exploiting initial bounding boxes and timestamp intervals to create a spatiotemporal mask cleanly shuts down cross-person attention leakage at inference time without requiring any fine-tuning.
- **Dimension-invariant directional scaling**: Multiplying the directional token bias by $\sqrt{d}$ makes the guidance hyperparameter $\gamma$ completely independent of the model's internal feature dimensionality, facilitating straightforward migration across diverse diffusion transformer architectures.
- **Automated VLM-based multi-person interaction benchmark**: Formulating social interaction assessment as binary visual question answering across three open-source VLMs with majority voting bypasses the severe limitations of traditional video fidelity metrics that overlook relational dynamics.

## Limitations & Future Work
- **Absence of integrated audio synchronization**: The controller operates purely on visual and text modalities, lacking speech-grounded behaviors like fine-grained lip synchronization and natural conversational interruptions.
- **Dependence on first-frame static boxes**: The spatiotemporal tube relies on static bounding box expansions; it can suffer from tracking drift under rapid character movements or complex physical occlusions.
- **Future directions**: The authors plan to integrate speech audio features, adapt the method to streaming avatar architectures for long-form video generation, replace static boxes with dynamic positional embeddings, and use LLMs as social interaction planners to automatically script multi-person behaviors.

## Related Work & Insights
- **vs AnyTalker / MultiTalk**: Existing multi-person generation frameworks depend heavily on audio-conditioned fine-tuning and rotary positional embeddings, typically failing beyond two speakers and degenerating into static videos under text-only driving; SocialDirector explicitly targets multi-agent physical and social interaction control via training-free attention modulation.
- **vs MS-Diffusion / FastComposer**: Earlier cross-attention masking works focused on 2D image personalization and multi-subject attribute binding; SocialDirector extends attention control to the 4D spatiotemporal video domain and introduces directional reweighting to solve active-target assignment.

## Rating
- Novelty: ⭐⭐⭐⭐ [Elegant training-free solution combining spatiotemporal masking and directional attention bias for multi-person interaction control]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Evaluated across two leading DiT backbones, multiple baselines, detailed ablations, and a novel VLM-based interaction benchmark]
- Writing Quality: ⭐⭐⭐⭐⭐ [Clear motivation, structured formulations, and comprehensive analysis of failure modes in diffusion video models]
- Value: ⭐⭐⭐⭐ [Highly practical and lightweight controller with immediate applicability to virtual avatar synthesis and controllable video generation]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] H-Control: Training-Free Camera Control via Block-Conditional Gibbs Refinement](https://en.papernotes.org/NeurIPS2026/video_generation/h_control_training_free_camera_control_via_block_conditional_gibbs_refinement/)
- [\[ICLR 2026\] DanceTogether: Generating Interactive Multi-Person Video without Identity Drifting](../../ICLR2026/video_generation/dancetogether_generating_interactive_multi-person_video_without_identity_driftin.md)
- [\[CVPR 2026\] SwitchCraft: Training-Free Multi-Event Video Generation with Attention Controls](../../CVPR2026/video_generation/switchcraft_training-free_multi-event_video_generation_with_attention_controls.md)
- [\[NeurIPS 2026\] TrajLoc: Trajectory-Attention Localization for Multi-Object Motion Control](https://en.papernotes.org/NeurIPS2026/video_generation/trajloc_trajectory-attention_localization_for_multi-object_motion_control/)
- [\[NeurIPS 2026\] FreeSpec: Training-Free Long Video Generation via Singular-Spectrum Reconstruction](https://en.papernotes.org/NeurIPS2026/video_generation/freespec_training_free_long_video_generation_via_singular_spectrum_reconstructio/)

</div>

<!-- RELATED:END -->
