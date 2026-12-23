---
title: >-
  [Paper Note] GRASP: Learning to Ground Social Reasoning in Multi-Person Non-Verbal Interactions
description: >-
  [NeurIPS 2026][Human Understanding][multimodal social reasoning] The paper introduces GRASP, the first large-scale grounded social reasoning benchmark that bridges high-level social QA with fine-grained gaze and gesture events (290K QA pairs across 46K videos), and proposes the Social Grounding Reward (SGR) to discipline MLLM reasoning traces toward verified interaction participants under GRPO, outperforming proprietary front-runners while eliminating ungrounded deliberation…
tags:
  - "NeurIPS 2026"
  - "Human Understanding"
  - "multimodal social reasoning"
  - "gaze tracking"
  - "deictic gestures"
  - "reinforcement learning post-training"
  - "social grounding reward"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/human_understanding/grasp_learning_to_ground_social_reasoning_in_multi-person_non-verbal_interaction/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/human_understanding/grasp_learning_to_ground_social_reasoning_in_multi-person_non-verbal_interaction/) for clean math rendering, diagrams, and cross-venue search.

# GRASP: Learning to Ground Social Reasoning in Multi-Person Non-Verbal Interactions

**Conference**: NeurIPS 2026  
**arXiv**: [2605.15764](https://arxiv.org/abs/2605.15764)  
**OpenReview**: [https://openreview.net/forum?id=OCToX2DQjz](https://openreview.net/forum?id=OCToX2DQjz)  
**Paper**: [https://arxiv.org/abs/2605.15764](https://arxiv.org/abs/2605.15764)  
**Area**: Others  
**Keywords**: multimodal social reasoning, gaze tracking, deictic gestures, reinforcement learning post-training, social grounding reward  
**Web**: [https://en.papernotes.org/NeurIPS2026/human_understanding/grasp_learning_to_ground_social_reasoning_in_multi-person_non-verbal_interaction/](https://en.papernotes.org/NeurIPS2026/human_understanding/grasp_learning_to_ground_social_reasoning_in_multi-person_non-verbal_interaction/)  

## TL;DR
The paper introduces GRASP, the first large-scale grounded social reasoning benchmark that bridges high-level social QA with fine-grained gaze and gesture events (290K QA pairs across 46K videos), and proposes the Social Grounding Reward (SGR) to discipline MLLM reasoning traces toward verified interaction participants under GRPO, outperforming proprietary front-runners while eliminating ungrounded deliberation hallucinations.

## Background & Motivation
In daily human-to-human interactions, conversational meaning and interpersonal dynamics are fundamentally shaped by nuanced non-verbal behaviors. A split-second glance toward an interlocutor, a deliberate deictic point toward an object, or a fleeting moment of mutual eye contact directly establishes who is being addressed, what entities are referenced, and how conversational turn-taking unfolds. Despite substantial strides in multimodal large language models (MLLMs), state-of-the-art architectures frequently fail to ground social reasoning in multi-person videos. Instead of attending to fine-grained physical evidence, modern MLLMs rely disproportionately on textual priors and global scene shortcuts. When prompted or incentivized with reinforcement learning to generate extended reasoning chains, they exhibit severe "overthinking" pathologies—generating verbose, plausible-sounding rationales that hallucinate interpersonal interactions and fail to correctly resolve who is looking at, gesturing toward, or responding to whom.

This deficiency stems from a critical fracture in current academic resources. On one hand, traditional non-verbal vision benchmarks (such as GazeFollow, VideoAttentionTarget, and SocialGesture) focus exclusively on primitive low-level perception, such as single-frame 2D gaze target regression or isolated gesture category classification, stripped of social narrative context. On the other hand, existing video social intelligence benchmarks (such as Social-IQ and SIV-Bench) evaluate broad, abstract common-sense questions without temporally precise, identity-consistent physical grounding of non-verbal events. Annotating multi-person gaze and gesture dynamics across large video corpora manually is prohibitively expensive. Consequently, standard reasoning-oriented reinforcement learning algorithms (e.g., GRPO) merely reward answer accuracy, driving models to lengthen their reasoning trajectories without ensuring that the cognitive steps are anchored to verified visual evidence.

The authors address this gap by establishing an automated bottom-up extraction pipeline that structures multi-person videos into identity-consistent gaze trajectories and deictic gestures, compiling them into a unified social event graph. On top of this representation, they introduce Social Grounding Reward (SGR), a clean, verifiable reinforcement learning signal that directly verifies whether the model's reasoning trace references the correct participants involved in the underlying social interaction. **Core idea: construct the first large-scale benchmark (GRASP) bridging high-level social reasoning and fine-grained gaze-gesture dynamics, and introduce a participant-precision Social Grounding Reward (SGR) that trains MLLMs to anchor social deduction strictly in verified non-verbal evidence under GRPO.**

## Method

### Overall Architecture
The proposed framework comprises two main phases: an automated bottom-up multimodal social event graph construction and QA generation pipeline, followed by a two-stage post-training methodology integrating structured evidence-decoupled warm-up with grounded reinforcement learning. On the dataset generation side, long videos are segmented into coherent clips via scene-cut detection. People are tracked across frames with SAM 3, faces are localized with RetinaFace and bound to person tracks via Hungarian matching, and normalized gaze trajectories are estimated using GazeAnywhere. Simultaneously, Gemini 3.1 Pro annotates deictic gestures (pointing, showing, giving, reaching) over frames overlaid with spatio-temporal IDs and timestamps, followed by a self-refinement verification loop. The resulting gaze and gesture events are fused into a unified social graph within a temporal proximity window, supporting a 16-category taxonomy of social reasoning questions. On the model learning side, an initial supervised fine-tuning (SFT) phase conditions the policy on structured dual-tag reasoning outputs, followed by GRPO reinforcement learning guided by a composite objective that directly penalizes spurious participant hallucinations via SGR.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multi-person Video Input"] --> B["Bottom-Up Multimodal Social Graph Construction<br/>Tracked gaze & gestures → 5 gaze + 4 gesture event types"]
    B --> C["Structured Format Supervised Fine-Tuning<br/>Dual-tag SFT decomposes gaze and gesture evidence → stable reference policy"]
    C --> D["Social Grounding Reward SGR Post-Training<br/>GRPO group sampling + participant-precision reward to align reasoning"]
    D --> E["Evidence-Grounded Social Multimodal Reasoning Output"]
```

### Key Designs

**1. Bottom-Up Multimodal Social Graph Construction: Bridging Primitive Cues to High-Order Social Events**
To circumvent the prohibitive costs and identity drift of manual multi-person annotation, the authors construct an automated bottom-up graph extraction pipeline. Videos sampled at 2 fps are processed with SAM 3 (using the prompt "people") to track bounding boxes $\mathcal{B}^{t}_{\text{person}} = \{b_i^t\}_{i \in \mathcal{P}}$ across time. In each frame, faces are localized with RetinaFace and associated with upper-body person regions using Hungarian matching to prevent cross-identity leakage. GazeAnywhere receives the face center $c_i^t$ and predicts the normalized gaze coordinate $g_i^t = (x_i^t, y_i^t) \in [0, 1]^2$. To decouple gaze motion from pan/tilt camera movements, gaze direction is formulated relative to the head center as $d_i^t = g_i^t - c_i^t$, yielding relative angular velocity $v_i^t = \|\partial_t d_i^t\| = \frac{\|d_i^t - d_i^{t-1}\|}{\Delta t}$. Group attention clustering is captured by the exponential median convergence score $s^t = \exp(-3.0 \cdot \text{median}_i \|g_i^t - \bar{g}^t\|)$. Using these representations, five operational social gaze events are extracted: mutual gaze, joint attention, gaze following, attention capture, and sudden gaze shifts. Concurrently, Gemini 3.1 Pro detects four deictic gestures (pointing, showing, giving, reaching) on video frames stamped with person-ID overlays and frame clocks $t=\text{X.XXs}$ (casting temporal localization into an OCR-like verification problem), polished via an iterative 7-point self-refinement loop. Gaze and gesture events occurring within a 3.0-second temporal window are linked into cross-modal edges, producing a unified social event graph capped at 25 events per video clip.

**2. Structured Format Supervised Fine-Tuning: Dual-Tag Decomposition to Overcome RL Cold-Start**
Applying policy optimization directly from base multimodal models leads to severe reward sparsity, because pre-trained foundations rarely generate structured, fine-grained descriptions of non-verbal events during stochastic exploration. To bootstrap learning, the authors design a Stage 1 warm-up utilizing 52K open-ended QA pairs from GRASP. Each training target is formatted explicitly into decoupled evidence blocks:
$$\texttt{<think>}\,\texttt{<gaze>}\,\mathcal{E}_{\text{gaze}}\,\texttt{</gaze>}\;\texttt{<gesture>}\,\mathcal{E}_{\text{ges}}\,\texttt{</gesture>}\,\texttt{</think>}\,\texttt{<answer>}\,a\,\texttt{</answer>}$$
where $\mathcal{E}_{\text{gaze}}$ and $\mathcal{E}_{\text{ges}}$ explicitly enumerate the temporally grounded gaze and gesture events retrieved from the underlying social graph, and $a$ represents the final verified answer. This warm-up conditions the model to systematically factor social reasoning into observable non-verbal primitives prior to drawing high-level conclusions. It yields a well-conditioned reference policy $\pi_{\text{ref}}$ that preserves format compliance and eliminates initial exploration divergence during subsequent reinforcement learning.

**3. Social Grounding Reward (SGR): Participant-Level Precision as an RL Learning Signal**
Standard RL with purely outcome-based correctness rewards tends to incentivize verbose rationales and ungrounded person enumerations, as the model attempts to maximize coverage. To enforce evidence-aware reasoning, the authors introduce the Social Grounding Reward (SGR). For any rollout trajectory $y_i$, the system extracts the predicted participant set $\mathcal{P}_i^{\text{pred}}$ mentioned inside the model's `<gaze>` and `<gesture>` thinking tags, comparing it directly against the ground-truth participant set $\mathcal{P}^{\text{gt}}(q)$ involved in the target social interaction:
$$r_i^{\text{gnd}} = w_i \cdot P(\mathcal{P}_i^{\text{pred}}, \mathcal{P}^{\text{gt}}(q)), \qquad w_i = 1 + R(\mathcal{P}_i^{\text{pred}}, \mathcal{P}^{\text{gt}}(q))$$
where $P(\cdot)$ and $R(\cdot)$ denote precision and recall over participant IDs. By assigning precision as the multiplicative core weighted by recall coverage ($w_i \in [1, 2]$), SGR heavily penalizes the lazy shortcut of naming all visible individuals in the scene. The model is forced to be highly selective, isolating exactly who is engaging with whom, thereby steering intermediate deliberation toward verified non-verbal evidence.

### Loss & Training
In Stage 2 reinforcement learning, policy optimization is conducted using GRPO across 238K multiple-choice QA instances. Given query $q$, the policy generates $K=8$ candidate rollouts $\{y_1, \dots, y_K\}$, computing advantage values via group-relative normalization $\hat{A}_i = \frac{r_i - \text{mean}(\{r_k\})}{\text{std}(\{r_k\})}$. The optimization objective is formulated as:
$$\max_{\pi_{\theta}} \mathbb{E}_{y \sim \pi_{\theta_{\text{old}}}} \left[ \sum_{i=1}^K \frac{\pi_{\theta}(y_i \mid q)}{\pi_{\theta_{\text{old}}}(y_i \mid q)} \hat{A}_i - \beta D_{\mathrm{KL}}(\pi_{\theta} \,\|\, \pi_{\text{ref}}) \right]$$
with KL regularization parameter $\beta = 0.05$ and advantage clipping at $\pm 5.0$. The composite scalar reward is defined as:
$$r_i = \lambda_{\text{acc}} r_i^{\text{acc}} + \lambda_{\text{fmt}} r_i^{\text{fmt}} + \lambda_{\text{str}} r_i^{\text{str}} + \lambda_{\text{gnd}} r_i^{\text{gnd}}$$
with balancing weights set to $(\lambda_{\text{acc}}, \lambda_{\text{fmt}}, \lambda_{\text{str}}, \lambda_{\text{gnd}}) = (1.0, 0.1, 0.05, 0.2)$. Here, $r_i^{\text{acc}}$ indicates answer correctness, $r_i^{\text{fmt}}$ enforces general tag formatting, $r_i^{\text{str}}$ ensures the presence of `<gaze>` and `<gesture>` blocks, and $r_i^{\text{gnd}}$ evaluates social grounding. Training is executed on $8\times$ NVIDIA H200 GPUs using DeepSpeed ZeRO-2 in bfloat16. SFT is run for 2 epochs at learning rate $2\times 10^{-6}$, and GRPO is optimized for 1 epoch at learning rate $3\times 10^{-6}$ with a maximum generation length of 1024 tokens.

## Key Experimental Results

### Main Results
Evaluation is conducted on GRASP-Bench (1,000 curated items spanning 16 categories across Easy, Medium, and Hard tiers) as well as three out-of-domain social benchmarks (MMSI, Online-MMSI, and TVQA+) under a strictly zero-shot transfer protocol.

| Model Category / Architecture | Gaze Reasoning Avg. (%) | Gesture Reasoning Avg. (%) | Joint Reasoning Avg. (%) | GRASP-Bench Overall (%) | MMSI Avg. (%) | TVQA+ Acc. (%) |
|---|---|---|---|---|---|---|
| **Proprietary Front-Runners** | | | | | | |
| Claude Sonnet 4.6 | 30.2 | 42.1 | 37.3 | 37.0 | - | - |
| GPT-5.4 | 34.9 | 51.2 | 39.0 | 43.9 | - | - |
| Gemini 3.1 Pro | 41.8 | 56.1 | 44.3 | 50.5 | - | - |
| **Supervised Fine-Tuned (SFT)** | | | | | | |
| Qwen2.5-VL-7B-Instruct | 34.3 | 34.1 | 33.8 | 36.2 | 57.4 | 70.4 |
| InternVL3.5-8B-Instruct | 31.9 | 34.1 | 38.3 | 36.6 | 53.0 | 67.1 |
| LLaVA-OV-1.5-8B-Instruct | 30.0 | 22.0 | 38.0 | 37.3 | 60.2 | 72.5 |
| Qwen3-VL-8B-Instruct | 28.3 | 41.5 | 38.0 | 38.3 | 59.7 | 71.9 |
| Qwen3.5-9B (Instruct) | 32.8 | 46.3 | 40.8 | 43.0 | 61.6 | 70.6 |
| **Standard RL Post-Trained** | | | | | | |
| Video-R1-7B | 37.1 | 26.8 | 36.6 | 36.3 | 55.7 | 71.2 |
| VideoChat-R1.5-7B | 32.6 | 43.9 | 33.4 | 33.7 | 57.1 | 69.9 |
| Qwen3-VL-8B-Thinking | 28.1 | 34.1 | 38.0 | 36.9 | 59.0 | 70.0 |
| Qwen3.5-9B (Thinking) | 23.6 | 29.3 | 28.2 | 31.7 | 60.0 | 65.6 |
| **Ours (Socially-Grounded RL)** | | | | | | |
| Qwen3-VL-8B + SGR | 46.3 | 39.0 | 48.1 | **50.4** | 60.1 | **73.2** |
| Qwen3.5-9B + SGR | 48.0 | 46.3 | 45.6 | **52.6** | **62.1** | 70.9 |

### Ablation Study
Systematic ablations on both the Qwen3-VL-8B and Qwen3.5-9B backbones evaluate the discrete contribution of each reward signal:

| Backbone & Training Config | Accuracy $r_i^{\text{acc}}$ | Format $r_i^{\text{fmt}}$ | Structure $r_i^{\text{str}}$ | Grounding $r_i^{\text{gnd}}$ | Gaze R. (%) | Gest. R. (%) | Joint R. (%) | Easy (%) | Hard (%) | Overall Avg. (%) |
|---|---|---|---|---|---|---|---|---|---|---|
| **Qwen3-VL-8B** | | | | | | | | | | |
| Instruct (SFT Baseline) | – | – | – | – | 28.3 | 52.7 | 38.0 | 49.9 | 36.0 | 38.3 |
| Standard GRPO (Outcome RL) | ✓ | ✓ | – | – | 34.3 | 50.8 | 41.1 | 56.1 | 33.9 | 41.1 |
| SGR Post-Training (Ours) | ✓ | ✓ | ✓ | ✓ | **46.3** | **58.0** | **48.1** | **63.1** | **42.1** | **50.4** |
| **Qwen3.5-9B** | | | | | | | | | | |
| Instruct (SFT Baseline) | – | – | – | – | 32.8 | 59.0 | 40.8 | 56.6 | 36.8 | 43.0 |
| Standard GRPO (Outcome RL) | ✓ | ✓ | – | – | 34.1 | 56.6 | 48.4 | 57.7 | 39.5 | 44.6 |
| SGR Post-Training (Ours) | ✓ | ✓ | ✓ | ✓ | **48.0** | **64.4** | **45.6** | **65.5** | **41.9** | **52.6** |

### Key Findings
- **Vanilla RL Fails in Social Scenarios**: Standard GRPO without grounding reward yields modest gains over SFT (+2.8% on Qwen3-VL and +1.6% on Qwen3.5), but struggles on fine-grained interaction tracking. Notably, several general-purpose reasoning models (e.g., Qwen3.5-Thinking at 31.7%) perform far below base instruct models (43.0%). Without grounded constraints, reinforcement learning merely encourages the generation of unanchored rationales that distract from subtle social cues.
- **SGR Drives Marked Leaps Across Difficulties**: Introducing SGR elevates overall accuracy to 50.4% on Qwen3-VL-8B (+9.3%) and 52.6% on Qwen3.5-9B (+8.0%), consistently surpassing massive proprietary systems including Gemini 3.1 Pro (50.5%) and GPT-5.4 (43.9%).
- **Rule-Out of Textual ID-Copying Shortcuts**: To diagnose whether models merely repeated person IDs found in the question text, the authors conducted an ID-corruption stress test. When person IDs in text options were consistently remapped while keeping visual video tracks identical, accuracy collapsed by 17.8% to 20.6% (with Gaze Following T4 falling by 29.9% and Reciprocal Gestures G4 falling by 35.5%). This confirms the model genuinely resolves text IDs into physical video participants.
- **Independence of Reasoning Length and Performance**: Analysis revealed virtually no correlation ($r=+0.039$) between rationale token length and accuracy across baselines. Crucially, SGR shortens average reasoning token budgets while boosting accuracy, yielding more concise, evidence-dense traces.

## Highlights & Insights
- **Bridging Low-Level Vision Geometry and High-Level LLM Deductions**: The paper elegantly blends continuous physical head-gaze dynamics (relative angular velocities, median convergence clustering) with LLM visual prompting (Gemini 3.1 Pro over stamped video frames with a 7-point self-refinement loop) to scalably construct 245K verified non-verbal events.
- **Minimalist Yet Potent Participant-Level Precision Reward**: Instead of optimizing complex spatial heatmap losses or intermediate feature similarity metrics, SGR introduces a lightweight text-level precision/recall evaluation on participant identity mentions within reasoning tags, effectively eliminating ungrounded candidate hallucinations.
- **Strong Zero-Shot Cross-Task Transferability**: SGR post-training on GRASP transfers cleanly to unrelated out-of-domain benchmarks (such as speaker target identification in MMSI and dialogue-grounded QA in TVQA+), demonstrating that grounded non-verbal perception serves as a general foundation for high-level social intelligence.

## Limitations & Future Work
- **Admitted Limitations**: SGR primarily enforces participant-level identity grounding; it does not currently impose strict millisecond-level temporal alignment penalties on gaze-gesture event intervals. Moreover, automatic event extraction introduces occasional noise in dense, crowded scenes (audited human validity stands at 74.2%).
- **Potential Weaknesses**: The gesture inventory is restricted to four deictic categories (pointing, showing, giving, reaching), leaving out iconic, metaphoric, and emotional facial micro-expressions. The underlying video distribution is also weighted toward gameplay (social deduction) and television dialogues, which may not capture all real-world cultural nuances.
- **Future Directions**: Future research could incorporate end-to-end spatial gaze cone projections directly into policy rewards and combine multi-modal vocal prosody to achieve comprehensive audio-visual social intelligence.

## Related Work & Insights
- **vs GazeFollow [Recasens et al., 2015] / VideoAttentionTarget [Chong et al., 2020]**: Prior gaze datasets restrict their scope to isolated 2D spatial point regression in single frames or short clips; GRASP scales gaze into temporal dyadic/triadic events (mutual gaze, joint attention) linked directly to social question answering.
- **vs SocialGesture [Cao et al., 2025]**: SocialGesture is limited to detecting deictic hand gestures in isolation; GRASP integrates gestures with contemporaneous gaze shifts within a 3.0-second window to enable complex cross-modal reasoning.
- **vs Video-R1 [Feng et al., 2025] / VL-Rethinker [Wang et al., 2025]**: While existing multimodal RL frameworks incentivize elongated thinking traces for general visual QA, they induce severe overthinking and hallucinations in social contexts; GRASP demonstrates that grounding reward signals are essential to anchor reasoning chains to genuine physical evidence.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Pioneers the bridge between fine-grained non-verbal events and high-level social video QA, introducing the elegant Social Grounding Reward (SGR)]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Comprehensive 16-category benchmark evaluation, zero-shot transfer across three benchmarks, rigorous ablations, and ID corruption diagnostics]
- Writing Quality: ⭐⭐⭐⭐⭐ [Lucid structure, clear mathematical formulations, and thorough appendix documentation]
- Value: ⭐⭐⭐⭐⭐ [Provides a crucial paradigm shift for mitigating visual hallucinations and ungrounded overthinking in video MLLMs]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] GRASP: Learning to Ground Social Reasoning in Multi-Person Non-Verbal Interaction](https://en.papernotes.org/NeurIPS2026/human_understanding/grasp_learning_to_ground_social_reasoning_in_multi_person_non_verbal_interaction/)
- [\[NeurIPS 2026\] Asymmetric Invertible Threat: Learning Reversible Privacy Defense for Face Recognition](https://en.papernotes.org/NeurIPS2026/human_understanding/asymmetric_invertible_threat_learning_reversible_privacy_defense_for_face_recogn/)
- [\[NeurIPS 2026\] Lost in Translation, Found in Embeddings: Sign Language Translation and Alignment](lost_in_translation_found_in_embeddings_sign_language_translation_and_alignment.md)
- [\[NeurIPS 2026\] HumanScore: Benchmarking Human Motions in Generated Videos](humanscore_benchmarking_human_motions_in_generated_videos.md)
- [\[NeurIPS 2026\] STRIDE: Automated Evaluation of Text-to-Trajectory Alignment across Diverse Contexts](https://en.papernotes.org/NeurIPS2026/human_understanding/stride_automated_evaluation_of_text-to-trajectory_alignment_across_diverse_conte/)

</div>

<!-- RELATED:END -->
