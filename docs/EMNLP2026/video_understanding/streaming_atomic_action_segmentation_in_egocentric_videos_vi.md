---
title: >-
  [Paper Note] Streaming Atomic Action Segmentation in Egocentric Videos via Iterative Boundary Refinement
description: >-
  [EMNLP 2026][Video Understanding][Streaming Atomic Action Segmentation] Proposes CoTT (Chains of Temporal Transitions), an annotation-free framework that structures LVLM reasoning around temporal transitions and combines it with iterative streaming distillation into a lightweight causal online model (CoTT-Lite), outperforming supervised baselines on EPIC-Kitchens-100 and Ego-Exo4D.
tags:
  - "EMNLP 2026"
  - "Video Understanding"
  - "Streaming Video Understanding"
  - "Atomic Action Segmentation"
  - "LVLM Distillation"
  - "Iterative Bootstrapping"
date: 2026-11-10
content_hash: dd41a105d2edccdd
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/video_understanding/streaming_atomic_action_segmentation_in_egocentric_videos_vi/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/video_understanding/streaming_atomic_action_segmentation_in_egocentric_videos_vi/) for clean math rendering, diagrams, and cross-venue search.

# Streaming Atomic Action Segmentation in Egocentric Videos via Iterative Boundary Refinement

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.1163/)  
**Area**: Video Understanding  
**Keywords**: Streaming Video Understanding, Egocentric Video, Atomic Action Segmentation, LVLM Distillation, Iterative Bootstrapping  
**Web**: [https://en.papernotes.org/EMNLP2026/video_understanding/streaming_atomic_action_segmentation_in_egocentric_videos_vi/](https://en.papernotes.org/EMNLP2026/video_understanding/streaming_atomic_action_segmentation_in_egocentric_videos_vi/)  

## TL;DR

This paper proposes CoTT (Chains of Temporal Transitions), an annotation-free framework that extracts dense atomic action pseudo-labels from unlabeled egocentric videos via decoupled LVLM transition captioning, language-based grouping, and visual boundary refinement, and distills them into a lightweight causal online model (CoTT-Lite) whose predictions iteratively bootstrap subsequent training rounds to surpass fully supervised online action localization baselines.

## Background & Motivation

With the proliferation of wearable cameras and augmented reality (AR) devices, video understanding is undergoing a fundamental shift from offline batch processing toward real-time egocentric streaming perception. Egocentric video naturally anchors scene semantics to the camera wearer's physical interactions with the surrounding physical environment, requiring intelligent agents to causally parse continuous video streams without access to unobserved future frames. Compared to coarse, high-level procedural activities like cooking or appliance repair—which are temporally diffuse and ambiguous for online decision-making—atomic actions defined as brief, object-directed physical interactions with unambiguous intent (e.g., "open fridge door", "pick up knife") serve as the fundamental, well-localized building blocks for streaming intelligence.

Despite its pivotal role, scaling egocentric atomic action segmentation is fundamentally bottlenecked by the staggering cost of dense temporal supervision. Long-form untrimmed first-person recordings contain numerous rapid, densely recurring hand-object interactions; exhaustively annotating their exact start and end timestamps requires manual effort exceeding three times the raw video duration. Large Vision-Language Models (LVLMs) represent a compelling alternative for synthetic supervision, yet off-the-shelf LVLM prompting fails on dense temporal segmentation: whole-video direct prompting inevitably collapses into high-level summaries of only the most salient events, whereas sliding-window prompting fragments and misaligns actions that cross clip boundaries, introducing heavy duplicate proposals and artificial boundary jitter.

To overcome this dilemma, the authors reframe the problem by decomposing atomic action formation into specialized sub-tasks and exploiting the inductive bias of causal models to overcome the temporal noise inherent to vision-language reasoning. **Core idea: propose Chains of Temporal Transitions (CoTT), an annotation-free framework that decouples pseudo-label generation into transition captioning, whole-video LLM grouping, and visual boundary refinement, distills these dense labels into a dual-head causal streaming model (CoTT-Lite), and leverages the temporal inductive biases of actionness and progression drops to iteratively bootstrap predictions, closing the gap to fully supervised models.**

## Method

### Overall Architecture

The CoTT architecture consists of two tightly coupled components: the offline annotation pipeline CoTT-Labeler and the lightweight causal streaming segmenter CoTT-Lite. Given an untrimmed, unlabeled first-person continuous video stream, the system aims to causally emit class-agnostic temporal spans $\Phi = \{(t_{s,m}, t_{e,m})\}_{m=1}^M$ precisely upon action completion. Offline, CoTT-Labeler processes raw video via a three-stage pipeline (frame-to-frame transition captioning, global LLM grouping, and visual boundary refinement) to generate high-density initial pseudo-labels $\tilde{\Psi}^{(0)}$. Online, CoTT-Lite ingests causal visual tokens through a temporal recurrent backbone to emit immediate boundary decisions. Furthermore, an iterative bootstrapping loop re-runs CoTT-Lite on the unlabeled training pool to harvest temporally regularized predictions as updated pseudo-labels $\tilde{\Phi}^{(r+1)}$, driving progressive self-enhancement across rounds.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    A["Untrimmed Egocentric Video Stream"] --> B["Stage 1: Frame-to-Frame Transition Captioning<br/>Extract local physical interactions & transition states"]
    B --> C["Stage 2: Long-Context Action Grouping<br/>LLM merges transitions into primitive actions via text"]
    C --> D["Stage 3: Boundary and Description Refinement<br/>Temporally padded visual re-sampling via LVLM"]
    D --> E["Dense Atomic Action Pseudo-Labels ˜Ψ(0)"]
    E --> F["Stage 4: Dual-Head Streaming Distillation (CoTT-Lite)<br/>Actionness onset & progression drop termination"]
    F --> G["Causal Online Segment Predictions ˜Φ(r+1)"]
    G -->|Iterative Bootstrapping Loop| F
    G --> H["Real-Time Streaming Atomic Action Segments"]
```

### Key Designs

**1. Frame-to-Frame Transition Captioning: Decoupling Local Evidence Extraction from Temporal Boundary Decisions**

Prompting an LVLM to perform end-to-end action temporal localization within a video clip suffers from severe fragmentation whenever interactions cross window boundaries. To circumvent this, Stage 1 splits long videos into short overlapping clips of $K=12$ frames sampled at 2 fps. Instead of identifying complete actions, the LVLM is strictly instructed to describe physical state changes between adjacent frame pairs:
$$D_{\text{trans}} = \{(\tau_\ell, \tau_{\ell+1}, d_{\text{trans},\ell}, s_\ell)\}_{\ell=1}^{K-1}$$
where $d_{\text{trans},\ell}$ is restricted to a concise phrase using a single low-level verb (e.g., grasp, open, pour) detailing physical contact between the wearer's hands and an object, and $s_\ell \in \{\text{start}, \text{continue}, \text{end}, \text{none}\}$ encodes the transition state. Because Stage 1 isolates local visual evidence, it is entirely free from the burden of enforcing window-level boundary consistency.

**2. Long-Context Action Grouping: Resolving Cross-Window Boundary Fragmentation via Pure Text Reasoning**

Directly extending the temporal context window of multimodal models is computationally prohibitive due to visual token bloat. In Stage 2, transition captions across the entire video are serialized into an extended text stream and passed to a Large Language Model (LLM). Taking advantage of long textual context windows, the LLM groups consecutive transitions based on semantic consistency and transition state sequences $s_\ell$ into cohesive primitive action proposals $\hat{\Psi} = \{(\hat{t}_{s,m}, \hat{t}_{e,m}, \hat{d}_m)\}_{m=1}^M$. This language-level aggregation demonstrates high resilience against surface lexical variance (e.g., merging "pour oil" and "drizzle oil") and noisy status tags, effectively bridging the artificial boundaries imposed by sliding windows.

**3. Boundary and Description Refinement: Local Visual Re-Querying for Sub-Second Timestamp Precision**

Primitive action proposals generated by text grouping inevitably exhibit loose boundary alignments. Stage 3 expands each proposal's temporal span with a temporal padding margin and re-samples 12 frames from the underlying video. These frames, accompanied by the candidate description, are re-fed to the LVLM. Operating as a targeted visual auditor rather than an unconstrained detector, the LVLM inspects exact physical contact transitions to refine the start and end timestamps, yields an authoritative single-verb interaction summary, and assigns a calibrated confidence score. This refines candidate intervals into high-fidelity pseudo-labels $\tilde{\Psi}^{(0)}$ with minimal computational cost.

**4. Dual-Head Causal Distillation and Iterative Bootstrapping: Infusing Temporal Inductive Biases to Rectify Teacher Noise**

While CoTT-Labeler generates high-quality pseudo-labels, its reliance on heavy offline LVLMs precludes real-time execution. The authors distill these labels into CoTT-Lite—a causal architecture pairing an EgoVideo visual encoder with a 3-layer LayerNorm-regularized unidirectional GRU (hidden size 768). CoTT-Lite deploys dual prediction heads: an Actionness Head detecting the initiation of hand-object engagement, and a Progression Head tracking the normalized percentage of action completion, where a sharp drop in progression causally triggers the action termination timestamp. Crucially, the smooth inductive bias of this recurrent structure filters out the boundary noise and discrete sampling artifacts of the LVLM. Bootstrapping round $r$ by retraining CoTT-Lite on its own predictions $\tilde{\Phi}^{(r+1)}$ enables the lightweight student to progressively surpass its offline teacher.

### Loss & Training

CoTT-Lite is trained in an online causal regime using pseudo-label supervision. Given streaming frame representations processed through the 3-layer GRU with a temporal history length of 64 frames, the actionness head outputs binary probability $p_\tau \in [0, 1]$ optimized via standard binary cross-entropy loss $\mathcal{L}_{\text{act}}$. The progression head outputs the relative completion ratio $v_\tau \in [0, 1]$ during active segments, trained using a discretized two-stage histogram loss $\mathcal{L}_{\text{prog}}$ to ensure robustness against non-linear execution speeds. The overall multi-task training loss is:
$$\mathcal{L} = \mathcal{L}_{\text{act}} + \lambda \mathcal{L}_{\text{prog}}$$
Optimization uses AdamW with an initial learning rate of $3 \times 10^{-4}$, weight decay of 0.01, and 15 epochs per bootstrapping round. After round $r$ completes, the frozen online model $S_\theta^{(r)}$ executes causal inference over the full unlabeled dataset $V_{\text{train}}$ to produce revised pseudo-labels $\tilde{\Phi}^{(r+1)}$, serving as supervision for round $r+1$.

## Key Experimental Results

### Main Results

Primary evaluations are conducted on two large-scale first-person benchmarks: EPIC-Kitchens-100 (EK100, over 100 hours of unscripted cooking interactions) and the egocentric subset of Ego-Exo4D (EgEx, 68.4 hours of multi-domain procedural tasks). Metrics follow the class-agnostic Online Temporal Action Localization (On-TAL) protocol using Hungarian matching F1, precision (Prec.), and recall (Rec.) at tIoU=0.5.

**Table 1: Streaming Atomic Action Segmentation on EK100 and Ego-Exo4D (tIoU=0.5)**

| Dataset | Method | Progression Head | Human GT Labels | F1 (%) | Precision (%) | Recall (%) |
|---|---|:---:|:---:|:---:|:---:|:---:|
| **EK100** | OAD-Grouping (ICCV 2021) | – | ✓ | 21.4 | 25.5 | 18.4 |
| | CAG-QIL (ICCV 2021) | – | ✓ | 23.1 | 21.3 | 25.2 |
| | SimOn (2022) | – | ✓ | 4.3 | 2.3 | 33.4 |
| | OAT (ECCV 2022) | – | ✓ | 27.5 | 17.5 | 63.7 |
| | ActionSwitch (ECCV 2024) | – | ✓ | 32.4 | 29.8 | 35.5 |
| | **CoTT-Labeler (Offline Pseudo-labels)** | – | ✗ | 31.1 | 31.8 | 30.5 |
| | **CoTT-Lite (w/o Prog.)** | ✗ | ✗ | 30.4 | 39.8 | 24.6 |
| | **CoTT-Lite (Bootstrapping Round 1)** | ✓ | ✗ | 37.4 | 45.0 | 31.9 |
| | **CoTT-Lite (Bootstrapping Round 2)** | ✓ | ✗ | **39.2** | 36.9 | **41.9** |
| | *GT-trained Supervised Upper Bound (ICCV 2025)* | ✓ | ✓ | 48.5 | 46.7 | 50.4 |
| **EgEx** | ActionSwitch (ECCV 2024) | – | ✓ | 18.7 | 25.0 | 15.0 |
| | MAT (ECCV 2024) | – | ✓ | 20.3 | 18.0 | 23.4 |
| | OAT (ECCV 2022) | – | ✓ | 31.7 | 36.1 | 28.3 |
| | **CoTT-Labeler (Offline Pseudo-labels)** | – | ✗ | 23.1 | 23.9 | 22.5 |
| | **CoTT-Lite (w/o Prog.)** | ✗ | ✗ | 20.5 | 24.0 | 18.0 |
| | **CoTT-Lite (Bootstrapping Round 1)** | ✓ | ✗ | 25.5 | 31.3 | 21.5 |
| | **CoTT-Lite (Bootstrapping Round 2)** | ✓ | ✗ | **28.8** | 31.0 | **26.9** |
| | *GT-trained Supervised Upper Bound (ICCV 2025)* | ✓ | ✓ | 34.3 | 34.1 | 34.5 |

### Ablation Study & Multi-Round Dynamics

Component ablations on GTEA confirm the essential roles of transition captioning and boundary refinement. In addition, extended self-bootstrapping up to Round 5 on EK100 traces the convergence trajectory, while hardware profiling highlights real-time deployment efficiency.

**Table 2: Ablation of CoTT-Labeler Components on GTEA (tIoU=0.5)**

| LVLM Backbone | Transition Captioning (Trans.) | Boundary Refinement (Refine) | F1 (%) | Precision (%) | Recall (%) |
|---|:---:|:---:|:---:|:---:|:---:|
| Qwen2.5-VL-32B | ✗ | ✗ | 3.6 | 5.6 | 3.5 |
| Qwen2.5-VL-32B | ✗ | ✓ | 19.0 | 11.3 | 59.0 |
| Qwen2.5-VL-32B | ✓ | ✗ | 35.9 | 53.6 | 4.8 |
| Qwen2.5-VL-32B | ✓ | ✓ | **44.2** | 55.1 | **36.9** |
| Qwen3-VL-32B | ✓ | ✓ | **45.6** | 34.6 | **66.7** |

**Table 3: Round-wise Evolution of Pseudo-Labels and Granularity on EK100**

| Label Source | F1 (%) | Prec. (%) | Rec. (%) | # Pred Segments | Segments/Video | Median Dur (s) | Mean Dur (s) | Video Coverage (%) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Human Ground Truth | – | – | – | – | 75.6 | 42 | 3.71 | 78.9 |
| Round 0 (CoTT-Labeler) | 31.2 | 31.9 | 30.5 | 9,254 | 67.1 | 41 | 3.92 | 67.4 |
| Labeler + GT-tuned smoothing | 34.4 | 36.0 | 32.8 | 8,803 | 63.8 | – | – | – |
| Round 1 (CoTT-Lite) | 37.4 | 45.1 | 32.0 | 6,860 | 49.7 | 29 | 5.62 | 78.1 |
| **Round 2 (CoTT-Lite Peak)** | **39.2** | 36.9 | **41.9** | 10,981 | **79.6** | 49 | **3.41** | 75.7 |
| Round 3 (CoTT-Lite) | 38.0 | 38.7 | 37.4 | 9,336 | 67.7 | 40 | 4.08 | 77.3 |
| Round 4 (CoTT-Lite) | 35.7 | 31.3 | 41.5 | 12,841 | 93.1 | 56 | 2.90 | 75.7 |
| Round 5 (CoTT-Lite) | 32.9 | 27.9 | 40.2 | 13,932 | 101.0 | 64 | 2.72 | 77.5 |

**Table 4: Deployment Efficiency on a 1-Minute 120-Frame Egocentric Video (Single GPU)**

| Inference Paradigm | Parameters | LVLM Calls | Response Latency (Buffer + Inference) | Streaming Causal | Peak GPU Memory |
|---|:---:|:---:|:---:|:---:|:---:|
| Whole-Video Direct LVLM | 32.5B | 1 | 88.9 s (60 s buffer + 28.9 s) | ✗ | 20–24 GB |
| Sliding-Window LVLM (K=12) | 32.5B | 10 | 9.2 s (6 s buffer + 3.2 s) | ✗ | 20–24 GB |
| **CoTT-Lite (Ours)** | **1.1B** | **0** | **59.9 ms (0 buffer + 59.9 ms)** | **✓** | **2.1 GB** |

### Key Findings

- **Student Surpassing Teacher is Non-Trivial**: On EK100, CoTT-Lite achieves 39.2% F1 at Round 2, outperforming its Labeler teacher by 8.0 percentage points (31.2%). Even an oracle GT-tuned post-hoc smoothing baseline applied to the Labeler yields only 34.4% F1 and 32.8% recall. This confirms that CoTT-Lite's improvement stems from active recovery of unannotated physical actions (recall rising from 30.5% to 41.9%), rather than mere temporal low-pass filtering. Furthermore, Round 2 predictions exhibit duration and frequency distributions (79.6 segments/video, 3.41s mean duration) that align remarkably well with human ground truth (75.6 segments/video, 3.71s mean duration).
- **Decoupled Architecture Overcomes Prompting Trade-offs**: Direct whole-video prompting produces coarse summaries (3.6% F1 on GTEA), while direct sliding-window prompting suffers from boundary fragmentation (9.1% mAP on THUMOS14). CoTT-Labeler cleanly breaks this dichotomy: evaluating on THUMOS14 under class-conditioned zero-shot settings yields 15.6% average mAP, exceeding prior training-free and test-time-adaptation (TTA) methods like AdaZAD (14.1%) without benchmark-specific adaptation.
- **Robust Cross-Dataset Generalization**: CoTT-Lite trained exclusively on Ego-Exo4D pseudo-labels transfers directly to the GTEA test set, achieving 41.8% F1. This rivals the model trained in-domain on GTEA pseudo-labels (43.7%) and substantially surpasses supervised baselines such as MAT (29.5%) and OAT (27.4%), highlighting the universal transferability of atomic action representations.

## Highlights & Insights

- **Asymmetric Knowledge Transfer**: Heavyweight 32B multimodal models are harnessed strictly offline for zero-cost pseudo-label creation, while runtime deployment is handled by an ultra-compact 1.1B recurrent segmenter operating at 500+ FPS, slashing response latency from seconds to 59.9 ms with only 2.1 GB GPU memory.
- **Structural Priors Rectify Foundation Model Uncertainty**: High-capacity vision-language models frequently output noisy, temporally dispersed timestamps. Imposing physical temporal priors via actionness and progression drop mechanisms in the causal network effectively filters out high-frequency hallucinated boundaries.
- **Scalable Taxonomy-Free Supervision**: By grounding annotations in low-level physical interactions rather than fixed semantic vocabularies, CoTT bypasses closed-set ontology restrictions, unlocking broad applicability across uncurated procedural and robotic video domains.

## Limitations & Future Work

- **Dependence on LVLM Instruction Adherence Floor**: Smaller open-source LVLMs (e.g., 7B scale) consistently fail to follow fine-grained transition state formatting instructions, leading to severe pipeline degradation and enforcing a reliance on 32B-scale models for offline label generation.
- **Information Bottleneck in Discarding Rich Textual Context**: During distillation into CoTT-Lite, the detailed natural-language summaries generated in Stage 3 (e.g., "open fridge door", "pour water into cup") are discarded in favor of scalar boundary intervals, leaving valuable semantic and affordance representations untapped.
- **Closed-Set Vocabulary Leakage in Large Dictionaries**: When evaluated under class-aware regimes with large vocabularies (e.g., EPIC-Kitchens verb-noun combinations), LVLMs frequently invent novel verbal synonyms rather than adhering strictly to predefined class rosters. Extending CoTT-Lite into a unified semantic-aware streaming segmenter remains a critical future direction.

## Related Work & Insights

- **vs Online Action Detection & Localization (OAD / On-TAL)**: Prior supervised methods (e.g., OAT, ActionSwitch, MAT) rely heavily on exhaustive human boundary annotations. CoTT establishes an annotation-free paradigm that approaches and even exceeds supervised baselines in class-agnostic settings.
- **vs Training-Free Zero-Shot Temporal Action Localization**: Prior zero-shot approaches (e.g., T3AL, FreeZAD, AdaZAD) depend on global similarity matching or test-time adaptation. CoTT-Labeler provides a robust alternative via multi-stage temporal reasoning, outperforming prior zero-shot methods on THUMOS14.
- **vs Foundation Models for Video Understanding**: While state-of-the-art video LLMs excel at macro-level reasoning and question answering, they struggle with precise timestamp delineation. CoTT demonstrates that structured reasoning chains combined with causal model distillation unlock precise temporal grounding without manual intervention.

## Rating

- Novelty: ⭐⭐⭐⭐⭐ [Pioneering integration of structured LVLM reasoning, causal streaming distillation, and iterative self-bootstrapping for annotation-free atomic action segmentation]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Extensive cross-benchmark evaluations on EK100, Ego-Exo4D, GTEA, and THUMOS14, tracking 5 bootstrapping rounds with detailed duration statistics and deployment profiling]
- Writing Quality: ⭐⭐⭐⭐⭐ [Rigorous problem formulation, transparent methodology, and complete prompt disclosures]
- Value: ⭐⭐⭐⭐⭐ [Offers a highly practical, annotation-free blueprint for deploying real-time egocentric action perception on wearable devices and robotics]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ECCV 2024\] Referring Atomic Video Action Recognition](../../ECCV2024/video_understanding/referring_atomic_video_action_recognition.md)
- [\[CVPR 2026\] StreamReady: Learning What to Answer and When in Long Streaming Videos](../../CVPR2026/video_understanding/streamready_learning_what_to_answer_and_when_in_long_streaming_videos.md)
- [\[CVPR 2026\] HERO: Hierarchical Embedding-Refinement for Open-Vocabulary Temporal Sentence Grounding in Videos](../../CVPR2026/video_understanding/hero_hierarchical_embedding-refinement_for_open-vocabulary_temporal_sentence_gro.md)
- [\[CVPR 2026\] Towards Streaming Referring Video Segmentation via Large Language Model](../../CVPR2026/video_understanding/towards_streaming_referring_video_segmentation_via_large_language_model.md)

</div>

<!-- RELATED:END -->
