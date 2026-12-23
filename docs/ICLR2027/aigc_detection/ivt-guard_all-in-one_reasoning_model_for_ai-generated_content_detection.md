---
title: >-
  [Paper Note] IVT-Guard: All-in-One Reasoning Model for AI-Generated Content Detection
description: >-
  [ICLR 2027][AIGC Detection][Multimodal Reasoning] Introduces the 152K multi-granularity CoT dataset IVT-Set and the three-stage IVT-Guard framework (AAP, A2E-SFT, EVC-GRPO) for unified interpretable image, video, and text AIGC detection, reaching 92.66%, 86.82%, and 97.29% average accuracy.
tags:
  - ICLR 2027
  - AIGC Detection
  - Multimodal LLM
  - Chain-of-Thought Reasoning
  - Reinforcement Learning
date: 2026-12-19
content_hash: 570be658ce0b2630
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/aigc_detection/ivt-guard_all-in-one_reasoning_model_for_ai-generated_content_detection/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/aigc_detection/ivt-guard_all-in-one_reasoning_model_for_ai-generated_content_detection/) for clean math rendering, diagrams, and cross-venue search.

# IVT-Guard: All-in-One Reasoning Model for AI-Generated Content Detection

**Conference**: ICLR 2027  
**arXiv**: [2609.33585](https://arxiv.org/abs/2609.33585)  
**OpenReview**: [https://openreview.net/forum?id=RafiZ0ikvb](https://openreview.net/forum?id=RafiZ0ikvb)  
**Area**: AIGC Detection  
**Keywords**: AIGC Detection, Multimodal LLM, Chain-of-Thought Reasoning, Artifact-Aware Injection, Reinforcement Learning  
**Web**: [https://en.papernotes.org/ICLR2027/aigc_detection/ivt-guard_all-in-one_reasoning_model_for_ai-generated_content_detection/](https://en.papernotes.org/ICLR2027/aigc_detection/ivt-guard_all-in-one_reasoning_model_for_ai-generated_content_detection/)  

## TL;DR
This paper introduces IVT-Set, a 152K multimodal dataset spanning image, video, and text with multi-granularity CoT trajectories, and proposes IVT-Guard, a unified reasoning detector trained via a three-stage paradigm (AAP → A2E-SFT → EVC-GRPO) that achieves 92.66%, 86.82%, and 97.29% overall accuracy across image, video, and text while producing verdict-consistent forensic explanations.

## Background & Motivation
Modern image generators, video diffusion models, and LLMs now synthesize highly realistic multimedia content, blurring the boundary between authentic and synthetic media. Yet existing AIGC detectors remain predominantly modality-specific and emit only black-box binary labels, which limits cross-modal generalization and leaves practitioners without auditable forensic evidence. While multimodal large language models (MLLMs) offer a promising foundation for unified and interpretable detection, two obstacles hold them back. First, current datasets are fragmented: single-modality corpora such as FakeClue (100K images), ViF-CoT-4K (4.4K videos), and DetectRL-X (3.45M texts) do not span modalities, whereas multimodal benchmarks such as CommGen15, GenBuster-Bench++, and LOKI are limited in scale, generator diversity, or multi-granularity chain-of-thought (CoT) supervision.

Second, MLLMs suffer from a reasoning-detection optimization dilemma during supervised fine-tuning. Evaluating six SFT strategies across GLM-4.6V-Flash, InternVL3.5-8B, and Qwen3-VL-8B-Instruct on image, video, and text out-of-distribution (OOD) splits reveals that answer-only supervision consistently outperforms standard CoT supervision across every backbone and modality. Common workarounds—placing the answer first, upweighting answer tokens, or shortening the CoT—still lag behind answer-only training. Under autoregressive token-level supervision, lengthy reasoning sequences dominate the language-modeling loss, diluting gradient signal on the final authenticity verdict and steering optimization toward fluent text generation at the expense of subtle modality-specific generation artifacts.

To break both the data silo and the optimization trade-off, the authors pair a tightly matched multimodal CoT corpus with a staged training pipeline that decouples low-level artifact perception, evidence-grounded reasoning, and verdict faithfulness before aligning them. **Core idea: pre-train modality-specific spatial and temporal perceptual amplifiers to capture fine-grained generation artifacts, inject those representations at dual granularities into the MLLM visual stream for multi-granularity CoT fine-tuning, and apply Evidence-Verdict Consistency GRPO (EVC-GRPO) with an external LLM judge to align reasoning traces with final predictions across image, video, and text.**

## Method

### Overall Architecture
Built on Qwen3-VL-8B-Instruct, IVT-Guard accepts image, video, or text inputs and outputs a structured forensic trace (`<thinking>`, `<key_features>`, `<explanation>`) followed by an explicit `<answer>` verdict (`real` or `fake`). The framework connects dataset construction with a three-stage training pipeline: IVT-Set first curates 152K closely matched real-fake pairs annotated with multi-granularity CoT trajectories; Stage 1 (AAP) trains separate spatial and temporal perceptual amplifiers with binary authenticity supervision; Stage 2 (A2E-SFT) freezes these encoders, fuses global/local and temporal/spatial artifact cues directly into the MLLM visual tokens via Artifact-Aware Injection, and jointly fine-tunes across all three modalities; Stage 3 (EVC-GRPO) optimizes the policy with accuracy, format, and external-judge evidence-verdict consistency rewards.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Raw Real & Synthetic Multimodal Data<br/>Image · Video · Text"] --> B["Multi-Granularity Reasoning Dataset (IVT-Set)<br/>Matched Pairing + 3-Stage CoT Annotation"]
    B --> C["Artifact-Aware Pre-training (AAP)<br/>SPA (CLIP+LoRA) & TPA (PE) Binary Supervision"]
    C --> D["Artifact-Aware Injection & A2E-SFT<br/>Global-Local / Temporal-Spatial Injection + CoT SFT"]
    B --> D
    D --> E["Evidence-Verdict Consistency GRPO (EVC-GRPO)<br/>8 Rollouts + External Judge Consistency + KL-Free GRPO"]
    E --> F["Structured Forensic Reasoning + Verdict<br/>thinking / key_features / explanation / answer"]
```

### Key Designs

**1. Multi-Granularity Reasoning Dataset (IVT-Set): Eliminating superficial shortcuts and building traceable evidence chains**

To counter modality fragmentation and prevent detectors from exploiting trivial quality or length cues, IVT-Set collects over 152K samples spanning 44 contemporary generators: 54,054 images (20 generators across GANs, diffusion/flow models, closed-source Midjourney V6, and autoregressive generators held out as OOD), 49,470 videos (14 open-source and commercial generators), and 48,672 texts (10 open-source and proprietary LLMs). Strict modality-specific pairing minimizes distribution gaps: image pairs require CLIP semantic similarity above 0.8 and DINOv2 structural similarity above 0.85 while balancing resolution, category, and Q-Insight quality scores (mean real-fake quality gap within 0.18 on a 5-point scale); fake videos are synthesized from real first frames and captions, proportionally rescaled, and uniformly re-encoded in YUV420p x265 HEVC so aesthetic and temporal consistency distributions closely overlap; text pairs are filtered via INSTRUCTOR embeddings for high similarity and matched length (real-to-fake length ratio 0.98–1.09).

Each sample is annotated through a three-stage pipeline—CoT Generation, CoT Quality Judgment, and a Critique-Refinement Loop. Conditioned on the ground-truth label, Qwen3-VL-235B-A22B-Instruct generates an initial four-part trajectory (`thinking`, `key_features`, `explanation`, and `answer`). Independent MLLM/LLM judges score each annotation across quality rubrics: low-scoring items are routed to human annotators for standardized revision, while the rest enter up to three rounds of critique and refinement using Qwen3-VL-235B-A22B-Thinking until passing the acceptance threshold.

**2. Artifact-Aware Pre-training (AAP): Instilling spatial and temporal forensic sensitivity into visual encoders**

Native MLLM visual encoders are pre-trained for high-level semantics and underrepresent subtle low-level synthesis traces such as texture irregularities or inter-frame dynamics errors. AAP addresses this bottleneck by training two modality-specific perceptual amplifiers under binary cross-entropy (BCE) authenticity supervision. For images, the **Spatial Perceptual Amplifier (SPA)** adapts CLIP ViT-L/14@336px with rank-8 LoRA and extracts the `[CLS]` token as the spatially aggregated artifact representation. For videos, the **Temporal Perceptual Amplifier (TPA)** uniformly samples 8 frames, extracts frame-level tokens via the Perception Encoder (PE-Core-L14-336) with its last six blocks fine-tuned, aggregates each frame through PE attention pooling, and mean-pools across frames to obtain a video-level temporal artifact representation. Isolating binary authenticity supervision forces both encoders to focus purely on forensic cues without interference from language-modeling objectives.

**3. Artifact-Aware Injection & A2E-SFT: Fusing dual-granularity forensic cues into MLLM visual tokens for grounded reasoning**

Simply appending an external classifier score does not let an MLLM ground its textual explanation in localized visual defects. In A2E-SFT, the pre-trained CLIP and PE encoders remain frozen, and **Artifact-Aware Injection** merges their complementary representations directly into the native visual tokens of Qwen3-VL-8B-Instruct. For images, **Global-Local Injection** projects the global artifact vector $\mathbf{f}_i$ via an MLP and broadcasts it across all native visual tokens $\mathbf{V}_i^{\mathrm{mllm}}$, while cross-attention selectively integrates local patch-level artifact tokens $\mathbf{F}_i[1:,:]$:

$$\widetilde{\mathbf{V}}_i^{\mathrm{img}} = \mathbf{V}_i^{\mathrm{mllm}} + \phi_{\mathrm{g}}^{\mathrm{img}}(\mathbf{f}_i) + \operatorname{CrossAttn}\!\left(\mathbf{V}_i^{\mathrm{mllm}},\,\phi_{\mathrm{l}}^{\mathrm{img}}\!\left(\mathbf{F}_i[1:,:]\right)\right)$$

For videos, **Temporal-Spatial Injection** mirrors this dual pathway per frame $t$: the video-level temporal artifact representation $\mathbf{h}_i$ is projected and shared across frames to supply global temporal context, while cross-attention injects frame-specific spatial artifact tokens $\mathbf{H}_{i,t}[1:,:]$, after which the enhanced frame tokens are concatenated into the final video representation:

$$\widetilde{\mathbf{V}}_{i,t}^{\mathrm{vid}} = \mathbf{V}_{i,t}^{\mathrm{mllm}} + \phi_{\mathrm{t}}^{\mathrm{vid}}(\mathbf{h}_i) + \operatorname{CrossAttn}\!\left(\mathbf{V}_{i,t}^{\mathrm{mllm}},\,\phi_{\mathrm{s}}^{\mathrm{vid}}\!\left(\mathbf{H}_{i,t}[1:,:]\right)\right)$$

Text inputs use the MLLM's native token embeddings directly. Joint autoregressive CoT fine-tuning over image, video, and text updates the MLP projectors, cross-attention layers, and all-linear MLLM LoRA adapters so the model learns to translate injected artifact signals into coherent forensic evidence.

**4. Evidence-Verdict Consistency GRPO (EVC-GRPO): Enforcing faithful alignment between reasoning traces and final predictions**

Even after A2E-SFT, standard SFT or outcome-only GRPO can still emit unfaithful trajectories—pointing out clear forgery artifacts yet predicting `real`, or guessing the right label from contradictory reasoning. EVC-GRPO samples $G=8$ rollouts per prompt and combines an accuracy reward $R_{\mathrm{acc}}$, a tag-order format reward $R_{\mathrm{fmt}}$, and an **Evidence-Verdict Consistency Reward**. Specifically, the explicit `<answer>` is stripped from each rollout, and the preceding reasoning trace is passed with a verification prompt to a lightweight external LLM judge (Qwen3-4B-Instruct-2507), which infers the implied verdict $\hat{a}_{i,j}\in\{\mathrm{real},\mathrm{fake},\mathrm{uncertain}\}$. Given model verdict $a_{i,j}$ and ground truth $c_i$, the consistency reward is:

$$R_{\mathrm{con}}(o_{i,j}, c_i) = \begin{cases} 1, & \hat{a}_{i,j} = a_{i,j} = c_i, \\ -1, & \hat{a}_{i,j} = c_i \neq a_{i,j}, \\ -0.5, & \hat{a}_{i,j} \neq c_i = a_{i,j},\ \hat{a}_{i,j}\in\{\mathrm{real},\mathrm{fake}\}, \\ 0, & \text{otherwise}. \end{cases}$$

Positive reward is granted only when the judge inference, model prediction, and ground truth all agree; a heavier penalty ($-1$) discourages flipping a correct reasoning chain into a wrong answer, whereas a lighter penalty ($-0.5$) discourages lucky guesses contradicted by the reasoning. The composite reward $R_{i,j} = 0.9\,R_{\mathrm{acc}} + 0.1\,R_{\mathrm{fmt}} + 0.2\,R_{\mathrm{con}}$ drives KL-free GRPO optimization ($\epsilon=0.2$) over both the MLLM policy and the injection modules.

### Loss & Training
Training uses 45K samples in total (15K per modality: 10K for A2E-SFT and 5K for EVC-GRPO). In AAP, SPA trains CLIP ViT-L/14@336px with rank-8 LoRA ($\alpha=16$, dropout 0.05) for 20 epochs (lr $1\times 10^{-4}$, batch size 32), while TPA fine-tunes the last 6 blocks of PE-Core-L14-336 for 3 epochs (lr $5\times 10^{-6}$ for PE, $5\times 10^{-5}$ for the head, batch size 16) with cosine decay. In A2E-SFT, frozen CLIP/PE encoders pair with rank-128 LoRA ($\alpha=256$) on Qwen3-VL-8B-Instruct plus injection modules for 3 epochs (lr $1\times 10^{-5}$, global batch size 128). In EVC-GRPO, the merged A2E-SFT checkpoint trains for 1 epoch with AdamW (lr $1\times 10^{-6}$, global batch size 128, PPO mini-batch 32, 8 rollouts per prompt, no KL term). Inference runs on vLLM with greedy decoding (temperature 0, max 4,096 tokens).

## Key Experimental Results

### Main Results
All modality-specific baselines are retrained on IVT-Set using their original recipes and evaluated under in-domain (ID), cross-dataset (CD), and unseen-generator out-of-domain (OOD) accuracy (%). The table below summarizes headline results across image (Table 2), video (Table 3), and text (Appendix Table 6), where Avg. is the mean of ID, average CD, and average OOD accuracy:

| Modality | Method | Category | ID (%) | Cross-Dataset (CD) Highlights | OOD Mean/Range (%) | Avg. (%) |
|----------|--------|----------|--------|-------------------------------|--------------------|----------|
| Image | PGC | Modality-specific | 93.12 | Chameleon 67.60 / GenImage 92.54 | 61.88–94.75 | 83.09 |
| Image | Qwen3-VL-235B-A22B | Generic MLLM | 67.63 | Chameleon 79.17 / LOKI 69.77 | 54.75–97.00 | 70.06 |
| Image | UniGenDet | MLLM Detector | 80.25 | Chameleon 63.74 / GenImage 95.36 | 68.62–93.25 | 78.03 |
| Image | **IVT-Guard (Ours)** | **Unified Reasoning** | **98.75** | **Chameleon 93.32 / LOKI 87.02 / GenImage 93.37 / GenBuster++ 66.30** | **93.48 (mean)** | **92.66** |
| Video | DeMamba | Modality-specific | 87.62 | LOKI 79.25 / AIGVDBench† 44.22 / GenBuster++ 62.45 | 55.88–88.25 | 73.50 |
| Video | Qwen3-VL-235B-A22B | Generic MLLM | 52.75 | LOKI 55.30 / AIGVDBench† 52.18 / GenBuster++ 61.95 | 48.38–87.25 | 55.01 |
| Video | Skyra-RL | MLLM Detector | 60.00 | LOKI 56.66 / AIGVDBench† 80.76 / GenBuster++ 51.40 | 49.12–97.25 | 62.72 |
| Video | **IVT-Guard (Ours)** | **Unified Reasoning** | **92.00** | **LOKI 89.25 / AIGVDBench† 88.64 / GenBuster++ 77.60** | **82.80 (mean)** | **86.82** |
| Text | WaveDetect | LLM Text Detector | 94.25 | LOKI 93.07 / BiScope 95.18 / DetectRL-X 95.26 / AIDetBench 87.00 | 92.25–96.00 | 93.79 |
| Text | DeepSeek-V4-Flash | Generic LLM | 48.75 | LOKI 50.83 / BiScope 57.63 / DetectRL-X 58.90 / AIDetBench 60.00 | 61.16–76.00 | 57.08 |
| Text | **IVT-Guard (Ours)** | **Unified Reasoning** | **98.38** | **CD mean 95.67 (AIDetBench 98.90)** | **97.82 (mean)** | **97.29** |

On OOD explanation reliability (Appendix Table 7), IVT-Guard leads both automated scoring (Qwen3.5-122B-A10B) and pairwise human Elo (initialized at 1,000): 4.70 / 1676 on image (vs. 3.91 / 1364 for Qwen3-VL-8B-Instruct), 4.34 / 1564 on video (vs. 3.06 / 1024 for Qwen3-VL-235B), and 4.28 / 1712 on text (vs. 3.68 / 1294 for Qwen3-VL-235B), outperforming the best baseline by +312, +540, and +418 Elo points.

### Ablation Study

Table 4 isolates the contribution of each training stage (ID / OOD accuracy, %):

| Config | Image (ID/OOD) | Video (ID/OOD) | Text (ID/OOD) | Note |
|--------|----------------|----------------|---------------|------|
| Base (Qwen3-VL-8B-Instruct) | 65.25 / 65.71 | 52.12 / 48.70 | 43.25 / 45.75 | Untuned backbone |
| + SFT (w/o AAP) | 91.00 / 85.96 | 57.50 / 54.18 | 98.38 / 97.46 | Minimal video gain |
| + SFT + GRPO (w/o AAP) | 89.75 / 87.15 | 69.13 / 63.00 | 98.88 / 97.71 | Still limited without artifact cues |
| + A2E-SFT (w/ AAP) | 99.00 / 92.27 | 91.88 / 78.40 | 98.75 / 97.63 | +6.31 / +24.22 pp image/video OOD |
| + A2E-SFT + GRPO | 98.63 / 92.00 | 91.25 / 81.88 | 98.75 / 97.87 | Image OOD dips by 0.27 pp |
| **+ A2E-SFT + EVC-GRPO** | **98.75 / 93.48** | **92.00 / 82.80** | **98.38 / 98.00** | **Best OOD across all three modalities** |

Table 5 ablates the perceptual amplifiers and Artifact-Aware Injection strategies at the A2E-SFT stage (ID / OOD accuracy, %):

| SPA | TPA | Fusion Setting | Image (ID/OOD) | Video (ID/OOD) | Text (ID/OOD) | Note |
|-----|-----|----------------|----------------|----------------|---------------|------|
| ✗ | ✗ | None | 91.00 / 85.96 | 57.50 / 54.18 | 98.38 / 97.46 | No artifact injection |
| ✓ | ✗ | Global+Patch | 98.00 / 91.79 | 59.13 / 53.25 | 97.25 / 97.21 | SPA boosts image OOD (+5.83 pp) |
| ✗ | ✓ | Global+Patch | 91.38 / 85.75 | 92.88 / 77.43 | 98.13 / 97.42 | TPA boosts video OOD (+23.25 pp) |
| ✓ | ✓ | Global-only | 98.50 / 91.71 | 92.38 / 78.38 | 98.13 / 97.83 | Holistic context carries main signal |
| ✓ | ✓ | Patch-only | 93.13 / 85.98 | 91.38 / 77.40 | 98.25 / 97.71 | Drops image OOD by 6.29 pp |
| ✓ | ✓ | Probe-attention | 98.63 / 91.29 | 92.25 / 78.18 | 98.25 / 97.67 | Weaker than direct dual-granularity fusion |
| **✓** | **✓** | **Global+Patch** | **99.00 / 92.27** | **91.88 / 78.40** | **98.75 / 97.63** | **Best overall A2E-SFT configuration** |

### Key Findings
- **AAP + A2E-SFT is the decisive driver for visual forensics**: Without AAP, standard CoT SFT stalls at 57.50%/54.18% ID/OOD accuracy on video, whereas adding AAP and Artifact-Aware Injection jumps performance to 91.88%/78.40% (+34.38/+24.22 pp), confirming that native MLLM visual encoders lack low-level spatiotemporal artifact sensitivity.
- **Global cues anchor detection while patch cues refine evidence**: Global-only injection already nears peak performance, whereas Patch-only loses 6.29 pp in image OOD accuracy; combining global/temporal broadcast with local/spatial cross-attention (`Global+Patch`) also outperforms learnable Probe-attention fusion.
- **EVC-GRPO unlocks both OOD accuracy and explanation faithfulness**: Vanilla GRPO atop A2E-SFT slightly degrades image OOD (92.27% → 92.00%), whereas adding the evidence-verdict consistency reward raises OOD accuracy across all three modalities to 93.48% (image), 82.80% (video), and 98.00% (text).
- **Positive cross-modal transfer, backbone generality, and perturbation robustness**: Joint tri-modal A2E-SFT outperforms single-modality models by +1.14, +2.67, and +9.30 pp OOD on image, video, and text (notably, adding image data boosts text OOD from 88.33% to 96.96%). Across three MLLM backbones (including InternVL3.5-8B), final OOD gaps narrow to just 1.08 pp (image) and 1.17 pp (video). Under JPEG compression, Gaussian blur, frame shuffling, 0.7× resizing, and adversarial text prompts, accuracy drops stay below 3 pp.

## Highlights & Insights
- **Rigorous empirical diagnosis of the reasoning-detection dilemma**: Rather than assuming CoT always helps, the authors benchmark six SFT variants across three MLLMs and show that explicit CoT supervision consistently hurts OOD accuracy under naive SFT, motivating a clean decoupled training design.
- **Token-stream dual-granularity injection over naive score concatenation**: Injecting pre-trained CLIP/PE forensic features via global broadcast plus local cross-attention lets the MLLM align fine-grained artifacts with localized visual tokens when writing explanations. This pattern of injecting frozen specialist perception encoders into an MLLM's token stream transfers naturally to medical anomaly reasoning and industrial defect inspection.
- **Asymmetric consistency reward for faithful RL reasoning**: Penalizing "right reasoning, wrong verdict" ($-1$) more heavily than "lucky right verdict, contradictory reasoning" ($-0.5$) directly curtails reward hacking and unfaithful rationales, offering a reusable recipe for any high-stakes verdict-plus-explanation RL task.

## Limitations & Future Work
- **Training judge overhead and multi-encoder inference latency**: EVC-GRPO invokes Qwen3-4B-Instruct-2507 across 8 rollouts per prompt during training, and inference requires running frozen CLIP/PE encoders alongside long CoT decoding (up to 4,096 tokens), yet runtime latency and memory overhead for high-throughput moderation are not benchmarked.
- **Fixed 8-frame video sampling and missing audio/cross-modal forgery**: Uniformly sampling 8 frames across 0.8–10 s clips can miss brief localized splices or high-frequency motion artifacts; furthermore, while IVT-Guard unifies image, video, and text inputs, it does not yet cover audio synthesis or joint multimodal manipulations (e.g., mismatched real image with fabricated caption or audio-visual desynchronization).
- **Headroom on hard cross-dataset and frontier closed-source generators**: Accuracy remains lower on Image GenBuster++ (66.30%) and Video Veo 3 (73.88%), suggesting room for adaptive keyframe selection, test-time compute scaling, or continually updated artifact amplifiers.

## Related Work & Insights
- **vs Modality-Specific Detectors (PGC / DeMamba / WaveDetect)**: Specialist detectors rely on modality-tailored frequency, patch, or spatiotemporal state-space features and output unexplainable binary scores; IVT-Guard absorbs specialist encoders as perceptual amplifiers inside one unified MLLM, surpassing the strongest single-modality baselines by 9.57, 13.32, and 3.50 pp while providing auditable forensic rationales.
- **vs Existing MLLM Detectors (FakeVLM / UniGenDet / BusterX++ / Skyra-RL)**: Prior MLLM detectors are mostly restricted to one or two modalities and rely on direct SFT or outcome-only RL that suffers from the reasoning-detection trade-off; by combining AAP artifact injection with EVC-GRPO consistency optimization, IVT-Guard outperforms UniGenDet by 14.63 pp on image and Skyra-RL by 24.10 pp on video.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Pinpoints the MLLM reasoning-detection dilemma and resolves it cleanly via dual-granularity artifact injection and consistency-aware RL
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across tri-modal ID/OOD/CD, human Elo explanation ratings, cross-modal complementarity, multiple backbones, and perturbations
- Writing Quality: ⭐⭐⭐⭐⭐ Clear problem framing, rigorous dataset engineering, well-structured methodology, and thorough appendix documentation
- Value: ⭐⭐⭐⭐⭐ The 152K multi-granularity CoT dataset IVT-Set and transferable perception-injection + consistency-RL recipe offer strong practical value for AIGC forensics

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Verus-Insight: Towards Explainable Artifact Detection in AI-Generated Videos](verus-insight_towards_explainable_artifact_detection_in_ai-generated_videos.md)
- [\[NeurIPS 2025\] Reasoning Compiler: LLM-Guided Optimizations for Efficient Model Serving](../../NeurIPS2025/aigc_detection/reasoning_compiler_llm-guided_optimizations_for_efficient_model_serving.md)
- [\[ICLR 2027\] Relative Patch Response Learning for Generalizable AI-Generated Image Detection](relative_patch_response_learning_for_generalizable_ai-generated_image_detection.md)
- [\[ICLR 2026\] Semantic Visual Anomaly Detection and Reasoning in AI-Generated Images](../../ICLR2026/aigc_detection/semantic_visual_anomaly_detection_and_reasoning_in_ai-generated_images.md)
- [\[ICLR 2026\] FakeXplain: AI-Generated Image Detection via Human-Aligned Grounded Reasoning](../../ICLR2026/aigc_detection/fakexplain_ai-generated_image_detection_via_human-aligned_grounded_reasoning.md)

</div>

<!-- RELATED:END -->
