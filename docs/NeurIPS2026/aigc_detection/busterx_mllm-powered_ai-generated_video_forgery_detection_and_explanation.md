---
title: >-
  [Paper Note] BusterX: MLLM-Powered AI-Generated Video Forgery Detection and Explanation
description: >-
  [NeurIPS 2026][aigc_detection][AI Video Forgery Detection] Proposes GenBuster-200K, GenBuster-Bench, and BusterX, an MLLM-based detector trained with DAPO reinforcement learning that uses long-chain physical reasoning as the detector itself.
tags:
  - NeurIPS 2026
  - aigc_detection
  - AI Video Forgery Detection
  - Multimodal Large Language Model
  - Reinforcement Learning
date: 2026-10-26
content_hash: 291bbf1f19bc7cc9
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/aigc_detection/busterx_mllm-powered_ai-generated_video_forgery_detection_and_explanation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/aigc_detection/busterx_mllm-powered_ai-generated_video_forgery_detection_and_explanation/) for clean math rendering, diagrams, and cross-venue search.

# BusterX: MLLM-Powered AI-Generated Video Forgery Detection and Explanation

**Conference**: NeurIPS 2026  
**arXiv**: [2505.12620](https://arxiv.org/abs/2505.12620)  
**Code**: [https://github.com/l8cv/BusterX](https://github.com/l8cv/BusterX)  
**Area**: AIGC Detection & Watermark  
**Keywords**: AI-Generated Video Detection, Multimodal LLM, Reinforcement Learning, Visual Reasoning Chain, Forensic Explainability  
**Web**: [https://en.papernotes.org/NeurIPS2026/aigc_detection/busterx_mllm-powered_ai-generated_video_forgery_detection_and_explanation/](https://en.papernotes.org/NeurIPS2026/aigc_detection/busterx_mllm-powered_ai-generated_video_forgery_detection_and_explanation/)  

## TL;DR
This paper introduces GenBuster-200K, a fair dataset of over 200K high-resolution videos, GenBuster-Bench with progressive dual-axis evaluation, and BusterX, an MLLM baseline trained via entropy-collapse-resistant reinforcement learning (DAPO) that turns long-chain spatiotemporal physical reasoning into the detector itself.

## Background & Motivation
As video synthesis systems such as Seedance 2.0, HunyuanVideo, and Sora achieve unprecedented visual fidelity, generated video clips have become visually indistinguishable from genuine footage. This rapid advancement brings severe risks of disinformation, political manipulation, and digital fraud. Early detection pipelines generally rely on 3D CNNs (e.g., 3D ResNeXt) or video Transformers (e.g., ViViT, VideoMAE), framing forensics as a closed black-box binary classification problem. While recent attempts have integrated Multimodal Large Language Models (MLLMs), they primarily treat them as auxiliary feature encoders or prompt them to produce post-hoc explanations after assigning a binary label, failing to establish step-by-step physical and causal reasoning as the actual detection mechanism.

This deficiency is exacerbated by the limitations of existing datasets and evaluation frameworks. Established benchmarks (such as GVD and GenVideo) rely predominantly on early-generation synthesis tools, creating video samples riddled with conspicuous visual artifacts and severe demographic disparities across gender, age, and ethnicity. Moreover, current evaluation protocols routinely compute aggregate accuracy over monolithic test splits. This black-box evaluation hides critical vulnerabilities across generator shifts (Out-of-Domain) and social media degradations (In-the-Wild), while completely ignoring the interpretability and factual grounding of forensic explanations. In real-world judicial and moderation workflows, a black-box verdict lacking verifiable forensic justification is virtually unusable.

To escape the cycle of outdated data, black-box decisions, and unverifiable explanations, this work reframes video forgery detection as a pure visual reasoning task. **Core idea: construct a high-resolution, demographically fair benchmark that decouples domain shifts from generational leaps, and train an MLLM via annotation-free reinforcement learning (DAPO) so that its internal physical reasoning trajectory serves directly as the forensic detector.**

## Method

### Overall Architecture
BusterX eliminates the need for supervised fine-tuning (SFT) and external explanation modules, operating directly on a multimodal foundation model (Qwen3.5-4B). Using reinforcement learning, the model is guided to perform multi-step causal spatiotemporal reasoning over sampled video frames. Input video clips undergo standardized spatiotemporal sampling (2.0 FPS at approximately 256×256 resolution) before being fed into the vision-language backbone. The model conducts thorough consistency audits and physical commonsense verification inside `<think> ... </think>` tokens, outputting the final verdict along with structured, human-readable forensic arguments.

The framework rests on three interdependent pillars: first, GenBuster-200K, a curated repository of 200,000 video clips with demographic fairness and uniform HEVC/H.265 encoding to prevent codec bias; second, GenBuster-Bench, a progressive benchmark spanning 2024–2026 generative eras paired with an accuracy-decoupled MLLM-as-a-Judge explanation assessment protocol; and third, an annotation-free RL optimization paradigm built on Direct Advantage Policy Optimization (DAPO) with composite format, accuracy, and length rewards.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Video Input & Spatiotemporal Sampling<br/>2.0 FPS / ~256x256 resolution"] --> B["High-Quality Fair Data Construction<br/>GenBuster-200K & unified HEVC encoding"]
    B --> C["Visual Reasoning Chain Detection<br/>Qwen3.5-4B generating think trace"]
    C --> D["Entropy-Stable RL Optimization<br/>DAPO policy update & composite rewards"]
    D --> E["Forensic Verdict & Interpretability Report<br/>Binary decision & spatiotemporal analysis"]
```

### Key Designs

**1. High-Quality Fair Data Construction & Unified Encoding: Eliminating Codec and Demographic Shortcut Learning**

Existing forgery benchmarks frequently incorporate exaggerated cartoonish scenes and exhibit skewed demographic representations, causing models to overfit to demographic attributes rather than genuine generative artifacts. GenBuster-200K curates 100K authentic videos from OpenVid-1M and generates 100K synthetic videos using state-of-the-art models including HunyuanVideo and LTX-Video. The construction pipeline follows a three-stage workflow: first, fairness-aware seed generation enforces balanced gender ratios (49:49:2 for female, male, and non-binary identities), normally distributed age brackets, and geographically diverse ethnicities; second, an ensemble of over 20 open-source LLMs (including DeepSeek-V3 and LLaMA variants) generates diverse scenario prompts under high-temperature sampling with explicit physical and aesthetic constraints; third, 5 trained annotators conduct rigorous quality control and ethical auditing to filter rendering anomalies, unsafe content, and cultural stereotypes.

To eliminate container-level and compression-related shortcut learning, all real and fake clips undergo standardized post-processing: every video is aligned to 1024×1024 resolution, 5.0-second duration, and 24 FPS. All clips are encoded using x265 into the yuv420p10le (10-bit) format, preventing models from exploiting discrepancies between x264 and x265 compression signatures.

**2. Visual Reasoning Chain-Driven Detection: Formulating Thinking as the Detector Itself**

Prior methods employ MLLMs strictly as auxiliary visual encoders or post-hoc caption generators, neglecting their inherent world-knowledge and physical commonsense reasoning capabilities. BusterX reformulates forgery detection as visual reasoning: rather than directly predicting `Real` or `Fake`, the model is required to produce explicit spatiotemporal deduction traces within `<think>` and `</think>` tags.

Within its thinking trajectory, the model performs three levels of verification: fine-grained spatiotemporal grounding (tracking fluid dynamics, rigid-body trajectories, and lighting shifts between timestamps like 0.0s and 2.0s); long-horizon logical consistency and object permanence (identifying sudden appearances or vanishings, such as spontaneous crowds on empty platforms); and real-world commonsense validation (cross-referencing environmental lighting, material properties, and contextual cultural/physical logic). Because the reasoning chain forms the foundation of the final prediction, BusterX reliably identifies synthetic artifacts even in hyper-realistic video content.

**3. Entropy-Stable RL Optimization: DAPO Exploration with Composite Rewards**

Relying on supervised fine-tuning with human-written forensic rationales is cost-prohibitive and traps models in rigid, superficial explanation templates. BusterX bypasses SFT entirely, training directly on raw video clips paired with binary labels via reinforcement learning. To resolve the catastrophic entropy collapse common in standard GRPO—which prematurely narrows the policy space and limits multi-step reasoning—the training adopts Direct Advantage Policy Optimization (DAPO). DAPO incorporates asymmetric clipping bounds $[\varepsilon_{\text{low}}, \varepsilon_{\text{high}}]$ on the policy ratio, preserving exploration entropy and encouraging the model to discover nuanced physical inconsistencies.

To enforce output structure, classification accuracy, and token efficiency, the optimization optimizes a composite reward function:
$$R = r_{\text{format}} + r_{\text{accuracy}} + r_{\text{soft\_overlong}}$$
Here, $r_{\text{format}}$ returns $0$ for valid `<think>...</think>\n\n...` formatting and $-1$ otherwise; $r_{\text{accuracy}}$ grants $+1$ when both format and classification match the ground truth, and $0$ otherwise; and $r_{\text{soft\_overlong}}$ imposes a smooth penalty against token inflation:
$$r_{\text{soft\_overlong}} = \begin{cases} 0, & L_{\text{gen}} \le L_{\text{max}} - L_{\text{cache}} \\ \frac{(L_{\text{max}} - L_{\text{cache}}) - L_{\text{gen}}}{L_{\text{cache}}}, & L_{\text{max}} - L_{\text{cache}} < L_{\text{gen}} \le L_{\text{max}} \\ -1, & L_{\text{max}} < L_{\text{gen}} \end{cases}$$
This penalty gradually scales down once response length exceeds $(L_{\text{max}} - L_{\text{cache}})$, capping generation at $L_{\text{max}}$ without breaking unfinished reasoning chains.

### A Worked Example
Consider an AI-generated video of ocean waves crashing onto rocky cliffs produced by a 2026-era engine. Leading commercial models (GPT-5.2 and Claude-Sonnet-4.6) both misclassify this video as authentic, misled by crisp surface rock textures and realistic wave foam highlights. BusterX executes the following verification trajectory:

1. **Input & Frame Sampling**: The 5-second video is sampled at 2.0 FPS, yielding keyframes resized to 256×256 and passed to the Qwen3.5-4B backbone.
2. **Autonomous Chain-of-Thought Generation**: The model enters `<think>` mode and inspects global scene consistency. It observes that directional lighting across the cliff face matches the background sky illumination. However, tracking the ocean surface across the timeline exposes a physical discontinuity: between 0.0s and 2.0s, an initially calm sea abruptly morphs into a towering wave crashing against the rocks at 1.2s without prior swell accumulation. At 2.0s, the airborne spray exhibits local Gaussian-like blending artifacts lacking the droplet breakup characteristic of natural water surface tension.
3. **Verdict & Grounded Explanation**: BusterX exits `<think>`, outputs `Fake`, and returns an itemized forensic report explaining the fluid dynamics discontinuity and texture degradation at the 1.2s–2.0s timestamp.

### Loss & Training
The model is optimized using the DAPO objective. For each prompt $q$, the reference policy $\pi_{\theta_{\text{old}}}$ samples a group of $G=8$ rollouts $\{o_i\}_{i=1}^G$. The reward function scores each trajectory, yielding normalized advantages $\hat{A}_{i,t} = \frac{r_i - \text{mean}(\{r\})}{\text{std}(\{r\})}$. The training objective is formulated as:
$$\mathcal{J}_{\text{DAPO}}(\theta) = \mathbb{E}_{(q,a)\sim\mathcal{D}, \{o_i\}_{i=1}^G\sim\pi_{\theta_{\text{old}}}} \left[ \frac{1}{\sum_{i=1}^G |o_i|} \sum_{i=1}^G \sum_{t=1}^{|o_i|} \min\left( r_{i,t}(\theta)\hat{A}_{i,t},\; \text{clip}\left(r_{i,t}(\theta), 1-\varepsilon_{\text{low}}, 1+\varepsilon_{\text{high}}\right)\hat{A}_{i,t} \right) \right]$$
where $r_{i,t}(\theta) = \frac{\pi_{\theta}(o_{i,t}\mid q, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t}\mid q, o_{i,<t})}$. Rollouts are constrained such that $0 < |\{o_i \mid \texttt{is\_equivalent}(a, o_i)\}| < G$. The policy ratio clipping bounds are set to $[0.8, 1.28]$. Training is performed with AdamW at a learning rate of $1 \times 10^{-6}$ using DeepSpeed ZeRO and bfloat16 mixed precision. Maximum response length is set to 4,096 tokens, with rollout generation accelerated via vLLM.

## Key Experimental Results

### Main Results
GenBuster-Bench provides three progressive tracks: ID evaluates seen generators (2024 era, 1,000 Real / 1,000 Fake); OOD assesses 8 unseen commercial generators (2025 era, 1,000 Fake); and Wild stress-tests curated hard negatives circulating on social media (2026 era, 150 Fake). Explanation quality is measured via Gemini 3 Flash Preview as Judge, scoring correctly predicted fake samples on a 1–5 scale across three forensic dimensions and normalized to $[0, 100]$. Overall ACC on OOD and Wild is computed as the macro-average of track fake accuracy and ID real accuracy.

| Method Class | Method | ID Real | ID Fake | ID ACC | OOD Fake | OOD ACC | Wild Fake | Wild ACC | Wild Rationale |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Classical Detector | 3D ResNeXt | 84.4 | 60.8 | 72.6 | 44.7 | 64.6 | 39.3 | 61.9 | - |
| Classical Detector | ViViT | 92.9 | 64.1 | 78.5 | 60.6 | 76.8 | 46.7 | 69.8 | - |
| Classical Detector | VideoMAE | 93.3 | 64.9 | 79.1 | 59.5 | 76.4 | 50.7 | 72.0 | - |
| Classical Detector | DeMamba | 93.8 | 70.2 | 82.0 | 66.9 | 80.4 | 48.0 | 70.9 | - |
| Closed-Source MLLM | GPT-5.2 (High) | 93.3 | 61.8 | 77.6 | 54.5 | 73.9 | 50.7 | 72.0 | 48.9 |
| Closed-Source MLLM | Grok-4.1-fast | 76.1 | 77.5 | 76.8 | 79.6 | 77.9 | 35.3 | 55.7 | 81.0 |
| Closed-Source MLLM | Claude-Haiku-4.5 | 84.7 | 58.7 | 71.7 | 53.5 | 69.1 | 19.3 | 52.0 | 74.5 |
| Closed-Source MLLM | Claude-Sonnet-4.6 | 61.6 | 83.2 | 72.4 | 83.9 | 72.8 | 63.3 | 62.5 | 78.3 |
| Open-Source MLLM | Qwen3.5-4B | 83.1 | 48.9 | 66.0 | 52.4 | 67.8 | 29.3 | 56.2 | 70.0 |
| Open-Source MLLM | Qwen3.5-27B | 76.3 | 54.8 | 65.6 | 58.0 | 67.2 | 38.0 | 57.2 | 79.7 |
| Open-Source MLLM | Qwen3.5-122B-A10B | 79.4 | 54.7 | 67.1 | 65.7 | 72.6 | 42.0 | 60.7 | 80.0 |
| Forensic MLLM | **BusterX (4B)** | **83.0** | **90.4** | **86.7** | **92.5** | **87.8** | **72.0** | **77.5** | **84.7** |

### Ablation Study & Degradation Robustness

The table below summarizes the effect of removing the reasoning chain and changing the RL objective, alongside BusterX's resilience under common social media perturbations (frame dropping, JPEG compression).

| Category | Variant / Perturbation | ID ACC (%) | OOD ACC (%) | Wild ACC (%) | Observation |
|:---|:---|:---:|:---:|:---:|:---|
| Ablation | **BusterX (Full)** | **86.7** | **87.8** | **77.5** | Full pipeline with DAPO reasoning |
| Ablation | w/o Thinking | 69.4 | 79.9 | 70.0 | Direct classification causes severe collapse across all tracks (-17.3% on ID) |
| Ablation | w/ GRPO Loss | 85.9 | 85.1 | 70.9 | Entropy collapse restricts reasoning exploration (-6.6% on Wild) |
| Robustness | None | 86.7 | 87.8 | 77.5 | Baseline clean performance |
| Robustness | 50% Frame Drop | 84.8 | 86.2 | 76.0 | Minimal degradation under temporal subsampling (-1.5% on Wild) |
| Robustness | 25% Frame Drop | 83.7 | 85.5 | 76.2 | Strong cross-frame generalization with only a quarter of frames |
| Robustness | JPEG 80 | 86.0 | 87.8 | 76.8 | Highly resilient against moderate spatial lossy compression |
| Robustness | JPEG 70 | 85.4 | 87.3 | 77.1 | Maintains >77% Wild accuracy despite heavy compression artifacts |

### Key Findings
- **Commercial MLLMs exhibit severe systematic biases**: Qwen3.5-122B suffers from conservative bias (79.4% on Real, 54.7% on Fake), whereas Claude-Sonnet-4.6 displays an over-forgery bias, dropping to 61.6% accuracy on authentic videos. BusterX achieves balanced classification (83.0% Real vs. 90.4% Fake).
- **Explicit reasoning chains are essential for detection**: Disabling `<think>` causes ID accuracy to plummet from 86.7% to 69.4%. Step-by-step physical reasoning cannot be substituted by merely scaling model parameters.
- **DAPO prevents policy entropy collapse**: Training curves show that standard GRPO experiences entropy collapse early in training, converging to superficial outputs. DAPO preserves policy entropy, sustaining multi-step exploration across diverse physical dimensions.
- **Judge evaluations align strongly with forensic experts**: Independent scoring by five forensic experts yielded a mean score of 78.7, correlating with Gemini 3 Flash evaluations at Spearman's $\rho = 0.64$ ($p < 0.01$).

## Highlights & Insights
- **Unifying detection and explanation into a single mechanism**: Rather than treating explanation as a secondary output, BusterX leverages the visual reasoning chain itself as the core classification driver.
- **Annotation-free RL for forensic exploration**: The framework avoids manual writing of reasoning steps, utilizing scalar binary rewards alongside DAPO and length penalties to trigger spontaneous discovery of physical and spatiotemporal violations.
- **Dual-axis progressive evaluation benchmark**: GenBuster-Bench decouples in-domain artifacts from cross-generator evolution and in-the-wild degradations, providing a diagnostic standard for video forensics.

## Limitations & Future Work
- **Pure visual modality focus**: The current model evaluates visual frames only, omitting audio tracks and audiovisual synchronization inconsistencies (e.g., lip-sync mismatches and ambient acoustic anomalies).
- **Resolution constraints on localized micro-artifacts**: Downsampling video frames to ~256×256 at 2.0 FPS limits the detection of fine-grained spatial anomalies such as subtle eye micro-movements or distant raster distortions.
- **Future trajectories**: Extending the architecture to multimodal audio-visual RL forensics and developing dynamic spatiotemporal Region-of-Interest (RoI) zooming to adaptively inspect suspicious localized areas.

## Related Work & Insights
- **vs Classical Detectors (DeMamba, VideoMAE)**: Classical methods train 3D CNNs or Transformers end-to-end for binary classification. While effective in-domain, they fail on unseen 2026 generators (Wild fake accuracy below 51%) and offer zero explainability. BusterX leverages open-world commonsense to exceed classical detectors by over 24% on Wild fake accuracy.
- **vs General Commercial MLLMs (GPT-5.2, Claude-Sonnet-4.6)**: Commercial models without forensic RL alignment fall prey to hyper-realistic textures or exhibit severe over-forgery/conservative biases. BusterX (4B) outperforms multi-billion-parameter commercial models across all three benchmark tracks.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First formulation of video forgery detection via RL reasoning chains with a dual-axis progressive benchmark.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 200K videos, 3 progressive tracks, extensive ablations, and human forensic expert validation.
- Writing Quality: ⭐⭐⭐⭐⭐ Thorough motivation, clear architectural exposition, and cohesive analysis.
- Value: ⭐⭐⭐⭐⭐ Establishes a transparent, explainable paradigm for video forensics with high utility for digital media moderation.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Rethinking the Readout: Unlocking Video Backbones for AI-Generated Video Detection](https://en.papernotes.org/NeurIPS2026/aigc_detection/rethinking_the_readout_unlocking_video_backbones_for_ai-generated_video_detectio/)
- [\[ICLR 2026\] Preserving Forgery Artifacts: AI-Generated Video Detection at Native Scale](../../ICLR2026/aigc_detection/preserving_forgery_artifacts_ai-generated_video_detection_at_native_scale.md)
- [\[NeurIPS 2026\] BIAS-ID: A Framework for Analyzing Transformation Biases in AI-Generated Image Detection](https://en.papernotes.org/NeurIPS2026/aigc_detection/bias_id_a_framework_for_analyzing_transformation_biases_in_ai_generated_image_de/)
- [\[NeurIPS 2026\] RiSE: Residual Subspace Expert for Generalizable Text-Centric Image Forgery Localization](https://en.papernotes.org/NeurIPS2026/aigc_detection/rise_residual_subspace_expert_for_generalizable_text-centric_image_forgery_local/)
- [\[ECCV 2026\] Code-in-the-Loop Forensics: Agentic Tool Use for Image Forgery Detection](https://en.papernotes.org/ECCV2026/aigc_detection/code-in-the-loop_forensics_agentic_tool_use_for_image_forgery_detection/)

</div>

<!-- RELATED:END -->
