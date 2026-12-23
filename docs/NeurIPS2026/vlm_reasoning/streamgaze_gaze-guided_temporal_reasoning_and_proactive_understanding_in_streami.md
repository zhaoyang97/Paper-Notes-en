---
title: >-
  [Paper Note] StreamGaze: Gaze-Guided Temporal Reasoning and Proactive Understanding in Streaming Videos
description: >-
  [NeurIPS 2026][VLM Reasoning][Streaming Video Understanding] StreamGaze introduces the first gaze-guided streaming video benchmark across past, present, and proactive tasks, exposing a substantial gap between MLLMs and human performance.
tags:
  - NeurIPS 2026
  - VLM Reasoning
  - Streaming Video Understanding
  - Gaze-Guided Reasoning
  - Proactive AI
date: 2026-10-26
content_hash: 4bbb90ae3b4c12c4
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/streamgaze_gaze-guided_temporal_reasoning_and_proactive_understanding_in_streami/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/streamgaze_gaze-guided_temporal_reasoning_and_proactive_understanding_in_streami/) for clean math rendering, diagrams, and cross-venue search.

# StreamGaze: Gaze-Guided Temporal Reasoning and Proactive Understanding in Streaming Videos

**Conference**: NeurIPS 2026  
**arXiv**: [2512.01707](https://arxiv.org/abs/2512.01707)  
**Code**: [https://github.com/daeunlee98/StreamGaze](https://github.com/daeunlee98/StreamGaze)  
**Area**: VLM Reasoning  
**Keywords**: Streaming Video Understanding, Gaze-Guided Reasoning, Temporal Causal Inference, Proactive Understanding, Multimodal LLMs  
**Web**: [https://en.papernotes.org/NeurIPS2026/vlm_reasoning/streamgaze_gaze-guided_temporal_reasoning_and_proactive_understanding_in_streami/](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/streamgaze_gaze-guided_temporal_reasoning_and_proactive_understanding_in_streami/)  

## TL;DR
StreamGaze is the first benchmark designed to evaluate how multimodal large language models leverage human gaze dynamics for online streaming video understanding across past reflection, present perception, and proactive future alerts, revealing a major capability gap between state-of-the-art MLLMs and human performance (0.535 vs. 0.827).

## Background & Motivation
Streaming video understanding has emerged as a foundational capability for embodied AI, robotics, and augmented reality (AR) glasses assistants. In real-world online interaction settings, models must process incoming frames sequentially and generate real-time inferences under strict causal temporal constraints without any access to future video frames. Although existing streaming benchmarks such as StreamingBench, OVO-Bench, and SVBench evaluate temporal memory and multi-turn conversational interaction, they almost exclusively evaluate passive comprehension over observed frames. More critically, they omit the primary perceptual cue driving real-world human decision-making: human eye gaze. Gaze serves as the most direct and reliable indicator of visual attention, cognitive load, and future behavioral intent, allowing humans to selectively filter environmental information and plan actions on the fly.

Incorporating eye gaze into streaming video understanding presents formidable spatio-temporal modeling and data engineering challenges. In natural first-person egocentric videos, constant head motions and camera jitter trigger dramatic background shifts, while raw eye-tracking streams are inherently noisy, exhibiting rapid saccadic leaps and micro-flicks. As a result, identifying what object the user is truly fixating on becomes an intricate spatio-temporal grounding problem. In an online streaming scenario where models must make sequential decisions based only on past and present frames, prior gaze-based benchmarks (such as GazeVQA and EgoGazeVQA) are inadequate because they either rely on static, short video clips or evaluate isolated per-frame gaze coordinates without preserving continuous scanpaths.

This paper tackles these challenges by formalizing foveal-perafoveal visual geometry and spatio-temporal stability criteria to transform noisy eye-tracking data into coherent scanpaths for streaming video evaluation. **Core idea: by combining spatial dispersion constraints, micro-saccade interruption tolerance, and color histogram scene-consistency filtering, StreamGaze extracts stable fixations and decouples foveal from peripheral visual fields, establishing the first all-time streaming benchmark spanning past reflection, present recognition, and proactive alert triggering.**

## Method

### Overall Architecture
StreamGaze develops a semi-automatic data construction pipeline that converts egocentric video streams and raw eye gaze trajectories into temporally grounded question-answering pairs. The overall pipeline takes an egocentric video sequence $\mathcal{V}=\{I_t\}_{t=1}^T$ and paired gaze trajectories $\mathcal{G}=\{(x_t, y_t)\}_{t=1}^T$ as inputs. The system first extracts a set of stable fixation intervals $\mathcal{F}$ using geometric pinhole projection, temporal dispersion constraints, and appearance consistency. Next, it decouples each frame into a $15^\circ$ circular field-of-view (FOV) patch and an out-of-FOV peripheral background region, utilizing visual prompts to guide an MLLM in extracting grounded object sets. These fixated objects are then organized into temporally ordered scanpaths. Finally, the scanpaths serve as the backbone to generate 10 diverse streaming QA tasks across past, present, and proactive timeframes, verified by human annotators.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    In["Egocentric Video & Raw Gaze Stream<br/>Input frames and 3D eye-tracking rays"] --> D1["Fixation Extraction & Stabilization<br/>Dispersion threshold + micro-saccade tolerance + HSV scene filtering"]
    D1 --> D2["Field-of-View Decoupling & Object Extraction<br/>15° circular FOV crop vs masked out-of-FOV background prompts"]
    D2 --> D3["Scanpath Construction & Streaming QA Generation<br/>Sequential attention transitions ➔ Past / Present / Proactive benchmark suite"]
    D3 --> Out["StreamGaze Benchmark Evaluation<br/>Temporal causal reasoning and proactive intervention assessment"]
```

### Key Designs

**1. Fixation Extraction and Stabilization: filtering saccades and camera transitions from raw gaze**

Raw egocentric gaze streams exhibit high-frequency jitter, micro-movements, and noise. Attempting to directly associate individual per-frame coordinates with semantic targets leads to severe visual misalignment. To address this, the pipeline extracts temporally and spatially stable fixation intervals $\mathcal{F}=\{f_i=(\bar{x}_i, \bar{y}_i, t_i^s, t_i^e)\}_{i=1}^N$. The extraction enforces three criteria: first, spatial stability requires all gaze points within an interval to stay within a normalized dispersion threshold $r_{\text{thresh}}$ around the centroid $(\bar{x}_i, \bar{y}_i)$; second, temporal stability requires the duration $t_i^e - t_i^s \ge \tau_{\text{dur}}$. To prevent physiological micro-saccades from prematurely splitting a genuine fixation, short spatial deviations lasting $\Delta t \le 200\text{ms}$ are treated as transient flicks and tolerated without terminating the episode. Finally, to eliminate abrupt camera view cuts or rapid head turns, consecutive frames within the candidate interval are evaluated using normalized Hue-Saturation histogram Pearson correlation, discarding segments where the minimum correlation $S_{\min} = \min \rho(H_t, H_{t+1})$ falls below $\tau_{\text{scene}} \approx 0.9$.

**2. Field-of-View Decoupling and Object Extraction: grounding attention vs peripheral context**

Disentangling what the user is attending to versus what is merely present in the scene background is essential for generating diagnostic distractors. Grounded in human visual perception literature, the foveal and perifoveal region covers approximately $5^\circ$ to $15^\circ$. StreamGaze computes the horizontal field of view (HFOV) from camera intrinsics and maps an angular radius of $r_{\text{deg}}=15^\circ$ to a pixel radius $\tau_{\text{fov}} = r_{\text{deg}} \times \frac{W_{\text{pixels}}}{\text{HFOV}_{\deg}}$. Each frame is thus partitioned into an in-FOV region $\mathcal{R}_{i, t}^{\text{fov}}$ and an out-of-FOV background region $\mathcal{R}_{i, t}^{\text{out}} = I_t \setminus \mathcal{R}_{i, t}^{\text{fov}}$. To extract objects reliably without cross-contamination, region-specific visual prompts guide InternVL-3.5-38B: for the in-FOV region, a circular crop centered at the fixation point is highlighted with a central red marker; for the out-of-FOV region, the central circular fixation area is occluded with a solid black disk. This masking forces the model to extract purely unattended background objects, creating disjoint candidate pools for fine-grained QA synthesis.

**3. Scanpath Construction and Streaming QA Generation: causal temporal reasoning and proactive alerting**

Extracted object sets across fixations are linked sequentially into a dynamic scanpath $\mathcal{S}=\{(\mathcal{O}_i^{\text{fov}}, \mathcal{O}_i^{\text{out}})\}_{i=1}^N$. StreamGaze formulates 10 benchmark tasks categorized into three causal temporal windows:
- **Past Tasks (Input history $[0, t_q]$)**: Non-Fixated Object Identification (NFI, identifying items visible in the background that were never fixated), Object Transition Prediction (OTP, predicting the next attended item based on current fixation), Gaze Sequence Matching (GSM, discriminating genuine 3-step fixation orderings from shuffled distractors), and Scene Recall (SR, recalling past background objects).
- **Present Tasks (Input sliding window $[t_q - 60\text{s}, t_q]$)**: Easy and Hard Object Identification (OI-E and OI-H, where OI-Hard draws distractors directly from out-of-FOV objects in the same frame), Object Attribute Recognition (OAR, determining color, material, or state), and Future Action Prediction (FAP, anticipating upcoming human actions based on recent fixation history).
- **Proactive Tasks (Online monitoring)**: Gaze-Triggered Alert (GTA, triggering an immediate alert when the user looks at a designated target) and Object Appearance Alert (OAA, proactively alerting when a specific object enters the peripheral field of view). Both tasks simulate streaming intervention using a multi-checkpoint evaluation protocol to measure precision and false-trigger suppression.

### A Worked Example
Consider an egocentric cooking scenario involving chopping an onion and retrieving condiments:
1. **Gaze Tracking & Stabilization**: An AR glasses wearer looks at an onion on a cutting board during $t \in [12.4\text{s}, 14.1\text{s}]$. The spatial dispersion algorithm stabilizes the coordinates, filters micro-flicks under 200 ms, verifies HSV histogram similarity (0.94), and confirms fixation $f_1$.
2. **Decoupling & Target Extraction**: A $15^\circ$ crop around the fixation point prompts InternVL-3.5 to identify $\mathcal{O}_1^{\text{fov}}=\{\text{half-cut red onion}\}$. Concurrently, the central masked frame extracts background objects $\mathcal{O}_1^{\text{out}}=\{\text{cutting board}, \text{soy sauce bottle}, \text{knife stand}\}$. The user then shifts gaze to the knife, registering $f_2$ and building scanpath $\mathcal{S}$.
3. **Causal Streaming Questions**:
    - Past (OTP): At $t=14.1\text{s}$, given video $[0, 14.1\text{s}]$, the model is asked "Which object will the user attend to next?" The correct option is "knife", with distractors sampled from global non-attended objects.
    - Present (OI-Hard): The model is asked "What is the user currently fixating on?" The answer is "red onion", while distractors are "soy sauce bottle" and "cutting board" from the same frame, testing whether the model truly follows the gaze prompt rather than picking the most prominent object.
    - Proactive (OAA): The model is tasked to monitor the "soy sauce bottle". When the user turns their head and the bottle enters the peripheral view at $t=25.0\text{s}$, the model must autonomously emit an alert ("Yes") without an explicit prompt, while remaining silent ("No") at $t<25.0\text{s}$.

### Loss & Training
While StreamGaze serves primarily as a zero-shot benchmark, the authors evaluate supervised adaptation to gauge whether gaze awareness can be acquired via fine-tuning. Using ViSpeak (built on Qwen2.5-Instruct, InternViT-300M, and a frozen VITA-1.5 audio encoder), the multimodal projector and LoRA parameters ($r=128$, $\alpha=256$) are fine-tuned with a learning rate of $1 \times 10^{-5}$ over 2 epochs. For proactive alert tasks, a negative-positive sampling strategy is employed: frames preceding the target's first fixation are supervised with empty responses to teach the model restraint and silence, while the exact trigger timestamp is supervised with a concise alert message (e.g., "You are now gazing at the screen"), teaching the model the precise boundary between passive observation and proactive intervention.

## Key Experimental Results

### Main Results
StreamGaze evaluates 14 baseline systems comprising human annotators, closed-source MLLMs, dedicated gaze models, general-purpose open-source MLLMs, and open-source streaming MLLMs. Accuracy is reported for past and present multiple-choice tasks, while proactive tasks report decision accuracy across multiple temporal checkpoints.

| Model Category | Method | Params | Frames / Rate | Past Tasks | Present Tasks | Proactive Tasks | Overall |
|---|---|---|---|---|---|---|---|
| **Human** | Human Oracle | - | Continuous | **0.800** | **0.880** | **0.773** | **0.827** |
| Closed-Source | GPT-4o | - | 16 | 0.541 | 0.606 | 0.373 | 0.535 |
| Closed-Source | Claude Sonnet 4 | - | 16 | 0.451 | 0.539 | 0.443 | 0.474 |
| Closed-Source | Claude Opus 4 | - | 16 | 0.348 | 0.412 | 0.478 | 0.399 |
| Gaze-Specific | AssistGaze | 26M | 32 | 0.257 | 0.222 | N/A | 0.223 |
| Open-Source | Qwen2.5-VL | 7B | Adaptive | 0.450 | 0.522 | 0.447 | 0.478 |
| Open-Source | InternVL-3.5 | 8B | Adaptive | 0.481 | 0.537 | 0.212 | 0.444 |
| Open-Source | EgoGPT | 7B | 32 | 0.479 | 0.491 | 0.222 | 0.436 |
| Open-Source | VITA 1.5 | 7B | 16 | 0.391 | 0.404 | 0.309 | 0.384 |
| Open-Source | MiniCPM-V | 8B | 32 | 0.364 | 0.374 | 0.348 | 0.365 |
| Open-Source | Kangaroo | 7B | 64 | 0.331 | 0.438 | 0.220 | 0.351 |
| Open Streaming | ViSpeak | 7B | 1 fps | 0.428 | 0.467 | 0.547 | 0.467 |
| Open Streaming | Dispider | 7B | 1 fps | 0.344 | 0.337 | 0.257 | 0.323 |
| Open Streaming | Flash-VStream | 7B | 1 fps | 0.252 | 0.190 | 0.330 | 0.243 |
| Open Streaming | VideoLLM-online | 8B | 2 fps | 0.000 | 0.004 | 0.396 | 0.080 |

*Note: Past aggregates NFI, OTP, SR, and GSM; Present aggregates OI-E, OI-H, OAR, and FAP; Proactive aggregates GTA and OAA.*

### Ablation Study

**Table 1: Counterfactual Gaze Signal Analysis (Qwen2.5-VL-7B)**  
Demonstrating whether gaze signals provide genuine grounding information rather than superficial visual bias.

| Configuration | OTP | OI (Hard) | FAP | OAA | Avg. Accuracy | Relative Change |
|---|---|---|---|---|---|---|
| w/o Gaze (No Gaze Input) | 0.432 | 0.479 | 0.457 | 0.250 | 0.405 | Baseline |
| w/ Gaze (True Gaze Prompting) | **0.471** | **0.530** | **0.540** | **0.276** | **0.454** | **+12.3%** |
| w/ Random Gaze (Noise Injected) | 0.281 | 0.383 | 0.395 | 0.121 | 0.295 | -27.2% |

**Table 2: Ablation of Reasoning Modalities on GPT-4o**  
Ablating the effects of Text CoT, Gaze estimation, and Visual bounding box reasoning.

| Text CoT | Gaze Reasoning | Visual Reasoning | NFI | SR | OI (Easy) | FAP | Avg. Accuracy |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| ✘ | ✘ | ✘ | 0.520 | 0.600 | 0.640 | 0.410 | 0.542 |
| ✔ | ✘ | ✘ | 0.100 | 0.620 | 0.680 | 0.470 | 0.467 |
| ✔ | ✔ | ✘ | 0.360 | 0.620 | **0.720** | 0.400 | 0.525 |
| ✔ | ✔ | ✔ | **0.440** | **0.660** | **0.720** | **0.440** | **0.565** |

### Key Findings
- **Substantial Human-Machine Performance Gap**: Human annotators achieve 0.827 average accuracy, while GPT-4o reaches only 0.535, followed by Qwen2.5-VL (0.478) and ViSpeak (0.467). The gap is most severe in dynamic gaze transition tracking (OTP: 0.449 vs. 0.889 human) and peripheral context recall (SR: 0.535 vs. 0.903 human), highlighting the difficulty models face in tracking attention evolution.
- **Static Gaze Models Collapse in Streaming Settings**: AssistGaze, despite being explicitly designed for eye-gaze VQA, drops to 0.223 overall accuracy. This confirms that lightweight models trained on static or trimmed video segments fail entirely to handle long-range causal streams.
- **Instruction Collapse in Streaming Dialogue Models**: Conversational streaming VideoLLMs (e.g., VideoLLM-online) score near 0.000 on past and present multiple-choice tasks because their training data biases them toward free-form chitchat (e.g., repeatedly outputting "You look at the camera") rather than following structured option-selection instructions. In contrast, frame-by-frame streaming models like ViSpeak excel at proactive triggering (GTA: 0.635).
- **Gaze is an Indispensable Causal Anchor**: As demonstrated in Table 1, adding true gaze provides substantial gains in future action prediction (+18.2%) and hard object identification (+10.6%). Conversely, supplying random gaze degrades overall performance to 0.295 (-27.2% below no-gaze), proving that models genuinely rely on gaze grounding rather than exploiting dataset artifacts.

## Highlights & Insights
- **From Passive QA to Proactive Assistance**: Whereas prior benchmarks evaluate reactive question-answering, StreamGaze benchmarks proactive, self-initiated alerts (GTA and OAA), establishing rigorous standards for when an intelligent assistant should act autonomously.
- **Physiologically Grounded Attention Decoupling**: By operationalizing the $15^\circ$ foveal-perafoveal boundary into visual prompts and masked peripheral backgrounds, the benchmark converts continuous, noisy gaze streams into discrete, high-signal semantic components that off-the-shelf MLLMs can process without custom architectures.
- **Tension Across Reasoning Chains**: The GPT-4o reasoning ablation shows that pure textual CoT can severely harm tasks like NFI (dropping from 0.520 to 0.100 due to over-reliance on language priors), whereas coupling text with explicit gaze coordinate estimation and visual grounding restores performance (0.565), showing the fragile interaction between reasoning modalities.

## Limitations & Future Work
- **Conservative Fixation Thresholding Discards Dynamic Movements**: To ensure annotation stability and avoid label noise, the pipeline applies strict fixation filters that eliminate 82.3% of smooth pursuit (SP) and 50.2% of vestibulo-ocular reflex (VOR) episodes, omitting dynamic tracking behaviors during rapid manipulation.
- **Invasive Visual Prompt Overlays**: Overlaying colored dots, circles, or heatmaps on video frames alters native pixel textures. Developing native streaming architectures capable of ingesting continuous gaze coordinates directly into cross-attention layers represents a more scalable path.
- **Inference Latency in Streaming Deployments**: Evaluating large 7B+ vision-language models at 1 fps on continuous streams incurs prohibitive computational and memory costs, necessitating more efficient streaming memory mechanisms for wearable AR form factors.

## Related Work & Insights
- **vs. GazeVQA & EgoGazeVQA**: Prior gaze benchmarks focus either on multi-camera industrial assembly or short trimmed clips with static per-frame gaze coordinates. StreamGaze provides the first streaming egocentric benchmark spanning hundreds of seconds with temporal scanpath dynamics across past, present, and proactive tasks.
- **vs. StreamingBench & OVO-Bench**: While established streaming benchmarks formulate causal online evaluation, they treat the camera wearer as a passive omnidirectional observer. StreamGaze introduces human visual attention dynamics, demonstrating that eye gaze is an essential signal for disambiguating user intention and driving proactive interventions.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First benchmark to integrate gaze dynamics and scanpaths into causal streaming video reasoning and proactive alerts.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates 14 baselines across closed-source, open-source, and streaming models, complemented by counterfactual gaze, prompting, and reasoning ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Precise mathematical formulations, thorough task taxonomy, and clear presentation of benchmark motivation.
- Value: ⭐⭐⭐⭐⭐ Sets a critical foundation for next-generation AR assistants, embodied agents, and human-aligned vision-language systems.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Enhancing Gaze Reasoning in Vision Foundation Models for Gaze Following](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/enhancing_gaze_reasoning_in_vision_foundation_models_for_gaze_following/)
- [\[CVPR 2026\] Streaming Video Crime Anticipation with Spatio-Temporal Causal Reasoning](../../CVPR2026/vlm_reasoning/streaming_video_crime_anticipation_with_spatio-temporal_causal_reasoning.md)
- [\[NeurIPS 2026\] MMOU: A Massive Multi-Task Omni Understanding and Reasoning Benchmark for Long and Complex Real-World Videos](mmou_a_massive_multi_task_omni_understanding_and_reasoning_benchmark_for_lo.md)
- [\[ACL 2026\] TemporalVLM: Video LLMs for Temporal Reasoning in Long Videos](../../ACL2026/vlm_reasoning/temporalvlm_video_llms_for_temporal_reasoning_in_long_videos.md)
- [\[CVPR 2026\] Learning Transferable Temporal Primitives for Video Reasoning via Synthetic Videos](../../CVPR2026/vlm_reasoning/learning_transferable_temporal_primitives_for_video_reasoning_via_synthetic_vide.md)

</div>

<!-- RELATED:END -->
