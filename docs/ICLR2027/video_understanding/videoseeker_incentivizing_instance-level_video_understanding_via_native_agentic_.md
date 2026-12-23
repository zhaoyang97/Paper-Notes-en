---
title: >-
  [Paper Note] VideoSeeker: Incentivizing Instance-level Video Understanding via Native Agentic Tool Invocation
description: >-
  [ICLR 2027][Video Understanding][Instance-level Video Understanding] VideoSeeker introduces a visual-prompted agentic video understanding paradigm with a 4-stage automated data pipeline and SFT+GRPO training, improving V2P-Bench by +13.7% over Qwen3-VL-8B.
tags:
  - ICLR 2027
  - Video Understanding
  - Instance-level Video Understanding
  - Visual Prompting
  - Agentic RL
date: 2026-12-19
content_hash: e7f2c7de1fb61abf
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/video_understanding/videoseeker_incentivizing_instance-level_video_understanding_via_native_agentic_/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/video_understanding/videoseeker_incentivizing_instance-level_video_understanding_via_native_agentic_/) for clean math rendering, diagrams, and cross-venue search.

# VideoSeeker: Incentivizing Instance-level Video Understanding via Native Agentic Tool Invocation

**Conference**: ICLR 2027  
**arXiv**: [2605.16079](https://arxiv.org/abs/2605.16079)  
**OpenReview**: [https://openreview.net/forum?id=Xe8kWl4hQD](https://openreview.net/forum?id=Xe8kWl4hQD)  
**Paper**: [Project Page](https://gaotiexinqu.github.io/VideoSeeker/)  
**Area**: Video Understanding  
**Keywords**: Instance-level Video Understanding, Visual Prompting, Native Tool Invocation, Agentic RL, GRPO  
**Web**: [https://en.papernotes.org/ICLR2027/video_understanding/videoseeker_incentivizing_instance-level_video_understanding_via_native_agentic_/](https://en.papernotes.org/ICLR2027/video_understanding/videoseeker_incentivizing_instance-level_video_understanding_via_native_agentic_/)  

## TL;DR
VideoSeeker introduces a native agentic tool-calling paradigm for visual-prompt-driven instance-level video understanding, combining a four-stage automated data synthesis pipeline with two-stage SFT and GRPO training to gain +13.7% over Qwen3-VL-8B on V2P-Bench (surpassing GPT-4o and Gemini-2.5-Pro) while transferring effectively to general long-video benchmarks.

## Background & Motivation
Large Vision-Language Models (LVLMs) have made rapid progress on video question answering and temporal grounding, with recent works such as Video-R1, VideoChat-R1, and VideoRFT applying reinforcement learning to strengthen temporal reasoning. Yet existing methods still center on holistic semantics and coarse-grained events, leaving two major gaps for instance-level video understanding. First, they decouple visual perception from language reasoning by relying on passive, single-pass uniform frame sampling and text-centric chain-of-thought, which easily misses fine-grained visual cues and triggers hallucinations in long videos. Second, they rely solely on text queries, forcing users to write verbose referring expressions in crowded multi-object scenes while still failing to specify exact spatial-temporal targets.

The core tension lies in bridging intuitive visual prompting with proactive multi-turn perception. Visual prompts (such as boxes, points, or masks) allow users to pinpoint target instances directly on video frames, but simply enabling tool-calling prompts on off-the-shelf open-source LVLMs actually degrades performance due to poor instruction following and erratic tool planning (e.g., Qwen3-VL-8B drops from 60.8 to 59.9 on V2P-Bench when Agent mode is turned on). At the same time, large-scale, high-quality visual-prompt video QA data is scarce and costly to annotate manually.

VideoSeeker tackles both the data bottleneck and policy internalization jointly by automating visual-prompt data construction and training the model to actively invoke perception tools. **Core idea: build a four-stage fully automated pipeline to synthesize diverse visual-prompt video QA data, and use cold-start SFT followed by three-component reward agentic GRPO to internalize a dual-tool active perception loop (`view_visual_prompt` + `crop_video`) into the LVLM.**

## Method

### Overall Architecture
Given an arbitrary-length video, a visual prompt frame, and a query, VideoSeeker aims to bind the visual prompt to the exact target instance and reason over its temporal dynamics to produce a grounded answer. The pipeline connects three stages end to end: a four-stage automated data synthesis pipeline converts raw video QA into 40.9k visual-prompt QA samples without manual annotation; a two-stage training strategy (cold-start SFT on rejection-sampled trajectories followed by agentic GRPO) internalizes native tool use into Qwen3-VL backbones; and at inference time, the policy executes a multi-turn active perception loop of global browsing, local temporal zooming, and evidence-based reasoning until emitting the final answer.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Raw Video QA Data<br/>LLaVA-Video-178K"] --> B["Four-Stage Visual-Prompt Data Synthesis<br/>Filter→Verify→SAM3 Mask→8-Type Render"]
    B --> C["Cold-Start SFT & Three-Reward GRPO<br/>34.2k SFT Trajectories → 4.1k OE GRPO"]
    C --> D["Dual-Tool Native Active Perception Loop<br/>view_visual_prompt + crop_video"]
    D -->|"<tool_call> gather evidence"| D
    D -->|"<answer> terminate"| E["Grounded Instance-Level Answer"]
```

### Key Designs

**1. Four-Stage Visual-Prompt Data Synthesis: converting generic video QA into instance-level visual-prompt data without manual annotation**

Running heavy video models over every raw QA pair is computationally wasteful, while unverified text-to-visual conversions frequently produce ambiguous multi-object questions. Starting from 147,245 raw video QA pairs in LLaVA-Video-178K, VideoSeeker uses a coarse-to-fine four-stage automated pipeline to filter, verify, segment, and render visual prompts at scale.

In Stage 1, GPT-4o performs low-cost text-only pre-screening to discard questions unsuitable for visual prompting (e.g., cinematography, background descriptions, counting, and abstract queries), retaining 44.5% (65,594 samples). In Stage 2, Gemini-3.1-Pro jointly inspects each video and QA pair through a five-step reasoning chain—target extraction, uniqueness verification, unique semantic tag generation for SAM3, temporal window localization, and rewriting the query with a unified `<vp>` placeholder—retaining 32.9% (48,457 samples). In Stage 3, SAM3 runs text-driven video segmentation at 1 FPS using the semantic tag to produce pixel-level masks (retaining 27.9%, 41,083 samples). In Stage 4, eight visual prompt types (rectangle, mask contour, ellipse, triangle, scribble, point, arrow, and set-of-mark) are uniformly sampled and rendered onto frames, and an LLM replaces `<vp>` with natural language referring to the rendered prompt, yielding 40,929 training samples (27.8%). Keeping `<vp>` as a unified intermediate placeholder allows new prompt formats to be swapped in without altering downstream interfaces.

**2. Cold-Start SFT & Three-Reward GRPO: internalizing native tool use while curbing redundant calls and reward hacking**

Base VLMs exhibit high tool-calling error rates in zero-shot agentic settings, whereas naive RL on multiple-choice questions collapses into random-guessing reward hacking. VideoSeeker therefore adopts a two-stage training recipe. First, a homogeneous teacher (Qwen3-VL-235B-A22B-Thinking) interacts with the video environment under rejection sampling, and a rule-based filter retains 34.2k correct multi-turn trajectories for cold-start SFT; pass-k filtering then selects 4.1k informative samples for RL.

Cold-start SFT establishes multi-turn tool formatting and multi-scale perception habits. In the second stage, GRPO optimizes open-ended (OE) multi-turn trajectories using a weighted sum of answer accuracy, format compliance, and tool parsimony:

$$R^{(k)} = \alpha \cdot R_{acc}^{(k)} + \beta \cdot R_{format}^{(k)} + \gamma \cdot R_{par}^{(k)}$$

Here $R_{acc}^{(k)} \in \{1, 0.5, 0\}$ is scored by Qwen3-VL-235B-A22B-Instruct as an LLM judge evaluating semantic consistency against the ground truth, $R_{format}^{(k)} \in \{0, 1\}$ checks strict adherence to the `<tool_call>` and `<answer>` schema, and the parsimony reward penalizes total tool invocations $N^{(k)}$ linearly:

$$R_{par}^{(k)} = \max\{0,\; 1 - \lambda \cdot N^{(k)}\}$$

Using open-ended LLM judging prevents multiple-choice guessing shortcuts, while $R_{par}$ incentivizes the agent to call tools only when additional visual evidence is genuinely needed, balancing accuracy with inference latency.

**3. Dual-Tool Native Active Perception Loop: replacing passive uniform sampling with cognitive anchoring and local temporal zoom**

Single-pass uniform sampling compresses long videos upfront, obscuring brief instance appearances and allowing the model to drift away from the target's appearance during long reasoning chains. VideoSeeker equips the policy with two complementary native perception tools: `view_visual_prompt` retrieves the decoded visual prompt frame on demand to maintain a persistent cognitive anchor of the target instance, and `crop_video` extracts a temporal clip over requested timestamps $(\tau_s, \tau_e)$ for fine-grained local inspection that strips away irrelevant segments.

During inference, the model receives initially encoded timestamped frames, the query, and tool specifications, then iterates for up to $T_{\max}=5$ rounds. Whenever the model emits a `<tool_call>` block, the environment executes the requested tool(s) and appends the returned visual observations to the message context; once sufficient evidence is gathered and an `<answer>` block is emitted, the rollout terminates. This native "active perception → local zoom → evidence-based reasoning" cycle mirrors human global-to-local video reading without relying on an external retriever.

### A Worked Example
For an instance-level query such as asking what the visually prompted person does during their second appearance, VideoSeeker first scans the uniformly sampled timestamped overview frames and emits a `<tool_call>` to `view_visual_prompt` in Round 1 to lock onto the person's visual attributes. After estimating the candidate interval for the second appearance, it invokes `crop_video(path, tau_s, tau_e)` in Round 2 to inspect that narrow window densely, confirms the action, and outputs the final response inside `<answer>`. Conversely, when a question can be resolved directly from the prompt frame alone (as in Appendix F, Case Study 2), the parsimony-regularized policy invokes only `view_visual_prompt` and answers immediately without unnecessary video cropping.

### Loss & Training
- **Cold-Start SFT**: Trained with standard autoregressive cross-entropy via LLaMA-Factory on 34.2k rejection-sampled trajectories for 1 epoch. The vision tower is frozen while the multimodal projector and LLM are full-parameter fine-tuned (`lr=1e-5`, cosine schedule, warmup 0.1, cutoff length 16,384, 1.0 FPS, max 256 frames, max single-frame pixels 112,896).
- **Agentic GRPO**: Trained via verl on 4.1k pass-k filtered samples for 1 epoch with group rollout size $G=8$, max tool rounds $T_{\max}=5$, `lr=1e-6`, KL coefficient `0.001`, entropy coefficient `0.0`, train batch size 32, mini-batch size 8, and reward weights $\alpha=0.8, \beta=0.15, \gamma=0.05$. All runs use 8 NVIDIA H800 GPUs and temperature 0 at evaluation.

## Key Experimental Results

### Main Results
Comparison on the instance-level V2P-Bench (average across 12 dimensions) and three general video understanding benchmarks (the Agent column indicates whether native tool calling is enabled):

| Model | Agent | V2P-Bench Avg. | Video-MME | LongVideoBench | LongVT | General Avg. |
|-------|-------|----------------|-----------|----------------|--------|--------------|
| GPT-4o | ✗ | 65.4 | 77.2 | 81.3 | 17.4 | 58.6 |
| Gemini-2.5-Pro | ✗ | 69.8 | 84.8 | - | - | - |
| InternVL3-8B | ✗ | 61.7 | - | - | - | - |
| LLaVA-Video-72B | ✗ | 58.6 | - | - | - | - |
| LongVT-7B | ✗ | - | 66.1 | - | 31.0 | - |
| Qwen3-VL-4B | ✗ | 59.2 | 65.3 | 62.6 | 38.5 | 55.5 |
| Qwen3-VL-4B | ✓ | 57.6 | 61.5 | 50.4 | 36.9 | 49.6 |
| **VideoSeeker-4B** | ✓ | **70.6** (+11.4) | **66.1** (+0.8) | **64.2** (+1.6) | **45.7** (+7.2) | **58.7** (+3.2) |
| Qwen3-VL-8B | ✗ | 60.8 | 67.4 | 64.6 | 39.4 | 57.1 |
| Qwen3-VL-8B | ✓ | 59.9 | 58.3 | 42.9 | 11.7 | 37.6 |
| **VideoSeeker-8B** | ✓ | **74.5** (+13.7) | **68.1** (+0.7) | **66.5** (+1.9) | **46.5** (+7.1) | **60.4** (+3.3) |

### Ablation Study
Ablations on V2P-Bench with the Qwen3-VL-8B backbone across tools, training stages, reward components, and RL data format:

| Dimension | Config | V2P-Bench Avg. | Note |
|-----------|--------|----------------|------|
| Baseline | Qwen3-VL-8B (no tools) | 60.8 | Base model without tool calling |
| Tools | `view_visual_prompt` only | 69.4 | +8.6; visual cognitive anchoring contributes most |
| Tools | `crop_video` only | 63.7 | +2.9; local temporal zooming helps |
| Tools | Both tools (full model) | **74.5** | +13.7; synergistic gain exceeds sum of parts |
| Stages | SFT only | 70.4 | +9.6; establishes reliable tool-calling behavior |
| Stages | Zero-shot RL (Single Turn) | 62.6 | +1.8; marginal gain without interaction |
| Stages | Zero-shot RL (Agentic) | 65.9 | +5.1; +3.3 higher than single-turn RL |
| Stages | SFT + Agentic RL (full model) | **74.5** | Two-stage cascade achieves best performance |
| Rewards | $R_{acc}$ only | 65.4 | Unconstrained output format hurts stability |
| Rewards | $R_{acc} + R_{format}$ | 73.1 | Format reward adds a major +7.7 jump |
| Rewards | $R_{acc} + R_{par}$ | 68.7 | Parsimony helps but still needs format reward |
| Rewards | Full three-component reward | **74.5** | All three rewards complement each other |
| RL Format | RL on Multiple-Choice (MC) | 43.8 | Drops 26.6 below SFT (70.4) due to reward hacking |
| RL Format | RL on Open-Ended (OE) | **74.5** | LLM-judged OE training prevents guessing collapse |

### Key Findings
- **Synergistic dual-tool gains vs. zero-shot degradation**: Simply turning on Agent mode on untrained Qwen3-VL-8B drops V2P-Bench to 59.9 and general benchmarks to 37.6. Once internalized, `view_visual_prompt` (+8.6) and `crop_video` (+2.9) combine for a +13.7 gain, confirming that anchoring instance appearance and zooming into temporal intervals are strongly complementary.
- **Heterogeneous distillation paradox**: Distilling Qwen3-VL-8B from a stronger heterogeneous teacher (Gemini-3.1-Pro, 83.8% on the rejection-sampled set) yields only 64.7% on V2P-Bench (-19.1% gap), whereas distilling from a homogeneous teacher (Qwen3-VL-235B-A22B-Thinking, 78.4%) yields 70.4% (-8.0% gap). Alignment in reasoning and tool-use patterns outweighs raw teacher accuracy.
- **Compositional transfer to general long-video reasoning**: Despite training exclusively on instance-level visual-prompt data, VideoSeeker-4B and 8B improve general video benchmarks by +3.2% and +3.3% on average, with the largest gains on needle-in-a-haystack long-video QA in LongVT (+7.2% and +7.1%).
- **Format compliance and open-ended judging are decisive for RL**: Removing $R_{format}$ drops accuracy from 74.5 to 68.7, and switching RL to multiple-choice data causes catastrophic reward hacking (43.8). Meanwhile, $R_{par}$ trims redundant tool calls and verbose reasoning chains, reducing inference latency.

## Highlights & Insights
- **Unified `<vp>` placeholder decoupling semantics from prompt rendering**: Rewriting queries around a generic `<vp>` token during video verification before uniformly sampling eight visual prompt types cleanly prevents overfitting to a single prompt geometry and makes adding new prompt styles trivial.
- **Empirical proof of the heterogeneous distillation paradox and MC reward hacking**: The paper provides crisp controlled evidence that homogeneous teachers transfer agentic trajectories far better than stronger heterogeneous teachers, and that open-ended LLM judges are essential to stop RL from exploiting multiple-choice guessing—both directly reusable lessons for agentic VLM post-training.
- **Treating the visual prompt itself as an on-demand tool**: Rather than injecting the prompt frame only once at the beginning of a long context, exposing `view_visual_prompt` as a callable tool lets the model re-check target appearance whenever needed; this pattern transfers naturally to multi-object tracking, embodied navigation, and cross-page document verification.

## Limitations & Future Work
- **Source dataset bias**: As noted in Appendix D, the data pipeline relies exclusively on LLaVA-Video-178K (72.1% YouTube, only 0.4% Ego4D), inheriting its domain skew and leaving egocentric or specialized domains under-represented.
- **Heavy reliance on proprietary models and strict filtering in data synthesis**: While inference uses compact 4B/8B open models, dataset construction depends on GPT-4o, Gemini-3.1-Pro, and SAM3, and explicitly filters out counting and multi-target ambiguous queries, limiting coverage of crowd counting and multi-instance interaction reasoning.
- **Minimal tool space**: The current toolbox includes only whole-frame prompt viewing and temporal cropping without spatial zoom-in cropping or dedicated multi-object tracking tools; expanding to joint spatiotemporal tools and multi-instance prompts is a natural next step.

## Related Work & Insights
- **vs LongVT / VITAL**: Both enable native temporal retrieval or visual toolboxes for long-video reasoning, but target holistic video semantics with text-only queries; VideoSeeker extends native tool calling to visual-prompted instance-level understanding with `view_visual_prompt` anchoring and an automated visual-prompt data pipeline.
- **vs Video-R1 / VideoChat-R1 / VideoRFT**: These RL-based video models strengthen text-centric CoT and temporal grounding over passively sampled frames; VideoSeeker moves visual evidence acquisition into the RL action space itself, substantially outperforming them on fine-grained long-video localization (VideoSeeker-8B 46.5 vs. Video-R1-7B 27.9 on LongVT).
- **vs DeepEyes / Pixel Reasoner**: Prior "thinking with images" works incentivize pixel-space tool calling on static images; VideoSeeker generalizes this agentic paradigm to temporal instance tracking in videos and uncovers key post-training principles around homogeneous distillation and open-ended RL rewards.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Combines visual-prompted instance-level video understanding with native dual-tool agentic RL and a complete automated synthesis pipeline.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across instance-level and three general long-video benchmarks, backed by ablations on tools, stages, rewards, data scale, distillation paradox, and reward hacking.
- Writing Quality: ⭐⭐⭐⭐☆ Clear motivation, clean method presentation, and insightful analyses, though the parsimony penalty coefficient $\lambda$ is omitted and several details live in the appendix.
- Value: ⭐⭐⭐⭐⭐ Compact 4B/8B open models surpass proprietary flagships on V2P-Bench and transfer to general long-video QA, with highly reusable insights on homogeneous distillation and open-ended agentic RL.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] VideoNSA: Native Sparse Attention Scales Video Understanding](../../ICLR2026/video_understanding/videonsa_native_sparse_attention_scales_video_understanding.md)
- [\[NeurIPS 2025\] INST-IT: Boosting Instance Understanding via Explicit Visual Prompt Instruction Tuning](../../NeurIPS2025/video_understanding/inst-it_boosting_instance_understanding_via_explicit_visual_prompt_instruction_t.md)
- [\[CVPR 2026\] META: Meta Evolution of Tool Trajectory Adaptation for Long-Video Understanding](../../CVPR2026/video_understanding/meta_meta_evolution_of_tool_trajectory_adaptation_for_long-video_understanding.md)
- [\[CVPR 2026\] LensWalk: Agentic Video Understanding by Planning How You See in Videos](../../CVPR2026/video_understanding/lenswalk_agentic_video_understanding_by_planning_how_you_see_in_videos.md)
- [\[ICML 2026\] VideoTemp-o3: Harmonizing Temporal Grounding and Video Understanding in Agentic Thinking](../../ICML2026/video_understanding/videotemp-o3_harmonizing_temporal_grounding_and_video_understanding_in_agentic_t.md)

</div>

<!-- RELATED:END -->
