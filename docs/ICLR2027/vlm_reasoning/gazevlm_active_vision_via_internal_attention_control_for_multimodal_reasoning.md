---
title: >-
  [Paper Note] GazeVLM: Active Vision via Internal Attention Control for Multimodal Reasoning
description: >-
  [ICLR 2027][VLM Reasoning][Active Vision] GazeVLM internalizes top-down spatial attention control into standard 4B VLMs via training-time attention suppression biases and GRPO, boosting HRBench-4k/8k by ~4 points while using ~5x fewer output tokens than zoom-in agents.
tags:
  - ICLR 2027
  - VLM Reasoning
  - Active Vision
  - Attention Control
  - Multimodal Reasoning
lang: en
date: 2026-12-19
content_hash: 5614444ef3356fe9
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/vlm_reasoning/gazevlm_active_vision_via_internal_attention_control_for_multimodal_reasoning/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/vlm_reasoning/gazevlm_active_vision_via_internal_attention_control_for_multimodal_reasoning/) for clean math rendering, diagrams, and cross-venue search.

# GazeVLM: Active Vision via Internal Attention Control for Multimodal Reasoning

**Conference**: ICLR 2027  
**arXiv**: [2605.07817](https://arxiv.org/abs/2605.07817)  
**OpenReview**: [https://openreview.net/forum?id=Mmqyvcl3j5](https://openreview.net/forum?id=Mmqyvcl3j5)  
**Area**: VLM Reasoning  
**Keywords**: active vision, internal attention control, multimodal reasoning, high-resolution VQA, GRPO  
**Web**: [https://en.papernotes.org/ICLR2027/vlm_reasoning/gazevlm_active_vision_via_internal_attention_control_for_multimodal_reasoning/](https://en.papernotes.org/ICLR2027/vlm_reasoning/gazevlm_active_vision_via_internal_attention_control_for_multimodal_reasoning/)  

## TL;DR
GazeVLM trains standard vision-language models (VLMs) to emit `<LOOK>` bounding-box actions paired with a training-time-only Gaussian attention suppression bias via SFT and GRPO, internalizing top-down spatial focus into the weights so the unmodified forward pass lifts 4B backbones by ~4 points on HRBench-4k/8k while using ~5x fewer output tokens than 7B zoom-in agents.

## Background & Motivation
Although vision-language models (VLMs) augmented with chain-of-thought (CoT) prompting have advanced multimodal reasoning, they still process visual evidence passively. An image is encoded once into a static sequence of visual tokens, and as autoregressive reasoning chains lengthen, newly generated text tokens progressively dominate causal self-attention while the original visual features are underweighted. Models consequently over-rely on linguistic priors, hallucinating objects or logical steps detached from the actual scene.

Existing remedies largely preserve this passive perception bottleneck. Grounded reasoning approaches (such as Kosmos-2, Ferret, and Argus) require models to output bounding-box coordinates alongside textual claims, but this creates only a superficial textual link without altering how the decoder attends to pre-encoded visual tokens during generation. External zoom-in and visual search agents (such as V*, Pixel-Reasoner, Ground-R1, and DeepEyes) instead crop and re-encode image patches at each step; while helpful for local detail, they append up to roughly a thousand extra visual tokens to the context window and fragment the image into isolated snapshots lacking cohesive global positioning.

Human visual cognition resolves complex queries neither by statically accumulating pixels nor by cropping out the scene, but through active vision: a meta-cognitive control loop that maintains global peripheral awareness, plans where to look next, routes foveal focus to task-relevant details while suppressing background distractors, and returns to the global view. **Core idea: equip a standard VLM with self-generated `<LOOK>` bounding-box actions paired with a continuous Gaussian attention suppression bias used strictly as a training-time teaching signal (via SFT and GRPO), then disable the bias at deployment so the unmodified forward pass autonomously shifts its own spatial attention between global context and local details without external cropping tools or extra visual tokens.**

## Method

### Overall Architecture
GazeVLM leaves the standard VLM architecture (vision encoder, projector, and LLM decoder, such as Qwen3-VL) completely unchanged and encodes the input image only once. During reasoning, the model alternates between `<THINK>` blocks for global planning and `<LOOK>` actions for localized inspection until emitting `<ANSWER>`. During training, each `<LOOK>` block activates a continuous spatial suppression bias on the decoder's attention logits to dampen visual tokens outside the gazed regions, and releases the bias at `</LOOK>` to restore the global view. After two-stage SFT and GRPO training, the external bias is switched off at deployment ($\beta \equiv 0$), and the model steers its own attention through the unmodified backbone forward pass.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Image + Question<br/>Vision encoder extracts fixed visual tokens once"] --> B["Structured Gaze Action Interface<br/>Interleave &lt;THINK&gt; and &lt;LOOK bbox&gt; blocks"]
    B -->|"Training: enter &lt;LOOK&gt; block"| C["Training-Time Gaussian Attention Suppression Bias<br/>Dampen outside tokens by distance to box<br/>Accumulate via max; release at &lt;/LOOK&gt;"]
    C -->|"Guides policy learning"| D["Two-Stage Internalization<br/>Curated-Trace SFT + Geometrically Grounded GRPO"]
    D -->|"Internalized into weights; disable bias (β=0)"| E["Deployment: Unmodified Forward Pass<br/>Self-directed attention routing to &lt;ANSWER&gt;"]
```

### Key Designs

**1. Structured Gaze Action Interface: Separating global planning from localized inspection in native text generation**

To give a VLM meta-cognitive control over where to attend without introducing external cropping tools or auxiliary encoders, GazeVLM defines a lightweight tag grammar over the standard vocabulary. The model plans and integrates evidence inside `<THINK>...</THINK>`, invokes localized visual inspection via `<LOOK at="[target]" bbox=[x1, y1, x2, y2]> [observation] </LOOK>`, and terminates with `<ANSWER>...</ANSWER>`. This explicitly separates finding targets globally from reading fine-grained local details, while reusing the single pre-encoded set of visual tokens throughout the entire trace.

**2. Training-Time Gaussian Attention Suppression Bias: Spatial focus as a teaching signal rather than an inference-time hook**

Emitting bounding-box coordinates in text alone does not compel the decoder to concentrate attention on those coordinates. GazeVLM assigns each visual token its normalized 2D patch coordinate $p_i=(c_i,r_i)\in[0,1]^2$; when a `<LOOK>` block specifies box $b=[x_1,y_1,x_2,y_2]$ during training, the Euclidean distance from $p_i$ to the box boundary is computed as $D(p_i,b)=\sqrt{\max(x_1-c_i,c_i-x_2,0)^2+\max(y_1-r_i,r_i-y_2,0)^2}$, defining a plateau-shaped suppression bias:

$$\beta_i(b) = -\alpha_s \frac{D^2(p_i, b)}{2\sigma^2}$$

where $\alpha_s=4$ sets suppression strength and $\sigma=0.25$ controls spatial falloff. Tokens inside the box incur zero penalty, whereas tokens outside are dampened exponentially with squared distance. For multi-object comparison queries, GazeVLM accumulates evidence across a sequence of gazed boxes $B=\{b_1,\dots,b_K\}$ by taking the element-wise maximum $\beta_i(B)=\max_{b\in B}\beta_i(b)$, keeping all previously inspected regions active; emitting `</LOOK>` immediately releases the bias to restore full global access. The bias is added across all decoder layers and heads exclusively to text-to-vision attention logits:

$$\tilde{s}(q_t, k_i) = s(q_t, k_i) + \mathbf{1}_{\text{text}}(q_t)\cdot \beta_i(B_t)$$

Isolating the bias to text queries preserves global visual-to-visual representations while steering language generation onto the targeted region. Crucially, deployment sets $\beta \equiv 0$, reducing attention to the base VLM's unmodified forward pass: the bias acts purely as a training-time teaching signal and regularizer that teaches the model weights to route attention autonomously when `<LOOK>` coordinates are generated.

**3. Two-Stage Internalization: Curated-Trace SFT and Geometrically Grounded GRPO**

Behavioral cloning via SFT alone teaches syntactic formatting but does not instill effective active vision (SFT with or without the bias performs comparably), whereas RL from scratch lacks structured navigation priors. GazeVLM therefore pairs warm-start SFT with GRPO. Training data is curated from GQA, ChartQA, PlotQA, and InfoVQA: Qwen3-VL-235B-A22B first removes questions solvable in one shot as well as ambiguous or multi-answer GQA queries, then synthesizes 10 candidate traces per query under a "No Oracle" rule forcing sequential discovery. Two filters retain 11,080 trajectories for SFT: (a) structural validity and answer correctness, scoring traces to favor 2–3 distinct `<LOOK>` actions while penalizing verbose traces with more than 5 looks; and (b) a spatial grounding check that overlays each predicted box on the image and asks the expert model to verify or refine the coordinates if the description does not match.

Before RL, the SFT model runs 8 rollouts per training sample to filter out near-100% easy and 0% impossible items, yielding a calibrated set of 4,453 prompts. GRPO then samples $G=8$ completions per prompt with the suppression bias active and optimizes a six-term composite reward:

$$R(c) = R_{\text{correct}}(c) + R_{\text{format}}(c) + R_{\text{bbox}}(c) + R_{\text{overlap}}(c) + R_{\text{excess}}(c) + R_{\text{len}}(c)$$

The correctness term $R_{\text{correct}}$ couples answer accuracy with a valid-gaze indicator $\mathbf{1}_{\text{gaze}}(c)$ (at least one `<LOOK>` block with box area in $[0.005,0.95]$ and a non-empty observation): $+1.5$ for correct with gaze, $+0.7$ for correct without gaze, $-0.2$ for incorrect with gaze, $-0.5$ for incorrect without gaze, and $-1.0$ if `<ANSWER>` is missing, discouraging ungrounded guessing. Additional terms reward strict formatting ($R_{\text{format}}=0.15$) and geometrically valid boxes ($R_{\text{bbox}}=0.10\times N_{\text{valid}}/N_L$), while penalizing redundant overlapping boxes ($R_{\text{overlap}}=-0.15\times\overline{\text{IoU}}$), excessive looping ($R_{\text{excess}}=-0.15$ for $N_L\ge 11$), and verbosity beyond 500 words ($R_{\text{len}}$), driving concise and goal-directed foveal fixations.

### Loss & Training
GazeVLM is trained primarily on `Qwen3-VL-4B-Instruct` (and verified on `Qwen3.5-4B-Think`) using LoRA ($r=64$, $\alpha=256$, $\text{dropout}=0.05$) applied to all linear projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`). SFT minimizes standard cross-entropy loss with the suppression bias active for 3 epochs at learning rate $1\times 10^{-5}$ on 11,080 traces. GRPO runs for 1 epoch at learning rate $5\times 10^{-6}$ with $G=8$ rollouts per prompt on 4,453 samples against the frozen SFT reference policy $\pi_{\text{ref}}$, linearly decaying the KL penalty $\beta$ from $0.04$ to $0.01$ over the first 50% of steps. Suppression hyperparameters are fixed at $\alpha_s=4$ and $\sigma=0.25$, and all runs use $8\times\text{A100-80GB}$ GPUs. Evaluation uses greedy decoding judged by `gpt-oss-120b` (validated against exact string matching on 1,600 HRBench predictions with 99.8% agreement).

## Key Experimental Results

### Main Results
Main comparison across chart/math reasoning, general vision-centric reasoning, and high-resolution benchmarks (all GazeVLM numbers are evaluated with the external suppression bias **disabled**, i.e., unmodified forward pass):

| Method | ChartQA | MathVista | MMBench | MMStar | CV-Bench | HRBench-4k | HRBench-8k |
|--------|---------|-----------|---------|--------|----------|------------|------------|
| OpenAI-o1 (closed) | - | 73.9 | - | - | - | - | - |
| GPT-4o (closed) | - | - | - | - | 66.0 | 59.0 | 55.5 |
| Qwen2.5-VL-7B | 83.3 | 67.9 | 83.8 | 57.9 | 73.7 | 68.5 | 59.5 |
| Pixel-Reasoner-7B (RL zoom) | - | - | - | - | - | 74.0 | 66.9 |
| Ground-R1-7B (RL zoom) | - | - | - | - | - | 75.0 | 71.1 |
| DeepEyes (RL zoom) | - | 70.1 | - | - | - | 75.1 | 72.6 |
| Qwen3-VL-4B (base) | 83.2 | 71.7 | 87.7 | 67.3 | 83.4 | 79.5 | 73.6 |
| GazeVLM (w/o gaze bias) | 85.5 | 68.1 | 88.7 | 67.1 | 84.5 | 79.0 | 74.4 |
| **GazeVLM (Ours, Qwen3-VL-4B)** | **85.8** | **73.3** | **89.2** | **69.0** | **85.4** | **83.4** | **78.0** |
| $\Delta$ (vs. Qwen3-VL-4B) | +2.6 | +1.6 | +1.5 | +1.7 | +2.0 | +3.9 | +4.4 |
| Qwen3.5-4B-Think (base) | 83.1 | 68.8 | 88.0 | 65.4 | 84.5 | 83.0 | 78.4 |
| **GazeVLM-Qwen3.5 (Ours)** | **85.8** | **77.4** | **90.0** | **71.2** | **86.2** | **86.9** | **82.1** |
| $\Delta$ (vs. Qwen3.5-4B-Think) | +2.7 | +8.6 | +2.0 | +5.8 | +1.7 | +3.9 | +3.7 |

### Ablation Study
**Table 1: Effect of training stage (SFT vs. GRPO) and training-time gaze bias (all evaluated with bias off)**

| Config | Train w/ Gaze Bias | MathVista | MMStar | ChartQA | HRBench-4k | HRBench-8k |
|--------|--------------------|-----------|--------|---------|------------|------------|
| Qwen3-VL-4B (base) | ✗ | 71.7 | 67.3 | 83.2 | 79.5 | 73.6 |
| SFT only | ✗ | 68.7 | 65.9 | 83.7 | 79.8 | 76.0 |
| SFT only | ✓ | 68.4 | 65.7 | 83.8 | 80.0 | 73.5 |
| SFT + GRPO (passive grounding) | ✗ | 68.1 | 67.1 | 85.5 | 79.0 | 74.4 |
| **SFT + GRPO (full GazeVLM)** | ✓ | **73.3** | **69.0** | **85.8** | **83.4** | **78.0** |

**Table 2: Computational efficiency and visual routing vs. external cropping (DeepEyes) on HRBench-4k / 8k**

| Method | 4k Tokens/Trace ↓ | 4k Calls/Trace ↓ | 4k Acc. ↑ | 8k Tokens/Trace ↓ | 8k Calls/Trace ↓ | 8k Acc. ↑ |
|--------|-------------------|------------------|-----------|-------------------|------------------|-----------|
| Qwen3-VL-4B-Instruct | 113.5 | 0.0 | 79.5 | 125.2 | 0.0 | 73.6 |
| DeepEyes (external ZOOM) | 1325.0 | 1.81 | 75.1 | 1268.0 | 1.71 | 72.6 |
| **GazeVLM (internal `<LOOK>`)** | **265.9** | **1.19** | **83.4** | **292.9** | **1.19** | **78.0** |
| Gain vs. DeepEyes | 4.98× fewer | 1.52× fewer | +8.3% | 4.33× fewer | 1.43× fewer | +5.4% |

### Key Findings
- **Gains stem from the synergy of GRPO and the gaze bias, not data curation alone**: Against the computationally matched passive grounding baseline `GazeVLM (w/o gaze bias)`—which shares the exact same teacher traces, prompts, box supervision, and GRPO reward—adding the training-time bias yields +5.2 on MathVista, +4.4 on HRBench-4k, and +3.6 on HRBench-8k. After SFT alone, however, training with the bias gives no advantage, showing that GRPO is what transforms syntactic imitation into genuine spatial attention routing.
- **The teaching signal is internalized and works best when turned off at inference**: On 200 HRBench samples, the IoU between the top-$k$ attended visual tokens and the $k$ tokens inside the emitted `<LOOK>` box jumps from $0.130\pm 0.009$ (base model fed the same traces) to $0.360\pm 0.018$ for GazeVLM with the bias off; artificially re-enabling the bias at inference raises IoU only modestly to $0.440\pm 0.018$ while slightly hurting accuracy (69.4 vs. 73.3 on MathVista; 82.5 vs. 83.4 on HRBench-4k; 76.5 vs. 78.0 on HRBench-8k).
- **`<LOOK>` blocks causally drive fine-detail extraction**: Disallowing `<LOOK>` blocks at inference (while still permitting `<THINK>` and `<ANSWER>`) drops accuracy on a 200-sample HRBench subset from 82.0 to 76.0 on HRBench-4k (-6.0) and from 76.0 to 71.0 on HRBench-8k (-5.0), with added errors concentrated in missed fine visual details.
- **Substantial efficiency advantage over zoom-in agents**: Because GazeVLM encodes each image once without appending re-encoded patch tokens, it generates $4.33\times\text{–}4.98\times$ fewer output tokens and invokes fewer visual actions (1.19 vs. 1.71–1.81) than DeepEyes, while outperforming 7B zoom-in agents by 5–12 points using a 4B backbone.

## Highlights & Insights
- **Training-time attention bias as a removable scaffold**: Treating logit suppression strictly as a training signal and disabling it at deployment avoids custom inference kernels or runtime coordinate parsing while proving that standard VLM weights can internalize top-down spatial routing.
- **Clean global-local-global mechanics**: Restricting modulation to text-to-vision queries via $\mathbf{1}_{\text{text}}(q_t)$ protects global visual representations, while max-pooling biases across accumulated boxes and releasing them at `</LOOK>` mirrors multi-region human scanpaths without bloating the context window.
- **Transferable meta-cognitive control pattern**: The recipe of emitting self-directed control tags, coupling them to internal computation biases during RL, and running unmodified inference generalizes naturally beyond 2D images to temporal frame focusing in long videos or section-level attention routing in long documents.

## Limitations & Future Work
- **Native-resolution information ceiling (author-acknowledged)**: Because GazeVLM never re-encodes cropped patches at higher resolution, targets occupying only a handful of pixels at native tokenization (such as extreme small objects in V*) lose signal before attention can act; a hybrid policy that falls back to physical zooming when internal foveation is uncertain is a natural extension.
- **Bias toward unnecessary gazing (author-acknowledged)**: Curated SFT traces keep only successful `<LOOK>` trajectories and the GRPO reward pays more for correct answers with gaze (+1.5 vs. +0.7), nudging the model to gaze even when a global glance suffices; mixing in non-gazing traces and rewarding direct global answers when adequate should improve efficiency.
- **Scale and modality generality remain open**: Experiments focus on 4B Qwen3-VL and Qwen3.5 backbones on single-image VQA; how well internal attention control scales to 30B–70B models or transfers to multi-image, video, and GUI navigation tasks remains to be tested.

## Related Work & Insights
- **vs. DeepEyes / Pixel-Reasoner / Ground-R1 (RL zoom-in agents)**: Those frameworks invoke external cropping tools that re-encode image patches and append hundreds of visual tokens per trace; GazeVLM performs foveation internally over pre-encoded tokens with nearly $5\times$ fewer output tokens and higher accuracy on HRBench, though it cannot recover sub-pixel detail already lost during initial encoding.
- **vs. Kosmos-2 / Ferret / Argus (passive grounded reasoning)**: Those models emit bounding-box coordinates in text without coupling them to decoder attention; GazeVLM's `w/o gaze bias` ablation demonstrates that tying coordinates to a training-time suppression bias under GRPO is essential for unlocking large gains on MathVista and high-resolution benchmarks.
- **vs. VCD / ASCD (test-time attention steering and contrastive decoding)**: Those methods intervene on attention or logits at inference time to curb single-turn hallucinations at extra decoding cost; GazeVLM shifts attention steering into training so the deployed model executes multi-step active vision with zero runtime overhead.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Reframing active vision as a training-time-only attention bias internalized via GRPO into an unmodified VLM forward pass is both original and remarkably clean.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Strong coverage across 7 benchmarks and two 4B backbones, backed by a matched passive-grounding baseline, attention-IoU internalization proof, `<LOOK>` causal intervention, and judge-vs-string-match verification.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp motivation, disciplined equations, and tightly focused mechanism analyses that directly test every core claim.
- Value: ⭐⭐⭐⭐⭐ Establishes a practical, tool-free, token-efficient paradigm for high-resolution multimodal reasoning with broad post-training implications.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ACL 2025\] Progressive Multimodal Reasoning via Active Retrieval](../../ACL2025/vlm_reasoning/progressive_multimodal_reasoning_via_active_retrieval.md)
- [\[ICLR 2026\] CompoDistill: Attention Distillation for Compositional Reasoning in Multimodal LLMs](../../ICLR2026/vlm_reasoning/compodistill_attention_distillation_for_compositional_reasoning_in_multimodal_ll.md)
- [\[NeurIPS 2025\] FlexAC: Towards Flexible Control of Associative Reasoning in Multimodal Large Language Models](../../NeurIPS2025/vlm_reasoning/flexac_towards_flexible_control_of_associative_reasoning_in_multimodal_large_lan.md)
- [\[ICML 2026\] Active Exploring like a Pigeon: Reinforcing Spatial Reasoning via Agentic Vision-Language Models](../../ICML2026/vlm_reasoning/active_exploring_like_a_pigeon_reinforcing_spatial_reasoning_via_agentic_vision-.md)
- [\[ICML 2026\] The Perceptual Bandwidth Bottleneck in Vision-Language Models: Active Visual Reasoning via Sequential Experimental Design](../../ICML2026/vlm_reasoning/the_perceptual_bandwidth_bottleneck_in_vision-language_models_active_visual_reas.md)

</div>

<!-- RELATED:END -->
