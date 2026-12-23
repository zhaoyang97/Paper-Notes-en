---
date: 2026-10-29
content_hash: 89a3528089d282f8
description: '[NeurIPS 2026][Multimodal VLM][temporal visual reasoning] Animation2Code
  introduces the first benchmark comprising 1,069 web animations for evaluating video-to-code
  de-rendering into executable HTML/CSS/JS, paired with human-aligned metrics that
  disentangle appearance fidelity from temporal alignment, revealing that frontier
  VLMs achieve strong appearance similarity (~0.84) but struggle severely with temporal
  motion reconstruction (~0.31).'
tags:
- NeurIPS 2026
- Multimodal VLM
- temporal visual reasoning
- video-to-code generation
- web animation de-rendering
- multimodal evaluation
- temporal dynamics
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/animation2code_evaluating_temporal_visual_reasoning_in_video-to-code_generation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/animation2code_evaluating_temporal_visual_reasoning_in_video-to-code_generation/) for clean math rendering, diagrams, and cross-venue search.

# Animation2Code: Evaluating Temporal Visual Reasoning in Video-to-Code Generation

**Conference**: NeurIPS 2026  
**arXiv**: [2606.28593](https://arxiv.org/abs/2606.28593)  
**OpenReview**: [https://openreview.net/forum?id=veADXfstkO](https://openreview.net/forum?id=veADXfstkO)  
**Code**: [https://anya-ji.github.io/animation2code-website](https://anya-ji.github.io/animation2code-website)  
**Area**: Multimodal VLM  
**Keywords**: temporal visual reasoning, video-to-code generation, web animation de-rendering, multimodal evaluation, temporal dynamics  
**Web**: [https://en.papernotes.org/NeurIPS2026/multimodal_vlm/animation2code_evaluating_temporal_visual_reasoning_in_video-to-code_generation/](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/animation2code_evaluating_temporal_visual_reasoning_in_video-to-code_generation/)  

## TL;DR
Animation2Code introduces the first benchmark comprising 1,069 web animations for evaluating video-to-code de-rendering into executable HTML/CSS/JS, paired with human-aligned metrics that disentangle appearance fidelity from temporal alignment, revealing that frontier VLMs achieve strong appearance similarity (~0.84) but struggle severely with temporal motion reconstruction (~0.31).

## Background & Motivation
Visual perception involves not only recognizing what is present at any single static slice of time, but also parsing how sequences of moments connect to one another through underlying temporal dynamics. In modern web user interfaces, animations serve to direct user attention, explain state transitions, and deliver expressive graphics. Understanding such dynamic visual sequences requires multimodal systems to track elements across multiple frames, infer relative movement vectors, and capture emergent apparent motions such as wave or ripple effects. While vision-language models (VLMs) have demonstrated impressive mastery over static visual de-rendering tasks—translating images of webpage layouts, charts, mathematical formulas, and presentation slides into executable programs—dynamic visual perception through code synthesis remains fundamentally unexplored.

De-rendering continuous video into discrete, executable programmatic logic poses challenges far steeper than both static de-rendering and conventional video question answering (Video QA). Standard video benchmarks evaluate comprehension through multiple-choice questions or open-ended natural language generation, allowing models to take shortcuts via static visual features, object co-occurrence priors, or language modeling bias. Conversely, de-rendering demands complete reconstruction of visual appearances alongside continuous trajectories, acceleration curves, and compositional transformations, expressing them deterministically via rendering engine syntax (such as CSS keyframes and JavaScript requestAnimationFrame loops). Prior to this work, no standardized dataset or human-aligned metric existed to evaluate web animation code generation while disentangling spatial appearance from temporal motion fidelity.

To bridge this critical gap, researchers from UC Berkeley introduced Animation2Code. **The core idea is to formalize dynamic visual perception as an end-to-end video-to-executable-web-code de-rendering benchmark, introducing a deterministic rendering sandbox together with a dual-metric evaluation suite that isolates animated bounding regions, computes perceptual appearance similarity via DTW-aligned DreamSim embeddings, and quantifies pure motion dynamics via Chamfer-aggregated point tracklet correlations.**

## Method

### Overall Architecture
The Animation2Code benchmark establishes an end-to-end evaluation pipeline covering real-world animation curation, deterministic headless browser recording, code de-rendering by multimodal models, and dual-axis decoupled visual assessment. Given a reference video $V_{\text{ref}}$ rendered deterministically from ground-truth source code, an evaluated model receives either native video or uniformly sampled frame sequences and generates a standalone, self-contained HTML document $C$ containing inline CSS and JavaScript. A headless Chromium environment then compiles and renders $C$ frame-by-frame via the Web Animations API into a candidate video $V_{\text{gen}}$, which is compared against $V_{\text{ref}}$ through decoupled appearance and temporal evaluation suites.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Reference Video V_ref<br/>1024×768 30FPS H.264"] --> B["Multimodal VLM<br/>Native video stream / sampled frames"]
    B --> C["Generate Standalone Code C<br/>Single HTML with inline CSS / JS"]
    C --> D["Headless Chromium Deterministic Rendering<br/>Web Animations API frame-by-frame stepping"]
    D --> E["Generated Video V_gen<br/>Aligned viewport canvas"]
    A & E --> F["Dynamic Region Extraction<br/>Pixel diff thresholding & bounding square crop"]
    F --> G["Appearance Similarity: DreamSim-DTW<br/>Perceptual cosine distance & optimal DTW path"]
    F --> H["Temporal Similarity: Tracklet Correlation<br/>Grid-initialized CoTracker3 & Chamfer matching"]
    G & H --> I["Decoupled Evaluation Report<br/>Appearance score 0-1 & temporal score 0-1"]
```

### Key Designs

**1. Deterministic Rendering Sandbox and Dynamic Region Extraction: Eliminating Static Background Noise**
Raw animations gathered from open-source repositories often depend on interactive user triggers (such as mouse hover or click events) and non-deterministic clock updates that induce frame-rate jitter. The benchmark normalizes all CodePen sources into autoplaying, single-file HTML documents and drives a headless Chromium engine via Puppeteer-capture and the Web Animations API to enforce exact frame-by-frame stepping at 30 FPS, ensuring byte-level deterministic video rendering.

When evaluating full-frame outputs ($1024 \times 768$), static background whitespace overwhelmingly dominates similarity measurements, inflating per-sample variance by $2.5\times$ to $3\times$ and obscuring genuine differences in animation quality. The authors design an adaptive cropping algorithm: taking the initial frame as baseline, pixels exhibiting absolute differences exceeding a threshold across subsequent frames are identified, and the minimal square bounding box enclosing all active pixels is computed. The larger crop between reference and generated videos is then downscaled to match the smaller crop, focusing metric computation strictly on regions where visual dynamics occur.

**2. Perceptual Appearance Similarity via DTW-Aligned DreamSim: Capturing Spatial Fidelity**
Standard pixel-level metrics like SSIM or PSNR are excessively fragile against minute geometric shifts, global spatial translations, and temporal phase offsets, failing to reflect human visual judgment. The appearance metric employs DreamSim, an ensemble perceptual visual encoder $\phi$ fine-tuned specifically on synthetic human preference data. To decouple appearance from minor playback speed variations or phase misalignments, Dynamic Time Warping (DTW) is utilized to determine the optimal frame alignment path.

Given reference frames $V_{\text{ref}} = \{F_i^*\}_{i=1}^n$ and generated frames $V_{\text{gen}} = \{F_j\}_{j=1}^m$, the perceptual distance between any frame pair is given by the cosine dissimilarity of their DreamSim embeddings:
$$D_{i,j} = 1 - \cos(\phi(F_i^*), \phi(F_j))$$
DTW identifies the optimal monotonic alignment path $P^* = \{(i_l, j_l)\}_{l=1}^L$ minimizing total cumulative distance. The appearance similarity score is computed as the average perceptual similarity along this path:
$$\mathcal{S}_{\mathrm{Appearance}} = \frac{1}{L} \sum_{l=1}^L \bigl(1 - D_{i_l, j_l}\bigr)$$
This metric isolates color, topology, and stylistic composition while remaining resilient to global spatial shifts.

**3. Temporal Similarity via Grid-Initialized Point Tracking and Chamfer Correlation: Appearance-Agnostic Motion Fidelity**
Optical flow metrics depend strictly on fine-grained pixel correspondence, which breaks down entirely when generated code produces structurally or stylistically distinct graphical primitives. To measure pure motion dynamics regardless of visual styling, the authors formulate a trajectory-level temporal similarity metric. Because off-the-shelf CoTracker3 tracking fails on textureless synthetic vector shapes, a $30 \times 30$ spatial grid initialization strategy is introduced: each grid cell is monitored to detect the exact frame where pixel intensities first change, spawning tracking query points at element onset.

For reference tracklet set $\mathcal{T} = \{\tau_i\}_{i=1}^n$ and generated tracklet set $\tilde{\mathcal{T}} = \{\tilde{\tau}_j\}_{j=1}^m$, let $q_i, \tilde{q}_j$ denote first-appearance frames and $\mathbf{d}_k^i = \tau_i(k+1) - \tau_i(k)$ represent displacement at step $k$. The motion correlation between tracklets over overlapping time window starting at $q_{ij} = \min(q_i, \tilde{q}_j)$ measures both directional consistency (cosine similarity) and speed consistency (ratio of velocity magnitudes):
$$\mathrm{\textbf{corr}}(\tau_i, \tilde{\tau}_j) = \frac{1}{T - q_{ij}} \sum_{k=q_{ij}}^{T-1} \frac{1}{2} \left[ \frac{\mathbf{d}_k^i \cdot \tilde{\mathbf{d}}_k^j}{\|\mathbf{d}_k^i\| \|\tilde{\mathbf{d}}_k^j\|} + \frac{\min(\|\mathbf{d}_k^i\|, \|\tilde{\mathbf{d}}_k^j\|)}{\max(\|\mathbf{d}_k^i\|, \|\tilde{\mathbf{d}}_k^j\|)} \right]$$
Pairwise correlations are then aggregated symmetrically across tracklet distributions using a Chamfer matching formulation:
$$\mathcal{S}_{\mathrm{Temporal}} = \frac{1}{2} \left( \frac{1}{m} \sum_{\tilde{\tau} \in \tilde{\mathcal{T}}} \max_{\tau \in \mathcal{T}} \mathrm{\textbf{corr}}(\tau, \tilde{\tau}) + \frac{1}{n} \sum_{\tau \in \mathcal{T}} \max_{\tilde{\tau} \in \tilde{\mathcal{T}}} \mathrm{\textbf{corr}}(\tau, \tilde{\tau}) \right)$$
This formulation enables rigorous measurement of trajectory shapes, velocity profiles, and temporal rhythm, completely decoupled from element appearances.

## Key Experimental Results

### Main Results
The authors benchmarked leading proprietary and open-weight multimodal models across zero-shot prompting, supervised fine-tuning (SFT), and multi-agent iterative self-refinement on the 214 test set animations.

| Setting | Model | Input FPS | Exec (%) | Appearance | Temporal |
|---|---|---|---|---|---|
| Native video input | Gemini 3 Flash Preview | 24 | 99.1 | 0.80 | **0.31** |
| Native video input | Gemini 3 Flash Preview | 2 | 98.1 | 0.80 | 0.30 |
| Native video input | Qwen3-VL-8B-Instruct | 24 | 84.6 | 0.69 | 0.24 |
| Native video input | Qwen3-VL-8B-Instruct | 2 | 85.5 | 0.67 | 0.23 |
| Image frames input | GPT-5.4 | 2 | **100.0** | **0.84** | 0.29 |
| Image frames input | Gemini 3 Flash Preview | 2 | **100.0** | 0.80 | 0.30 |
| Image frames input | Claude Sonnet 4.6 | 2 | 99.5 | 0.82 | 0.29 |
| Image frames input | LLaMA 4 Scout | 2 | 97.7 | 0.62 | 0.21 |
| Image frames input | Qwen3-VL-8B-Instruct | 2 | 80.4 | 0.70 | 0.24 |
| SFT (Video, 2 FPS) | Qwen3-VL-8B (LoRA) | 2 | 98.6 | 0.43 | 0.09 |
| SFT (Video, 2 FPS) | Qwen3-VL-8B (Full SFT) | 2 | 94.9 | 0.46 | 0.08 |
| Iterative Refinement | Qwen3-VL-8B (Iteration 3) | 2 | 85.5 | 0.73 | 0.28 |

### Ablation Study
The evaluation setup was rigorously ablated across bounding box extraction strategies and input sampling rates.

**Table 1: Effect of Evaluation Region on Appearance and Temporal Metrics**

| Baseline Strategy | Claude (App. / Temp.) | GPT (App. / Temp.) | Gemini (App. / Temp.) | Standard Deviation & Noise Profile |
|---|---|---|---|---|
| Full Frame | 0.672 (0.281) / 0.269 (0.111) | 0.705 (0.271) / 0.268 (0.097) | 0.633 (0.281) / 0.271 (0.105) | Substantial variance ($2.5\times-3\times$) due to static canvas dilution |
| Animated Only (Ours) | **0.816** (0.106) / **0.287** (0.094) | **0.837** (0.100) / **0.289** (0.084) | **0.799** (0.104) / **0.295** (0.096) | Clean signal, sharp model differentiation, high human agreement |

**Table 2: Input Sampling Frame Rate Sweep Across Models**

| Model & Modality | 2 FPS (App. / Temp.) | 8 FPS (App. / Temp.) | 16 FPS (App. / Temp.) | 24 FPS (App. / Temp.) |
|---|---|---|---|---|
| Gemini 3 Flash (Video) | 0.799 / 0.295 | 0.801 / 0.315 | 0.804 / **0.321** | 0.797 / 0.309 |
| GPT-5.4 (Image Frames) | **0.837** / 0.289 | 0.825 / 0.286 | 0.819 / 0.283 | — (context token limit) |
| Claude Sonnet 4.6 (Image) | 0.816 / 0.287 | 0.821 / 0.294 | — | — |
| Qwen3-VL-8B (Video) | 0.673 / 0.234 | 0.689 / 0.237 | 0.692 / 0.230 | 0.693 / 0.238 |

### Key Findings
- **The Divergence of Appearance and Temporal Dynamics**: While execution rates reach saturation ($\ge 97\%$) and static appearance similarity is high (0.84 for GPT-5.4), temporal fidelity remains universally poor across all architectures (capping at 0.31 for Gemini). Human evaluation confirms this orthogonality: the Spearman correlation between human appearance and temporal preferences is only $\rho = 0.60$.
- **Prior Collapse Under Supervised Fine-Tuning**: Fine-tuning Qwen3-VL with LoRA or full parameter updates increases syntactic code execution rate to 98.6%, but catastrophic degradation occurs in visual grounding: appearance drops to 0.43-0.46 and temporal similarity collapses to 0.08-0.09. The model memorizes stereotypical HTML/CSS templates at the expense of dynamic video conditioning.
- **Diminishing Returns from Dense Temporal Sampling**: Increasing input frame rate from 2 FPS to 24 FPS yields negligible improvements (Gemini temporal score shifts only from 0.295 to 0.309). This indicates that the core bottleneck is symbolic temporal reasoning and programmatic mapping, rather than input perceptual bandwidth.
- **The Static Rendering Illusion**: Despite producing code that compiles without error, models frequently output completely motionless webpages. GPT-5.4 exhibits the lowest static output rate (13.1%), whereas 41.5% of Qwen3-VL's executable outputs are completely static.

## Highlights & Insights
- **De-Rendering as a Rigid Proving Ground for Temporal Perception**: Reframing video understanding as code synthesis establishes a deterministic, artifact-driven evaluation paradigm where visual dynamics must be explicitly translated into executable mathematical primitives.
- **Decoupled Evaluation Methodology**: The combination of animated-region cropping, DTW-DreamSim perceptual comparison, and Chamfer-based velocity tracklet matching effectively eliminates background bias and solves the long-standing challenge of measuring motion without pixel-level optical flow correspondence.
- **Empirical Warning on SFT Pitfalls**: The steep degradation observed under SFT provides crucial insight into visual code generation: training models directly on output source code without rich intermediate grounding priors causes rapid collapse into memorized static patterns.

## Limitations & Future Work
- **Tracklet Noise on Synthetic Vector Primitives**: CoTracker3 occasionally struggles with tiny, fast-moving, or highly abstract geometric elements that lack natural image textures, introducing slight noise into temporal trajectory scores.
- **Domain Scope**: The dataset is derived primarily from CodePen CSS/JS animations, excluding complex 3D physics simulations (e.g., Blender, WebGL/Three.js) or mathematical animation frameworks (e.g., Manim).
- **Intermediate Abstractions & Reinforcement Learning**: Future research could explore intermediate symbolic representations (such as keyframe motion trajectories) or RL with execution feedback (RLVR) to incentivize models to explore correct temporal animation curves.

## Related Work & Insights
- **vs Design2Code / Interaction2Code**: While prior benchmarks focus on static layouts or discrete event-triggered UI transitions (hover/click), Animation2Code is the first to evaluate continuous, autonomous visual motion de-rendering.
- **vs Video-MME / TempCompass / TimeBlind**: Conventional video understanding benchmarks test passive temporal comprehension through QA pairs; Animation2Code demands active algorithmic reconstruction, preventing models from exploiting textual shortcuts.
- **vs WebVR**: WebVR evaluates website recreation from screen-recording demonstrations of interactive workflows; Animation2Code benchmarks continuous motion dynamics and provides an appearance-temporal decoupled evaluation suite.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering benchmark formalizing web animation de-rendering to evaluate temporal visual reasoning.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive study spanning frontier proprietary and open-source models, zero-shot, FPS ablation, SFT, refinement, and extensive Prolific human preference alignment.
- Writing Quality: ⭐⭐⭐⭐⭐ Mathematically formal, cleanly structured, and insightful failure analysis.
- Value: ⭐⭐⭐⭐⭐ Establishes a foundational standard for evaluating temporal reasoning and multimodal program synthesis.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] AdaCodec: A Predictive Visual Code for Video MLLMs](adacodec_a_predictive_visual_code_for_video_mllms.md)
- [\[CVPR 2026\] GeoTikzBridge: Advancing Multimodal Code Generation for Geometric Perception and Reasoning](../../CVPR2026/multimodal_vlm/geotikzbridge_advancing_multimodal_code_generation_for_geometric_perception_and_.md)
- [\[AAAI 2026\] VIR-Bench: Evaluating Geospatial and Temporal Understanding of MLLMs via Travel Video Itinerary Reconstruction](../../AAAI2026/multimodal_vlm/vir-bench_evaluating_geospatial_and_temporal_understanding_of_mllms_via_travel_v.md)
- [\[NeurIPS 2026\] SLVR: Structured Latent Visual Reasoning via Human-like Reasoning Flows](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/slvr_structured_latent_visual_reasoning_via_human_like_reasoning_flows/)
- [\[CVPR 2026\] LASAR: Towards Spatio-temporal Reasoning with Latent Cognitive Map](../../CVPR2026/multimodal_vlm/lasar_towards_spatio-temporal_reasoning_with_latent_cognitive_map.md)

</div>

<!-- RELATED:END -->
