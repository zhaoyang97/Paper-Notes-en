---
title: >-
  [Paper Note] Words That Make Language Models Perceive
description: >-
  [NeurIPS 2026][audio_speech][sensory prompting] Lightweight sensory prompts like 'see' or 'hear' steer text-only LLMs into geometric representational alignment with specialized vision and audio encoders via generative hidden states.
tags:
  - NeurIPS 2026
  - audio_speech
  - sensory prompting
  - generative representations
  - representational alignment
date: 2026-10-26
content_hash: e977d15598246ade
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/audio_speech/words_that_make_language_models_perceive/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/audio_speech/words_that_make_language_models_perceive/) for clean math rendering, diagrams, and cross-venue search.

# Words That Make Language Models Perceive

**Conference**: NeurIPS 2026  
**arXiv**: [2510.02425](https://arxiv.org/abs/2510.02425)  
**Code**: [https://github.com/sophicle/sensory](https://github.com/sophicle/sensory)  
**Area**: Speech and Audio Processing  
**Keywords**: sensory prompting, generative representations, mutual k-NN alignment, cross-modal geometry, symbol grounding  
**Web**: [https://en.papernotes.org/NeurIPS2026/audio_speech/words_that_make_language_models_perceive/](https://en.papernotes.org/NeurIPS2026/audio_speech/words_that_make_language_models_perceive/)  

## TL;DR
By appending lightweight sensory instruction cues (e.g., "see" or "hear") and pooling hidden states across autoregressive generation trajectories, purely text-trained LLMs dynamically steer their internal representational geometry toward frozen specialist vision (DINOv2) and audio (BEATs) encoders without any multimodal fine-tuning.

## Background & Motivation
Whether large language models (LLMs) trained strictly on next-token text prediction can acquire genuine perceptual understanding has long been challenged by the classical symbol grounding problem. Conventional wisdom posits that language offers mere derivative descriptions rather than raw perceptual sensations, rendering LLMs susceptible to manipulating superficial word co-occurrences without anchored sensory representations. Recently, the Platonic Representation Hypothesis argued that as models scale across disparate modalities, their kernel structures converge toward a shared statistical manifold, hinting at a modality-independent latent world model.

However, existing literature almost exclusively treats this cross-modal alignment as a static, pre-training artifact evaluated via single-pass forward embeddings. This paradigm encounters a fundamental limitation: single-pass embeddings fail to capture the dynamic perceptual hypotheses that models unfold during autoregressive continuation. When processing natural text, an LLM implicitly maintains a probability distribution over the latent perceptual causes—visual scenes, auditory events, or abstract discourses—that could have generated the narrative. Evaluating alignment exclusively through static embeddings systematically underestimates the extent to which grounded sensory structures reside within text-only models.

This paper approaches the issue from a dynamic perspective: representations are not frozen single-pass vectors, but evolving reasoning trajectories across generation steps. **Core idea: by prepending minimal sensory prompt cues (such as "see" or "hear") to condition autoregressive text continuations, pooling hidden states across all layers and generation steps yields generative representations that actively align with the geometry of specialist vision and audio encoders at inference time.**

## Method

### Overall Architecture
The framework establishes an inference-time methodology to extract and evaluate dynamic sensory representations from text-only LLMs. Given a paired multimodal dataset (images or audio clips paired with captions), the caption is prefixed with a sensory prompt cue. A frozen LLM autoregressively generates a continuation of length $T$. Hidden states across all residual layers and decoding steps are pooled into a single vector termed the "generative representation". Sample-wise cosine kernels are subsequently computed to measure representational overlap against frozen specialist encoders (e.g., DINOv2 for vision, BEATs for audio) via mutual $k$-NN alignment.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input caption c + sensory prompt p<br/>(e.g., SEE or HEAR instruction)"] --> B["Autoregressive generation<br/>Decode continuation sequence of T tokens"]
    B --> C["Generative representation extraction<br/>Mean-pool across all L layers and T steps"]
    C --> D["Construct sample similarity kernel<br/>K_ij = cos(z_i, z_j)"]
    D --> E["Mutual k-NN alignment evaluation<br/>Compare with specialist visual/audio kernels"]
    E --> F["Downstream perceptual verification<br/>Text-space VQA / Diffusion fidelity"]
```

### Key Designs

**1. Generative Representation Extraction: Transcending Single-Pass Embedding Limits**
Standard representation analysis extracts features from a single forward pass, either by taking the final token's hidden state or by average-pooling the input prompt tokens, denoted as $z_e^{(p)}(c) = \frac{1}{Lt}\sum_{\ell=1}^{L}\sum_{i=0}^{t}h_i^{(\ell)}$. This paper introduces generative representations that explicitly aggregate the autoregressive trajectory. As the model produces tokens $y_1, \dots, y_T$, each step incorporates historical context through causal attention and residual streams. The generative representation $z_g^{(p)}(c, T)$ pools over all layers $L$ and continuation tokens $T$:
$$z_g^{(p)}(c, T) = \frac{1}{L(t+T)}\sum_{\ell=1}^{L}\sum_{i=t}^{t+T}h_i^{(\ell)}$$
where $h_i^{(\ell)}$ is the hidden state at position $i$ in layer $\ell$. Residual connections ensure that this linear summation effectively synthesizes the multi-step representational evolution of the model rather than relying on a static snapshot.

**2. Mutual $k$-NN Alignment: Non-Parametric Evaluation of Relational Geometry**
To compare representational spaces across models operating on different modalities and dimensionalities, the framework avoids linear procrustes or probe training in favor of non-parametric mutual $k$-nearest neighbors (mutual $k$-NN). Let $K_{ij} = \cos(z_i, z_j)$ be the cosine similarity kernel over $n$ dataset samples, and let $N_k^K(i)$ denote the top-$k$ nearest neighbors of sample $i$ under kernel $K$. The alignment between two kernels $K$ and $K'$ is computed as:
$$\text{Align}(K, K') = \frac{1}{n}\sum_{i=1}^{n}\frac{|N_k^K(i) \cap N_k^{K'}(i)|}{k}$$
This rank-based metric captures neighbourhood topology and relational clustering, remaining invariant to arbitrary linear transformations or dimensional mismatches between the text model and the sensory encoders.

**3. Sensory Cueing and Double Dissociation: Steering Modality Priors**
Because neutral text descriptions can stem from multiple sensory interpretations, prepending explicit instruction verbs (e.g., "imagine what it would be like to see..." vs. "imagine what it would be like to hear...") conditions the generative distribution on a specific modality prior. This elicits a distinct double dissociation: a SEE cue systematically increases alignment with vision encoders (DINOv2) while reducing alignment with audio encoders (BEATs). Conversely, a HEAR cue amplifies alignment with BEATs while degrading alignment with DINOv2. Crucially, single-pass embeddings $z_e$ fail to exhibit this controllability, proving that sensory alignment arises from active semantic expansion during generation.

**4. Sensory Ablation and Hallucination Controls: Confirming Structured Semantics**
To verify that geometric alignment gains do not merely stem from trivial lexical priming or hallucinations of generic sensory vocabulary, two rigorous controls were executed. First, sensory-word ablation stripped modality-specific descriptors from the generated text while preserving underlying semantic arguments, which triggered a dramatic collapse in mutual $k$-NN alignment. Second, random visual attributes from Visual Genome (10 random words) were appended to or substituted into the captions; in both instances, alignment sharply deteriorated. These checks demonstrate that alignment gains reflect genuine relational correspondences tied to scene-coherent sensory elaboration rather than superficial word frequency.

### A Worked Example
Consider the caption from the WiT dataset: "Nasi goreng Pattaya (Pattaya fried rice), a local delicacy from Pattaya, Thailand. It is fried rice served in a pouch of omelette...":
1. **Under the No-cue condition**: The LLM continuation elaborates on encyclopedic and geopolitical context (e.g., discussing popularity across Southeast Asia), retrieving disparate nearest neighbors such as "Yam thale (Thai dish)", "Lankascincus gansi (a skink species)", and the "Korean–Chinese Cultural Center".
2. **Under the SEE cue condition**: The continuation shifts decisively toward visual appearance and tangible culinary components ("the main components: fried rice, omelette, and the sauce... toppings like shrimp, chicken, or vegetables"). Its top-$k$ nearest neighbors in kernel space immediately converge onto visually coherent food items, such as "Blinchiki filled with cheese and topped with blackberries" and "Spaghetti topped with pulled pork in a marinara sauce".
3. **Representational convergence**: Overlap with the top-$k$ neighbors of DINOv2 on the ground-truth image increases substantially, demonstrating that the text representation has reorganized around visual scene geometry.

### Loss & Training
All primary experiments evaluate **completely frozen** models without weight optimization or parameter updates. Evaluated LLMs include the Qwen3 suite (0.6B to 32B), the Llama 3/3.1 family, and Phi-4. Specialist sensory encoders remain frozen (DINOv2-Base ViT-B/14 at 768 dimensions for vision; BEATs-Iter3 pre-trained on AudioSet for audio). Generation lengths range across $T \in \{32, 64, 128, 256, 512\}$ tokens using standard decoding. The methodology operates purely at inference time with zero training loss.

## Key Experimental Results

### Main Results
To demonstrate that sensory prompting translates into practical perceptual reasoning, the authors adopt the "VQA without V" protocol on the MME benchmark. Images are translated into detailed text descriptions via Qwen2.5-VL-3B-Instruct, and Qwen3-14B answers yes/no perceptual questions using only the generated descriptions under either a neutral (No cue) or visual (SEE cue) instruction.

| Evaluation Category | Sample Count $n$ | Neutral Baseline (No cue) | Visual Prompting (SEE cue) | Absolute Gain ($\Delta$) |
|---|---|---|---|---|
| Artwork | 400 | 60.50 | 61.50 | +1.00 |
| Celebrity | 340 | 50.29 | 51.76 | +1.47 |
| Code Reasoning | 40 | 95.00 | 97.50 | +2.50 |
| Color | 60 | 81.67 | 81.67 | +0.00 |
| Commonsense | 140 | 81.43 | 82.86 | +1.43 |
| Count | 60 | 70.00 | 75.00 | +5.00 |
| Existence | 60 | 85.00 | 90.00 | +5.00 |
| Landmark | 400 | 53.50 | 54.75 | +1.25 |
| Position | 60 | 51.67 | 55.00 | +3.33 |
| Posters | 294 | 70.07 | 78.91 | +8.84 |
| Scene | 400 | 70.75 | 72.25 | +1.50 |
| Numerical Calculation | 40 | 80.00 | 80.00 | +0.00 |
| Text Translation | 40 | 97.50 | 92.50 | -5.00 |
| **Overall** | **2334** | **64.78** | **67.14** | **+2.36** |

### Ablation & Analysis Study
To quantify the visual-auditory separation induced by sensory prompting across model scales, a discrimination axis $v = \frac{\mu_{\text{SEE}} - \mu_{\text{HEAR}}}{\|\mu_{\text{SEE}} - \mu_{\text{HEAR}}\|}$ was constructed in embedding space. The table evaluates raw projection shift $\Delta\mu$, effect size (Cohen's $d$), and discriminability (AUROC).

| Dataset | Model | Mean Shift $\Delta\mu$ | Effect Size Cohen's $d$ | Discriminability AUROC |
|---|---|---|---|---|
| WiT (Image-Text) | Qwen3-4B | 6.6 | 1.95 | 0.92 |
| WiT (Image-Text) | Qwen3-8B | 13.3 | 2.13 | 0.94 |
| WiT (Image-Text) | Qwen3-14B | 19.0 | 2.34 | 0.96 |
| WiT (Image-Text) | Qwen3-32B | 21.0 | 2.65 | 0.97 |
| AudioCaps (Audio-Text) | Qwen3-4B | 10.6 | 3.14 | 0.98 |
| AudioCaps (Audio-Text) | Qwen3-8B | 19.4 | 3.10 | 0.98 |
| AudioCaps (Audio-Text) | Qwen3-14B | 28.8 | 4.11 | 0.99 |
| AudioCaps (Audio-Text) | Qwen3-32B | 32.4 | 4.52 | 1.00 |

### Key Findings
- **Inverted U-Curve with Generation Length**: Alignment with sensory encoders monotonically improves as generation scales from 32 to 256 tokens, as longer continuations give the model sufficient context to ground scene attributes. Beyond 256 tokens (at 512 tokens), alignment begins to degrade due to semantic drift and unconstrained hallucination.
- **Model Scale Drives Modality Disentanglement**: As model capacity grows from 4B to 32B, the separation along the visual-auditory projection axis widens dramatically, with AUROC reaching 0.97 on WiT and 1.00 on AudioCaps. Smaller models exhibit a pronounced inductive bias toward visual framing even for auditory captions, whereas larger models maintain a balanced, controllable stance.
- **Hierarchical Representational Stability**: Layer-wise probing confirms that sensory alignment is not a superficial artifact of the final output projection head. The alignment trend persists consistently throughout intermediate Transformer layers, with cross-layer averaging providing the most robust noise-smoothed representation.

## Highlights & Insights
- **Inference-Time Steerability Over Passive Convergence**: Moves beyond the view that cross-modal convergence is an immutable model property, showing that prompt engineering actively steers text models into specialized sensory subspaces.
- **Generation as Dynamic Representation Building**: Redefines representation extraction from static single-pass embeddings into an active autoregressive trajectory that unlocks latent multimodal world models.
- **Unimodal LLMs as Proxy Perceptual Encoders**: Demonstrates that text-only LLMs can serve as lightweight multimodal encoders and visual-spatial reasoning engines for downstream tasks like text-space VQA and diffusion guidance.

## Limitations & Future Work
- **Disparity in Audio vs. Vision Alignment**: Baseline alignment with self-supervised audio encoders (BEATs) remains lower than with visual encoders (DINOv2), largely because acoustic models capture low-level spectral and rhythmic features that align less directly with natural language semantics than high-level visual entities.
- **Susceptibility to Phrasing and Hallucination**: Alignment sensitivity varies across instruction verbs ("describe" proves more effective and neutral than "imagine"). Unconstrained sensory generation also risks inventing unsupported physical details in strict factual settings.
- **Future Directions**: Extending the prompting paradigm to tactile sensing, 3D spatial geometry, and robotic physics, while formulating systematic prompt optimization techniques.

## Related Work & Insights
- **vs Platonic Representation Hypothesis (Huh et al., 2024)**: Huh et al. identified passive representational convergence across modalities during pre-training scale; this work demonstrates that convergence can be dynamically and selectively invoked at inference time via sensory prompt conditioning.
- **vs Symbol Grounding in LLMs (Patel & Pavlick, 2022; Xu et al., 2025)**: While prior probes reported that text models struggle to capture sensorimotor properties, this study reveals that static single-pass evaluations undercount latent grounded knowledge that becomes evident during autoregressive generation.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering concept connecting autoregressive generative representations to inference-time sensory geometric steering.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive cross-modal (vision and audio) evaluation spanning multiple model families (Qwen3, Llama 3, Phi-4) and rigorous controls.
- Writing Quality: ⭐⭐⭐⭐⭐ Elegantly formulated, seamlessly connecting philosophical foundations of symbol grounding with empirical findings.
- Value: ⭐⭐⭐⭐⭐ Highly impactful for understanding internal representations of LLMs and developing parameter-free multimodal alignment tools.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] PitchBench: Measuring Pitch Hearing in Audio-Language Models](https://en.papernotes.org/NeurIPS2026/audio_speech/pitchbench_measuring_pitch_hearing_in_audio-language_models/)
- [\[NeurIPS 2026\] Enhancing Speech Large Language Models through Reinforced Behavior Alignment](https://en.papernotes.org/NeurIPS2026/audio_speech/enhancing_speech_large_language_models_through_reinforced_behavior_alignment/)
- [\[NeurIPS 2026\] TELEVAL: A Benchmark Designed for Spoken Language Models in Chinese Interactive Scenarios](televal_a_benchmark_designed_for_spoken_language_models_in_chinese_interactive_s.md)
- [\[ICLR 2026\] Continuous Audio Language Models](../../ICLR2026/audio_speech/continuous_audio_language_models.md)
- [\[NeurIPS 2026\] Overcoming State Inertia in Full-Duplex Spoken Language Models via Activation Steering](https://en.papernotes.org/NeurIPS2026/audio_speech/overcoming_state_inertia_in_full-duplex_spoken_language_models_via_activation_st/)

</div>

<!-- RELATED:END -->
