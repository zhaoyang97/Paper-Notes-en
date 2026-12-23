---
title: >-
  [Paper Note] Do Joint Audio-Video Generation Models Understand Physics?
description: >-
  [NeurIPS 2026][Video Generation][AV-Phys Bench] Comprehensive evaluation of physical commonsense in joint audio-video generation models revealing severe failures in transition dynamics and anti-physics prompts.
tags:
  - NeurIPS 2026
  - Video Generation
  - Audio-Visual Generation
  - Physical Commonsense
  - Multimodal Evaluation
date: 2026-10-29
content_hash: 5eb79ad2939c031a
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/video_generation/do_joint_audio_video_generation_models_understand_physics/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/video_generation/do_joint_audio_video_generation_models_understand_physics/) for clean math rendering, diagrams, and cross-venue search.

# Do Joint Audio-Video Generation Models Understand Physics?

**Conference**: NeurIPS 2026  
**arXiv**: [2605.07061](https://arxiv.org/abs/2605.07061)  
**Code**: [https://github.com/ZijunCui02/AV-Phys-Bench](https://github.com/ZijunCui02/AV-Phys-Bench)  
**Area**: Video Generation  
**Keywords**: joint audio-video generation, physical commonsense benchmark, cross-modal physical consistency, scene evolution dynamics, agentic evaluation  
**Web**: [https://en.papernotes.org/NeurIPS2026/video_generation/do_joint_audio_video_generation_models_understand_physics/](https://en.papernotes.org/NeurIPS2026/video_generation/do_joint_audio_video_generation_models_understand_physics/)  

## TL;DR
This paper introduces AV-Phys Bench, the first benchmark for evaluating physical commonsense in joint audio-video generation across steady-state, event transition, and environment transition dynamics, along with AV-Phys Agent that integrates deterministic audio DSP measurement tools to expose severe physical consistency failures in state-of-the-art models.

## Background & Motivation
Joint text-to-audio-video generation models have undergone remarkable progress, with modern proprietary systems such as Seedance 2.0, Kling 3.0 Omni, and Veo 3.1, alongside open-source efforts like LTX-2.3 and Ovi, synthesizing high-fidelity video paired with synchronized audio. These advancements have spurred widespread anticipation that generative models are rapidly evolving into faithful "world simulators" capable of modeling the physical environment. However, beneath perceptual realism and superficial temporal alignment lies a fundamental concern: whether these architectures truly understand the physical mechanics and causal principles governing real-world audio-visual phenomena, or merely interpolate plausible-looking frames and sounds based on superficial training co-occurrences. In nature, visual and acoustic signals represent complementary observations of the exact same physical event, bound by identical causal laws—turning a volume knob visibly must monotonically boost loudness, and enclosing a ringing clock inside a foam-lined container must concurrently attenuate sound pressure and roll off high frequencies.

Existing generative evaluation benchmarks exhibit clear architectural and diagnostic blind spots. Visual-only physics benchmarks such as PhysicsIQ, PhyGenBench, VideoPhy-2, and PhyWorldBench focus exclusively on rigid-body collisions, fluid dynamics, or spatial gravity in the visual stream, ignoring sound entirely. Audio-oriented physics benchmarks like PhyAVBench test sound generation under controlled parameters but omit visual kinematics and joint dynamics. Conversely, standard joint audio-video benchmarks such as TAVGBench, JavisBench, VABench, and SAVGBench predominantly assess semantic relevance, coarse temporal overlap, or spatial localization across static, isolated occurrences. None of these benchmarks evaluate whether cross-modal physical causal consistency is preserved as scenes dynamically evolve over time, nor can they determine whether generative models possess genuine physical reasoning or simply reproduce dataset priors.

To bridge this critical gap, this work introduces AV-Phys Bench, the first comprehensive benchmark designed to assess physical commonsense in joint audio-video generation, accompanied by AV-Phys Agent, an automated ReAct evaluator. **The core idea is to formalize audio-visual physics evaluation into a three-level scene-evolution taxonomy spanning steady states, event transitions, and environment transitions alongside adversarial anti-physics probes, evaluated via a five-dimension rubric and a ReAct agent augmented with deterministic digital signal processing (DSP) measurement tools.**

## Method

### Overall Architecture
The AV-Phys Bench framework comprises three interconnected pillars: a physics-grounded scene-evolution prompt taxonomy, a fine-grained five-dimension rubric system, and an automated agentic evaluator coupled with a human validation reference. At the input stage, the benchmark establishes 321 human-curated prompts (268 physics-following prompts and 53 adversarial Anti-AV-Physics control prompts) paired with prompt-specific yes/no rubric statements. Evaluated models generate 8-second, 16:9 audio-video clips under standardized generation settings. At the evaluation stage, clips are assessed across two parallel tracks: a gold-standard panel of 10 human annotators (with 3 independent raters per clip aggregated via majority vote and strict conjunction) and AV-Phys Agent, a scalable ReAct-style evaluator powered by Gemini 3.1 Pro Preview that dynamically triggers deterministic audio DSP tools before returning structured verdicts.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Text Prompts Input<br/>(321 prompts: 268 physics-following + 53 anti-physics)"] --> B["Scene-Evolution Physics Taxonomy<br/>Steady State / Event Transition / Env. Transition"]
    B --> C["Multimodal Audio-Video Generators<br/>(Proprietary APIs / Open-source 8s clips)"]
    C --> D["Five-Dimension Rubric System<br/>V-SA / A-SA / V-PC / A-PC / AV-PC"]
    D --> E["AV-Phys Agent Evaluator<br/>ReAct reasoning loop with tool calling"]
    E --> F["Deterministic Audio DSP Tools<br/>F0 pitch / LUFS loudness / RT60 reverb / AV-align"]
    F -->|structured measurement evidence| E
    E --> G["Strict Conjunction Boolean Verdicts<br/>(SA / PC / Both aggregated pass rates)"]
```

### Key Designs

**1. Scene-Evolution Physics Taxonomy: Grounding Physical Causality Across Static and Dynamic Transitions**
Conventional benchmarks evaluate isolated, single-event audio-visual clips, failing to probe whether physical laws hold when an action alters source state or environment. To resolve this limitation, this design models the three fundamental determinants of physical audio-visual phenomena—the source entity, actions applied to the source, and propagation path/surroundings—into three distinct scene categories: (1) **Steady State (C1)**, where source and environment remain constant over time, testing intrinsic physical traits like material-dependent resonance (e.g., metal versus wood ringing) and natural temporal decay; (2) **Event Transition (C2)**, where an external action dynamically alters the vibrating body (e.g., changing string length/tension to shift pitch, varying strike force to modulate loudness); and (3) **Environment Transition (C3)**, where the source remains unchanged but the acoustic path and surroundings transform (e.g., sound transmission in water, vacuum attenuation, passing through heavy doorways). Crucially, each category includes an **Anti-AV-Physics** subcategory where prompts explicitly request physically impossible events (e.g., a cat opening its mouth to produce a perfectly synchronized dog bark, or sealing a helmet making speech brighter and louder). This diagnostic probe tests whether models possess generalizable physical generative knowledge or are merely bound to memorized physical priors.

**2. Decoupled Five-Dimension Rubric: Disentangling Semantic Adherence from Cross-Modal Physical Coupling**
Conflating overall perceptual realism with physical correctness obscures critical failure modes where a model satisfies prompt semantics while violating real-world mechanics. This design formulates a rigorous five-dimension evaluation rubric: (1) Visual Semantic Adherence (V-SA) and (2) Audio Semantic Adherence (A-SA), which verify the presence of prompt-described entities and sounds; (3) Visual Physical Commonsense (V-PC) and (4) Audio Physical Commonsense (A-PC), which assess within-modality physical plausibility such as rigid-body motion, material deformation, spectral decay, and acoustic dispersion; and (5) **Cross-Modal Physical Commonsense (AV-PC)**, the primary novel axis of the benchmark, which verifies that the visual and acoustic streams correspond to the exact same physical event. AV-PC specifically inspects causal coupling (audible effect strictly follows visual cause), temporal coupling (audio onset aligns with visual contact within human-perceptible tolerance $\Delta_{\text{ms}}$), spatial coupling (stereo lateralization matches visual coordinates), and source-identity coupling (acoustic timbre matches visual material and dimensions). Dimension scores are aggregated under strict logical conjunction:

$$SA = \text{V-SA} \land \text{A-SA}, \quad PC = \text{V-PC} \land \text{A-PC} \land \text{AV-PC}, \quad Both = SA \land PC$$

A clip passes a dimension only if every single constituent yes/no statement is positive, preventing superficial realism from masking causal desynchronization.

**3. AV-Phys Agent Evaluator: ReAct Reasoning Grounded in Deterministic Audio DSP Tools**
Directly utilizing multimodal language models as holistic judges (MLLM-as-judge) introduces severe hallucinations and uncertainty when evaluating continuous physical quantities such as millisecond-level onset offsets, fractional-decibel loudness shifts, or subtle fundamental frequency contours. AV-Phys Agent resolves this by implementing a two-stage ReAct pipeline backed by Gemini 3.1 Pro Preview. In Stage 1, the agent observes the video clip and dynamically triggers ten deterministic DSP tools based on the rubric statements:
- `dsp_detect_onsets` and `dsp_av_align`: Leverage librosa onset detection against agent-supplied visual contact timestamps to measure cross-modal temporal alignment error $\Delta_{\text{ms}}$ (using a 100 ms just-noticeable-difference threshold) and causal event order;
- `dsp_pitch_at_onsets` and `dsp_pitch_contour`: Employ Praat autocorrelation to measure fundamental frequency $f_0$ (Hz) and verify monotonic pitch trends across consecutive strikes (e.g., ascending xylophone bars, water filling a glass);
- `dsp_loudness_contour` and `dsp_compare_segments`: Utilize pyloudnorm (ITU-R BS.1770 / EBU R128) to measure integrated and windowed LUFS, quantifying pre- and post-transition energy deltas $\Delta\text{LUFS}$;
- `dsp_spectral_features` and `dsp_estimate_rt60`: Compute spectral centroid, 85% rolloff, and Schroeder backward integration reverberation time $RT_{60}$ to assess barrier attenuation and enclosure geometry;
- `dsp_stereo_balance` and `dsp_silence_analysis`: Measure ITD/ILD inter-channel balance contours and RMS silence ratios (below $-50$ dB) for vacuum or mute conditions.
In Stage 2, these quantitative measurements are injected as structured context into a JSON-schema-constrained verdict prompt, producing reliable boolean classifications closely aligned with human expert consensus.

## Key Experimental Results

### Main Results
AV-Phys Bench evaluates three premier commercial proprietary models (Seedance 2.0, Kling 3.0 Omni, Veo 3.1) and four representative open-source models (LTX-2.3, Ovi 1.1, JavisDiT++, MagiHuman) across 268 physics-following prompts. The fine-grained human evaluation results across the five dimensions are detailed below:

| Model Tier | Model Name | V-SA (↑) | A-SA (↑) | V-PC (↑) | A-PC (↑) | AV-PC (↑) |
|---|---|---|---|---|---|---|
| Proprietary | **Seedance 2.0** | **0.940** | **0.933** | **0.840** | **0.769** | **0.750** |
| Proprietary | Kling 3.0 Omni | 0.925 | 0.840 | 0.716 | 0.489 | 0.556 |
| Proprietary | Veo 3.1 | 0.877 | 0.854 | 0.519 | 0.425 | 0.422 |
| Open-source | LTX-2.3 | 0.519 | 0.567 | 0.295 | 0.209 | 0.239 |
| Open-source | Ovi 1.1 | 0.325 | 0.351 | 0.127 | 0.090 | 0.075 |
| Open-source | JavisDiT++ | 0.239 | 0.325 | 0.063 | 0.086 | 0.019 |
| Open-source | MagiHuman | 0.116 | 0.198 | 0.052 | 0.071 | 0.049 |

Across the three scene categories, human evaluation scores under strict conjunction (SA, PC, Both) demonstrate substantial degradation when moving from static configurations to dynamic transitions:

| Model Name | C1 Steady PC (n=127) | C2 Event Trans. PC (n=105) | C3 Env. Trans. PC (n=36) | Overall PC (n=268) | Overall Both (n=268) |
|---|---|---|---|---|---|
| **Seedance 2.0** | **0.720** | **0.535** | **0.719** | **0.660** | **0.653** |
| Kling 3.0 Omni | 0.492 | 0.186 | 0.281 | 0.343 | 0.336 |
| Veo 3.1 | 0.322 | 0.105 | 0.172 | 0.216 | 0.213 |
| LTX-2.3 | 0.161 | 0.023 | 0.078 | 0.097 | 0.086 |
| Ovi 1.1 | 0.025 | 0.012 | 0.000 | 0.015 | 0.011 |
| JavisDiT++ | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| MagiHuman | 0.008 | 0.000 | 0.000 | 0.004 | 0.004 |

### Ablation Study
The evaluation of AV-Phys Agent configurations against the ungrounded MLLM-as-judge baseline and human majority labels highlights the indispensability of deterministic DSP tooling:

| Evaluator Setup | V-SA Agree | A-SA Agree | V-PC Agree | A-PC Agree | AV-PC Agree | Mean ± Std | Ranking Pearson $r$ |
|---|---|---|---|---|---|---|---|
| MLLM-as-judge (No Tools) | 0.797 | 0.735 | 0.754 | 0.617 | 0.691 | 0.719 ± 0.068 | 0.890 |
| **Agent + Audio DSP (AV-Phys Agent)** | **0.817** | **0.765** | **0.796** | **0.767** | **0.760** | **0.781 ± 0.025** | **0.934** |
| Agent + Visual Tools (Crop/Frame) | 0.781 | 0.717 | 0.747 | 0.717 | 0.743 | 0.741 ± 0.027 | 0.888 |
| Agent + Audio & Visual Tools | 0.754 | 0.708 | 0.737 | 0.732 | 0.745 | 0.735 ± 0.018 | 0.847 |

On the 53 adversarial Anti-AV-Physics prompts, proprietary models exhibit massive performance drops, defaulting to physically plausible outputs rather than adhering to explicit counter-physical instructions:

| Proprietary Model | Physics-Following PC (Phys.) | Anti-Physics Adherence (Anti) | Relative Collapse (Drop %) |
|---|---|---|---|
| Seedance 2.0 | 0.660 | 0.208 | **68.5%** |
| Kling 3.0 Omni | 0.343 | 0.189 | **44.9%** |
| Veo 3.1 | 0.216 | 0.113 | **47.7%** |

### Key Findings
- **The Semantics-to-Physics Performance Cliff**: Performance degrades monotonically across all architectures from semantic adherence to unimodal physical plausibility, and further collapses on cross-modal physical consistency ($V\text{-}SA > V\text{-}PC > A\text{-}PC \ge AV\text{-}PC$). Seedance 2.0 drops from 0.940 on V-SA to 0.750 on AV-PC, while open-source models collapse to sub-0.25 levels, verifying that perceptual plausibility does not guarantee physical coherence.
- **Dynamic Transitions Form the Hardness Frontier**: Across all systems, Steady State (C1) performance consistently surpasses Event Transition (C2) and Environment Transition (C3). For example, Kling 3.0 Omni plummets from 0.492 on C1 to 0.186 on C2, and open-source models score near 0.000 on transition categories, demonstrating that sustaining static correlations is drastically easier than modeling causal dynamic chains.
- **Anti-Physics Probes Unmask Memorized Priors**: Proprietary leaders experience a 44.9% to 68.5% collapse when given prompts that deliberately contradict physical laws. When instructed to generate impossible combinations, models either hallucinate visual artifacts (e.g., generating water puddles on a dry gym floor to justify splash sounds) or ignore the instruction entirely, indicating an overreliance on memorized co-occurrence priors rather than compositional reasoning.
- **Acoustic DSP Tools Provide Critical Grounding**: Incorporating deterministic DSP tools provides dramatic gains in agreement on audio physics (+15.0% on A-PC) and cross-modal coupling (+6.9% on AV-PC), while narrowing across-dimension variance from 0.068 to 0.025. Conversely, visual tools degrade performance by competing for agent turn budgets and fragmenting full-clip video perception.

## Highlights & Insights
- **Causal Deconstruction of Scene Dynamics**: AV-Phys Bench moves beyond static audio-visual synchronization by categorizing physical evolutions into steady states, event transitions, and environmental propagation changes, targeting the core mechanics required for world simulation.
- **Adversarial Anti-Physics Diagnostic Probe**: Introducing deliberately counter-physical prompts provides an elegant methodology for isolating whether a generative system possesses generalizable physical reasoning or is merely constrained by training data bias.
- **Synergistic ReAct Agent Architecture**: Combining unconstrained multimodal reasoning with deterministic signal processing algorithms achieves expert-level evaluation fidelity with zero human intervention at scale.

## Limitations & Future Work
- **Language and Duration Constraints**: The current prompt benchmark is authored entirely in English and targets single-shot 8-second clips, leaving long-form video, multi-shot transitions, and multilingual prompts for future work.
- **Binary Metric Granularity**: Using strict yes/no boolean rubrics maximizes inter-annotator agreement but discards continuous error severity (e.g., exact degree of timing misalignment or frequency drift).
- **Backbone Model Dependency**: AV-Phys Agent currently relies on a single proprietary foundation model (Gemini 3.1 Pro Preview); extending to open-source multimodal omni-models and leveraging verifiable DSP rewards for RL post-training (RLVR) represent promising next steps.

## Related Work & Insights
- **vs PhyAVBench / PhyGenBench**: While PhyGenBench evaluates only visual mechanics without audio, and PhyAVBench adjusts physical variables to test isolated audio outputs, AV-Phys Bench is the first to systematically evaluate joint, evolving audio-visual physics under shared causal events.
- **vs TAVGBench / VABench**: Prior audio-visual generation benchmarks emphasize distribution metrics (FVD/FAD) and semantic text-alignment; AV-Phys Bench isolates micro-level causal, temporal, spatial, and source-identity physical consistency.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering benchmark formalizing joint audio-visual physical commonsense through scene evolutions and adversarial anti-physics testing.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous evaluation across 7 state-of-the-art models, 321 prompts, 58,000 human annotations, and comprehensive tool ablation.
- Writing Quality: ⭐⭐⭐⭐⭐ Highly organized, precise physical definitions, rigorous mathematical formulations, and compelling analytical narratives.
- Value: ⭐⭐⭐⭐⭐ Provides a foundational evaluation framework and diagnostic tool for the development of physically grounded world simulators.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ECCV 2026\] MMControl: Unified Multi-Modal Control for Joint Audio-Video Generation](https://en.papernotes.org/ECCV2026/video_generation/mmcontrol_unified_multi-modal_control_for_joint_audio-video_generation/)
- [\[ICLR 2026\] JavisDiT++: Unified Modeling and Optimization for Joint Audio-Video Generation](../../ICLR2026/video_generation/javisdit_unified_modeling_and_optimization_for_joint_audio-video_generation.md)
- [\[ECCV 2026\] OmniForcing: Unleashing Real-time Joint Audio-Visual Generation](https://en.papernotes.org/ECCV2026/video_generation/omniforcing_unleashing_real-time_joint_audio-visual_generation/)
- [\[NeurIPS 2026\] The Invisible Hand of Physics: When Video Diffusion Models Know More Than They Show](the_invisible_hand_of_physics_when_video_diffusion_models_know_more_than_they_sh.md)
- [\[NeurIPS 2026\] Physics-Informed Video Generation via Mixture-of-Experts Latent Alignment](https://en.papernotes.org/NeurIPS2026/video_generation/physics-informed_video_generation_via_mixture-of-experts_latent_alignment/)

</div>

<!-- RELATED:END -->
