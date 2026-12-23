---
title: >-
  [Paper Note] DuraS2ST: Chain-of-Thought and Reinforcement Learning for Duration-Aligned Speech-to-Speech Translation
description: >-
  [EMNLP 2026][Reasoning][Speech-to-Speech Translation] Addressing the critical challenge of acoustic duration mismatch in speech-to-speech translation, DuraS2ST reformulates duration alignment as a forward-planning reasoning task, generating an explicit chain-of-thought to deliberate lexical choices and phonetic sequence lengths, optimized via multi-modal GRPO with a smooth duration margin reward and modality-aware reward attribution.
tags:
  - "EMNLP 2026"
  - "Reasoning"
  - "Speech-to-Speech Translation"
  - "Isochronous Alignment"
  - "Chain-of-Thought Reasoning"
  - "Reinforcement Learning"
  - "Modality-Aware Reward Attribution"
date: "2026-11-10"
content_hash: "0000000000000000"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/llm_reasoning/duras2st_chain_of_thought_and_reinforcement_learning_for_duration_aligned__1525/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/llm_reasoning/duras2st_chain_of_thought_and_reinforcement_learning_for_duration_aligned__1525/) for clean math rendering, diagrams, and cross-venue search.

# DuraS2ST: Chain-of-Thought and Reinforcement Learning for Duration-Aligned Speech-to-Speech Translation

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.1525/)  
**Code**: [https://github.com/Mia11939/DuraS2ST](https://github.com/Mia11939/DuraS2ST)  
**Area**: LLM Reasoning  
**Keywords**: Speech-to-Speech Translation, Isochronous Alignment, Chain-of-Thought Reasoning, Reinforcement Learning, Modality-Aware Reward Attribution  
**Web**: [https://en.papernotes.org/EMNLP2026/llm_reasoning/duras2st_chain_of_thought_and_reinforcement_learning_for_duration_aligned__1525/](https://en.papernotes.org/EMNLP2026/llm_reasoning/duras2st_chain_of_thought_and_reinforcement_learning_for_duration_aligned__1525/)  

## TL;DR
Addressing the critical challenge of acoustic duration mismatch in speech-to-speech translation, DuraS2ST reformulates duration alignment as a forward-planning reasoning task, generating an explicit chain-of-thought to deliberate lexical choices and phonetic sequence lengths, optimized via multi-modal GRPO with a smooth duration margin reward and modality-aware reward attribution.

## Background & Motivation
Speech-to-speech translation (S2ST) plays an indispensable role in time-critical cross-lingual applications such as video dubbing and simultaneous interpretation. Beyond demanding high semantic fidelity and accurate preservation of speaker timbre and prosodic nuances, these scenarios impose strict isochrony constraints: the synthesized target speech must match the temporal duration of the source utterance. In video dubbing, duration discrepancy immediately results in severe audio-visual desynchronization, where prolonged target speech causes speech-to-lip drift and spills over into adjacent video shots, while truncated speech leaves awkward silences. Despite rapid advances in discrete acoustic unit modeling and large-scale speech language models (SLMs), prevailing systems autoregressively synthesize target speech without explicit temporal planning, leaving duration consistency an unresolved challenge.

Prior efforts to enforce duration alignment generally fall into two categories, both suffering from intrinsic mechanical limitations. Cascaded pipelines typically translate text and generate speech independently, resorting to post-hoc digital time-stretching or non-linear resampling to force length conformance. Such brute-force signal manipulations heavily warp speech naturalness, distort vocal timbre, and destroy prosodic cadence. On the other hand, modern end-to-end models introduce acoustic duration predictors, speed control tokens, or length conditioning embeddings to steer decoding. However, these methods treat duration strictly as a low-level acoustic constraint, forcing the acoustic decoder to passively squeeze or stretch speech frames. They inherently lack a high-level cognitive deliberation mechanism to negotiate the fundamental trade-off between lexical information density and phonetic articulatory duration. In contrast, professional human translators and voice actors resolve timing constraints through deliberate paraphrasing—carefully selecting vocabulary and syntactic structures with fitting syllable counts before vocal articulation.

Inspired by human dubbing practices, this paper reformulates duration-aligned S2ST from an acoustic post-processing problem into a symbolic forward-planning reasoning task. By leveraging the latent reasoning potential of a unified speech language model, the system first generates an explicit chain-of-thought (CoT) trajectory to plan target wording and calculate phonetic footprints in discrete symbolic space before emitting any acoustic token. **Core idea: formulate duration-aligned S2ST as a plan-then-synthesize reasoning framework, construct DuraSet-440K with phonetic reasoning supervision for cold-start initialization, and employ multi-modal GRPO with Duration Margin Reward (DMR) and Modality-Aware Reward Attribution (MARA) to optimize semantic fidelity and temporal isochrony jointly.**

## Method

### Overall Architecture
DuraS2ST is built upon Step-Audio-2-mini-Think, an omni-modal speech language model natively capable of interleaving text tokens and discrete acoustic tokens within a single autoregressive sequence. The framework follows a unified "think-then-speak" paradigm structured into two distinct training phases: Phase I performs full-parameter supervised fine-tuning (SFT) on DuraSet-440K, a newly curated large-scale corpus featuring phoneme-grounded reasoning traces; Phase II applies Group Relative Policy Optimization (GRPO) using a multi-dimensional reward design comprising semantic quality, a non-linear Duration Margin Reward (DMR), and an ordered control-tag format gate, with credits routed cleanly through Modality-Aware Reward Attribution (MARA).

During autoregressive generation, given a source speech representation $X_{src}$, the model first emits a reasoning trajectory $y_{CoT}$ enclosed by `<think>` and `</think>` tags, determining appropriate target lexical choices and evaluating syllable/phoneme counts against the source duration budget. Conditioned on this deliberate planning, the model transitions into `<tts_start>` and `<tts_end>` tags to generate an interleaved target sequence $y_{TA4}$, in which every translated text token is immediately paired with four discrete acoustic tokens, which are subsequently rendered into a synchronized speech waveform by the neural vocoder.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Source Speech X_src<br/>Extract acoustic representation & duration budget"] --> B["Phase I: DuraSet-440K SFT<br/>Bilingual duration-aligned corpus with phoneme CoT"]
    B --> C["Phase II: Multi-Modal GRPO<br/>Online rollout generation of G reasoning & speech streams"]
    C --> D["Duration Margin Reward (DMR)<br/>Log-Sigmoid soft constraint establishing feasible error margin"]
    D --> E["Modality-Aware Reward Attribution (MARA)<br/>Acoustic duration advantage restricted to speech span"]
    E --> F["Output: Interleaved y_TA4 & Synchronized Audio<br/>Strict duration alignment with high translation fidelity"]
```

### Key Designs
**1. DuraSet-440K Bilingual Reasoning Corpus: Resolving the Scarcity of Phoneme-Grounded Forward-Planning Supervision**

Conventional S2ST datasets lack explicit duration matching annotations and deliberative rationale traces. To establish supervised cold-start foundations, the authors developed DuraSet-440K, encompassing 440,705 parallel utterances (approximately 1,000 hours of speech). The construction pipeline comprises three rigorous stages: first, candidate extraction from LEMAS filters source utterances with natural durations (averaging 7.89s) and prompts GPT-4o to generate five stylistically varied translation candidates ranging from concise to verbose; second, an in-house duration-controllable zero-shot TTS model synthesizes each candidate using the source audio as a timbre prompt, where frame scaling factors are strictly bounded within $[0.5, 2.0]$ to avoid distortion, followed by hard multi-dimensional filtering across Fun-ASR word error rate ($\text{WER} \le 0.05$), absolute duration gap ($|\Delta d| \le 5\text{s}$), relative duration gap ($|\Delta d| / d_{src} \le 0.20$), and WavLM speaker verification cosine similarity ($\ge 0.86$); third, deterministic lexicon lookup (BigCiDian) maps candidate transcriptions to International Phonetic Alphabet (IPA) sequences, prompting GPT-4o to construct a 150–300 word rationale that explicitly deliberates wording alternatives, syllable footprints, and target duration budgets under a strict no-spoiler constraint.

**2. Duration Margin Reward (DMR): Resolving Degradation Caused by Rigid Absolute Regression Penalties**

During reinforcement learning, applying strict linear or mean-squared error penalties on duration discrepancies leads to severe policy collapse: minor natural pauses or articulatory variations are heavily penalized, forcing the model to compromise translation fidelity or produce unnaturally rushed or dragged speech. DuraS2ST models temporal alignment as a bounded feasible region via the non-linear Duration Margin Reward (DMR). Letting predicted and target acoustic token sequence lengths be $L_{pred}$ and $L_{tgt}$, the relative duration gap is computed as $\delta = |L_{pred} - L_{tgt}| / L_{tgt}$. Given an acceptable error threshold $\tau = 0.05$ (5% relative error tolerance) and smoothing scale $s = 0.02$, the signed margin is defined as $m = (\tau - \delta) / s$. The duration reward is formulated as a scaled Log-Sigmoid function:
$$R_{dur} = \frac{\sigma(\kappa \cdot \text{clip}(m, -B, B)) - \sigma(-\kappa B)}{\sigma(\kappa B) - \sigma(-\kappa B)}$$
where $\sigma(\cdot)$ denotes the Log-Sigmoid function, $\kappa = 0.5$ controls reward sharpness, and $B = 5$ sets the margin clipping bound, normalizing $R_{dur} \in [0, 1]$. This formulation grants maximum flat rewards to outputs within the $\pm 5\%$ tolerance window, concentrates sharp learning gradients across the recoverable $5\% \sim 15\%$ mismatch zone, and smoothly saturates for extreme outliers, stabilizing policy updates without compromising acoustic naturalness.

**3. Modality-Aware Reward Attribution (MARA): Resolving Cross-Modality Credit Contamination Across Reasoning and Speech**

Standard GRPO calculates a single scalar advantage by summing all reward components and uniformly broadcasts it across every generated token. In an interleaved multimodal rollout, the preceding span $P$ comprises textual CoT tokens, whereas the subsequent span $A$ contains interleaved text-acoustic tokens ($y_{TA4}$). Indiscriminately applying downstream acoustic duration penalties to preceding thinking tokens causes "Cross-Modality Reward Contamination": valid semantic planning and lexical reasoning are erroneously penalized for acoustic duration fluctuations stemming from the speech decoder. To insulate cognitive planning, MARA standardizes translation quality reward $R_{qua}$ (combining sentence-level SacreBLEU and reference-free COMETKiwi) and duration reward $R_{dur}$ independently within each group of $G$ rollouts to derive component advantages $\hat{A}_{qua}$ and $\hat{A}_{dur}$. Advantages are then attributed strictly according to token modality:
$$\hat{A}_t = \begin{cases} \hat{A}_{qua}^{(i)}, & t \in P \\ \hat{A}_{qua}^{(i)} + \hat{A}_{dur}^{(i)}, & t \in A \end{cases}$$
By shielding the reasoning span $P$ from duration error gradients while maintaining translation quality supervision across both spans, MARA allows the model to refine verbal reasoning unhindered by downstream acoustic variance.

### Loss & Training
The system employs a disciplined two-phase training protocol:

1. **Phase I: Supervised Fine-Tuning**: Full-parameter fine-tuning of Step-Audio-2-mini-Think on 8 NVIDIA A100-80GB GPUs using DeepSpeed ZeRO-3 with bfloat16 precision. Optimized using AdamW with learning rate $1 \times 10^{-5}$, 5% linear warmup, per-device batch size 1 with gradient accumulation 16 (effective global batch size 128), and maximum sequence length 16,384 tokens over 4,000 steps. The objective minimizes sequence autoregressive negative log-likelihood:
$$\mathcal{L}_{SFT}(\theta) = - \sum_{i=1}^N \log P_\theta(y_{CoT}^{(i)}, y_{TA4}^{(i)} \mid X_{src}^{(i)})$$
2. **Phase II: Multi-Modal GRPO Reinforcement Learning**: Initialized from the SFT checkpoint, LoRA adapters ($r=16, \alpha=32$) are attached to all linear projections and trained for 1,000 steps with learning rate $1.5 \times 10^{-5}$ and reference policy KL coefficient $\beta = 0.001$. For each query, $G=16$ rollouts are generated via vLLM at temperature 1.0. A deterministic binary format gate $g(Y) \in \{0, 1\}$ validates correct sequential order of `<think>`, `</think>`, `<tts_start>`, `<tts_end>`; raw rewards are multiplied by $g(Y)$ prior to MARA attribution ($r_k = g(Y) \cdot R_k$), ensuring malformed rollouts receive zero credit.

## Key Experimental Results

### Main Results
Evaluation was conducted on the out-of-domain CVSS-T benchmark (4,897 speech pairs; ZH $\to$ EN 6.3h, EN $\to$ ZH 8.2h). Metrics evaluate translation fidelity (Text-BLEU, Speech-BLEU via Whisper/Paraformer, reference-based COMET), acoustic/speaker preservation (SECS via WavLM), and duration consistency (SLC-0.2 and SLC-0.4 denoting percentage of samples within $\pm 20\%$ and $\pm 40\%$ duration ratio; MADE denoting mean absolute duration error in seconds; MRDE denoting mean relative duration error).

| Model Category | System / Variant | Direction | Text-BLEU↑ | Speech-BLEU↑ | COMET↑ | SECS (Timbre)↑ | SLC-0.2 (±20%)↑ | MADE (s)↓ | MRDE↓ |
|---|---|---|---|---|---|---|---|---|---|
| Commercial Reference | GPT-4o | ZH $\to$ EN | – | 23.13 | 0.710 | 0.018 | 0.442 | 1.59s | 0.246 |
| Omni SLM | Qwen2.5-Omni-7B | ZH $\to$ EN | 10.86 | 10.82 | 0.638 | 0.142 | 0.190 | 7.85s | 1.310 |
| Omni SLM | Kimi-Audio | ZH $\to$ EN | 19.87 | 13.91 | 0.698 | 0.188 | 0.429 | 2.56s | 0.462 |
| Traditional S2ST | SeamlessM4T-v2-Large | ZH $\to$ EN | 23.57 | 22.77 | 0.704 | 0.041 | 0.312 | 2.06s | 0.310 |
| Isochronous Baseline | UniSS (Quality) | ZH $\to$ EN | 25.86 | 24.54 | 0.780 | 0.309 | 0.913 | 0.74s | 0.125 |
| Base Backbone | DuraS2ST-Baseline | ZH $\to$ EN | 24.14 | 23.09 | 0.740 | 0.453 | 0.305 | 2.22s | 0.396 |
| Full Proposed | **DuraS2ST-Think-RL** | **ZH $\to$ EN** | **28.71** | **25.88** | **0.794** | **0.518** | **0.934** | **0.42s** | **0.068** |
| Commercial Reference | GPT-4o | EN $\to$ ZH | – | 31.46 | 0.845 | 0.051 | 0.565 | 1.09s | 0.253 |
| Traditional S2ST | SeamlessM4T-v2-Large | EN $\to$ ZH | 26.66 | 24.36 | 0.767 | 0.055 | 0.660 | 0.89s | 0.183 |
| Isochronous Baseline | UniSS (Quality) | EN $\to$ ZH | 33.03 | 32.16 | 0.828 | 0.315 | 0.984 | 0.34s | 0.067 |
| Base Backbone | DuraS2ST-Baseline | EN $\to$ ZH | 27.57 | 26.92 | 0.821 | 0.333 | 0.487 | 2.04s | 0.629 |
| Full Proposed | **DuraS2ST-Think-RL** | **EN $\to$ ZH** | **31.47** | **30.43** | **0.834** | **0.379** | **0.997** | **0.23s** | **0.038** |

### Ablation Study
To isolate the progressive contributions of SFT data, chain-of-thought supervision, reinforcement learning, and the duration margin reward, the authors evaluated ablation variants on CVSS-T alongside Zero-GRPO configurations (RL directly initialized from base SLM without DuraSet-440K SFT):

| Experimental Variant | Training Setup & Configuration | EN-ZH SLC-0.2↑ | EN-ZH MADE (s)↓ | ZH-EN SLC-0.2↑ | ZH-EN MADE (s)↓ | ZH-EN AVGBLEU↑ | Core Observation & Impact |
|---|---|---|---|---|---|---|---|
| Step-Audio-2-mini-Think | Base backbone, zero in-domain training | 0.487 | 2.04s | 0.305 | 2.22s | 23.62 | Severe duration drift, lacks temporal control |
| DuraS2ST-Instruct | DuraSet-440K SFT without `<think>` CoT | 0.981 | 0.63s | 0.926 | 1.31s | 26.12 | SFT data significantly narrows duration error |
| DuraS2ST-Think | DuraSet-440K SFT with explicit `<think>` CoT | 0.993 | 0.18s | 0.930 | 0.48s | 24.88 | Explicit CoT cuts MADE by >60% to sub-second |
| **DuraS2ST-Think-RL** | **SFT + Full Multimodal GRPO** | **0.997** | **0.23s** | **0.934** | **0.42s** | **27.30** | **Highest translation quality & duration consistency** |
| Zero-GRPO (Full) | GRPO directly on base SLM (no SFT) | 0.455 | 1.15s | 0.302 | 1.97s | – | Demonstrates RL capability to optimize duration directly |
| Zero-GRPO (w/o Rdur) | Zero-GRPO with Duration Margin Reward removed | 0.448 | 1.83s | 0.319 | 1.93s | – | MADE degrades rapidly, validating DMR necessity |

### Key Findings
- **Explicit reasoning trajectories drive sub-second duration synchronization**: Comparing DuraS2ST-Instruct against DuraS2ST-Think proves the pivotal utility of cognitive forward planning. Holding training data identical, the inclusion of the `<think>` trajectory reduced mean absolute duration error (MADE) from 0.63s to 0.18s on EN $\to$ ZH and from 1.31s to 0.48s on ZH $\to$ EN, confirming that symbolic deliberation over phoneme sequence lengths before speech synthesis prevents downstream acoustic divergence.
- **Multimodal GRPO expands the Pareto frontier of quality and duration**: While SFT with CoT slightly constricted ZH $\to$ EN AVGBLEU (24.88) due to stringent length pressure, multi-dimensional GRPO boosted AVGBLEU to 27.30 while further trimming MRDE to 0.068. The combination of DMR and MARA successfully optimizes non-differentiable sequence metrics without compromising acoustic fidelity.
- **Zero-GRPO validates DMR as an autonomous soft constraint**: Applying GRPO with DMR directly to the un-finetuned backbone halved EN $\to$ ZH MADE from 2.04s to 1.15s without any duration-aligned demonstration data; removing DMR caused MADE to rebound to 1.83s, highlighting its robustness as an optimization driver.

## Highlights & Insights
- **Reconceptualizing acoustic duration control as cognitive verbal planning**: Instead of treating temporal alignment as digital signal compression or black-box acoustic conditioning, DuraS2ST mimics human voice actors by deliberating wording and syllable count before speech articulation.
- **Modality-Aware Reward Attribution (MARA)**: Identifies and remedies cross-modality credit assignment contamination in interleaved generation, establishing a reusable paradigm where cognitive reasoning tokens are protected from downstream physical rendering penalties.
- **Log-Sigmoid Duration Margin Reward (DMR)**: Innovatively replaces rigid distance penalties with a smooth feasible-region reward that tolerates micro-variations while delivering targeted gradients on recoverable timing gaps.

## Limitations & Future Work
- **Inference Latency in Think-then-Speak Generation**: Requiring full autoregressive generation of the CoT rationale before emitting speech tokens increases the Real-Time Factor (RTF) from 0.50 to 2.99 on a single A100 GPU, rendering the current architecture well-suited for offline dubbing but unsuitable for streaming simultaneous translation.
- **Language Pair Generalization**: Empirical verification is currently focused on Chinese-English bidirectional translation. Expanding to morphologically complex or agglutinative language families remains an important validation frontier.
- **Future Directions**: Exploring fine-grained streaming CoT mechanisms where semantic planning and discrete acoustic token emission interleave chunk-by-chunk at the clause level.

## Related Work & Insights
- **vs UniSS (Cheng et al., 2025b)**: UniSS also employs unified modeling and structured CoT prompting; DuraS2ST distinguishes itself through phoneme-grounded rationale synthesis and multimodal GRPO with MARA, achieving superior ZH $\to$ EN translation accuracy (AVGBLEU 27.30 vs 25.20) and higher speaker timbre fidelity (SECS 0.518 vs 0.309).
- **vs SeamlessM4T (Meta, 2023a/b)**: While SeamlessM4T supports massively multilingual acoustic mapping, it lacks explicit forward duration planning, resulting in substantial duration drift (MADE 0.89s–2.06s; SLC-0.2 31%–66%); DuraS2ST achieves 93%–99% SLC-0.2, fulfilling industrial dubbing requirements.
- **vs VideoDubber (Wu et al., 2023)**: VideoDubber relies on cascaded text translation with duration-conditioned embeddings followed by separate TTS; DuraS2ST realizes a fully end-to-end speech language model that bypasses acoustic time-stretching artifacts.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Pioneering reformulation of duration-aligned S2ST into symbolic CoT reasoning and multi-modal RL]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Extensive quantitative evaluation on CVSS-T, human MOS study, detailed ablations, and Zero-GRPO analysis]
- Writing Quality: ⭐⭐⭐⭐⭐ [Exemplary structure, rigorous mathematical formulations, and coherent technical narratives]
- Value: ⭐⭐⭐⭐⭐ [High industrial and academic significance for automated video dubbing, virtual avatar synthesis, and multimodal post-training]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[EMNLP 2026\] HoliTok: A Continuous Holistic Tokenization with Robust Dual Capabilities of Speech Generation and Understanding](holitok_a_continuous_holistic_tokenization_with_robust_dual_capabilities_of_spee.md)

</div>

<!-- RELATED:END -->
