---
title: >-
  [Paper Note] SayNext-Bench: Why Do LLMs Struggle with Next-Utterance Anticipation?
description: >-
  [NeurIPS 2026][LLM Evaluation][Next-Utterance Anticipation] Benchmarking multimodal next-utterance anticipation and introducing SayNext-Chat with cognitively inspired priming tokens.
tags:
  - NeurIPS 2026
  - LLM Evaluation
  - Next-Utterance Anticipation
  - Multimodal Dialogue
  - Semantic Priming
date: 2026-10-30
content_hash: 7d6c5e2a9b3f4180
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_evaluation/saynext-bench_why_do_llms_struggle_with_next-utterance_anticipation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_evaluation/saynext-bench_why_do_llms_struggle_with_next-utterance_anticipation/) for clean math rendering, diagrams, and cross-venue search.

# SayNext-Bench: Why Do LLMs Struggle with Next-Utterance Anticipation?

**Conference**: NeurIPS 2026  
**arXiv**: [2602.00327](https://arxiv.org/abs/2602.00327)  
**OpenReview**: [https://openreview.net/forum?id=OOXhN5Y5Xz](https://openreview.net/forum?id=OOXhN5Y5Xz)  
**Code**: [https://saynext.github.io/](https://saynext.github.io/)  
**Area**: LLM Evaluation  
**Keywords**: Large Language Model Evaluation, Next-Utterance Anticipation, Multimodal Dialogue, Priming Factors, Cognitively Inspired Architecture  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_evaluation/saynext-bench_why_do_llms_struggle_with_next-utterance_anticipation/](https://en.papernotes.org/NeurIPS2026/llm_evaluation/saynext-bench_why_do_llms_struggle_with_next-utterance_anticipation/)  

## TL;DR
Addressing the struggle of leading LLMs in anticipating human next-utterance behavior during multimodal dialogues, this paper introduces SayNext-Bench with a comprehensive multi-level evaluation suite and proposes SayNext-Chat, a cognitively inspired dual-route MLLM featuring learnable priming tokens.

## Background & Motivation
Recent years have witnessed remarkable breakthroughs in large language models (LLMs) and multimodal foundation models (MLLMs), empowering them to generate fluent, contextually appropriate, and coherent responses across diverse conversational domains. However, this surface-level communicative proficiency masks a fundamental cognitive gap: when tasked with anticipating what a human interlocutor will say next given the preceding question and the speaker's concurrent non-verbal reactions (such as subtle facial expressions, gaze shifts, and bodily gestures), leading proprietary systems like GPT-4o and Gemini 2.5, as well as open-source MLLMs, struggle markedly to produce semantically and intentionally consistent predictions.

This failure stems from a mechanistic divergence between artificial neural architectures and biological cognition. Human communication intrinsically relies on active predictive processing: listeners continuously leverage multimodal sensory cues to infer the interlocutor's latent cognitive and emotional states, pre-activating high-level anticipatory mental representations prior to speech. In sharp contrast, modern LLMs are primarily optimized for passive, statistical next-token prediction over static text corpora, which naturally overlooks non-verbal behavioral cues and lacks explicit top-down cognitive priors. Moreover, existing conversational benchmarks either focus narrowly on task-oriented dialogue state tracking or isolate discrete emotion recognition without grounding them in proactive communicative generation. **The core idea is to establish next-utterance anticipation as an expressive proxy task probing deep human-cognitive simulation in MLLMs, constructing SayNext-Bench with multi-level metrics across four generalization protocols, and designing SayNext-Chat, a dual-route framework fusing perceptual inputs with high-level cognitive priors via learnable priming tokens.**

## Method

### Overall Architecture
The SayNext task formalizes a conversational turn as a dyadic interactive unit. Given the preceding question utterance $T_A^{\mathcal{Q}}$ from an interlocutor and concurrent non-verbal visual expressions $V_B^{\mathcal{Q}}$ from the target speaker, the objective is to model the mapping $f_\theta: (T_A^{\mathcal{Q}}, V_B^{\mathcal{Q}}) \mapsto \tilde{T}_B^{\mathcal{R}}$ approximating the real response $T_B^{\mathcal{R}}$. To support this, the authors construct SayNext-PC (including SayNext-PC2K and SayNext-PC19K), capturing continuous-view, high-stakes press conference interactions where micro-expressions and gestures remain steadily observable.

SayNext-Chat implements a dual-route cognitive framework: a fast intuitive route maps multimodal perception directly into conversational tokens, while a deep cognitive route infers latent psychological priors via a structured priming codebook, injecting them as dedicated soft priming tokens alongside an explicit vector regression objective.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    InText["Question Text TAQ"] --> FastRoute
    InVid["Speaker Reaction Video VBQ"] --> VisBackbone["Visual Backbone InternViT"]
    VisBackbone --> FastRoute["Fast Intuitive Route<br/>MLP Visual Projection"]
    VisBackbone --> ConvLayers["Deep Cognitive Route<br/>2-Layer Conv + FC Network"]
    ConvLayers --> PrimeEmbed["Priming Projection & Token Generation<br/>Inject Priming Token into LLM"]
    ConvLayers --> PrimePred["Predicted Priming Vector"]
    Codebook["Priming Codebook<br/>20 Psychological Facets"] -.-> TargetVec["Target Priming Vector"]
    TargetVec -.-> MSELoss["Mean Squared Error Loss Lprim"]
    PrimePred --> MSELoss
    FastRoute --> LLM["LLM Backbone InternLM2.5"]
    PrimeEmbed --> LLM
    LLM --> OutText["Autoregressive Anticipated Response"]
    LLM --> CELoss["Autoregressive Cross-Entropy Loss Ljoint"]
    CELoss --> DynamicLoss["Dynamic Balanced Loss L = Ljoint + λprim Lprim"]
    MSELoss --> DynamicLoss
```

### Key Designs

**1. Cognitively Inspired Priming Codebook and Target Vector Induction: Distilling Latent Belief Priors**

Rooted in the cognitive psychology principle of semantic priming—where contextual exposure pre-activates relevant semantic memory networks—the method computationally formalizes high-level communicative priors over forthcoming speech. Using GPT-4.1 on training splits, recurrent behavioral and psychological characteristics are extracted and organized via $k$-means clustering. Evaluating cluster cohesion and separation using the Silhouette Coefficient across candidate settings identifies $k=20$ as optimal (balancing granularity against LLM annotation stability), yielding a standardized codebook of 20 bipolar factors (e.g., Perceived Pressure, Affect, Opponent Appraisal, Motivation). Each training response is assigned a target priming vector $\mathbf{y} \in [-1, 1]^{20}$, where sign captures polarity and magnitude reflects manifestation intensity, providing an explicit and structured supervision signal for communicative anticipation.

**2. Fast and Deep Dual-Route Prediction Architecture: Disentangling Perception and Cognitive Priors**

Reflecting dual-process cognitive theories, SayNext-Chat decouples direct perception from anticipatory prior inference. The fast route encodes video frames using InternViT-300M and maps them through an MLP projector into the text embedding space, concatenated with question tokens. The deep route processes the visual representations through a convolutional and fully connected adapter network that performs two roles: first, it projects into a 20-dimensional vector $\hat{\mathbf{y}}$ supervised by mean squared error against target vector $\mathbf{y}$; second, it produces a continuous embedding injected into InternLM2.5-7B as a dedicated **priming token**, prepended to the visual sequence. This architectural separation prevents semantic interference between low-level pixel features and high-level social cognition, enhancing output stability and intent fidelity.

**3. Multi-Level Evaluation Framework: Going Beyond Surface-Level Lexical Matching**

Given the intrinsic one-to-many nature of human dialogue, surface metrics such as BLEU-4 alone fail to evaluate anticipation quality. SayNext-Bench establishes a three-tier evaluation system:
- **Level 1: Lexical Similarity**: Captures surface n-gram overlap (BLEU-4, ROUGE-L) alongside semantic vector alignment (BERTScore-F1, Sentence-BERT);
- **Level 2: Emotion-Intention Consistency**: Measures continuous affective alignment using Valence and Arousal dimensions from the NRC-VAD lexicon, supplemented by dedicated classifiers evaluating 7-class discrete emotion consistency (DEC) and 9-class empathetic intention consistency (IC);
- **Level 3: Overall Alignment**: Employs frontier LLMs (GPT-4.1 and Gemini-2.5-Pro) as judges in blind pairwise preference rankings against reference utterances.

### Loss & Training
The overall training objective combines the autoregressive language modeling cross-entropy loss $\mathcal{L}_{\text{joint}}$ with the priming vector regression loss $\mathcal{L}_{\text{prim}}$:

$$\mathcal{L} = \mathcal{L}_{\text{joint}} + \lambda_{\text{prim}} \mathcal{L}_{\text{prim}}$$

To prevent the regression loss from perturbing token distributions during early training iterations, an exponential moving average (EMA) dynamic weighting scheme modulates $\lambda_{\text{prim}}$:

$$\lambda_{\text{prim}} = \min\left(\max\left(\frac{\tilde{\mathcal{L}}_{\text{prim}}^{(t)}}{\mathcal{L}_{\text{prim}}^{(0)} + \epsilon}, 0\right), 1\right)$$

$$\tilde{\mathcal{L}}_{\text{prim}}^{(t)} = \mu \tilde{\mathcal{L}}_{\text{prim}}^{(t-1)} + (1 - \mu) \mathcal{L}_{\text{prim}}^{(t)}$$

where smoothing factor $\mu = 0.99$. The model is optimized using AdamW with cosine learning rate decay initialized at $1 \times 10^{-4}$ on $2\times$ A100 GPUs. Both visual and language backbones are adapted using LoRA ($r=16$), while the priming adapter is trained from scratch.

## Key Experimental Results

### Main Results
Under the primary Subject-Dependent evaluation protocol on SayNext-PC2K, SayNext-Chat is benchmarked against commercial frontier models and open-source MLLMs:

| Model | LO-B (%) ↑ | LO-R (%) ↑ | SS-B ↑ | SS-S ↑ | CEC-V ↑ | CEC-A ↑ | DEC ↑ | IC ↑ | JGPT Win Rate ↑ | JGem Win Rate ↑ |
|---|---|---|---|---|---|---|---|---|---|---|
| No-vision (Text-only baseline) | 0.574 | 11.005 | 0.4921 | 0.2632 | 0.61549 | 0.69160 | 0.9037 | 0.8044 | — | — |
| InstructBLIP-7B | 0.466 | 8.679 | 0.4596 | 0.2856 | 0.50761 | 0.60748 | 0.6758 | 0.6424 | 7.26% | 9.33% |
| VideoLLaMA3-7B | 0.554 | 13.696 | 0.5397 | 0.4072 | 0.71166 | 0.75820 | 0.8450 | 0.7407 | 16.30% | 12.30% |
| LLaVA-NeXT-Video-7B | 0.472 | 12.143 | 0.4469 | 0.3715 | 0.63044 | 0.69315 | 0.8755 | 0.7894 | 17.93% | 15.70% |
| Emotion-LLaMA-7B | 0.380 | 14.046 | 0.5139 | 0.3478 | 0.78967 | 0.82126 | 0.5793 | 0.5348 | 6.81% | 5.48% |
| InternVL2-8B | 0.772 | 13.936 | 0.5468 | 0.4546 | 0.79863 | 0.81969 | 0.9064 | 0.8172 | 21.78% | 25.19% |
| GPT-4o (Commercial Frontier) | 1.081 | 14.623 | 0.5489 | 0.4415 | 0.79441 | 0.80838 | 0.9034 | 0.8053 | — | — |
| Gemini-2.5-Flash (Commercial) | 0.710 | 11.951 | 0.5300 | 0.3686 | 0.65538 | 0.70022 | 0.8663 | 0.7340 | — | — |
| **SayNext-Chat (Ours)** | **2.307** | **17.957** | **0.5651** | **0.4722** | **0.80140** | **0.82847** | **0.9378** | **0.8874** | **29.93%** | **32.00%** |

### Ablation Study
Ablations on InternVL2-8B and VideoLLaMA3-7B examine the effects of priming token integration versus prompt-based variants (reported as relative deltas $\Delta$ over the unadapted zero-shot baseline):

| Backbone | Variant Configuration | $\Delta$LO-B (%) ↑ | $\Delta$LO-R (%) ↑ | $\Delta$SS-B ↑ | $\Delta$SS-S ↑ | $\Delta$CEC-V ↑ | $\Delta$CEC-A ↑ | $\Delta$DEC ↑ | $\Delta$IC ↑ |
|---|---|---|---|---|---|---|---|---|---|
| InternVL2-8B | Factor in Prompt | -0.708 | -3.343 | -0.03988 | -0.07260 | -0.10859 | -0.08465 | -0.09979 | -0.09082 |
| InternVL2-8B | Vector in Prompt | -0.715 | -3.278 | -0.03517 | -0.06980 | -0.08949 | -0.08249 | -0.09642 | -0.12409 |
| InternVL2-8B | Only Finetune | +1.308 | +3.664 | +0.01870 | +0.01770 | -0.02506 | -0.01751 | +0.00768 | +0.03758 |
| InternVL2-8B | **Finetune + Priming (Ours)** | **+1.535** | **+4.021** | **+0.01830** | **+0.01760** | **+0.00277** | **+0.00878** | **+0.03139** | **+0.07017** |
| VideoLLaMA3-7B | Factor in Prompt | -0.425 | -2.189 | -0.01173 | -0.04620 | -0.01678 | -0.02802 | -0.00916 | -0.02984 |
| VideoLLaMA3-7B | Vector in Prompt | -0.445 | -1.931 | -0.00570 | -0.05310 | -0.02608 | -0.04135 | -0.02683 | -0.02981 |
| VideoLLaMA3-7B | Only Finetune | +1.309 | +3.586 | +0.02332 | +0.04560 | +0.06546 | +0.04309 | +0.06166 | +0.10080 |
| VideoLLaMA3-7B | **Finetune + Priming (Ours)** | **+1.558** | **+3.816** | **+0.02501** | **+0.05930** | **+0.07069** | **+0.04652** | **+0.07647** | **+0.12450** |

### Key Findings
- **Priming Synergizes with Fine-Tuning**: While conventional LoRA tuning increases surface lexical overlap, it often degrades continuous emotion alignment (Valence and Arousal); pairing fine-tuning with supervised priming tokens consistently resolves this trade-off, producing significant gains in intention (+0.0702) and discrete emotion consistency (+0.0314).
- **Failure of Textual Prompt Priming**: Injecting explicit factor descriptions or numerical vector strings directly into the prompt degrades performance across all levels, demonstrating that LLMs cannot effectively parse raw psychological coordinates via textual prompts alone.
- **Indispensability of Visual Non-verbal Signals**: The no-vision baseline lags noticeably behind SayNext-Chat on semantic similarity and affective metrics. Cross-attention analysis demonstrates that SayNext-Chat attends broadly across the entire facial region and expressive bodily gestures, whereas baseline models tend to fixate narrowly on the mouth.

## Highlights & Insights
- **Bridging Cognitive Neuroscience and Deep Generative Models**: Conceptually translating semantic priming and dual-route cognition into a modular codebook regression and soft-token injection pipeline equips conversational agents with predictive cognitive priors.
- **Holistic Benchmark Suite for Proactive Conversational Agents**: Formulating next-utterance anticipation with rigorous data curation across multi-level metrics, subject-dependent/independent splits, and cross-scenario settings (IEMOCAP) establishes a reliable testbed for social-cognitive user simulation.
- **Backbone-Agnostic Mechanism**: The priming factor induction and dual-route architecture generalize effectively across different open-source multimodal backbones (InternVL2, VideoLLaMA3).

## Limitations & Future Work
- **Intrinsic Stochasticity of Natural Utterances**: Due to the inherent one-to-many ambiguity of conversational speech, lexical overlap (BLEU-4) remains around 2.3%, highlighting the fundamental difficulty of exact token-level anticipation.
- **Complex Pragmatic Nuances**: The model exhibits lower accuracy when handling pragmatic phenomena such as irony, sarcasm, and playful humor, often falling back onto literal surface sentiments.
- **Single-Turn Scope**: The primary experiments focus on single-turn question-response pairs; dynamic modeling of evolving interpersonal relationship histories and multi-turn discourse trajectories remains an open frontier.

## Related Work & Insights
- **vs Multimodal Emotion Recognition (e.g., IEMOCAP, MELD, Emotion-LLaMA)**: Traditional emotion recognition frameworks isolate classification into static categorical labels; SayNext-Bench embeds emotional and intentional understanding into generative next-utterance anticipation.
- **vs Task-Oriented User Simulators (e.g., GenTUS, Agenda-Based Models)**: Previous simulators operate strictly on text-based goal tracking and slot filling; this work pioneers multimodal user simulation encompassing non-verbal visual cues and psychological priors.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates multimodal next-utterance anticipation and introduces an innovative priming token architecture.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluations covering 2K and 19K scales, zero-shot transfer on IEMOCAP, ablations, user studies, and LLM-as-Judge rankings.
- Writing Quality: ⭐⭐⭐⭐⭐ Well-structured narrative with rigorous formalization and clear cognitive framing.
- Value: ⭐⭐⭐⭐⭐ Establishes a foundational paradigm for proactive human–AI interaction, user simulation, and communicative intent modeling.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[AAAI 2026\] Do LLMs Really Struggle at NL-FOL Translation? Revealing Their Strengths via a Novel Benchmarking Strategy](../../AAAI2026/llm_evaluation/do_llms_really_struggle_at_nl-fol_translation_revealing_their_strengths_via_a_no.md)
- [\[NeurIPS 2026\] BBOWP-Bench: Evaluating LLMs on Black-Box Optimization Word Problems](https://en.papernotes.org/NeurIPS2026/llm_evaluation/bbowp-bench_evaluating_llms_on_black-box_optimization_word_problems/)
- [\[NeurIPS 2026\] L2-Bench: An Evaluation Benchmark for Measuring LLM Capabilities in Second Language Education](https://en.papernotes.org/NeurIPS2026/llm_evaluation/l2_bench_an_evaluation_benchmark_for_measuring_llm_capabilities_in_second_langua/)
- [\[ICML 2026\] Rethinking Psychometric Evaluation of LLMs: When and Why Self-Reports Predict Behavior](../../ICML2026/llm_evaluation/rethinking_psychometric_evaluation_of_llms_when_and_why_self-reports_predict_beh.md)
- [\[NeurIPS 2026\] MLS-Bench: A Holistic and Rigorous Assessment of AI Systems on Building Better AI](mls-bench_a_holistic_and_rigorous_assessment_of_ai_systems_on_building_better_ai.md)

</div>

<!-- RELATED:END -->
