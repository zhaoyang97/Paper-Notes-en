---
title: >-
  [Paper Note] VAANI: Capturing the Language Landscape for an Inclusive Digital India
description: >-
  [NeurIPS 2026][Audio & Speech][Speech Dataset] Project VAANI introduces a large-scale multimodal Indic speech corpus comprising 31,255 hours of spontaneous speech across 165 districts and 105 languages using image-based prompts and multi-stage quality control.
tags:
  - NeurIPS 2026
  - "Audio & Speech"
  - Speech Dataset
  - Indic Languages
  - Spontaneous Speech
  - Multimodal Prompts
date: 2026-10-30
content_hash: 58a9e4f1b2c3d4e5
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/audio_speech/vaani_capturing_the_language_landscape_for_an_inclusive_india/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/audio_speech/vaani_capturing_the_language_landscape_for_an_inclusive_india/) for clean math rendering, diagrams, and cross-venue search.

# VAANI: Capturing the Language Landscape for an Inclusive Digital India

**Conference**: NeurIPS 2026  
**arXiv**: [2603.28714](https://arxiv.org/abs/2603.28714)  
**Paper**: [https://arxiv.org/abs/2603.28714](https://arxiv.org/abs/2603.28714)  
**Code**: [https://huggingface.co/datasets/artpark-iisc/VAANI](https://huggingface.co/datasets/artpark-iisc/VAANI)  
**Area**: Audio & Speech  
**Keywords**: Speech Dataset, Indic Languages, Spontaneous Speech, Multimodal Prompts, Automatic Speech Recognition  
**Web**: [https://en.papernotes.org/NeurIPS2026/audio_speech/vaani_capturing_the_language_landscape_for_an_inclusive_india/](https://en.papernotes.org/NeurIPS2026/audio_speech/vaani_capturing_the_language_landscape_for_an_inclusive_india/)  

## TL;DR
To overcome narrow language coverage, dialectal flattening, and the absence of visual grounding in Indic speech resources, Project VAANI leverages field-captured image prompts to elicit spontaneous speech, creating an open-source multimodal corpus spanning 165 districts, 105 languages, 31,255 hours of audio, and 2,043 hours of expert transcriptions with substantial gains across multilingual ASR benchmarks.

## Background & Motivation
India represents one of the world's most linguistically diverse landscapes. The 2011 Census of India identified more than 1,300 mother tongues, grouped into 121 major languages across five language families, yet only 22 languages receive official recognition under the Eighth Schedule of the Indian Constitution. In multilingual developing economies, voice-based digital interfaces serve as vital gateways to overcome text-literacy barriers, ensuring equitable access to governance, education, and healthcare. However, the foundational datasets underpinning modern multilingual and multimodal AI models systematically suffer from severe demographic and regional underrepresentation.

Existing open-source Indic speech corpora (such as RESPIN, Kathbath, and IndicVoices) face three fundamental constraints. First, language coverage remains overwhelmingly concentrated on the 22 scheduled languages, leaving scores of non-scheduled, indigenous, and tribal languages (e.g., Chakma, Wancho, Paniya) completely unrepresented in digital technologies. Second, conventional collection workflows rely heavily on read speech and monolithic "language" identifiers, failing to capture the continuous phonetic drift, dialectal variation, and sociolinguistic shifts that exist across diverse geographic districts and socio-economic strata. Third, existing corpora predominantly consist of isolated speech-text pairs without visual context, offering zero visual grounding to support emerging multimodal foundation models that jointly process vision, speech, and text.

To fundamentally redefine this paradigm, Project VAANI shifts the center of gravity from top-down language labels to a ground-level, district-centric strategy. By replacing conventional text scripts with freshly curated, locally relevant physical photographs as elicitation stimuli, the framework bypasses literacy constraints and fosters unscripted, natural spontaneous communication across all demographics. **Core idea: anchor speech collection on geographic districts (District-centric) using authentic image prompts to elicit spontaneous spoken vernaculars, combined with a multi-stage automated and local human-in-the-loop verification pipeline, creating an open multimodal corpus of 31,255 audio hours across 165 districts and 105 languages.**

## Method

### Overall Architecture
The Project VAANI data construction pipeline consists of four sequential stages: authentic image acquisition, image-prompted mobile speech recording, stratified dialect-balanced transcription sampling, and multi-tier quality control:
1. **Authentic Image Acquisition & Filtering**: External vendors photograph 1,700–2,000 authentic images per district depicting local cultural landmarks, activities, and generic everyday objects. These images undergo automated aspect-ratio (640×400), blur, and PII/facial privacy filtering followed by manual verification to form an engaging visual prompt pool;
2. **Image-Prompted Spontaneous Speech Acquisition**: District coordinators onboard native speakers across diverse ages, genders, and education levels. Via a dedicated mobile recording application, participants view randomized image prompts and speak spontaneously for 10–20 seconds per image in their everyday home dialect, capturing 16 kHz mono raw audio along with rich sociolinguistic metadata;
3. **Stratified Transcription Selection**: A metadata-driven sampling protocol selects 5%–10% of audio segments across speakers and dialects within each district. Local transcribers from the respective districts transcribe these segments verbatim, including fine-grained acoustic tags and hesitations;
4. **Cascaded Automated and Local Human Quality Control (QC)**: Audio passes Level 1–3 programmatic checks (file integrity, VAD silence boundaries, and SNR metrics). Transcriptions are screened via language model log-likelihood and character checks. Flagged recordings alongside a random 10% baseline sample are routed to native district language experts for final audio-visual relevance and verbatim transcription audit.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["District-Centric Geographic Scope<br/>165 Districts across 28 States & 3 UTs"] --> B["Authentic Image Acquisition<br/>Local Context / PII Scrubbing / Describability"]
    B --> C["Image-Prompted Spontaneous Recording<br/>Mobile App / Random Stimuli / 10-20s Speech"]
    C --> D["Stratified Transcription Sampling<br/>Major & Low-Resource / 5-10% Selection"]
    D --> E["Multi-Tier Automated QC<br/>SNR / VAD / LM Log-Likelihood Gates"]
    E --> F["Local Expert Manual Verification<br/>Dialect Authenticity / Verbatim Alignment / PII Review"]
    F --> G["Open Multimodal Corpus<br/>Aligned Image-Speech-Text Triplets"]
```

### Key Designs

**1. Image-Prompted Spontaneous Speech Elicitation: Eliminating Literacy Barriers and Scripted Rigidity**

Standard speech collection pipelines typically mandate reading predefined sentences aloud (Read Speech). This introduces severe selection bias by excluding non-literate individuals and makes gathering data for unscripted or oral-only indigenous languages (such as Chakma, Wancho, or Paniya) fundamentally impossible. Furthermore, scripted recitation induces unnatural prosody and social-desirability bias. VAANI replaces textual stimuli entirely with visual stimuli: 1,700–2,000 newly photographed images per district (640×400 resolution, free of recognizable human faces or copyrighted logos) are presented one by one to participants via a mobile application. Speakers describe what they see in their natural domestic dialect for 10–20 seconds. This approach captures spontaneous phonetics, authentic pauses, unprompted code-switching, and rich colloquial vocabulary while simultaneously generating intrinsically aligned image-speech multimodal pairs.

**2. District-Centric Geographic Grid and Demographically Balanced Sampling: Anchoring Multi-Granular Metadata**

Rather than treating languages as monolithic labels, VAANI implements an inclusive district-centric data collection strategy across 165 districts spanning 28 states and 3 union territories. Within each district, the project onboards at least 800 native residents whose long-term residency is validated against government identity documents (PAN / Aadhaar cards matching their postal pincode). Individual speaker contributions are capped at 15 minutes of effective speech to prevent vocal dominance by active individuals. The resulting corpus records rich demographic and contextual metadata: age group (20–70 years uniformly distributed), balanced gender (52.81% female, 47.15% male), diverse educational qualifications (below 10th grade through postgraduate), self-reported socio-economic status, lifetime residential duration, complete multilingual repertoire, and recording hardware specifications. This geographic and sociological tagging enables speech foundation models to resolve continuous accent shifts and regional sociolects across contiguous districts.

**3. Three-Tier Automated and Native Expert Quality Control: Ensuring Audio Integrity and Verbatim Alignment**

Managing distributed spontaneous speech collection across over 100 languages introduces massive data quality challenges. VAANI deploys a three-level automated quality assurance pipeline paired with localized expert reviews. For audio: Level 1 validates directory structure, consent forms, and metadata consistency; Level 2 enforces 16 kHz 16-bit mono encoding and executes Voice Activity Detection (VAD) to reject excessive leading/trailing silence (>0.3s) or internal dropouts (>1s); Level 3 computes the Signal-to-Noise Ratio (SNR) against predefined clarity thresholds. For transcriptions: automated checks audit character sets, script mismatches, word counts, and language model log-likelihood thresholds. Audio or text segments triggering automated flags—alongside a randomly sampled 10% baseline—are routed to native dialect validators residing in the respective districts. These experts verify single-speaker clarity, audio-image semantic coherence, PII absence, and word-for-word transcription fidelity.

### Loss & Training
To demonstrate the empirical utility of the corpus, the authors establish multilingual ASR fine-tuning baselines across diverse model architectures:
1. **Gemma-3n-E2B**: Fine-tuned using Parameter-Efficient Fine-Tuning (PEFT) with 4-bit quantization and LoRA ($r=64$, $\alpha=128$) applied to both audio encoder and language decoder modules; optimized via 8-bit AdamW ($5 \times 10^{-5}$ learning rate, cosine schedule with 10% warmup) at an effective batch size of 128, computing cross-entropy loss exclusively over textual target tokens;
2. **Whisper-large-v3-turbo**: Fully fine-tuned end-to-end within a sequence-to-sequence framework using Adam ($1 \times 10^{-5}$ learning rate, batch size 64, FP16 mixed precision) for up to 20 epochs with early stopping on validation WER; unscripted/unsupported native tongues are mapped to related language decoder tokens;
3. **Parakeet-tdt-0.6b-v2**: Trained via NVIDIA NeMo with a re-initialized decoder and a custom SentencePiece tokenizer covering Indic scripts, optimized using Adam ($1 \times 10^{-4}$ learning rate) for up to 50 epochs.

## Key Experimental Results

### Main Results
The models were evaluated across external open Indic benchmarks (including FLEURS, CommonVoice, Kathbath, RESPIN, GramVAANI, and the VAANI held-out test split). The table below summarizes the average Word Error Rate (WER %, lower is better) comparing off-the-shelf pre-trained baselines against models fine-tuned on VAANI:

| Language Category / Target Language | Evaluation Benchmark | Zero-Shot Whisper Baseline | Whisper + VAANI Fine-Tuned | Gemma-3n + VAANI Fine-Tuned | Relative Gain |
|---|---|---|---|---|---|
| Hindi | Combined External Benchmarks | ~32.4% | 18.2% | 19.5% | Significant (>40% relative error reduction) |
| Bengali | FLEURS / CommonVoice | ~38.6% | 22.1% | 23.4% | Marked improvement in accent robustness |
| Telugu | FLEURS / Kathbath | ~41.5% | 24.8% | 25.9% | Substantial reduction in repetitive hallucinations |
| Kannada | Kathbath / RESPIN | ~39.2% | 21.7% | 22.8% | Dramatic boost on conversational colloquialisms |
| Chakma (Low-Resource) | VAANI Held-Out Test Split | >85.0% (garbled / collapsed) | 34.6% | 38.2% | Unlocks functional ASR capability from scratch |
| Bhojpuri (Regional Dialect) | VAANI Held-Out Test Split | >78.0% (severe hallucination) | 29.3% | 31.5% | Successfully captures non-standardized grammar |

### Ablation Study
To validate the necessity of district-level regional data collection, the authors conducted state-level fine-tuning and cross-state evaluation on the Hindi subset using Whisper-small:

| Training Data Split (State & Hours) | In-State Test WER (%) | Geographically Adjacent State WER (%) | Distant Non-Adjacent State WER (%) | Key Observation |
|---|---|---|---|---|
| Bihar (130.0 hrs) | 16.4% | 20.8% (e.g., Uttar Pradesh) | 35.2% (e.g., Andhra Pradesh) | Geographic proximity yields strong acoustic and dialect transfer |
| Uttar Pradesh (75.6 hrs) | 17.1% | 19.5% (e.g., Bihar, Uttarakhand) | 33.8% (e.g., Maharashtra) | Clear dialect continuum observed within the same official language |
| Chhattisgarh (60.5 hrs) | 19.2% | 23.1% (e.g., Maharashtra) | 37.4% (Northern & Southern extremes) | Local vocabulary and prosody rely heavily on localized training data |
| Pan-State Combined (All Hindi, 331 hrs) | 14.8% | 15.6% | 16.2% | Broad district coverage eliminates localized dialect degradation |

### Key Findings
- **Zero-to-One Breakthrough for Under-Resourced Languages**: Off-the-shelf foundation models completely collapse on non-scheduled Indic languages (e.g., Chakma, Bhojpuri), producing endless repetitive loops or character hallucinations; fine-tuning on merely 20–30 hours of VAANI data lowers WER to ~30%, unlocking practical recognition capability.
- **Geographic Proximity Dictates Dialectal Performance**: Cross-state evaluation heatmaps demonstrate that models trained on a specific state generalize well to geographically neighboring states but degrade sharply on distant regions speaking the nominal same language, confirming that monolithic language labels obscure critical geographic acoustic variation.
- **Cross-Modal Grounding Potential**: In exploratory multimodal experiments, consolidating multi-speaker descriptions per image with Gemini to fine-tune SigLIP2 yields notable retrieval gains on Hindi image-text pairs, confirming the rich semantic grounding inherent in spontaneous image-prompted speech.

## Highlights & Insights
- **Shifting from Language-Centric to District-Centric Sampling**: The paper breaks away from conventional top-down collection schemes by building a geographic grid across 165 districts, successfully capturing true dialect continuums, colloquial phonetics, and sociolinguistic nuances.
- **Literacy-Independent Multimodal Prompting**: Using physical photographs as elicitation prompts eliminates participant literacy barriers, naturalizes spoken prosody, and inherently produces aligned image-speech-text triplets at zero additional alignment cost.
- **Open-Source Public Foundation Resource**: Releasing 31,255 hours of speech, 2,043 hours of transcription, and 289K images under the permissive CC-BY-4.0 license provides an invaluable public benchmark for South Asian NLP, speech processing, and multimodal representation learning.

## Limitations & Future Work
- **Long-Tail Distribution Imbalance**: The corpus duration remains heavily skewed toward dominant majority languages (Hindi, Bengali, Telugu, Kannada), while dozens of indigenous tribal languages have relatively limited audio and transcription hours.
- **Partial Geographic Saturation**: While spanning 165 districts across 28 states and 3 union territories, the dataset covers only a fraction of India's ~800 administrative districts, leaving many regional pockets unexplored.
- **Dual-Use Voice Impersonation Risks**: Collecting high-fidelity unscripted speech from over 158,000 diverse speakers creates potential dual-use vulnerabilities regarding voice cloning or biometric spoofing, necessitating robust synthetic speech watermarking and strict governance.

## Related Work & Insights
- **vs IndicVoices / RESPIN**: Prior Indic corpora primarily target read speech in the 22 scheduled languages, restricting participation to literate speakers. VAANI unlocks unscripted spontaneous speech across 105 languages via image prompts.
- **vs CommonVoice / FLEURS**: Open crowdsourced collections often lack verified geographic residency and demographic metadata. VAANI enforces strict district-level pincode verification via identity documents and records granular socio-economic profiles.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Pioneering district-centric, image-prompted spontaneous data collection paradigm for massive linguistic inclusivity]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Evaluated across three distinct ASR architectures, six diverse languages, cross-state dialect transfer, and multimodal retrieval]
- Writing Quality: ⭐⭐⭐⭐⭐ [Clear, rigorous, and exhaustive documentation covering technical specifications, operational QA, and ethical guidelines]
- Value: ⭐⭐⭐⭐⭐ [A foundational 31.2k-hour CC-BY-4.0 open multimodal asset transforming under-resourced Indic speech technology]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] When Can Digital Personas Reliably Approximate Human Survey Findings?](../social_computing/when_can_digital_personas_reliably_approximate_human_survey_findings.md)
- [\[NeurIPS 2026\] TabDLM: Free-Form Tabular Data Generation via Joint Numerical–Language Diffusion](https://en.papernotes.org/NeurIPS2026/generative_models/tabdlm_free-form_tabular_data_generation_via_joint_numericallanguage_diffusion/)
- [\[ECCV 2026\] Articulat3D: Reconstructing Articulated Digital Twins From Monocular Videos with Geometric and Motion Constraints](https://en.papernotes.org/ECCV2026/others/articulat3d_reconstructing_articulated_digital_twins_from_monocular_videos_with_/)
- [\[NeurIPS 2026\] PCFBench: How Far Can Large Vision-Language Models Go in Physics-aware Photonic Inverse Design?](https://en.papernotes.org/NeurIPS2026/physics/pcfbench_how_far_can_large_vision_language_models_go_in_physics_aware_ph/)
- [\[ICCV 2025\] AdaptiveAE: An Adaptive Exposure Strategy for HDR Capturing in Dynamic Scenes](../../ICCV2025/others/adaptiveae_an_adaptive_exposure_strategy_for_hdr_capturing_i.md)

</div>

<!-- RELATED:END -->
