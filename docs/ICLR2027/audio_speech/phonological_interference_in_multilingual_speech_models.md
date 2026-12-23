---
title: >-
  [Paper Note] Phonological Interference in Multilingual Speech Models
description: >-
  [ICLR 2027][Audio & Speech][Phonological Interference] Identifies phonological interference in multilingual phoneme-level speech models, traces it causally to a 15D whitened language subspace, and proposes label-free Windowed Language Estimation (WLE) to remove 34%–69% of code-switching interference at inference time.
tags:
  - ICLR 2027
  - Audio & Speech
  - Phonological Interference
  - Code-Switching
  - Language Subspace
date: 2026-12-19
content_hash: 100f54136fe54de6
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/audio_speech/phonological_interference_in_multilingual_speech_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/audio_speech/phonological_interference_in_multilingual_speech_models/) for clean math rendering, diagrams, and cross-venue search.

# Phonological Interference in Multilingual Speech Models

**Conference**: ICLR 2027  
**arXiv**: [2610.11275](https://arxiv.org/abs/2610.11275)  
**OpenReview**: [https://openreview.net/forum?id=XSBrOVGVXn](https://openreview.net/forum?id=XSBrOVGVXn)  
**Paper**: [https://moranyanuka.github.io/phonological-interference](https://moranyanuka.github.io/phonological-interference)  
**Area**: Audio & Speech  
**Keywords**: Multilingual Speech Models, Phonological Interference, Code-Switching, Language Subspace, Inference-Time Intervention  
**Web**: [https://en.papernotes.org/ICLR2027/audio_speech/phonological_interference_in_multilingual_speech_models/](https://en.papernotes.org/ICLR2027/audio_speech/phonological_interference_in_multilingual_speech_models/)  

## TL;DR
This paper identifies phonological interference—a systematic failure mode where multilingual phoneme-level speech models infer a single language from global context and impose its phonology over local phoneme decisions—traces it causally to a 15-dimensional whitened language subspace, and introduces Windowed Language Estimation (WLE), an inference-time repair without external language labels that removes 34%–69% of interference across two phone recognizers and a TTS model while leaving monolingual performance virtually intact.

## Background & Motivation
Phoneme-level speech models operate directly on phonemes (IPA segments), the smallest sound units that distinguish words, making them indispensable for low-resource language documentation, non-native pronunciation assessment, and fine-grained speech synthesis. Yet representative universal phone recognizers such as POWSM and PhoneticXeus, as well as IPA-conditioned speech synthesis models like fine-tuned CosyVoice3, frequently fail on the exact inputs they are meant to handle: code-switched utterances that alternate between languages mid-sentence, and low-resource languages absent from training. A model that accurately transcribes or pronounces monolingual English and French in isolation will systematically replace English `[ɹ]` with French uvular `[ʁ]` when both languages appear in the same utterance.

Prior work on code-switched speech largely evaluates degradation through word-level metrics such as WER or relies on data augmentation and retraining, without pinpointing how phoneme-level errors arise internally. The underlying tension is straightforward: a single acoustic frame or IPA symbol carries minimal language identity, so models must rely on broader context to estimate the language; however, bidirectional encoders and long-context LMs implicitly assume a single training language across the entire utterance. Consequently, the global language estimate bleeds across code-switching boundaries or locks onto the nearest training language for unseen speech, overriding local phoneme predictions with the assumed language's inventory.

Drawing inspiration from low-dimensional language subspaces in multilingual text LLMs, the authors separate phonological interference from general accuracy loss via an unshared-versus-shared phoneme recall metric, locate the internal language subspace through whitened language centroids, verify its causal role via activation steering, and design a surgical inference-time fix. **Core idea: phonological interference in multilingual speech models is causally driven by a low-dimensional language subspace occupying under 2% of hidden dimensions, and replacing only each frame's coordinates in this subspace with the model's own estimate from a short local window (WLE) substantially removes code-switching interference without degrading monolingual accuracy.**

## Method

### Overall Architecture
The study progresses through four connected stages: quantifying interference, constructing the language subspace, verifying causality across speech paradigms, and repairing interference at inference time. First, the authors define an unshared phoneme recall drop metric alongside a linear language probe to isolate interference on code-switched and unseen-language speech. Second, they extract a 15-dimensional whitened language subspace from monolingual training centroids. Third, they steer monolingual hidden states toward a target language inside this subspace to causally reproduce interference in phone recognizers, TTS, and Whisper ASR. Finally, they introduce Windowed Language Estimation (WLE), which swaps only the language-subspace projection of global hidden states with projections computed from short local windows.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multilingual Speech / IPA Input<br/>(Code-Switched or Unseen Language)"] --> B["Unshared Phoneme Recall & Interference Metric<br/>Compare sep vs. tog to isolate interference"]
    B --> C["Whitened Low-Dimensional Language Subspace<br/>16 language centroids + Σw whitening → 15D basis"]
    C --> D["Causal Subspace Intervention & ASR Extension<br/>Steer monolingual speech → B to reproduce interference"]
    D --> E["Windowed Language Estimation (WLE)<br/>Replace subspace with 2s / 24-phoneme local estimate"]
    E --> F["Low-Interference Phoneme Transcript / Speech"]
```

### Key Designs

**1. Unshared Phoneme Recall & Interference Metric: Isolating phonological imposition from general accuracy drop**

Code-switching and out-of-distribution speech introduce acoustic and prosodic shifts that can lower overall accuracy, making raw PER insufficient to prove phonological interference. For any language pair $(A, B)$, the authors partition reference phonemes into **unshared phonemes** (present in one language but absent in the other, such as English `/θ/` and `/ɹ/` relative to French) and **shared phonemes** (present in both, such as `/t/`). An unshared phoneme counts as lost only when deleted or substituted by a phoneme from the other language, whereas shared phonemes require exact matches.

On code-switched utterances containing one span per language, each span is processed alone (`sep`) and together (`tog`), and interference is defined as the recall drop on the worse-performing span:

$$\Delta = r_{\min}^{\textsc{sep}} - r_{\min}^{\textsc{tog}}$$

Whereas a general accuracy drop lowers shared and unshared recall alike, phonological interference causes unshared recall to fall far more steeply. For unseen languages (DoReCo), where no `sep`/`tog` pair exists, a 16-class logistic regression probe identifies the training language the model assigns to each recording; ranking clips within each language into probe-confidence terciles tests whether stronger commitment to an assigned training language causes greater loss of phonemes that the assigned language lacks. For TTS evaluation, synthesized audio is force-aligned and split at the language boundary before independent transcription by PhoneticXeus so the evaluator's own interference does not contaminate scores.

**2. Whitened Low-Dimensional Language Subspace: Extracting causal language directions without optimization**

Probing reveals that adding a second language to the context sharply lowers a span's own-language probe score even when its audio is unchanged (e.g., dropping by 0.31–0.49 in POWSM and 0.29–0.30 in PhoneticXeus). To isolate the internal representation carrying this estimate without learned alignment optimization, the authors compute the mean hidden state (centroid) for each of the 16 training languages at every block; centered, these 16 centroids span at most 15 directions.

Orthogonal projection onto raw centroids mixes language separation with high-variance within-language acoustic directions and damages shared phonemes during intervention. Instead, the authors whiten the centroids using the average within-language covariance $\Sigma_w$ (regularized with ridge $\lambda = 10^{-3}\,\mathrm{tr}(\Sigma_w)/D$) and take the top-$k$ singular directions $V \in \mathbb{R}^{D \times k}$ with $k=15$, yielding the subspace projection:

$$\mathrm{proj}_{\mathrm{lang}}(\mathbf{h}) = \Sigma_w^{1/2} V V^\top \Sigma_w^{-1/2}\,\mathbf{h}$$

This 15-dimensional subspace accounts for less than 2% of each model's hidden width yet cleanly separates language identity from phonetic content, reducing the shared-to-unshared damage ratio from 0.37 to 0.29 in POWSM and from 0.29 to 0.23 in PhoneticXeus compared to unwhitened projection.

**3. Causal Subspace Intervention & ASR Extension: Reproducing interference and linking it to ASR language confusion**

To establish that the language subspace causally drives interference rather than merely correlating with language identity, the authors perform activation replacement on held-out monolingual utterances in language $A$. Across deep blocks (blocks 6–8 in POWSM, 14–18 in PhoneticXeus, 14–22 in CosyVoice3's LM, and 21–31 in Whisper's encoder), each frame's projection onto the language subspace is replaced by the centroid projection of target language $B$ while preserving all orthogonal components:

$$\mathbf{h} \leftarrow \mathbf{h} - \mathrm{proj}_{\mathrm{lang}}(\mathbf{h}) + \mathrm{proj}_{\mathrm{lang}}(\mathbf{c}_B)$$

Steering monolingual speech reproduces phonological interference directly: phone recognizers lose 86%–88% of unshared phoneme recall and TTS loses roughly half, while shared phonemes drop only a quarter to a third as much, with the single $A \to B$ direction accounting for 97% of the full 15D effect. Controls rule out generic disruption: equal-rank random subspaces yield $\Delta = 0.03\text{–}0.06$, global-mean erasure causes roughly half the drop without targeting any language, and steering toward a third language $C$ inserts virtually no $B$-specific phonemes while erasing $A$'s phonemes absent from $C$. Applying the identical edit to Whisper large-v3's encoder raises target language token probability by $+0.201$ and shifts transcript language confidence by $+0.221$, showing that phoneme-level interference and word-level ASR language confusion share the same encoder subspace.

**4. Windowed Language Estimation (WLE): Label-free inference-time local repair**

Because interference arises when a global language estimate overwrites the 15-dimensional language subspace, WLE restricts only that subspace to a local context window while leaving the remaining >98% of hidden dimensions intact to preserve global acoustic and prosodic coherence. At each edited block and frame, the subspace component is swapped with that of a local windowed encoding $\mathbf{h}_{\mathrm{win}}$:

$$\mathbf{h} \leftarrow \mathbf{h} - \mathrm{proj}_{\mathrm{lang}}(\mathbf{h}) + \mathrm{proj}_{\mathrm{lang}}(\mathbf{h}_{\mathrm{win}})$$

For phone recognizers, the audio is encoded twice—once globally and once in 2 s sliding windows with a 1 s hop, taking each frame's $\mathbf{h}_{\mathrm{win}}$ from the window where it lies furthest from an edge. For CosyVoice3 TTS, which takes IPA sequences, the utterance is generated in ~12-phoneme chunks aligned to word boundaries: in the **fixed window** mode, ~24 input phonemes centered on the chunk (~2 s of speech) are generated standalone without history, and their mean hidden states serve as $\mathbf{h}_{\mathrm{win}}$ while the chunk is generated with full preceding context; in the **span window** mode, the two language spans themselves serve as windows (using the switch boundary but no language labels). Because $\mathbf{h}_{\mathrm{win}}$ comes from the model's own representations of the same input, WLE requires no external language identifier and avoids distribution shifts from subtracting training-set centroids.

### A Worked Example
Consider a French–English code-switched sentence from SwitchLingua: *"Le Président américain a annoncé une décision importante aujourd'hui. Can you believe he revoked Biden's security clearance?"*. When the English span is processed alone (`sep`), all three models accurately produce English-specific phonemes such as `[ɹ]` in `revoked` and `[ɹ]`, `[ʊ]` in `security`. When processed together (`tog`), the longer French prefix pulls the English span's coordinates in the 15D language subspace toward French, causing PhoneticXeus, POWSM, and CosyVoice3 TTS to replace `[ɹ]` with French `[ʁ]` and shift `[ʊ]` toward French `[y]` or `[u]`. Under WLE, the 2 s (or span-level) local window around the English words yields a clean English language-subspace projection; injecting it into the global hidden states restores `[ɹ]` and `[ʊ]` across all three models. Across all SwitchLingua recordings exhibiting interference, WLE recovers at least half of the recall drop in 79% (TTS), 57% (PhoneticXeus), and 43% (POWSM) of cases.

## Key Experimental Results

### Main Results

**Table 1: Code-switching phonological interference and WLE repair (SwitchLingua, Tables 1 & 12; Spliced FLEURS, Table 17)**

| Model | Condition | SwitchLingua $r_{\min}^{\textsc{tog}} \uparrow$ | SwitchLingua $\Delta$ (interference) $\downarrow$ | Interference Removed | Spliced FLEURS $\Delta \downarrow$ |
|-------|-----------|------|------|------|------|
| CosyVoice3 (TTS) | No intervention | 0.410 | 0.302 | — | 0.253 |
| CosyVoice3 (TTS) | WLE (fixed window) | 0.513 | 0.199 | 34% | — |
| CosyVoice3 (TTS) | WLE (span window) | **0.619** | **0.093** | **69%** | — |
| CosyVoice3 (TTS) | Oracle (known language) | 0.606 | 0.106 | 65% | — |
| PhoneticXeus | No intervention | 0.138 | 0.507 | — | 0.186 |
| PhoneticXeus | 2s sliding window (full) | 0.443 | 0.202 | 60% | 0.037 |
| PhoneticXeus | WLE (language subspace) | **0.430** | **0.214** | **58%** | **0.047** |
| PhoneticXeus | Oracle (known frame lang.) | 0.536 | 0.108 | 79% | 0.028 |
| POWSM (CTC) | No intervention | 0.146 | 0.448 | — | 0.459 |
| POWSM (CTC) | 2s sliding window (full) | 0.441 | 0.153 | 66% | 0.081 |
| POWSM (CTC) | WLE (language subspace) | **0.306** | **0.288** | **36%** | **0.234** |
| POWSM (CTC) | Oracle (known frame lang.) | 0.472 | 0.121 | 73% | 0.143 |

**Table 2: Monolingual speech cost on PRiSM benchmarks (change relative to unmodified decoding; negative is better)**

| Model | Benchmark (Seen / Unseen) | Sliding Window $\Delta$PER (pp) $\downarrow$ | WLE $\Delta$PER (pp) $\downarrow$ | Sliding Window $\Delta$PFER (pp) $\downarrow$ | WLE $\Delta$PFER (pp) $\downarrow$ |
|-------|---------------------------|------|------|------|------|
| POWSM | TIMIT (Seen) | +0.96 | **+0.07** | +0.47 | **+0.01** |
| POWSM | L2-ARCTIC (Seen) | +1.55 | **+0.10** | +0.31 | **-0.00** |
| POWSM | GMU accent (Seen) | +2.14 | **-0.32** | +0.73 | **-0.07** |
| POWSM | DoReCo (Unseen) | +1.97 | **-0.09** | **-0.45** | +0.05 |
| PhoneticXeus | TIMIT (Seen) | +1.33 | **+0.08** | +0.49 | **+0.03** |
| PhoneticXeus | L2-ARCTIC (Seen) | +3.22 | **+0.14** | +0.50 | **+0.03** |
| PhoneticXeus | GMU accent (Seen) | +2.71 | **-0.09** | +1.01 | **-0.04** |
| PhoneticXeus | DoReCo (Unseen) | +2.08 | **-0.22** | +1.06 | **+0.15** |

### Ablation Study

**Table 3: Causal steering controls (Table 9) and WLE subspace ablations (Tables 12 & 16)**

| Experiment & Config | POWSM (CTC) | PhoneticXeus | CosyVoice3 (TTS) | Note |
|---------------------|-------------|--------------|------------------|------|
| Causal edit: Language subspace $\to B$ ($\Delta_{\text{unsh}} / \Delta_{\text{sh}}$) | 0.777 / 0.229 | 0.728 / 0.182 | 0.346 / 0.107 | Removes 52%–88% unshared recall; selectivity 0.25–0.31 |
| Causal edit: Single direction $A \to B$ ($\Delta_{\text{unsh}}$) | 0.753 | 0.709 | 0.337 | Captures 97% of full 15D unshared recall drop |
| Causal edit: Erased to global mean ($\Delta_{\text{unsh}}$) | 0.417 | 0.397 | 0.227 | Roughly half the loss without targeting any language |
| Causal edit: Equal-rank random subspace ($\Delta_{\text{unsh}}$) | 0.029–0.030 | 0.048–0.062 | 0.025–0.034 | Negligible impact; rules out generic perturbation |
| WLE control: Equal-rank random subspace (SwitchLingua $\Delta$) | 0.451 | 0.494 | 0.380 (fixed) / 0.330 (span) | Matches no-intervention baseline (0.448 / 0.507 / 0.302) |
| WLE basis subset: Missing both pair languages (share of window gain) | 0.00–0.05 | 0.24–0.34 | — | Basis must contain at least one language of the pair |

### Key Findings
- **Interference concentrates heavily on unshared phonemes and reflects true phonological replacement**: Across SwitchLingua and Spliced FLEURS, code-switching costs models 32%–79% of unshared phoneme recall—1.9$\times$ to 8.2$\times$ the exact-match drop of shared phonemes. On SwitchLingua, 65%–78% of losses are replacements by the other language's phonemes, sitting 3.0$\times$–4.3$\times$ farther in PanPhon articulatory feature distance than the closest phoneme in the other language (only 19%–42% match the closest phoneme). Fixed-effects logistic regression holding phoneme and language pair constant confirms that the same phoneme loses extra recall odds by 2.2$\times$ (POWSM) and 1.3$\times$ (PhoneticXeus) when the neighboring language lacks it.
- **Unseen languages suffer from the same internal language commitment**: Across 43 unseen DoReCo languages, comparing the lowest and highest probe-confidence terciles reduces unshared phoneme recall by 0.053 (POWSM) and 0.060 (PhoneticXeus) while slightly increasing shared phoneme recall (+0.015 and +0.029), ruling out audio-quality confounds; the drop persists when restricted to consonants only (-0.054 and -0.067).
- **WLE achieves a strong interference-vs.-monolingual tradeoff**: A naive 2 s sliding window lowers interference but degrades monolingual PER by 0.96–3.22 pp and PFER by up to 1.06 pp (worsening to +4.9–13.5 pp PER at 1 s). By editing only the 15D language subspace, WLE stays within $\pm 0.35$ pp PER and $\pm 0.15$ pp PFER on monolingual benchmarks while removing 34%–69% of SwitchLingua interference and 49%–75% of Spliced FLEURS interference.
- **Depth distribution and basis coverage**: Early blocks (before block 5 in POWSM or block 11 in PhoneticXeus) contribute almost nothing, and no single block accounts for over 75% of the full effect, showing that the language estimate is recomputed across deep layers. Because the 16 language centroids lie in near-general position, removing both languages of an evaluated pair from the basis collapses WLE toward random-subspace levels, explaining why WLE cannot directly repair unseen DoReCo languages.

## Highlights & Insights
- **Clean causal separation via unshared/shared contrast and within-phoneme regression**: Raw PER or WER conflates domain shift with phonological interference. Pairing unshared-vs.-shared recall with fixed-effects regression over phonemes that are shared in some language pairs and unshared in others (e.g., English `/ɪ/` next to German vs. Spanish) decisively rules out inherent phoneme difficulty as a confound.
- **Optimization-free whitened subspace + self-bootstrapped local interchange (WLE)**: Without training any auxiliary classifier or optimizing subspace projections, 16 whitened language centroids pinpoint a <2% subspace that decouples local language identity from long-range acoustic context. This inference-time interchange intervention transfers naturally to multilingual ASR encoders and other sequence models suffering from global context bleed.
- **Unified mechanism bridging phoneme-level interference and word-level ASR confusion**: Demonstrating the same causal language subspace across autoregressive phone recognition (POWSM), CTC recognition (PhoneticXeus), LLM-based TTS (CosyVoice3), and Whisper large-v3 establishes a shared mechanistic root for language confusion across speech paradigms.

## Limitations & Future Work
- **Restricted code-switching patterns**: As the authors note, experiments cover utterances with a single language switch between two spans; multi-switch sentences, intra-word switching, and very short single-word insertions (where a 2 s fixed window inevitably mixes both languages) remain untested.
- **No inference-time repair yet for unseen languages**: Evidence on DoReCo is observational (comparing confidence terciles without intervention), and WLE cannot fix unseen languages because their centroids are absent from the 16-language basis and local windows agree with the full-clip language estimate on monolingual speech.
- **Inference overhead and target-specific TTS instability**: WLE requires dual encoding (global plus sliding window) for recognizers and additional history-free local chunk generations for TTS. Moreover, steering CosyVoice3 toward four target languages (Korean, Zulu, Kinyarwanda, Vietnamese) causes 1.4–1.9$\times$ duration inflation and synthesis degradation whose cause remains open.
- **Concrete next steps**: Adaptive window sizing or lightweight switch-boundary detection could close the remaining gap between WLE and the Oracle (especially in POWSM); for unseen languages, shrinking or debiasing coordinates in the language subspace toward the global mean—or adding language-invariance regularization during training—could curb overconfident phonology imposition.

## Related Work & Insights
- **vs. Language confusion & steering in text LLMs (Chang et al., 2022; Dumas et al., 2025; Park et al., 2026)**: Prior LLM studies identify low-dimensional language subspaces and steer hidden states toward a known target language or source-language anchor. Speech frames and IPA tokens lack explicit language identity, so this work extends whitened subspace analysis to speech models and replaces target-label steering with label-free local window self-estimation (WLE).
- **vs. Code-switched speech recognition & data augmentation (Liu et al., 2026; Lee et al., 2025; Stafford et al., 2026)**: Earlier speech studies track code-switching failures via word-level metrics or mitigate them through synthetic code-switched training data. This paper provides the first systematic phoneme-level measurement and causal explanation across both recognition and synthesis, offering a zero-training inference repair that complements data-centric approaches.
- **vs. Speech model interpretability probing (Pasad et al., 2021; Martin et al., 2023; Millet & Dunbar, 2022)**: Existing interpretability analyses probe phonetic structure or native-language perceptual biases statically without intervention. By framing WLE as an optimization-free interchange intervention over whitened language centroids, this paper turns mechanistic interpretability directly into an inference-time fix.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First systematic definition, measurement, and causal subspace attribution of phonological interference across phoneme-level recognition and synthesis, paired with an elegant label-free inference repair (WLE).
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates three phoneme-level models plus Whisper ASR across three benchmarks and PRiSM monolingual suites, backed by random-subspace, third-language, mean-erasure, fixed-effects regression, and window/basis ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp problem framing, disciplined prose, transparent confidence intervals and caveats, and tightly aligned main text and appendix details.
- Value: ⭐⭐⭐⭐⭐ Provides both a reusable mechanistic framework for multilingual speech interpretability and a practical, low-cost inference-time fix for code-switched speech.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ACL 2026\] \[b\] = \[d\] − \[t\] + \[p\]: Self-supervised Speech Models Discover Phonological Vector Arithmetic](../../ACL2026/audio_speech/bd-tp_self-supervised_speech_models_discover_phonological_vector_arithmetic.md)
- [\[ICLR 2027\] MuLA-Bench: A Multilingual Long-Form Audio Understanding Benchmark via Multi-Tier Auditing](mula-bench_a_multilingual_long-form_audio_understanding_benchmark_via_multi-tier.md)
- [\[ICLR 2027\] Why Full-Duplex Speech Models Collapse in Long Conversations](why_full-duplex_speech_models_collapse_in_long_conversations.md)
- [\[NeurIPS 2025\] EuroSpeech: A Multilingual Speech Corpus](../../NeurIPS2025/audio_speech/eurospeech_a_multilingual_speech_corpus.md)
- [\[ACL 2026\] How Tokenization Limits Phonological Knowledge Representation in Language Models and How to Improve Them](../../ACL2026/audio_speech/how_tokenization_limits_phonological_knowledge_representation_in_language_models.md)

</div>

<!-- RELATED:END -->
