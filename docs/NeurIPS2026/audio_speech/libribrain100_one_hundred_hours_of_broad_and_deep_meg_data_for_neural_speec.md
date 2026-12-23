---
title: >-
  [Paper Note] LibriBrain100: One Hundred Hours of Broad and Deep MEG Data for
  Neural Speech Decoding at Scale
description: >-
  [NeurIPS2026][Others][Brain-Computer Interface] Introduces LibriBrain100, a
  104-hour non-invasive MEG speech dataset combining 80h deep within-subject and
  32-subject broad recordings with phonetic-semantic diversity, demonstrating
  strong cross-subject generalization on word classification.
tags:
  - NeurIPS2026
  - Others
  - Brain-Computer Interface
  - Neural Speech Decoding
  - Magnetoencephalography (MEG)
date: 2026-10-30
content_hash: c3b3ee742d3847e7
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/audio_speech/libribrain100_one_hundred_hours_of_broad_and_deep_meg_data_for_neural_speec/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/audio_speech/libribrain100_one_hundred_hours_of_broad_and_deep_meg_data_for_neural_speec/) for clean math rendering, diagrams, and cross-venue search.

# LibriBrain100: One Hundred Hours of Broad and Deep MEG Data for Neural Speech Decoding at Scale

**Conference**: NeurIPS 2026  
**arXiv**: [2608.25204](https://arxiv.org/abs/2608.25204)  
**Code**: [https://huggingface.co/datasets/pnpl/LibriBrain2](https://huggingface.co/datasets/pnpl/LibriBrain2)  
**Area**: Audio & Speech  
**Keywords**: Brain-Computer Interface, Neural Speech Decoding, Magnetoencephalography (MEG), Word Classification, Cross-Subject Generalization  
**Web**: [https://en.papernotes.org/NeurIPS2026/audio_speech/libribrain100_one_hundred_hours_of_broad_and_deep_meg_data_for_neural_speec/](https://en.papernotes.org/NeurIPS2026/audio_speech/libribrain100_one_hundred_hours_of_broad_and_deep_meg_data_for_neural_speec/)  

## TL;DR
LibriBrain100 introduces an open-source, 104-hour non-invasive MEG continuous speech decoding benchmark combining an 80.5-hour deep single-subject repository with a 32-subject broad cohort, demonstrating that supervised fine-tuning of foundation models on deep data effectively transfers to data-constrained new subjects on word classification.

## Background & Motivation
Neural speech decoding aims to translate or reconstruct linguistic content directly from brain activity, serving as a critical foundation for assistive neuroprosthetics designed to restore communication to individuals living with severe paralysis or anarthria. In recent years, invasive electrophysiological systems using surgically implanted electrodes—such as electrocorticography (ECoG) and intracortical microelectrode arrays—have made astonishing strides, occasionally surpassing automatic speech recognition systems with word error rates below 5% in clinical cohorts. However, invasive solutions inherently demand neurosurgical procedures, carrying long-term infection hazards, tissue response issues, and clinical barriers that inevitably exclude the vast majority of patients in need. Non-invasive alternatives, particularly magnetoencephalography (MEG) which captures whole-cortex dendritic currents at millisecond resolution without surgical intervention, represent the ultimate clinical goal, yet progress has remained markedly slower.

The primary impediment holding back non-invasive neural decoding is the severe lack of large-scale, standardized, and diverse public benchmarks. While deep learning in computer vision flourished upon the standardized evaluation protocols of ImageNet, the speech neuroimaging community has long wrestled with a structural dilemma between data depth and subject breadth. Existing MEG speech corpora typically adopt either a "breadth-first" strategy—such as MOUS, MEG-MASC, or Le Petit Prince, which span dozens of participants but provide under two hours of recording per individual, yielding insufficient within-subject signal-to-noise ratio—or a "depth-first" strategy like the initial LibriBrain release, which demonstrated that deep within-subject data (around 50 hours) drives decoding gains fastest. Nevertheless, the original LibriBrain remained restricted to a single individual listening exclusively to detective novels (Sherlock Holmes), thereby precluding any evaluation of cross-subject generalization and leaving the distinct cortical representations of low-level acoustics versus high-level semantics underexplored.

LibriBrain100 was engineered to resolve these depth, breadth, and stimulus diversity bottlenecks simultaneously. **Core idea: construct LibriBrain100, a standardized 104-hour continuous speech MEG benchmark integrating an unprecedented 80.5-hour deep single-subject component with a 32-subject broad cohort, spanning phonetically balanced corpora (TIMIT / MOCHA-TIMIT) and semantically diverse podcasts (The Moth) to validate that deep individual data can be successfully transferred to data-constrained new subjects via supervised fine-tuning.**

## Method

### Overall Architecture
The LibriBrain100 benchmark and processing pipeline encompass four tightly integrated stages: whole-head biomagnetic acquisition, rigorous spatiotemporal preprocessing and millisecond-level alignment, dual-tier depth/breadth data partitioning, and standardized word-classification decoding with long-context foundation backbones. During acquisition, 306-channel superconducting quantum interference device (SQUID) arrays record continuous cortical signals while healthy volunteers listen to natural connected speech. Minimal preprocessing corrects for head movement via continuous head position indicators (HPI), applies signal space separation (tSSS) to reject environmental magnetic artifacts, and resamples signals to 250 Hz to preserve high-gamma oscillations. Acoustic segments and transcripts are time-locked at word and phoneme boundaries using forced alignment verified by over 200 hours of expert phonetic curation. Finally, the pre-trained MEG-XL model is fine-tuned to classify 50-word vocabularies under rigorous within- and cross-subject evaluation protocols.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Continuous Speech Stimuli<br/>Sherlock Canon + TIMIT + MOCHA + Podcasts"] --> B["306-Channel MEG Acquisition<br/>102 Magnetometers + 204 Gradiometers (1 kHz)"]
    B --> C["Minimal Preprocessing & Alignment<br/>Continuous HPI + tSSS Filtering + 250 Hz Downsampling"]
    C --> D["Dual-Tier Data Architecture<br/>Sub-0 80.5h Deep Tier + 32-Subject 23.7h Broad Tier"]
    D --> E["MEG-XL Foundation Backbone<br/>Multi-Subject Long-Context Pretrained Checkpoint"]
    E --> F["Word Classification & Few-Shot Transfer<br/>50-Class Top-10 Balanced Accuracy"]
```

### Key Designs

**1. Dual-Tier Deep and Broad Data Architecture: Bridging Subject Depth with Cross-Individual Generalization**
To reconcile the conflicting demands of single-subject asymptotic performance and multi-subject clinical transferability, LibriBrain100 establishes an explicit two-tiered data structure. The deep component consists of 80.5 hours of high-quality MEG recordings from Subject 0 (sub-0), which is 8 times larger than the next largest deep dataset (Armeni et al., ~10 hours) and approximately 80 times larger than standard multi-subject datasets. This deep component completes the entire nine-book canon of Sherlock Holmes (68.1 hours), providing unprecedented within-subject volume to test scaling limits. Complementing this, the broad component incorporates 32 new subjects (sub-1 to sub-32), each contributing approximately 44 minutes across two recording sessions (totaling 23.7 hours). This structure directly mirrors realistic neuroprosthetic deployment scenarios, where patient fatigue and clinical constraints strictly limit calibration data to short calibration sessions (10–40 minutes) that must leverage pre-trained foundation priors.

**2. Multi-Corpus Stimulus Design Spanning the Acoustic-to-Semantic Spectrum**
Unlike existing datasets that focus on uniform prose narration, LibriBrain100 incorporates complementary speech corpora deliberately positioned along the acoustic-phonetic and lexical-semantic axes. First, the Sherlock Holmes audiobook canon provides extended, highly controlled narrative prose read primarily by a single consistent British English narrator to minimize acoustic variance. Second, the benchmark adds TIMIT (6,300 utterances across 630 speakers from 8 US dialect regions) and MOCHA-TIMIT (920 connected-speech utterances from UK speakers), providing rigorous phonetic balancing, allophonic diversity, and natural co-articulation processes (e.g., assimilation, vowel reduction). Third, to maximize lexical-semantic diversity, 30 autobiographical podcast stories (6 hours) from The Moth were selected using a sentence-embedding dispersion criterion that maximizes the mean cosine distance from the corpus centroid. This tripartite design enables researchers to systematically disentangle auditory sensory representations from high-order narrative comprehension.

**3. Minimal Preprocessing Pipeline with High-Gamma Preservation and Expert Temporal Curation**
To ensure wide accessibility for machine learning researchers without sacrificing electrophysiological integrity, the pipeline implements standardized minimal preprocessing. Continuous head position was tracked via five head position indicator (HPI) coils and Polhemus 3D digitization (mapping ~300 scalp points), realigning all recordings to a common reference position. Spatiotemporal signal space separation (tSSS) attenuated external interference, power line interference at 50 Hz and 100 Hz was removed using notch filtering, and signals were band-pass filtered between 0.1 and 125 Hz before downsampling to 250 Hz (4 ms temporal bins). This carefully retains the high-gamma band (70–125 Hz), which is crucial for speech tracking, while avoiding aggressive physiological artifact removal that could distort subtle neural components. For time-locking, custom Praat Voice Activity Detection (59 dB threshold, 600 ms duration) performed initial utterance segmenting, followed by Gentle (Kaldi GMM-HMM) forced alignment to produce 39 ARPABET phoneme labels and word timestamps, backed by over 200 hours of manual expert review.

**4. Standardized Word-Classification Evaluation Curriculum Grounded on Foundation Models**
LibriBrain100 transitions the evaluation curriculum from low-level voice activity detection and phoneme discrimination to continuous word classification over a 50-word functional and lexical vocabulary. Using the pre-trained MEG-XL backbone (pre-trained on ~300 hours across 800 subjects from MOUS, Cam-CAN, and SMN4Lang), multichannel neural windows $\mathbf{X} \in \mathbb{R}^{C \times T}$ ($C=306$ channels, $T$ spanning from 0.2 s pre-word-onset to 0.6 s post-onset) are mapped to vocabulary tokens $y \in \mathcal{V}$. To counter severe class imbalances in natural continuous speech, performance is measured via top-10 balanced accuracy:
$$
\text{Balanced Acc}_{10} = \frac{1}{|\mathcal{V}|} \sum_{c \in \mathcal{V}} \frac{\sum_{i=1}^{N_c} \mathbb{I}(y_i = c \wedge c \in \text{top}_{10}(\hat{\mathbf{p}}_i))}{N_c}
$$
where random chance baseline is exactly 0.20 ($10/50$). Splits are strictly held out: Sherlock Book 1 Chapter 11 serves as validation and Chapter 12 as testing; TIMIT adopts the standard 24-speaker core test set; MOCHA-TIMIT partitions sets A/D for training and B/C for validation/testing; and The Moth uses fixed narrative holdouts to completely prevent cross-stimulus data leakage.

## Key Experimental Results

### Main Results
The primary evaluation explores three core scenarios: Task 1 (Many-to-One), assessing whether adding multi-subject broad data improves single-subject decoding; Task 2 (One-to-Many), evaluating transfer from Subject 0's deep data to the 32 broad subjects; and Task 3 (Efficiency), testing generalization under declining fine-tuning budgets.

| Evaluation Setting / Task | Training Configuration | Evaluation Set / Target Cohort | Core Metric (Top-10 Balanced Acc) | Relative Gain over Baseline | Statistical Significance |
|---|---|---|---|---|---|
| Task 1: Many-to-One | Subject 0 Data Only | Sherlock Test Set (Sub-0) | ~0.72 | +0.52 (vs chance 0.20) | - |
| Task 1: Many-to-One | Joint Training (Sub-0 + Sub 1–32) | Sherlock Test Set (Sub-0) | ~0.71 | +0.51 (vs chance 0.20) | Marginal drop |
| Task 1: Many-to-One | Joint Training (Sub-0 + Sub 1–32) | TIMIT / MOCHA / Podcasts | Substantially outperforms Sub-0 only | Enhanced OOD generalization | $p < 0.05$ / $p < 0.01$ |
| Task 2: One-to-Many | Sub 1–32 Shallow Data Only | Sherlock Test Set (Sub 1–32 Mean) | ~0.38 | +0.18 (vs chance 0.20) | - |
| Task 2: One-to-Many | Jointly Fine-Tuned w/ Sub-0 (Ours) | Sherlock Test Set (Sub 1–32 Mean) | ~0.53 | +0.33 (+15% absolute gain) | $p < 0.001$ |

### Ablation Study
The ablation experiments investigate the impact of restricting subject-specific fine-tuning data (Task 3) and analyze the architectural trade-off between fully supervised models and self-supervised foundation models across data depth regimes.

| Configuration / Trial | Fine-Tuning Budget (Per-Subject Time) | Includes Sub-0 Deep Prior? | Cross-Subject Top-10 Balanced Acc | Observations & Findings |
|---|---|---|---|---|
| 100% Training Split (12 subjects) | 100% (~40 min) | Yes | ~0.53 | Full fine-tuning baseline |
| 50% Training Split (10 subjects) | 50% (~20 min) | Yes | ~0.52 | Virtually no degradation; difference not significant |
| 25% Training Split (10 subjects) | 25% (~10 min) | Yes | ~0.51 | Preserves strong generalization with only 10 min data |
| 25% Training Split (w/o Sub-0) | 25% (~10 min) | No (w/o Sub-0) | ~0.36 | Severe collapse when lacking deep single-subject prior |
| Supervised Architecture (d'Ascoli) | Deep Data (Sub-0, 80h) | - | Outperforms self-supervised | Deep in-domain data favors high-capacity supervised fitting |
| Foundation Backbone (MEG-XL) | Broad Shallow Data (Sub 1–32) | - | Outperforms supervised baseline | Broad cross-subject transfer relies on pre-trained priors ($p<0.01$) |

### Key Findings
- **Deep Single-Subject Data Drives Multi-Subject Generalization**: Jointly fine-tuning MEG-XL with Subject 0's 80 hours of deep recordings lifts the average word classification accuracy on 32 new subjects from ~38% to ~53% (a 15 percentage point gain). Non-parametric Mann-Whitney U-tests confirm that this improvement is consistent and statistically significant across all 32 participants ($p < 0.001$).
- **Near-Zero Degradation with Minimal Per-User Calibration**: Downscaling per-subject calibration data from 100% (~40 minutes) down to 25% (approximately 10 minutes) incurs negligible performance degradation (~53% to ~51%), with differences failing to reach statistical significance. This demonstrates that deep data pre-training effectively captures invariant neural speech dynamics, making clinical calibration feasible within a 10-minute session.
- **Divergent Regimes for Supervised versus Pre-Trained Architectures**: On deep within-subject data (Sub-0), fully supervised models outperform foundation models by exploiting domain-specific neural idiosyncrasies. In contrast, on shallow cross-subject data (Sub 1–32), self-supervised pre-trained backbones (MEG-XL) achieve superior generalization, as broad statistical priors effectively compensate for limited per-user recordings.

## Highlights & Insights
- **Record-Setting 80-Hour Non-Invasive Depth**: Sub-0's 80.5 hours of continuous MEG recordings exceed the nearest non-LibriBrain deep dataset by 8-fold and conventional multi-subject datasets by 80-fold, establishing a new scaling frontier for non-invasive neural decoding.
- **Orthogonal Acoustic-Phonetic and Semantic Disentanglement**: Pairing the rigorous allophonic coverage of TIMIT and MOCHA-TIMIT with the high semantic dispersion of The Moth autobiographical podcasts provides an unprecedented testbed for probing auditory sensory versus high-level semantic cortex mechanisms.
- **Turnkey Open-Source Python Ecosystem**: The `pnpl` package provides seamless, task-centric PyTorch `Dataset` wrappers with selective sub-corpus streaming from Hugging Face, eliminating massive raw-file download barriers for deep learning practitioners.

## Limitations & Future Work
- **Passive Listening versus Active Speech Production**: All data were acquired during passive listening to continuous speech, which features high stimulus-response time-locking. Real-world assistive BCIs must decode attempted or imagined speech (inner speech) from paralyzed users, where signal-to-noise ratios and cortical substrates diverge considerably.
- **Absence of Open-Vocabulary Brain-to-Text Baseline**: The current release focuses strictly on 50-word discrete classification rather than unconstrained continuous brain-to-text decoding, as the latter remains rapidly evolving and lack standardized baseline stability.
- **Future Directions**: The authors are actively collecting non-invasive inner speech corpora and plan to introduce standardized open-vocabulary brain-to-text benchmark tracks accompanied by competitive public leaderboards.

## Related Work & Insights
- **vs LibriBrain (Özdogan et al., 2025)**: The initial LibriBrain provided ~52 hours for a single subject on Books 1–7 of Sherlock Holmes with no multi-subject cohort or semantic diversity. LibriBrain100 expands Sub-0 to 80.5 hours (completing all 9 books), adds 32 new subjects (23.7 hours), integrates TIMIT/MOCHA-TIMIT and podcasts, and advances the evaluation curriculum to word classification.
- **vs MOUS / MEG-MASC (Schoffelen et al., 2019; Gwilliams et al., 2023)**: Conventional multi-subject MEG datasets provide broad coverage (up to 96 subjects) but under 1–2 hours per participant, limiting model capacity. LibriBrain100 provides both extensive multi-subject benchmarking (33 subjects) and unmatched within-subject depth.
- **vs Invasive Speech Neuroprostheses (Moses et al., 2021; Card et al., 2024)**: While surgical implants deliver high accuracy, LibriBrain100 benchmarks non-invasive mutual information transfer (OVMI) against seminal 50-word invasive results, demonstrating that non-invasive MEG decoders are steadily closing the gap with early surgical milestones.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes the largest and most systematically balanced 100+ hour deep and broad non-invasive MEG speech benchmark to date.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorously benchmarks within-subject scaling, 32-subject cross-individual transfer, fine-tuning data efficiency, and supervised vs. self-supervised regimes.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally structured with meticulous documentation of phonetic balancing, semantic dispersion, signal processing, and ethical stewardship.
- Value: ⭐⭐⭐⭐⭐ Provides an indispensable, reproducible foundational infrastructure that substantially lowers barriers to non-invasive speech BCI research.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Do Speech BCIs Need Larger Models? Rethinking Neural Decoding beyond Scaling](https://en.papernotes.org/NeurIPS2026/audio_speech/do_speech_bcis_need_larger_models_rethinking_neural_decoding_beyond_scaling/)
- [\[NeurIPS 2025\] Data-Juicer 2.0: Cloud-Scale Adaptive Data Processing for and with Foundation Models](../../NeurIPS2025/audio_speech/data-juicer_20_cloud-scale_adaptive_data_processing_for_and_with_foundation_mode.md)
- [\[NeurIPS 2026\] SENSE: Semantic Neural Speech Synthesis from Brain Dynamics via Spatial Graph Encoding](https://en.papernotes.org/NeurIPS2026/audio_speech/sense_semantic_neural_speech_synthesis_from_brain_dynamics_via_spatial_graph_enc/)
- [\[NeurIPS 2026\] Rethinking Training Targets, Architectures and Data Quality for Universal Speech Enhancement](rethinking_training_targets_architectures_and_data_quality_for_universal_speech_.md)
- [\[NeurIPS 2026\] OmniCapBench: A Deep-Structured Evaluation Framework for Fine-Grained Audio-Visual Captioning](https://en.papernotes.org/NeurIPS2026/audio_speech/omnicapbench_a_deep-structured_evaluation_framework_for_fine-grained_audio-visua/)

</div>

<!-- RELATED:END -->
