---
title: "Generative Models Enhanced by Sequence Labelling and Aspect-Code Switching Improve Cross-lingual Aspect-Based Sentiment Analysis"
distinctions: [Oral]
description: "EMNLP 2026 paper note: ACS + SeqLab combines sequence-to-sequence modeling with encoder-level auxiliary sequence labeling and aspect-code switching to advance cross-lingual ABSA and TASD across eleven languages."
tags:
  - "EMNLP 2026"
  - "LLM Reasoning"
  - "Cross-lingual ABSA"
  - "Aspect-Based Sentiment Analysis"
  - "Sequence Labelling"
  - "Aspect-Code Switching"
date: 2026-11-10
content_hash: 163c96d9401adebf
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/llm_reasoning/generative_models_enhanced_by_sequence_labelling_and_aspect_code_switching_improve_cross_lingual_aspect_based_sentiment_analysis_1531/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/llm_reasoning/generative_models_enhanced_by_sequence_labelling_and_aspect_code_switching_improve_cross_lingual_aspect_based_sentiment_analysis_1531/) for clean math rendering, diagrams, and cross-venue search.

# Generative Models Enhanced by Sequence Labelling and Aspect-Code Switching Improve Cross-lingual Aspect-Based Sentiment Analysis

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.1531/)  
**Area**: LLM Reasoning  
**Keywords**: Cross-lingual ABSA, Sequence Labelling, Aspect-Code Switching, Generative Models, Constrained Inference  
**Web**: [https://en.papernotes.org/EMNLP2026/llm_reasoning/generative_models_enhanced_by_sequence_labelling_and_aspect_code_switching_improve_cross_lingual_aspect_based_sentiment_analysis_1531/](https://en.papernotes.org/EMNLP2026/llm_reasoning/generative_models_enhanced_by_sequence_labelling_and_aspect_code_switching_improve_cross_lingual_aspect_based_sentiment_analysis_1531/)  

## TL;DR
This paper introduces a generative cross-lingual aspect-based sentiment analysis framework that combines an encoder auxiliary sequence labelling task (SeqLab) with alignment-free aspect-code switching (ACS) data augmentation, leveraging token-level word boundary supervision and dual-path confidence verification to achieve new state-of-the-art results across eleven languages and three domains.

## Background & Motivation
Fine-grained aspect-based sentiment analysis (ABSA) is crucial for identifying specific sentiment elements—namely aspect terms, aspect categories, and sentiment polarities—from unstructured user opinions. While monolingual ABSA has achieved impressive milestones, the vast majority of comprehensively annotated datasets are strictly concentrated in high-resource languages such as English. Annotating domain-specific fine-grained reviews across diverse languages is prohibitively expensive, which establishes zero-shot cross-lingual ABSA as a critical research frontier. Early cross-lingual methods relied on word alignment tools (e.g., FastAlign) or cross-lingual static word embeddings, while recent advances primarily employ multilingual encoder-only transformers like mBERT and XLM-R; nevertheless, cross-lingual adaptation still suffers from language-specific morphological shifts, colloquial phrasing, and severely limited representation of low-resource languages in multilingual language model pre-training.

Furthermore, while monolingual ABSA has steadily transitioned toward flexible sequence-to-sequence architectures capable of jointly resolving compound tasks such as Target-Aspect-Sentiment Detection (TASD), generative modeling remains remarkably underexplored in cross-lingual ABSA. When applied directly in zero-shot cross-lingual scenarios, multilingual autoregressive models (such as mT5) exhibit severe hallucinations and lexical boundary blurring. Specifically, decoders frequently hallucinate non-existent aspects, output source-language aspect terms in target-language evaluations (e.g., generating English "staff" instead of French "personnel"), or misalign multi-word entity boundaries. Existing attempts relying on large language models (LLMs)—whether through few-shot prompting or offline synthetic data generation (such as LACA)—incur prohibitive computational overhead, high inference latency, and data privacy vulnerabilities, making their deployment impractical in latency-sensitive production environments.

To address the twin bottlenecks of word boundary degradation in autoregressive decoding and supervision scarcity in target languages, this work explores a lightweight yet highly complementary paradigm: preserving fine-grained token-level boundary inductive bias in the encoder representation while constructing synthetic bilingual bridges via alignment-free lexical code-switching. **Core Idea: Construct an integrated generative framework combining Aspect-Code Switching (ACS) augmentation with encoder-assisted Sequence Labelling (SeqLab) and dual-branch inference verification, anchoring aspect boundaries and filtering low-confidence hallucinated tuples at inference time without requiring massive external parameters or LLM distillation.**

## Method

### Overall Architecture
The framework is built upon a multilingual sequence-to-sequence foundation (such as mT5 or mBART) and systematically unifies data-level augmentation with representation-level joint supervision. The entire pipeline operates in three distinct phases: first, an alignment-free aspect-code switching (ACS) mechanism expands source-language annotations into a balanced quadruple training pool comprising original source, translated target, and two cross-lingual code-switched sentence variants; second, the encoder-decoder backbone is jointly trained to autoregressively decode structured sentiment tuples while an auxiliary linear classification head on top of the encoder predicts token-level sequence labels; third, at inference time, a dual-path verification algorithm checks the conditional probabilities of generated words against an empirical confidence threshold and verifies aspect terms against encoder sequence labelling predictions, pruning hallucinated or low-confidence sentiment tuples.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Source Labeled Data<br/>x_S and Sentiment Tuples y_S"] --> B["Aspect-Code Switching Augmentation<br/>Bracket-Marked Translation & Bidirectional Aspect Swapping"]
    B --> C["Joint Representation & Optimization<br/>Autoregressive Generation + Encoder Auxiliary Sequence Labelling"]
    C --> D["Dual-Branch Inference Verification<br/>Decoder Word Probability Threshold & Encoder Entity Set Filtering"]
    E["Final Verified Sentiment Tuples<br/>(aspect, category, polarity)"]
    D --> E
```

### Key Designs

**1. Aspect-Code Switching Augmentation: Mitigating Supervision Scarcity and Word Alignment Noise**
Standard cross-lingual fine-tuning restricted solely to the source language fails to adapt the model to target-language syntax and lexical distributions, whereas standard machine-translation annotation pipelines introduce detrimental alignment noise through external word aligners. To circumvent alignment errors, this work adopts an alignment-free aspect-code switching mechanism. Distinctive special bracket symbols (e.g., `{}`, `[]`) are injected around each aspect term in the source sentence $x^S$ prior to translating via commercial translation APIs. Once translated into $x^T$, the target aspect terms are unambiguously recovered using the symbol closures, discarding invalid translations where markers are dropped (roughly 6%). The method then synthesizes two complementary aspect-code-switched variants: $x^{ST}$, where target-language aspect terms replace the originals within the source-language sentence frame, and $x^{TS}$, where source-language aspect terms are substituted into the translated target sentence frame. Merging all four subsets $\{D^S, D^T, D^{ST}, D^{TS}\}$ into a uniform sampling pool exposes the model to diverse cross-lingual syntactic contexts and disentangles aspect semantics from language-specific backgrounds.

**2. Encoder Auxiliary Sequence Labelling: Overcoming Word Boundary Degradation and Truncation in Autoregressive Decoders**
When an autoregressive sequence-to-sequence model generates structured tuples in natural language, its attention distribution is dominated by global token sequences, lacking explicit local token-boundary constraints. This frequently results in missed aspect extractions, partial extractions (such as truncating "zal dlja nekurjaˆsih" to "zal"), or span intrusions. To introduce a sharp token-level inductive bias, a lightweight linear layer with weights $W \in \mathbb{R}^{d \times |\mathcal{Y}|}$ and bias $b$ is placed directly on top of the multilingual encoder. For each word in the input $x = \{x_i\}_{i=1}^n$, the first subtoken hidden vector $h_i$ is mapped to label probabilities:
$$P_\Theta(y_i \mid x_i) = \text{softmax}(W h_i + b)$$
The label space is defined as $\mathcal{Y} = \{\text{T-POS}, \text{T-NEG}, \text{T-NEU}, \text{O}\}$, which identifies token-level aspect boundaries while simultaneously infusing sentiment polarity signals. This auxiliary supervision directly backpropagates gradients into the encoder's contextual representations during fine-tuning, sharply enhancing boundary localization for subsequent cross-attention decoding without adding cumbersome token-transition matrices.

**3. Dual-Branch Inference Verification: Eliminating Hallucinations and Inconsistent Low-Confidence Tuples**
Autoregressive decoding on unseen target-language distributions occasionally produces fluent yet hallucinated tuples or false positive aspect terms. To ensure precision, the framework implements a dual-stage post-generation filtering procedure at inference. For each generated candidate tuple $t = (a, c, p)$, the decoder's token generation probabilities are inspected. If every word within the candidate tuple exhibits a conditional probability exceeding an empirically calibrated strict threshold $\tau = 0.999$, the tuple is accepted directly as high-confidence output. Conversely, if any word's probability falls below $\tau$, a secondary consistency check is triggered against the aspect terms $A_{\text{enc}}$ identified by the encoder's auxiliary sequence labelling task. The candidate tuple is retained if and only if the generated aspect term $a$ is a substring of an element in $A_{\text{enc}}$ or vice versa; otherwise, it is permanently discarded. This dual-branch mechanism strikes an optimal balance between precision and coverage, suppressing false positive hallucinations while avoiding costly re-decoding.

### Loss & Training
The entire network is optimized end-to-end using a joint multi-task objective combining the sequence generation loss $\mathcal{L}_{\text{Gen}}$ and the auxiliary sequence labelling loss $\mathcal{L}_{\text{SeqLab}}$:
$$\mathcal{L} = \mathcal{L}_{\text{Gen}} + \alpha \cdot \mathcal{L}_{\text{SeqLab}}$$
where the generation objective $\mathcal{L}_{\text{Gen}}$ is the standard cross-entropy loss over the generated target sequence:
$$\mathcal{L}_{\text{Gen}} = - \frac{1}{|D|} \sum_{(x,y) \in D} \frac{1}{n} \sum_{i=1}^n \log P_\Theta(y_i \mid x, y_{1}^{i-1})$$
and the auxiliary sequence labelling objective $\mathcal{L}_{\text{SeqLab}}$ is the token-level cross-entropy loss:
$$\mathcal{L}_{\text{SeqLab}} = - \frac{1}{|D|} \sum_{(x,y) \in D} \frac{1}{n} \sum_{i=1}^n y_i \log P_\Theta(y_i \mid x_i)$$
The balancing coefficient is set to $\alpha = 0.1$. The model is trained using the AdamW optimizer with a batch size of 16 for up to 25 epochs on a single 48 GB NVIDIA L40 GPU. Main experiments utilize mT5-base with a learning rate of 1e-4, complemented by experiments on mT5-large (1e-4) and mBART-large (1e-5). For tuple serialization, special delimiter tokens `<aspect>`, `<category>`, `<polarity>`, `<ssep>`, and `<null>` are added to the vocabulary, and category labels are converted into natural phrases (e.g., "FOOD#QUALITY" becomes "food quality") to harmonize decoding with pre-trained language distributions.

## Key Experimental Results

### Main Results
The framework is rigorously evaluated on the SemEval-2016 restaurant benchmark across five non-English target languages (Spanish, French, Dutch, Russian, Turkish) and extended to parallel hotel and laptop benchmarks covering ten diverse European and Asian target languages. Evaluations span both end-to-end ABSA (E2E-ABSA) and target-aspect-sentiment detection (TASD). All reported numbers represent average Micro-F1 scores across 5 random seeds.

The table below reports cross-lingual performance on the SemEval-2016 restaurant domain with English as the source language (base-sized models):

| Task | Method | Spanish (Es) | French (Fr) | Dutch (Nl) | Russian (Ru) | Turkish (Tr) | Average§ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **E2E-ABSA** | ZERO-SHOT (Li et al., 2020) | 67.10 | 56.43 | 59.03 | 56.80 | 46.21 | 59.84 |
| | TRANSLATION-TA (Li et al., 2020) | 58.10 | 47.00 | 56.19 | 50.34 | 40.24 | 52.91 |
| | BILINGUAL-TA (Li et al., 2020) | 61.87 | 49.34 | 58.64 | 52.89 | 41.44 | 55.69 |
| | ACS (Zhang et al., 2021) | 67.32 | 59.39 | 62.83 | 60.81 | – | 62.59 |
| | ACS-DISTILL (Zhang et al., 2021) | 69.24 | 59.90 | 63.74 | 62.02 | – | 63.73 |
| | CL-XABSA (Lin et al., 2023) | 64.85 | 59.47 | 59.75 | 61.13 | – | 61.16 |
| | EQUI-XABSA (Lin et al., 2024) | 69.56 | 60.68 | 61.31 | 62.34 | – | 63.47 |
| | MT5-LACA (Šmíd et al., 2025b) | 72.03 | **63.92** | 65.70 | 62.92 | – | 65.92 |
| | GPT-4o mini (Zero-shot) | 50.02 | 48.21 | 49.14 | 45.19 | 45.78 | 48.14 |
| | **Ours: ACS + SEQLAB (mT5-base)** | **72.56** | 62.42 | **72.00** | **68.99** | **53.02** | **68.99** |
| **TASD** | GPT-4o mini (Zero-shot) | 40.92 | 39.80 | 35.13 | 32.66 | 32.41 | 37.13 |
| | MT5-LARGE-CD (Šmíd et al., 2025a) | 57.60 | 50.40 | 50.40 | 54.90 | 43.80 | 53.33 |
| | ZERO-SHOT (mT5-base) | 54.60 | 49.81 | 59.64 | 55.08 | 39.61 | 54.78 |
| | ZERO-SHOT + SEQLAB | 58.00 | 51.79 | 62.25 | 58.05 | 43.42 | 57.52 |
| | ACS (mT5-base) | 64.98 | 55.14 | 65.79 | 63.55 | 49.41 | 62.37 |
| | **Ours: ACS + SEQLAB (mT5-base)** | **66.28** | **56.30** | **66.58** | **64.27** | **46.35** | **63.36** |

*Note: § indicates that the average score excludes Turkish to ensure a fair comparison with prior works.*

### Ablation Study
To isolate the exact contribution of each architectural component, systematic ablations were conducted on the E2E-ABSA task in the restaurant domain:

| Configuration | Spanish (Es) | French (Fr) | Dutch (Nl) | Russian (Ru) | Average F1 (%) | Note |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **ACS + SEQLAB (Full Model)** | **72.56** | 62.42 | **72.00** | **68.99** | **68.99** | Full generative framework with SeqLab and inference verification |
| └ w/o Inference Stage (- inference) | 71.63 | **63.55** | 71.42 | 68.80 | 68.85 | Removing dual-path verification causes a 0.14% drop |
| └ Vanilla Generation (VANILLA ACS) | 70.84 | 62.30 | 71.52 | 67.96 | 68.16 | Omitting SeqLab auxiliary task leads to a 0.83% drop |
| └ Encoder-only Baseline (ENCODER-ONLY) | 65.28 | 57.82 | 60.42 | 59.17 | 60.67 | Sequence tagging with encoder only drops by 8.32% |
| **ZERO-SHOT + SEQLAB** | **63.35** | **60.18** | **69.07** | **63.36** | **63.99** | Zero-shot adaptation with SeqLab assistance |
| └ w/o Inference Stage (- inference) | 61.19 | 58.82 | 68.37 | 63.27 | 62.91 | Drops 1.08% without inference verification |
| └ Vanilla Zero-shot (VANILLA ZERO-SHOT) | 62.30 | 57.83 | 66.46 | 60.64 | 61.81 | Pure zero-shot mT5 drops 2.18% behind SeqLab |
| └ Zero-shot Encoder-only (ENCODER-ONLY) | 60.89 | 55.82 | 58.47 | 52.26 | 56.86 | Encoder BIO tagging lags 7.13% behind SeqLab |

Analysis of training and inference hyperparameters on the English validation set reveals:
- **Auxiliary loss weight $\alpha$**: Models remain robust across $\alpha \in [0.005, 1.0]$, achieving peak performance at $\alpha = 0.1$. Setting $\alpha = 2.0$ causes generative loss degradation, whereas $\alpha = 0.001$ fails to instill boundary awareness.
- **Inference probability threshold $\tau$**: Setting $\tau = 0.999$ delivers the optimal trade-off (72.45% F1 on Spanish). A lower threshold ($\tau = 0.9$) permits 71.85% of low-confidence predictions to pass unchecked, while an overly aggressive threshold ($\tau = 0.9999$) accepts almost nothing directly (0.49% ratio), overly constraining generation.
- **Sentiment information in sequence labelling**: Injecting polarity labels into the auxiliary encoder task improves development set F1 by nearly 1% (81.14% vs. 80.22%) compared to binary aspect-presence tagging.

### Key Findings
1. **Generative Modeling Outperforms Discriminative Encoders**: Sequence-to-sequence generation consistently surpasses pure encoder BIO sequence labelling by 7–8% across both zero-shot and augmented settings, proving that natural language target sequences provide superior inductive structure for complex sentiment tuples.
2. **ACS and SeqLab Exhibit Strong Orthogonal Synergy**: Aspect-code switching bridges cross-lingual vocabulary disparities (yielding +7% average gains over zero-shot), while encoder sequence labelling tightens word boundary precision (+1% to +2% additional improvement), enabling a 580M mT5 model to outperform massive LLM-based data augmentation (MT5-LACA by +3.07%).
3. **Linguistic Distance and Domain Divergence**: Romance and Germanic languages transfer robustly from English (with Spanish and Dutch reaching the highest scores), whereas typologically distant languages with agglutinative morphology (such as Turkish) represent the steepest bottleneck. On translated parallel datasets (hotel and laptop), cross-lingual models match or exceed monolingual performance due to translation artifact alignment.

## Highlights & Insights
- **Dual-Branch Decoupled Supervision**: The architecture elegantly marries the global semantic flexibility of an autoregressive decoder with the fine-grained token-level boundary sharpness of a bidirectional encoder without introducing structural decoding bottlenecks.
- **Extreme-Threshold Inference Filtering**: Discovering that generative models output deceptively high token probabilities even on incorrect tuples enabled the authors to calibrate a sharp 0.999 threshold that directs questionable predictions to encoder-based string verification.
- **Small-Model Efficiency Triumphs Over LLMs**: Relying on an efficient 580M-parameter mT5 backbone, this lightweight solution outstrips GPT-4o zero-shot prompting by over 18% and rivals fine-tuned 70B parameter LLMs, offering a practical blueprint for low-latency, privacy-preserving cross-lingual ABSA.

## Limitations & Future Work
- **First-Token Word Boundary Simplification**: The auxiliary sequence labelling operates solely on single words rather than phrase spans, which limits explicit modeling of complex multi-word aspect structures.
- **Aspect Category and Modality Gaps**: While SeqLab substantially reduces aspect term errors, it does not directly model aspect categories in the auxiliary loss, leaving semantically similar category distinctions (e.g., "food quality" vs. "food style_options") dependent on decoder pre-training.
- **Encoder-Decoder Architectural Constraint**: The current formulation depends strictly on bidirectional encoder representations, making it non-trivial to transfer directly to modern decoder-only causal LLM architectures without specialized prefix-attention adapters.

## Related Work & Insights
- **vs. ACS & ACS-DISTILL (Zhang et al., 2021)**: Prior ACS methods were restricted to encoder-only classification backbones (XLM-R) and relied on unlabelled target-domain distillation. This work integrates ACS into Seq2Seq generative frameworks and introduces SeqLab, outperforming ACS-DISTILL by more than 5% on average without target-domain distillation.
- **vs. LLM-LACA (Šmíd et al., 2025b)**: LLM-LACA depends on heavy 8B–70B LLaMA models for target data synthesis. This approach demonstrates that lightweight machine-translated code-switching combined with internal representation regularization achieves competitive or superior performance at a fraction of the computational expense.
- **vs. MT5-LARGE-CD (Šmíd et al., 2025a)**: While constrained decoding enforces rigid prefix-tree search during autoregressive generation, the post-hoc probability threshold and encoder intersection mechanism employed here avoids search space bottlenecks and generalizes smoothly to complex TASD tuples.

## Rating
- Novelty: ⭐⭐⭐⭐☆ (Combines encoder token-level boundary supervision with aspect-code switching in generative cross-lingual architectures)
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ (Evaluated across 11 languages, 3 domains, multiple backbones, and supported by exhaustive ablations and error analysis)
- Writing Quality: ⭐⭐⭐⭐⭐ (Clear logical progression, mathematically precise formulations, and thorough qualitative error classification)
- Value: ⭐⭐⭐⭐⭐ (Demonstrates that compact 580M models can outperform large language models in fine-grained multilingual extraction)
