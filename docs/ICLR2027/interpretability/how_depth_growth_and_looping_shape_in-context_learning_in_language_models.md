---
title: >-
  [Paper Note] How Depth Growth and Looping Shape In-Context Learning in Language Models
description: >-
  [ICLR 2027][Interpretability][In-Context Learning] Empirical and mechanistic study showing that depth-grown and looped LMs share an inductive bias toward ICL by propagating early induction heads across depth.
tags:
  - ICLR 2027
  - Interpretability
  - In-Context Learning
  - Depth Growth
  - Looped Transformers
date: 2026-12-19
content_hash: de6769d16158ac3f
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/interpretability/how_depth_growth_and_looping_shape_in-context_learning_in_language_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/interpretability/how_depth_growth_and_looping_shape_in-context_learning_in_language_models/) for clean math rendering, diagrams, and cross-venue search.

# How Depth Growth and Looping Shape In-Context Learning in Language Models

**Conference**: ICLR 2027  
**arXiv**: [2610.31421](https://arxiv.org/abs/2610.31421)  
**OpenReview**: [https://openreview.net/forum?id=MOIKCu9eSG](https://openreview.net/forum?id=MOIKCu9eSG)  
**Area**: Interpretability  
**Keywords**: in-context learning, depth growth, looped Transformers, induction heads, function-vector heads  
**Web**: [https://en.papernotes.org/ICLR2027/interpretability/how_depth_growth_and_looping_shape_in-context_learning_in_language_models/](https://en.papernotes.org/ICLR2027/interpretability/how_depth_growth_and_looping_shape_in-context_learning_in_language_models/)  

## TL;DR
This paper investigates how depth growth (LIDAS/MIDAS) and parameter-tied looping shape in-context learning (ICL) across 360M–3B pretrained language models and controlled RegBench/Omniglot tasks, showing that both induce a shared inductive bias toward context use (earlier acquisition, stronger retention against weight memorization, and larger long-context/few-shot gains) driven mechanistically by propagating early induction heads across depth and increasing causal reliance on them.

## Background & Motivation
How a language model acquires its depth affects not only training or parameter efficiency, but also the computations it learns. Depth growth methods such as MIDAS and LIDAS start from a shallow network and periodically duplicate a central block of layers, after which the copies train independently. Looped Transformers instead apply a shared block of layers repeatedly within each forward pass with weights tied throughout training. Although grown layers perform "soft" parameter reuse at duplication events whereas looped layers maintain hard sharing, both have recently attracted interest for reasoning gains over full-depth dense baselines and for suggestive signs of stronger in-context learning (ICL).

Improved reasoning accuracy alone, however, does not establish better learning from context. A model's predictions can draw on fixed associations memorized in the weights (in-weights learning, IWL), on patterns inferred from the current sequence (ICL), or on a mixture of both. Moreover, two standard operational measures of ICL—reduced negative log-likelihood (NLL) at later token positions and accuracy scaling with few-shot demonstrations—capture distinct facets supported by partially different attention-head circuits (induction heads versus function-vector heads). Prior studies largely stopped at synthetic regression or final-checkpoint accuracy, leaving open how depth reuse shapes ICL emergence during training, whether it protects ICL from transience when memorization is possible, and how attention-head mechanisms reorganize under layer duplication or looping.

To connect behavioral gains to internal circuits, the authors pair multi-scale language-model evaluations (360M, 1.7B, and 3B dense reference sizes) with controlled formal-language (RegBench) and image-classification (Omniglot) experiments, followed by attention-head lineage tracing and causal mean-ablation interventions. **Core idea: depth growth and looping share an inductive bias toward learning from context via soft or hard parameter reuse—accelerating ICL emergence and strengthening its retention against in-weights memorization, while mechanistically propagating early induction heads across depth so that both few-shot performance and later-token prediction rely more heavily on induction heads than in dense baselines.**

## Method

### Overall Architecture
Rather than proposing a new architecture, this paper constructs a four-stage empirical and mechanistic analysis pipeline spanning macroscopic behavior, controlled disentanglement, training-time circuit lineage tracing, and causal head ablation. Starting from matched dense, depth-grown (LIDAS/MIDAS), and looped ($\operatorname{Loop}\,p\text{-}b\times r\text{-}c$) models trained under shared data and optimizer-step budgets, the first two stages isolate context gains, ICL emergence timing, and ICL-vs-IWL competition, while the latter two trace prefix-matching (PS) and function-vector (FV) head ancestries across training and verify their causal contributions via exclusive mean ablation.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Matched Model Families<br/>Dense / Depth-Grown / Looped"] --> B["Multi-Scale LM Context Evaluation<br/>Position-Wise NLL & Few-Shot Scaling"]
    B --> C["Controlled ICL vs. IWL Disentanglement<br/>RegBench + Omniglot Dual Probes"]
    C --> D["Inverse Head Lineage Tracing<br/>Trace PS/FV Ancestors via Layer Maps"]
    D --> E["Exclusive Mean-Ablation Testing<br/>Drop Top-2% Overlap & Measure Causality"]
    E --> F["Shared Context Bias &<br/>Induction-Head Dominance"]
```

### Key Designs

**1. Multi-Scale LM Context Evaluation: Separating Absolute Loss from Context Gains**

Comparing raw dataset perplexity conflates static parameter capacity—where looped models have fewer unique weights—with how effectively a model exploits additional context. The study aligns training data, token order, and final inference FLOPs across three dense reference scales: 360M (32 layers, 209.7B tokens), 1.7B (24 layers, 419.4B tokens), and 3B (36 layers, 100B tokens using the SmolLM3 recipe). LIDAS starts at $b=4$ layers and duplicates the central 4 layers under the depth-proportional Prop-1 schedule (copying both weights and Adam first/second moments without resetting the learning-rate schedule), saving an estimated 26% training FLOPs at 3B and 22% at 360M/1.7B. Looped models follow $\operatorname{Loop}\,p\text{-}b\times r\text{-}c$ ($p$ prelude layers, a $b$-layer block applied $r$ times, and $c$ coda layers; e.g., $\operatorname{Loop}\,10\text{-}8\times 2\text{-}10$ at 3B with 28 unique layers and ~2.45B parameters).

On 10,000 long FineWeb-Edu documents, token losses are grouped into power-of-two position bins to report both raw binned $\Delta\text{NLL}$ relative to dense and early-to-late improvement $\Delta S_m(x)$ from positions 40–60 to later bins $W_x=\{x/2+1,\dots,x\}$, alongside the windowed ICL-Score:

$$S_{\mathrm{ICL}} = \frac{1}{21}\sum_{j=40}^{60}\bar{\ell}_j - \frac{1}{21}\sum_{j=490}^{510}\bar{\ell}_j$$

Paired with few-shot scaling on GSM8K, five multiple-choice benchmarks, three BigBench generation tasks, and grid-graph tracing, this protocol cleanly separates marginal gains from longer context or more demonstrations from baseline memorization capacity.

**2. Controlled ICL vs. IWL Disentanglement: Isolating Emergence and Retention**

Natural-language pretraining cannot precisely separate when a model retrieves stored facts versus when it infers rules on the fly. The authors therefore add two controlled suites. First, RegBench concatenates random walks from a single deterministic finite automaton (DFA) per sequence and tests on held-out automata using total variation distance (TVD) against the uniform distribution over legal next symbols and DFA legality accuracy, broken down by string index and symbol position to capture within-string adaptation speed.

Second, Omniglot image-classification sequences (eight image–label pairs plus one query image) probe ICL and IWL under two training distributions. In the **fixed-label bursty** setting ($P(\text{bursty})=1$), every training class has a persistent label and the query class always appears in context, so both context matching and weight memorization solve training queries; two separate probes—held-out classes with per-sequence random 0/1 labels (ICL) and training classes absent from context (IWL)—track ICL transience over 40M steps. In the **ICL-only** setting, labels 0 and 1 are randomly reassigned in every sequence, removing any persistent weight solution to isolate the timing and consistency of ICL emergence over 1M steps.

**3. Inverse Head Lineage Tracing: Mapping Early Induction Heads Across Duplication**

Final-checkpoint heatmaps alone cannot tell whether recurring strong heads across depth were independently learned late in training or inherited via layer copying. At each saved checkpoint, the authors compute every head's prefix-matching score (PS, mean attention probability to the successor of an earlier occurrence across 1,000 repeated 50-token random sequences) and function-vector score (FV, increase in correct first-answer-token probability when patching a head's last-token output on label-shuffled 10-shot prompts with its clean task mean across 29 tasks).

Crucially, they fix the final top-2% PS (or FV) heads (12 heads at 3B) and **invert the exact layer-duplication maps** backward through every growth event to the initial 4-layer model, applying within-stage triangular log-step smoothing that never crosses growth boundaries. Tracing fixed identities backward directly reveals how many early ancestors produce the strongest final heads, linking shallow early emergence to periodic depth-wise repetition.

**4. Exclusive Mean-Ablation Testing: Quantifying Causal Reliance on PS vs. FV Heads**

High PS or FV scores are correlational diagnostics, and many FV heads also exhibit induction behavior, making naive top-$k$ ablation ambiguous. Following the mean-ablation protocol of Yin and Steinhardt (2025), the authors replace the pre-output-projection activations of $f\in\{1\%,3\%,5\%,7\%,9\%,15\%,20\%\}$ of head applications with mean activations (counting and ablating each pass separately in looped models). To disentangle the two circuits, they use **exclusive rankings**: exclusive induction ablations first exclude the top-2% FV heads before ranking by PS, and exclusive FV ablations exclude the top-2% PS heads before ranking by FV. Causal impact is measured via changes in token-overlap F1 on 19 held-out 10-shot tasks and position-wise NLL increases $\delta_j$ plus $\Delta S_{\mathrm{ICL}}$ on 10,000 FineWeb-Edu documents.

### Loss & Training
All language models are autoregressive decoder-only Transformers trained with next-token cross-entropy, pre-RMSNorm, SwiGLU MLPs, tied embeddings, and AdamW ($\beta_1=0.9, \beta_2=0.95$, gradient clip 1.0, bf16 forward, fp32 accumulation). The 360M/1.7B models train for 200k steps (2k warm-up, $1-\sqrt{\cdot}$ decay from step 170k), while 3B models train for 42,400 steps (100B tokens, switching at step 36,040 to a math/code/reasoning-heavy decay mixture with linear decay, document-boundary attention masking, and RoPE omitted every fourth layer). Growth stages follow Prop-1 allocation $T_i = \frac{i}{\sum_{j=1}^K j} T_{\mathrm{prop}}$ with weights and Adam moments copied at each event. RegBench (12 effective layers, GPT-2 style, 250k steps, 4 seeds) and Omniglot (small ResNet encoder + width-64 causal Transformer, 40M/1M steps, 4/8 seeds) use standard cross-entropy.

## Key Experimental Results

### Main Results
The table below summarizes OLMES general benchmark accuracy (5-shot ranked classification, 2048-token limit) across all three scales alongside the headline 3B long-context and few-shot findings reported in the main text:

| Scale | Strategy | 9-task MC ↑ (%) | MMLU ↑ (%) | Key 3B Context & Few-Shot Observations |
|-------|----------|-----------------|------------|----------------------------------------|
| 360M | Dense Baseline | 54.69 | **34.67** | — |
| 360M | MIDAS | 56.00 | 34.11 | — |
| 360M | LIDAS | **57.10** | 34.09 | ~22% training FLOPs saved |
| 360M | $\operatorname{Loop}\,4\text{-}12\times 2\text{-}4$ | 54.21 | 33.69 | 20 unique layers (~244M params) |
| 1.7B | Dense Baseline | 62.97 | 40.12 | — |
| 1.7B | MIDAS | 64.61 | 40.43 | — |
| 1.7B | LIDAS | **64.69** | **40.86** | ~22% training FLOPs saved |
| 1.7B | $\operatorname{Loop}\,4\text{-}8\times 2\text{-}4$ | 63.25 | 39.89 | 16 unique layers (~1.17B params) |
| 3B | Dense Baseline | 61.33 | 39.15 | 36 unique layers; lowest early-token NLL |
| 3B | LIDAS | **62.89** | **39.28** | ~26% FLOPs saved; beats dense NLL past pos ~1000; ~+7% on 8-shot GSM8K |
| 3B | $\operatorname{Loop}\,10\text{-}8\times 2\text{-}10$ | 60.53 | 38.32 | 28 unique layers (~2.45B params); larger early-to-late NLL drop; beats dense on GSM8K across all shots |

### Ablation Study
The table below consolidates the 3B lineage-tracing counts, exclusive mean-ablation interventions (1%–20% fractions and 9% position-wise NLL), and controlled Omniglot probes:

| Analysis Dimension | Configuration | Key Measurement / Outcome | Note |
|--------------------|---------------|---------------------------|------|
| 3B PS Lineage Tracing | LIDAS (12 final top-2% PS heads) | Trace to 4 ancestors in initial 4L model; early L2H9 & L2H10 account for **10/12** | Layer duplication propagates early induction heads every 4 layers |
| 3B FV Lineage Tracing | LIDAS (12 final top-2% FV heads) | Trace to 8 ancestors; L3H13 & L3H15 account for **6/12** | FV heads also recur at block intervals but emerge later |
| 3B Exclusive Ablation (19-task F1 & ICL-Score) | PS ablation excl. top-2% FV (vs. Dense) | Larger drops in both few-shot F1 and ICL-Score for LIDAS and Loop at higher fractions | Grown and looped models rely more strongly on induction heads |
| 3B 9% Position-Wise NLL Ablation | Exclusive PS vs. Exclusive FV (4096 context) | FV effect plateaus early; PS effect grows with position and **exceeds** FV late in LIDAS & Loop | Dense stays FV-dominated across context; grown/looped shift to induction |
| Omniglot Dual Probes (Fixed-Label / ICL-Only) | LIDAS & $\operatorname{Loop}\,4\times 3$ vs. Dense 12L | Higher ICL & lower IWL in fixed-label (Loop lowest IWL); earlier ICL emergence in ICL-only | Depth reuse favors retaining context solutions over memorization |

### Key Findings
- **Worse early tokens, stronger late-context gains**: On 3B FineWeb-Edu, both LIDAS and the looped model trail the dense baseline at very early positions ($\le 8$), then reduce NLL much faster as context grows. Although the parameter-smaller looped model retains higher absolute NLL at the end of the sequence, its early-to-late improvement exceeds dense; LIDAS matches dense around position 1,000, achieves lower NLL thereafter and on average, and widens its GSM8K lead to roughly +7% at 8 shots.
- **Rapid within-string adaptation on unseen formal languages**: On RegBench, grown ($b=3$/prop-3) and $\operatorname{Loop}\,2\times 6$ models achieve lower test TVD than the 12-layer dense baseline, with the advantage emerging after roughly 15 symbols inside the first string, peaking around string 4, and remaining steady across subsequent strings.
- **Trade-off between ICL retention and in-weights learning**: On fixed-label bursty Omniglot, LIDAS closely tracks the ICL and IWL trajectories of its 4-layer starting model (which it branches from at 50k steps), while $\operatorname{Loop}\,4\times 3$ matches LIDAS on ICL retention at the cost of substantially lower IWL. When fixed labels are removed (ICL-only), 4-layer dense, grown, and looped models all emerge earlier than the 12-layer dense model before all converge near 100% by 1M steps.
- **Temporary post-growth dips and shifted circuit balance**: Growth events momentarily disrupt prefix matching and ICL-Score (e.g., 1.7B MIDAS drops to $-0.723$ immediately after step 24,285) before recovering to higher peak PS than dense. Across all models, FV heads remain the primary driver of few-shot F1, showing that depth reuse shifts the relative balance toward induction heads rather than eliminating FV heads.

## Highlights & Insights
- **Inverse duplication lineage tracing links training dynamics to final circuits**: Instead of inspecting only final heatmaps, inverting LIDAS's exact layer-copying maps proves that 10 of the 12 strongest final 3B induction heads descend from just two heads (L2H9 and L2H10) already active in the 4-layer stage. This directly explains why independently trained grown layers preserve periodic loop-like structure across depth.
- **Tight behavioral-to-causal evidence chain**: The paper avoids attributing reasoning gains loosely to "better thinking," instead separating relative context gain ($\Delta S_m(x)$) from absolute NLL, isolating ICL-vs-IWL competition on Omniglot, and grounding the behavioral shift in exclusive mean ablations of PS versus FV heads.
- **Actionable guidance for efficient pretraining**: Progressive central-block growth (LIDAS) saves 22%–26% training FLOPs while effectively amplifying early context-copying circuits across depth. Future growth schedules could trigger initial duplication right after shallow induction heads emerge, or pair grown trunks with selective looping for test-time scaling.

## Limitations & Future Work
- **Single-seed LM runs and minor setup asymmetries**: Each language-model arm at 360M, 1.7B, and 3B uses one training seed; 3B lacks a MIDAS run, and the 360M looped model omits the $1/\sqrt{2L_{\mathrm{init}}}$ output-projection scaling. On RegBench, validation selection chose width 256 for $\operatorname{Loop}\,2\times 6$ versus 128 for dense and grown models, matching data/steps rather than width or compute.
- **Early-token and memorization cost under hard weight sharing**: Reduced unique parameters in looped models yield noticeably weaker IWL on Omniglot, higher absolute NLL on FineWeb-Edu, and slightly lower knowledge-heavy MMLU accuracy (38.32% vs. 39.15% at 3B), highlighting a real tension between weight memorization and context generalization.
- **Future directions**: Promising follow-ups include adaptive growth schedules coupled to early induction-head phase transitions, adding lightweight layer-specific adapters or MoE capacity to looped blocks to recover IWL capacity, and testing whether induction-head dominance persists at 10B+ scales and 32K–128K contexts.

## Related Work & Insights
- **vs. Kapl et al. (2026b) (From Growing to Looping)**: That prior work identified shared iterative depth-wise patterns between grown and looped models and reported few-shot gains on synthetic reasoning primitives; this paper extends the picture to 3B natural-language context scaling, RegBench/Omniglot ICL–IWL dynamics, inverse head-lineage tracing, and causal head ablations.
- **vs. Yin & Steinhardt (2025) (Which Attention Heads Matter for ICL)**: They showed in dense LMs that few-shot performance depends mostly on FV heads whereas token-loss ICL-Score depends mostly on induction heads; adopting their exclusive mean-ablation protocol, this paper confirms the overall hierarchy while showing that depth reuse substantially increases the causal contribution of induction heads to both metrics.
- **vs. Singh et al. (2023) (Transient Nature of Emergent ICL)**: They demonstrated on Omniglot that ICL fades as IWL takes over under fixed labels; this paper shows that architectural and training depth construction (growth and looping) directly modulates that competition and preserves ICL much more strongly.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Unifies depth growth and looping under a shared context-learning inductive bias and introduces clean inverse lineage tracing of induction heads through layer duplication.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Spans 360M/1.7B/3B pretrained LMs, RegBench, Omniglot, and thorough exclusive head ablations, tempered slightly by single-seed LM runs and the missing 3B MIDAS run.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear, disciplined prose that carefully separates relative context gains from absolute loss and correlational head scores from causal ablations, backed by comprehensive appendices.
- Value: ⭐⭐⭐⭐☆ Offers concrete insights for compute-efficient pretraining via model growth, looped reasoning architectures, and understanding the ICL–IWL trade-off.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Comparing the learning dynamics of in-context learning and fine-tuning in language models](../../ICLR2026/interpretability/comparing_the_learning_dynamics_of_in-context_learning_and_fine-tuning_in_langua.md)
- [\[ICLR 2027\] Subliminal Learning Through Mechanism Reuse: How Models Can Transmit Hidden Traits In Unrelated Data](subliminal_learning_through_mechanism_reuse_how_models_can_transmit_hidden_trait.md)
- [\[ICLR 2026\] Mixing Mechanisms: How Language Models Retrieve Bound Entities In-Context](../../ICLR2026/interpretability/mixing_mechanisms_how_language_models_retrieve_bound_entities_in-context.md)
- [\[ICLR 2027\] A Theory of Platonic Representations in Language Models](a_theory_of_platonic_representations_in_language_models.md)
- [\[ICML 2026\] How Few-Shot Examples Add Up: A Causal Decomposition of Function Vectors in In-Context Learning](../../ICML2026/interpretability/how_few-shot_examples_add_up_a_causal_decomposition_of_function_vectors_in_in-co.md)

</div>

<!-- RELATED:END -->
