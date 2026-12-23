---
title: >-
  [Paper Note] Convergent Emergence of In-Context Learning Across Modalities
description: >-
  [ICLR 2027][Pretraining][In-Context Learning] A controlled cross-modality evaluation framework showing that paired-mapping few-shot ICL emerges from next-token prediction across six modalities and shares a correlated task-difficulty profile across five of them.
tags:
  - ICLR 2027
  - Pretraining
  - In-Context Learning
  - Cross-Modality Emergence
  - Autoregressive Pretraining
date: 2026-12-19
content_hash: a099946c7d59cb1a
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_pretraining/convergent_emergence_of_in-context_learning_across_modalities/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_pretraining/convergent_emergence_of_in-context_learning_across_modalities/) for clean math rendering, diagrams, and cross-venue search.

# Convergent Emergence of In-Context Learning Across Modalities

**Conference**: ICLR 2027  
**arXiv**: [2609.14011](https://arxiv.org/abs/2609.14011)  
**OpenReview**: [https://openreview.net/forum?id=o0eustAJW1](https://openreview.net/forum?id=o0eustAJW1)  
**Code**: [https://github.com/N8python/shared-emergence-icl-modalities](https://github.com/N8python/shared-emergence-icl-modalities)  
**Area**: Pretraining  
**Keywords**: In-Context Learning, Cross-Modality Emergence, Autoregressive Pretraining, Convergent Emergence Hypothesis, Deranged Control  
**Web**: [https://en.papernotes.org/ICLR2027/llm_pretraining/convergent_emergence_of_in-context_learning_across_modalities/](https://en.papernotes.org/ICLR2027/llm_pretraining/convergent_emergence_of_in-context_learning_across_modalities/)  

## TL;DR
This paper introduces a controlled cross-modality evaluation framework that instantiates the same 100 abstract 8-bit transformation tasks across diverse domains, demonstrating that paired-mapping few-shot in-context learning (ICL) emerges organically from next-token prediction across six modalities and exhibits a significantly correlated per-task difficulty profile across five non-image modalities.

## Background & Motivation
Few-shot in-context learning (ICL) is one of the most consequential emergent capabilities of large language models trained solely on next-token prediction: given input-output demonstrations in the prompt, a model infers the latent rule and applies it to a held-out query without gradient updates or natural-language instructions. In non-linguistic domains such as genomics, proteins, and time series—where tasks cannot easily be verbalized—few-shot prompting is often the only weight-free mechanism for conditioning a foundation model. Recent isolated studies have reported emergent ICL in visual sequence models (Bai et al., 2024) and genomic models (Breslow et al., 2026), while representation-alignment studies such as the Platonic Representation Hypothesis (Huh et al., 2024) suggest that models trained on distinct modalities converge toward similar internal geometries at scale.

Yet nearly everything known about emergent ICL comes from human-text LLMs, leaving two foundational questions unresolved. First, is organic few-shot ICL an artifact of human-language distributional structure (such as parallelisms, burstiness, or linguistic compositionality), or a broader consequence of next-token prediction on rich structured sequences? Second, when ICL does emerge in different modalities, do those models acquire modality-specific tricks shaped by their corpora, or do they converge onto a shared abstract substrate? Prior work lacked a common cross-modality yardstick: evaluating each modality on its own native tasks prevents direct structural comparison and leaves open whether models are simply recalling pretraining patterns or exploiting marginal output-distribution shortcuts.

To test these questions on equal footing, the authors formulate the Convergent Emergence Hypothesis: if a single abstract mechanism underlies emergent ICL regardless of corpus, then holding the abstract task fixed should yield correlated per-task benefits from correct input-output pairings across modalities. **Core idea: instantiate a shared suite of 100 abstract 8-bit string transformations across eight modalities via decodable modality-specific encodings, pair every evaluation with a deranged label-shuffling control to isolate true input-output mapping induction, and measure cross-modality correlation across per-task ICL profiles.**

## Method

### Overall Architecture
The framework holds the underlying abstract function fixed while swapping only the modality-specific surface encoding and pretrained autoregressive model. It starts from a curated suite of 100 deterministic 8-bit string transformations with provable output identifiability, maps few-shot demonstrations and held-out queries into each modality's native input space, evaluates exact-match accuracy under both clean and deranged label-pairing conditions, and finally compares the resulting 100-task paired-effect profiles across modalities via rank correlation and behavioral clustering.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Abstract 8-Bit Input Space<br/>{0,1}^8"] --> B["Shared Bitstring Suite &<br/>Output Identifiability"]
    B --> C["Cross-Modality Encoding &<br/>Constrained Decoding"]
    C --> D["Deranged Control &<br/>Paired-Mapping Testing"]
    D --> E["Direction-Invariant Clustering &<br/>Cross-Modality Correlation"]
    E --> F["Convergent Emergence Assessment"]
```

### Key Designs

**1. Shared Bitstring Suite & Output Identifiability: eliminating cross-modality task mismatch and ambiguity**

Comparing models on modality-native benchmarks confounds ICL ability with corpus memorization and incomparable task difficulty. The authors fix the input and output spaces to all 256 8-bit strings and construct 100 deterministic functions comprising 30 unary primitives (such as bit reversal, circular rotation, majority vote, parity fill, and half-swapping) and 70 two-step compositions. Because these abstract bitstring maps are out-of-distribution for almost all non-linguistic corpora, models cannot succeed merely by recalling pretraining continuations.

A subtler confound is output ambiguity: if multiple candidate functions agree with the $n$ shown demonstrations yet disagree on the held-out query, scoring could penalize a model that inferred a completely consistent rule. Using a union bound over pairwise disagreement counts across the 99 non-constant tasks (mean Hamming disagreement 244.45 out of 256, minimum 16), the authors derive an exact lower bound on output identifiability. The probability that the held-out output is uniquely determined exceeds 99.1% by $n=8$ shots and reaches 99.9% by $n=16$, ensuring that low accuracy reflects genuine induction difficulty rather than task underdetermination.

**2. Cross-Modality Encoding & Constrained Decoding: mapping one abstract task onto discrete tokens, pixels, and waveforms**

To feed the same abstract task into models with wildly different tokenizers and input geometries without leaking language priors, each modality is assigned an injective, decodable encoding $\phi_M$ and separator $\psi_M$. For discrete-symbol modalities, bit symbols and separators are freshly randomized every trial so models cannot exploit fixed pretraining associations with literal `0` and `1` tokens: Language (Qwen3) samples distinct single digits 0–9; Genome (Evo2) samples distinct nucleotides from $\{A,C,G,T\}$; Protein (ProGen2) samples distinct canonical amino acids; and Integer Sequences (NextTerm) samples digits 1–9 with literal commas separating both inputs/outputs and demonstrations.

Non-1D and continuous modalities use encodings matched to their native structure. ImageGPT packs each demonstration into a single 32-pixel raster row—a left-padded 16-pixel separator color cluster followed by 8 input pixels and 8 output pixels drawn from randomized color clusters. TimesFM 2.5 (patch size 32) represents each bit as a fixed signed 16-step half-sine sub-lobe ($+s_{16}$ for 1, $-s_{16}$ for 0), packing two bits per patch and separating inputs and outputs with all-zero 32-step patches; at inference, it averages the forecast of the prompt with the sign-flipped forecast of the negated prompt to enforce sign-flip invariance before projecting onto $\pm s_{16}$. Qwen3, Evo2, and NextTerm decode greedily over their full vocabularies, whereas ImageGPT and ProGen2 perform constrained greedy decoding over only the two trial-specific bit logits at each output step.

**3. Deranged Control & Paired-Mapping Testing: separating function induction from output-distribution shortcuts**

High accuracy on a few-shot prompt does not prove that a model inferred the input-output mapping, because simple shortcuts such as copying the marginal output distribution (e.g., outputting all zeros on biased tasks) can yield nontrivial accuracy. To isolate true paired-mapping ICL, every evaluation cell is paired with a deranged control sequence $Q_n$ that preserves the exact demonstrated inputs, output multiset, and scored query target $O_{n+1}$, while shuffling demonstration pairings. Specifically, for $n>1$, the protocol samples up to 256 random permutations and selects the first permutation minimizing unchanged output positions (stopping early at zero, or rotating left by one if needed).

The paired-mapping benefit at $n$ shots is defined as the mean within-task gap between clean and deranged accuracy:

$$\Delta_n = \frac{1}{|F|} \sum_{f \in F} \left( X_{f,\mathrm{clean},n} - X_{f,\mathrm{deranged},n} \right)$$

At each primary modality's maximum shot count $n_{\max}$, statistical significance is assessed via an exact one-sided within-task condition-swap test (enumerating all $2^m$ sign flips after removing zero differences), followed by Holm adjustment across the six primary modalities. Only a statistically significant positive $\Delta_n$ confirms that the model exploits the paired input-output relationship rather than marginal output statistics or prompt formatting.

**4. Direction-Invariant Clustering & Cross-Modality Correlation: measuring shared structure and modality-specific shapes**

Aggregate accuracy can mask fundamentally different capability profiles across models. To test the Convergent Emergence Hypothesis, the authors form a 100-dimensional per-task paired-gain vector for each representative model at $n_{\max}$ and compute pairwise Spearman rank correlations across all 15 modality pairs, assessing significance via $10^6$ task-label permutations with Holm correction.

To interpret which transformations drive agreement or divergence, the 100 functions are clustered by their full 256-input truth tables rather than surface syntax. Functions related by directional sibling swaps (e.g., `rotl1` vs. `rotr1`) or global bitstring reflection are first merged into 62 direction-invariant semantic orbits. Pairwise behavioral similarity is then computed with a Gaussian kernel ($\sigma=0.25$) over a custom edit distance allowing single-bit substitution, unit circular left/right shifts, and full complementation. Applying classical multidimensional scaling (retaining the 36-dimensional positive eigenspace) and $k$-means yields seven behavioral clusters—Global Broadcast, Half Segments, Parity Masking, Half Swaps, Bit Inversion, Bit Reversal, and Local Shifts—exposing the distinct capability geometry of each modality.

### A Worked Example
Consider a single 4-shot trial of the `identity` function ($f(x)=x$) where one demonstration has input `10110101` and output `10110101`. In Language, a trial might randomly map `0→5`, `1→6`, and separator `→3`, turning that demonstration into the flat digit string `65665656656656563` for Qwen3. In Genome, the exact same example becomes 17 nucleotides drawn from three random bases; in Image, it fills one 32-token raster row (16 separator pixels, 8 input pixels, 8 output pixels); and in Time Series, it becomes 4 input half-sine patches, 1 zero separator patch, 4 output patches, and 1 zero separator patch. Under the clean prompt $P_4$, each demonstrated output matches its paired input, allowing an in-context learner to infer copying and reproduce the 8-bit query. Under the deranged prompt $Q_4$, the same four outputs are reassigned to mismatched inputs, breaking the identity rule while keeping the exact same token distribution—so any systematic accuracy margin of $P_4$ over $Q_4$ directly measures paired-mapping ICL.

## Key Experimental Results

### Main Results
All six primary modalities and two negative/weak control modalities are evaluated over $T=128$ trials per task and condition using exact-match accuracy (all 8 bits correct; 4 bits for Chess):

| Modality | Representative Model | $n_{\max}$ | Clean Acc. | Deranged Acc. | Paired Gap (pp) [95% CI] | Holm-Adjusted $p$ |
|----------|----------------------|------------|------------|---------------|--------------------------|-------------------|
| Integer seq. | NextTerm-440M | 64 | 48.1% | 16.7% | 31.4 [25.6, 37.6] | $1.1 \times 10^{-22}$ |
| Image | ImageGPT-large | 31 | 43.5% | 18.3% | 25.2 [19.5, 31.3] | $1.6 \times 10^{-19}$ |
| Time series | TimesFM-2.5 (200M) | 48 | 32.6% | 14.0% | 18.5 [15.1, 22.0] | $4.5 \times 10^{-22}$ |
| Genome | Evo2-40B | 64 | 33.2% | 15.2% | 18.0 [15.0, 21.0] | $6.3 \times 10^{-22}$ |
| Language | Qwen3-14B | 64 | 30.0% | 16.1% | 13.9 [10.8, 17.1] | $1.6 \times 10^{-20}$ |
| Protein | ProGen2-base (764M) | 48 | 26.4% | 16.5% | 9.9 [8.2, 11.7] | $9.3 \times 10^{-22}$ |
| Music (control) | Musicroll-50M | 32 | 17.32% | 16.25% | 1.07 (weak, late-shot only) | $1.74 \times 10^{-2}$ |
| Chess (control) | ChessGPT-50M | 8 | overlaps deranged | overlaps clean | -0.16 (no paired effect) | 0.640 (unadjusted one-sided) |

### Ablation Study
Rather than modular architecture ablations, the paper conducts controlled structural, scaling, and negative-modality analyses summarized below:

| Analysis Dimension | Config / Comparison | Key Quantitative Result | Note |
|--------------------|---------------------|-------------------------|------|
| Cross-modality correlation (5 non-image) | Language, Genome, Protein, Integer seq., Time series | Spearman $\rho = 0.35$–$0.89$ (all significant) | Genome and Protein correlate most tightly ($\rho = 0.89$), supporting shared ICL structure |
| Cross-modality correlation (Image vs. others) | ImageGPT-large vs. 5 non-image modalities | $\rho = 0.44$ with Language; $\rho = 0.06$–$0.15$ with the other four | Nonsignificant ($p \ge 0.05$) with non-language modalities; emergence and convergence can decouple |
| Semantic cluster profiles ($k=7$) | Paired gain per behavioral cluster at $n_{\max}$ | ImageGPT dominates Bit Reversal (0.66) & Local Shifts (0.61); NextTerm/Evo2/ProGen2 peak on Half Segments; Qwen3 peaks on Global Broadcast; TimesFM peaks on Local Shifts | Similar aggregate scores hide sharply distinct modality-specific strengths |
| Model scale trends | ImageGPT, NextTerm, Qwen3, Evo2, ProGen2 | Monotone for ImageGPT & NextTerm; Qwen3 plateaus after 8B; Evo2 peaks at 7B (not 40B); ProGen2 peaks at base (764M) then drops for large/xlarge | Scale generally strengthens paired-mapping ICL but is neither sufficient nor strictly monotonic |
| Negative / weak controls | ChessGPT-50M (4-bit knight signal-reset) & Musicroll-50M (1B-token piano roll) | Chess shows zero paired gap (-0.16 pp); Musicroll reaches only 1.07 pp at $n=32$ ($9.3\times$ smaller than ProGen2-base) | Complex, rule-governed sequence corpora do not automatically guarantee strong emergent ICL |

### Key Findings
- **Paired-mapping ICL emerges reliably across all six primary modalities**: Clean accuracy rises steadily with shot count while deranged controls stay substantially flatter, producing paired gains from 9.9 pp (Protein) to 31.4 pp (Integer seq.), all highly significant after Holm correction ($p \le 1.6 \times 10^{-19}$). Emergent ICL therefore requires neither human language nor 1D discrete token sequences.
- **Convergence holds across five modalities, while ImageGPT decouples emergence from convergence**: Per-task paired gains are positively and significantly correlated among all five non-image modalities ($\rho = 0.35$–$0.89$), peaking at $\rho = 0.89$ between Genome and Protein. By contrast, ImageGPT-large achieves the second-largest overall gain (25.2 pp) yet correlates weakly with non-language modalities ($\rho = 0.06$–$0.15$) and exhibits an anomalous profile favoring Bit Reversal, Local Shifts, and Half Swaps.
- **Parameter scale helps overall, but exhibits notable non-monotonic anomalies**: Within families, paired-mapping ICL generally strengthens with parameter count, yet Evo2-7B outperforms Evo2-40B and ProGen2-base sharply outperforms ProGen2-large and ProGen2-xlarge. Deranged accuracy trajectories also diverge across architectures (rising monotonically for NextTerm while receding after 8 shots for Evo2).
- **Structured sequence modeling does not automatically yield strong ICL**: ChessGPT-50M improves with more demonstrations identically under clean and deranged prompts, indicating pure output-distribution adaptation rather than mapping induction. Musicroll-50M yields no significant effect at early shots ($p \ge 0.098$) and only a 1.07 pp gap at $n=32$ ($p_{\mathrm{Holm}} = 0.0174$), nearly an order of magnitude below the weakest primary modality.

## Highlights & Insights
- **Decoupling emergence from convergence**: By moving beyond aggregate accuracy to per-task rank correlation matrices, the authors show that a model can develop strong paired-mapping ICL (ImageGPT) without sharing the task-difficulty geometry of other modalities—a nuance invisible to scalar benchmarks.
- **Rigorous, reusable confound-control methodology**: Combining a provable output-identifiability bound, per-trial randomized symbol mappings to curb prior leakage, and minimum-overlap deranged controls creates a clean evaluation protocol that transfers directly to auditing emergent ICL in new domains such as audio, robotics, or molecular graphs.
- **Behavioral complement to the Platonic Representation Hypothesis**: Whereas representation-alignment studies examine whether internal embeddings converge across modalities, this work demonstrates partial convergence at the level of external emergent capabilities, reinforcing the practical transferability of LLM prompting techniques to non-linguistic foundation models.

## Limitations & Future Work
- **Asymmetry of proving a negative**: Elicitation experiments can confirm that ICL exists in a modality, but failed or weak elicitations (ChessGPT-50M and Musicroll-50M) cannot prove its absence—different encodings, larger model scales, or more pretraining tokens might still unlock stronger effects.
- **Uncontrolled cross-modality priors prevent absolute strength rankings**: Modalities carry distinct inductive biases (e.g., 2D raster layout and image augmentations for ImageGPT; OEIS numerical pattern pretraining for NextTerm), so raw clean accuracy or paired-gap magnitudes cannot be used to claim one modality is intrinsically better at ICL than another.
- **Deterministic, noise-free task scope**: All 100 tasks are noiseless 8-bit deterministic transformations rather than realistic noisy regression, classification, or structured scientific problems, and task complexity is treated as an uncalibrated bag of functions rather than a smoothly controlled difficulty parameter.
- **Unexplained empirical anomalies and lack of predictive theory**: The sharp scale drop in ProGen2-large/xlarge, the divergent deranged-control curves across architectures, and the lack of a pre-hoc theory predicting which corpus properties and scales trigger ICL remain open challenges.

## Related Work & Insights
- **vs Meta-ICL (Garg et al., 2022; Min et al., 2022a; Raventos et al., 2023)**: Meta-ICL explicitly trains models on few-shot prompt families, yielding strong in-family adaptation that often fails to compose or generalize out-of-distribution; this paper strictly studies organic ICL emerging from standard next-token prediction on natural corpora.
- **vs Single-Modality Non-Linguistic ICL (Bai et al., 2024; Breslow et al., 2026)**: Prior studies demonstrated emergent ICL individually in visual sequences and genomes using domain-specific tasks; this work unifies eight modalities under a single 100-task abstract suite and deranged control to test whether those emergent abilities share a common cross-modality structure.
- **vs The Platonic Representation Hypothesis (Huh et al., 2024; Gröger et al., 2026)**: Representation-convergence work investigates whether internal nearest-neighbor geometries align across modalities as models scale; this paper offers an external capability-level counterpart, showing that per-task ICL difficulty profiles converge across five modalities while identifying images as a boundary case.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First systematic cross-modality test of the Convergent Emergence Hypothesis across eight domains, cleanly separating ICL emergence from cross-modality convergence.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers six primary modalities, scaling sweeps, two negative/weak controls, $T=128$ trials per task, and exact Holm-adjusted tests, though control models are limited to 50M parameters and tasks to deterministic 8-bit strings.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear framing with candid discussion of negative-proof asymmetry, prior confounds, and empirical anomalies, backed by thorough appendices and released code.
- Value: ⭐⭐⭐⭐⭐ Reshapes scientific understanding of ICL beyond human language and lays an empirical foundation for transferring few-shot prompting to non-linguistic foundation models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2025\] The Atlas of In-Context Learning: How Attention Heads Shape In-Context Retrieval Augmentation](../../NeurIPS2025/llm_pretraining/the_atlas_of_in-context_learning_how_attention_heads_shape_in-context_retrieval_.md)
- [\[ICLR 2027\] Nested Sparsity for Scalable Pretraining and Continual Learning](nested_sparsity_for_scalable_pretraining_and_continual_learning.md)
- [\[ICLR 2027\] CORTEX: Learning to Share and Specialize in Dense Language Models](cortex_learning_to_share_and_specialize_in_dense_language_models.md)
- [\[ICML 2025\] When Can In-Context Learning Generalize Out of Task Distribution?](../../ICML2025/llm_pretraining/when_can_in-context_learning_generalize_out_of_task_distribution.md)
- [\[ICLR 2027\] Effective Learning Rate Governs Loss Dynamics in Language Model Pretraining](effective_learning_rate_governs_loss_dynamics_in_language_model_pretraining.md)

</div>

<!-- RELATED:END -->
