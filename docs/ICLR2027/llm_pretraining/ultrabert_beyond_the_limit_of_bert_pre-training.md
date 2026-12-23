---
title: >-
  [Paper Note] UltraBERT: Beyond the Limit of BERT Pre-Training
description: >-
  [ICLR 2027][Pretraining][Bidirectional Encoder] Revisits trillion-token MLM pretraining to introduce UltraBERT, combining 5%/50% dual-ratio batch mixing with decoupled LM heads and selective low-ratio cascade distillation to reach 91.0 on GLUE and 47.7 on BEIR.
tags:
  - ICLR 2027
  - Pretraining
  - Bidirectional Encoder
  - Masked Language Modeling
  - Knowledge Distillation
date: 2026-12-18
content_hash: 1abd894dd182f44f
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_pretraining/ultrabert_beyond_the_limit_of_bert_pre-training/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_pretraining/ultrabert_beyond_the_limit_of_bert_pre-training/) for clean math rendering, diagrams, and cross-venue search.

# UltraBERT: Beyond the Limit of BERT Pre-Training

**Conference**: ICLR 2027  
**arXiv**: [2610.15028](https://arxiv.org/abs/2610.15028)  
**OpenReview**: [https://openreview.net/forum?id=5nZYvSLKhV](https://openreview.net/forum?id=5nZYvSLKhV)  
**Area**: Pretraining  
**Keywords**: Bidirectional Encoder, Masked Language Modeling, Pretraining, LM Head Decoupling, Knowledge Distillation  
**Web**: [https://en.papernotes.org/ICLR2027/llm_pretraining/ultrabert_beyond_the_limit_of_bert_pre-training/](https://en.papernotes.org/ICLR2027/llm_pretraining/ultrabert_beyond_the_limit_of_bert_pre-training/)  

## TL;DR
By auditing bidirectional encoder pretraining at trillion-token scale, UltraBERT mixes 5% and 50% masked sequences within each batch through decoupled LM heads and restricts cascade pruning and logit distillation to the 5% branch, becoming the first single encoder to achieve state of the art across both classification (91.0 GLUE) and retrieval (47.7 BEIR).

## Background & Motivation
Even as decoder-only large language models dominate generative tasks, bidirectional encoders remain indispensable for high-throughput non-generative workloads such as retrieval-augmented generation (RAG), pretraining data filtering, and reward modeling. Recent modernized encoders—including MosaicBERT, ModernBERT, NeoBERT, Ettin Encoder, and LFM2.5-Encoder—have imported architectural upgrades like RoPE, SwiGLU, FlashAttention-2, alternating local/global attention, and trillion-token budgets. Yet their core masked language modeling (MLM) recipe, particularly the masking ratio, is still inherited from small-scale BERT-era studies conducted at 10B–100B tokens. As a result, existing encoders remain sharply polarized: models that lead on classification (GLUE, SQuAD 2.0, RewardBench) lag on retrieval (BEIR), and retrieval-oriented encoders underperform on classification.

Training controlled 150M, 380M, and 1.3B encoders up to 8.8 trillion tokens uncovers three findings that small budgets obscured. First, unlike causal decoders that keep scaling with tokens, encoders saturate on downstream fine-tuned tasks around 1–2T tokens (and as early as 275B tokens on BEIR) even while pretraining and validation losses continue to fall. Second, once evaluated at saturation where convergence speed no longer confounds comparisons, classification monotonically favors lower masking ratios across all model sizes—contradicting prior claims that larger encoders want higher masking—whereas retrieval consistently peaks at 50% masking due to higher representation effective rank. Third, pruning and logit distillation from a 1.3B teacher boosts classification at low masking ratios (15%) but actively degrades retrieval at 50% masking.

These observations show that throwing more tokens at a single masking ratio cannot lift an encoder's ceiling; a truly general encoder must accommodate both masking regimes without letting them interfere. **Core idea: mix 5% and 50% masked sequences at a 4:1 ratio in every batch using two decoupled LM heads to prevent gradient conflict, while applying cascade width pruning and 1.3B teacher logit distillation exclusively to the 5% low-masking branch and keeping standard MLM on the 50% high-masking branch.**

## Method

### Overall Architecture
UltraBERT starts from a pretrained 1.3B bidirectional encoder teacher and derives 380M and 150M student models via cascade width pruning while preserving all 24 layers. During student training, each batch mixes 5% and 50% masked sequences at a 4:1 ratio and routes each regime to its own untied LM head. The 5% head optimizes KL divergence against the 1.3B teacher's logits to raise the classification ceiling, while the 50% head optimizes standard MLM cross-entropy to preserve high-rank retrieval representations, followed by a native 32K context extension over the final 100B of 2T training tokens.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Pretrained 1.3B Teacher Encoder"] --> B["Cascade Width Pruning<br/>24 Layers Fixed: 1.3B → 380M → 150M"]
    B --> C["Dual-Ratio Mixing & LM Head Decoupling<br/>4:1 Batch Mix of 5% and 50% Masking"]
    C -->|5% Masked → Dedicated LM Head| D["Selective Low-Ratio Distillation<br/>1.3B Logit KL on 5% + Standard MLM on 50%"]
    C -->|50% Masked → Dedicated LM Head| D
    D --> E["2T-Token Training & 32K Context Extension<br/>UltraBERT-380M / 150M"]
```

### Key Designs

**1. Cascade Width Pruning: Inheriting Capacity from a 1.3B Teacher Without Losing Depth**

Because from-scratch encoders hit an immovable downstream ceiling around 1–2T tokens, pushing smaller encoders further requires transferring capacity from a larger parent. UltraBERT adopts Cascade Distillation: the 1.3B teacher is pruned to 380M and distilled, and the distilled 380M model is pruned again to 150M, with both students distilled directly from the original 1.3B parent rather than from the intermediate 380M checkpoint. Pruning operates strictly along width while keeping depth fixed at 24 layers: 1.3B→380M shrinks hidden size from 2,048 to 1,024, head dimension from 256 to 128, and SwiGLU intermediate size from 5,632 to 3,072; 380M→150M further reduces hidden size to 768, attention heads from 8 to 6, and intermediate size to 1,024.

Component importance is scored via forward passes alone on a calibration set of 2,000 pretraining documents packed into 1,024 sequences of 1,024 tokens. Hidden channels are scored from pre-attention normalization outputs (aggregated across layers due to the shared residual stream), attention heads from per-head outputs entering the output projection, and FFN neurons from gated activations entering the down projection (both kept per layer), using sequence means followed by batch $L_2$ norms. When halving the head dimension from 256 to 128, query and key projections keep every other rotary frequency pair to preserve RoPE dimension pairing, with queries scaled by $1/\sqrt{2}$ to preserve attention logit magnitudes; value and output projections receive a shared random orthogonal projection that preserves their product in expectation.

**2. Dual-Ratio Mixing & LM Head Decoupling: Resolving Gradient Conflict Between Classification and Retrieval**

Controlled saturation experiments reveal a fundamental tension: low masking (3%–6%) minimizes contextual corruption and maximizes classification—where the historical advantage of ELECTRA-style Replaced Token Detection (RTD) over MLM virtually vanishes near 3%, avoiding RTD's severe retrieval penalty—while high masking (50%) forces mean-pooled representations to utilize more dimensions, raising their effective rank and maximizing BEIR scores. Attempting to raise effective rank artificially at 6% masking via the KoLeo regularizer (proved in Appendix D to flatten singular values by driving the distribution toward isotropy) still underperforms 50% masking on BEIR while hurting GLUE. Inspecting weight geometry via PCA and singular value spectra shows that 6% and 50% encoders learn nearly identical input embeddings but sharply divergent LM heads: the 6% head concentrates its singular values into a lower-dimensional subspace.

Because encoder gradients flow back through the LM head, sharing one head across masking regimes creates multi-task gradient interference. Prior mixing strategies—decaying masking from 50% to 6% or sampling uniformly from $\mathcal{U}(5\%, 50\%)$—either suffer from early high-corruption ceilings or collapse to the ~30% average behavior. UltraBERT instead treats the two extremes as separate tasks within every batch, mixing 5% and 50% masked sequences at a 4:1 ratio (compensating for sparser gradients and slower convergence at 5%) and routing each ratio to its own untied LM head. Decoupling lets each head form its preferred geometry, matching the standalone 6% model on GLUE and the standalone 50% model on BEIR simultaneously—at zero inference cost since LM heads are discarded downstream.

**3. Selective Low-Ratio Distillation: Confining Teacher Signals to the Low-Masking Regime**

UltraBERT uses logit-based KL distillation rather than attention-score or Gram-matrix distillation, whose $O(L^2)$ memory and compute requirements are incompatible with FlashAttention and 32K context lengths. However, controlled 1.3B→380M distillation experiments (Table 2) uncover an unexpected asymmetry: at 15% masking, distillation raises GLUE from 90.2 to 90.8 while leaving BEIR unchanged at 46.0; at 50% masking, distillation yields no GLUE gain (89.6) and actively degrades BEIR from 47.2 to 46.5. Much like RTD generators failing under heavy corruption, a teacher predicting over 50% masked context likely produces noisy or trivial distributions that harm retrieval representation quality.

UltraBERT therefore applies teacher supervision asymmetrically: the 5% masked sequences (80% of each batch) are trained with KL divergence against the frozen 1.3B teacher through the low-masking LM head, while the 50% masked sequences (20% of each batch) are trained with standard MLM cross-entropy through the high-masking LM head:

$$\mathcal{L} = \mathcal{L}_{\mathrm{KL}}^{(5\%)}\!\left(p_T \,\|\, p_{S,\text{low}}\right) + \mathcal{L}_{\mathrm{MLM}}^{(50\%)}\!\left(p_{S,\text{high}}\right)$$

Here $p_T$ denotes the 1.3B teacher's token distribution at 5% masked positions, and $p_{S,\text{low}}$, $p_{S,\text{high}}$ denote the student distributions from the two decoupled LM heads. This selective objective captures teacher-driven classification gains without eroding the high-rank representation geometry learned from 50% MLM.

### Loss & Training
All encoders share a 24-layer modernized backbone with SwiGLU, untied LM heads, the SmolLM2 tokenizer (49,152 vocabulary), and alternating local/global attention (global every third layer). RoPE base frequencies are set to 10K for local layers and 640K for global layers, with the global base raised to 2.56M during 32K context extension. Optimization uses AdamW ($\beta_1=0.9, \beta_2=0.95, \epsilon=10^{-8}$, weight decay 0.1, gradient clipping 1.0) with a warmup-stable-decay schedule (10B warmup, final 10% linear decay to zero; peak LR `3e-4` for from-scratch ablations and `1e-4` for UltraBERT distillation).

Both UltraBERT-380M and UltraBERT-150M are trained for 2T tokens total (batch size 4M tokens: 2,048 sequences of length 2,048), extending sequence length to 32K over the final 100B tokens. The static pretraining mixture contains 1,227.8B unique tokens (~1.63 epochs) spanning Web 66.9% (DCLM, FineWeb-Edu), Code 14.0% (Stack-Edu), Academic 7.1% (peS2o), Math 5.8% (MegaMath, FineMath, InfiWebMath), Reference 3.7% (Cosmopedia v2, Wikipedia), and Instruction 2.5% (FLAN, StackExchange, Natural Reasoning). Because multi-stage data annealing barely affected fine-tuned downstream accuracy in preliminary runs, a single mixture is kept throughout; including 2.5% instruction data also enables zero-shot instruction following via `[MASK]` positions.

## Key Experimental Results

### Main Results
Across both base ($\le 200\text{M}$) and medium ($\le 500\text{M}$) parameter regimes (excluding LM heads), UltraBERT establishes new state-of-the-art performance across classification and retrieval benchmarks simultaneously:

| Model (Scale) | # Params | GLUE | SQuAD 2.0 | MultiCoNER v2 | Few-NERD | RewardBench | BEIR | RAR-b Code | RAR-b Math | MLDR | LongEmbed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RoBERTa (Base) | 125M | 86.4 | 83.7 | 56.5 | 67.1 | 63.2 | 39.6 | 11.7 | 33.4 | 28.7 | 33.8 |
| NomicBERT (Base) | 137M | 84.0 | 82.7 | **60.1** | 66.9 | 64.1 | 42.0 | 13.8 | 30.2 | 29.9 | 45.0 |
| ModernBERT (Base) | 149M | 88.4 | 86.7 | 57.4 | 66.7 | 68.0 | 42.6 | 29.6 | 46.1 | 37.7 | 63.2 |
| Ettin Encoder (Base) | 149M | 88.9 | 87.4 | 57.4 | 66.5 | 70.3 | 42.4 | 31.8 | 47.1 | 35.9 | 60.1 |
| **UltraBERT (Base)** | **152M** | **89.5** | **89.2** | 57.9 | **67.4** | **73.0** | **45.2** | **39.1** | **55.4** | **43.5** | **72.0** |
| RoBERTa (Medium) | 355M | 88.9 | 89.4 | 62.3 | 68.1 | 68.5 | 42.8 | 20.3 | 37.8 | 29.5 | 32.2 |
| LFM2.5-Encoder (Med) | 355M | 89.2 | 87.2 | 62.7 | 67.9 | 68.5 | 47.3 | 38.6 | 50.2 | **44.5** | 71.7 |
| ModernBERT (Medium) | 395M | 90.4 | 89.8 | 60.9 | 67.6 | 72.8 | 45.2 | 34.0 | 46.1 | 39.9 | 63.5 |
| Ettin Encoder (Medium) | 395M | 90.8 | 90.4 | 62.3 | 67.8 | 76.7 | 45.9 | 38.5 | 54.0 | 40.9 | 64.3 |
| **UltraBERT (Medium)** | **380M** | **91.0** | **90.9** | **63.5** | **68.3** | **78.8** | **47.7** | **47.0** | **61.7** | 44.1 | **74.9** |

### Ablation Study
Controlled ablations on 150M masking-ratio mixing and LM head decoupling (Table 1) and 1.3B→380M logit distillation over 500B tokens (Table 2):

| Masking Strategy (150M Encoder) | GLUE | BEIR | Note |
|---|---:|---:|---|
| Single 6% | **89.5** | 43.5 | best for classification, weak on retrieval |
| Single 15% | 88.9 | 43.8 | standard BERT ratio, suboptimal on both |
| Single 30% | 88.3 | 44.2 | middle ground |
| Single 50% | 87.5 | 45.0 | best for retrieval, -2.0 on GLUE vs. 6% |
| Decay $50\% \to 6\%$ | 88.8 | 43.9 | hurts GLUE and falls far short of 50% BEIR |
| Uniform $\mathcal{U}(5\%, 50\%)$ | 88.0 | 44.2 | collapses to single 30% behavior |
| Mix $\{5\%, 50\%\}$ (shared head) | 88.9 | 44.7 | improves BEIR but head conflict caps GLUE |
| **$\{5\%, 50\%\}$ + LM Head Decoupling** | **89.4** | **45.1** | matches both single-6% GLUE and single-50% BEIR |

| Distillation Config (1.3B → 380M, 500B tokens) | GLUE | BEIR | Note |
|---|---:|---:|---|
| 15% Masking: 1.3B teacher | 91.8 | 47.4 | teacher upper bound |
| 15% Masking: 380M from scratch | 90.2 | 46.0 | same-size baseline |
| 15% Masking: 380M pruned + distilled | **90.8** | 46.0 | +0.6 on GLUE, unchanged on BEIR |
| 50% Masking: 1.3B teacher | 90.7 | 48.3 | teacher upper bound |
| 50% Masking: 380M from scratch | 89.6 | **47.2** | same-size baseline |
| 50% Masking: 380M pruned + distilled | 89.6 | 46.5 | no GLUE gain, -0.7 drop on BEIR |

### Key Findings
- **Downstream saturation caps pure token scaling**: Training 150M and 1.3B encoders up to 8.8T tokens keeps reducing training and WikiText-103 validation loss, yet GLUE and SQuAD 2.0 plateau around 1–2T tokens and BEIR saturates by 275B tokens. Even after instruction tuning on 6 MCQA benchmarks, the 1.3B encoder plateaus while the SmolLM2-1.7B decoder keeps climbing, confirming a structural scaling gap between encoders and decoders.
- **Masking ratio trends invert at saturation, and low-ratio MLM neutralizes RTD's edge**: Once convergence speed is factored out, classification degrades monotonically as masking rises across all scales. Removing CoLA as a confounder—where just 100B tokens of continued RTD training jumps CoLA by +9.9 points versus +0.5 on the rest of GLUE (Table 6)—shows that RTD's advantage over MLM peaks near 15% and disappears near 3% and 50%. In Appendix C.2, DeBERTaV3 trails UltraBERT by 24.6 (base) and 22.9 (large) points on retrieval average.
- **Head decoupling and selective distillation are both essential**: Mixing $\{5\%, 50\%\}$ without decoupling leaves GLUE stuck at 88.9 (matching single 15%), whereas decoupling recovers 89.4 GLUE and 45.1 BEIR. Restricting KL distillation to the 5% branch secures the classification boost while avoiding the 0.7-point BEIR drop seen when distilling at 50% masking.
- **Strong parameter efficiency, reasoning retrieval, and 32K long-context fidelity**: UltraBERT-152M matches RoBERTa-large on classification with 2.3x fewer parameters (GLUE 89.5 vs. 88.9) and outperforms Ettin-encoder-400M on retrieval at 2.6x smaller size. Gains are largest on RAR-b Code (+7.3/+8.4) and Math (+8.3/+7.7), and UltraBERT is the only encoder maintaining 99%+ Passkey recall@1 across every length up to 32K at both sizes.

## Highlights & Insights
- **Decoupling convergence speed from final ceilings via saturation-regime ablations**: By mapping the 1–2T token saturation threshold first and running all objective comparisons at saturation, the authors overturn the widely held belief that larger encoders require larger masking ratios—a methodological lesson directly applicable to any compute-abundant pretraining study.
- **Diagnosing representation conflict through LM head geometry**: Comparing input embeddings and LM heads via PCA and singular value spectra pinpoints the output projection as the locus of task interference. Splitting the LM head resolves the classification–retrieval trade-off cleanly with zero downstream inference overhead, a pattern easily transferable to multi-task self-supervised learning.
- **RoPE-preserving width pruning**: Halving attention head dimensions via alternating rotary frequency pairs with $1/\sqrt{2}$ query scaling, paired with shared random orthogonal projections on value and output matrices, provides a clean engineering blueprint for width-pruning any RoPE-based Transformer without breaking long-context behavior.

## Limitations & Future Work
- **English-only scope and student scale ceiling**: Both the pretraining mixture and evaluation suite focus on English, leaving multilingual transfer and cross-lingual retrieval untested; the 1.3B teacher is also not evaluated as a dual-ratio model in the main comparison table.
- **Limited sensitivity analysis on mixing ratio and 50% distillation mechanics**: While the 4:1 sequence split is motivated by slower 5% convergence, the paper does not ablate alternative batch ratios or explicit loss weights, and the explanation for why 50% distillation harms BEIR remains qualitative rather than backed by teacher-entropy or gradient-variance measurements.
- **Scaling teachers and gated retrieval distillation**: Future work could explore distilling from stronger teachers (e.g., 3B+ bidirectional encoders or adapted decoders) and testing confidence- or entropy-gated distillation on the high-masking branch to see whether retrieval can also benefit from teacher guidance.

## Related Work & Insights
- **vs ModernBERT / Ettin Encoder**: These models modernize encoder backbones with RoPE, alternating attention, and trillion-token training, but retain a single fixed masking ratio (such as 30%), forcing a trade-off between classification and retrieval; UltraBERT outperforms both across the board using the same architectural class by fixing the MLM recipe.
- **vs DeBERTaV3 (ELECTRA / RTD)**: RTD has long been viewed as superior for classification at the expense of severe retrieval degradation; by isolating CoLA as a confounder and comparing at saturation, UltraBERT shows that low-ratio MLM closes the classification gap while preserving strong retrieval representations.
- **vs Minitron / Ministral 3 (Cascade Distillation)**: Cascade width pruning and logit distillation were developed for causal decoders where distillation helps uniformly; UltraBERT uncovers that bidirectional encoders exhibit regime-dependent distillation behavior and resolves it by restricting KL supervision to low-masking sequences.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Overturns entrenched MLM assumptions at trillion-token saturation and introduces zero-overhead LM head decoupling with selective distillation.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Spans 8.8T-token scaling curves, three model scales, ten classification and retrieval benchmarks, and careful CoLA/KoLeo/geometry analyses.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear narrative linking three empirical discoveries directly to each architectural and training choice, backed by thorough reproducibility appendices.
- Value: ⭐⭐⭐⭐⭐ Establishes a principled new pretraining recipe for general-purpose bidirectional encoders serving RAG, classification, and reward modeling.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Latent Taxonomies: How Property Induction Develops in Language Model Pre-training](latent_taxonomies_how_property_induction_develops_in_language_model_pre-training.md)
- [\[ICLR 2027\] Synthetic Pre-pretraining Survives Scale, but Not as a Grammatical Prior](synthetic_pre-pretraining_survives_scale_but_not_as_a_grammatical_prior.md)
- [\[ICLR 2027\] Delta-Matching: Closing the Final Gap of Native 8-bit Training for LLMs](delta-matching_closing_the_final_gap_of_native_8-bit_training_for_llms.md)
- [\[ICLR 2026\] Pre-training under Infinite Compute](../../ICLR2026/llm_pretraining/pre-training_under_infinite_compute.md)
- [\[ICLR 2027\] Broken Symmetry in BF16 Attention: Why FlashAttention Gradients Blow Up Late in Training](broken_symmetry_in_bf16_attention_why_flashattention_gradients_blow_up_late_in_t.md)

</div>

<!-- RELATED:END -->
