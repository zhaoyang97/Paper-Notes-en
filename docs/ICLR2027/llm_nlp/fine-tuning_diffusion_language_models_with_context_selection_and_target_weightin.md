---
title: >-
  [Paper Note] Fine-Tuning Diffusion Language Models with Context Selection and Target Weighting
description: >-
  [ICLR 2027][LLM (Other)][Diffusion Language Models] GoldiMask couples non-monotone submodular context reveal selection with capped water-filling target weighting for discrete diffusion LLM SFT, improving reasoning and code accuracy while cutting parallel decoding steps.
tags:
  - ICLR 2027
  - "LLM (Other)"
  - Diffusion Language Models
  - Supervised Fine-Tuning
  - Submodular Optimization
date: 2026-12-19
content_hash: 450ead48f2644126
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_nlp/fine-tuning_diffusion_language_models_with_context_selection_and_target_weightin/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_nlp/fine-tuning_diffusion_language_models_with_context_selection_and_target_weightin/) for clean math rendering, diagrams, and cross-venue search.

# Fine-Tuning Diffusion Language Models with Context Selection and Target Weighting

**Conference**: ICLR 2027  
**arXiv**: [2609.38385](https://arxiv.org/abs/2609.38385)  
**OpenReview**: [https://openreview.net/forum?id=A5ta3GbrBF](https://openreview.net/forum?id=A5ta3GbrBF)  
**Area**: LLM (Other)  
**Keywords**: diffusion language models, supervised fine-tuning, submodular optimization, context selection, target weighting  
**Web**: [https://en.papernotes.org/ICLR2027/llm_nlp/fine-tuning_diffusion_language_models_with_context_selection_and_target_weightin/](https://en.papernotes.org/ICLR2027/llm_nlp/fine-tuning_diffusion_language_models_with_context_selection_and_target_weightin/)  

## TL;DR
This paper introduces **GoldiMask**, a two-pass supervised fine-tuning (SFT) strategy for masked discrete diffusion language models (DLLMs) that selects revealed context via non-monotone submodular maximization and reweights remaining masked targets via response-driven capped water-filling, achieving the highest average accuracy across reasoning and code benchmarks while reducing parallel decoding iterations.

## Background & Motivation
Masked discrete diffusion language models (DLLMs) predict multiple tokens in parallel and can revise earlier decisions, making them an increasingly competitive alternative to autoregressive language models. In standard diffusion SFT, response tokens are masked independently and uniformly at random, and the model learns to reconstruct the masked positions from visible context. However, this blind split is poorly suited to diffusion post-training and can even degrade base model accuracy. Recent adaptive SFT methods such as LIFT, GIFT, CART, and AGDO adjust masking rates, revealed positions, or loss weights using entropy, confidence, proximity, or attention signals, yet they treat context construction and loss weighting largely in isolation.

The core tension in masked diffusion SFT is that **revealing a token and supervising that token are coupled, mutually exclusive decisions**. Unmasking a ground-truth token enriches the bidirectional attention context available to other masked positions, but simultaneously removes that token from the supervised target set for the current step. Static confidence-rank or proximity heuristics risk prematurely revealing high-value supervision targets or piling redundant context onto already well-supported positions. Likewise, once context is revealed, the remaining targets respond unevenly and have different remaining headroom, so uniform loss weighting dilutes the most informative gradients.

This paper approaches diffusion SFT by explicitly coordinating context selection and target supervision within each training example. **Core idea: run a no-gradient first pass to obtain initial ground-truth probabilities and final-layer attention, select a reveal set via non-monotone submodular maximization to maximize saturating support for intermediate-confidence targets, and then run a second pass to weight the remaining targets by their positive log-probability gain and post-reveal priority using budget-preserving capped water-filling.**

## Method

### Overall Architecture
GoldiMask executes a two-forward, one-backward training step on every prompt-response pair. After over-masking the response beyond the sampled noise level $t$ to form a candidate pool, a gradient-free first forward pass extracts initial ground-truth probabilities and final-block head-averaged attention scores to drive non-monotone submodular reveal selection. Replacing the chosen reveal set with ground-truth tokens, a second forward pass evaluates the remaining masked targets under the realized context, computes response-aware target utilities, and converts them via capped water-filling into normalized loss weights for the single backward update.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Prompt + Response<br/>Over-Masking Candidate Pool"] --> B["First Forward Pass (No Grad)<br/>Initial Probabilities & Final-Layer Attention"]
    B --> C["Non-Monotone Submodular Context Selection<br/>Balance Attention Support vs. Supervision Cost"]
    C --> D["Reveal Selected Ground-Truth Tokens<br/>Second Forward Pass"]
    D --> E["Context-Gain Target Prioritization<br/>Positive Log-Prob Gain & Post-Reveal Priority"]
    E --> F["Capped Water-Filling Loss Weighting<br/>Budget-Preserving Weights & Backprop"]
```

### Key Designs

**1. Over-Masking & Coupled Reveal Budget: Creating a Structured Selection Pool**

Standard diffusion SFT masks response tokens directly at the target rate $t \sim \mathcal{U}(0,1)$, leaving no room to choose which tokens serve as context. GoldiMask adopts an over-mask-then-reveal setup: it draws an excess masking fraction $\rho$ from $\mathcal{U}(0.1, 1-t)$ when $t < 0.9$ (and $\mathcal{U}(0, 1-t)$ otherwise), and masks each response position independently with probability $t+\rho$ to form candidate set $\mathcal{C}$. Given the desired supervised count $K = \lfloor tL \rfloor$, the reveal budget is $B = |\mathcal{C}| - K$. If $|\mathcal{C}| \le K$, no tokens are revealed and supervision falls back to uniform weighting; otherwise, $B$ tokens are selected into reveal set $R \subseteq \mathcal{C}$ and replaced with their ground-truth tokens, while $\mathcal{S} = \mathcal{C}\setminus R$ remains masked for supervision. This preserves the effective masking schedule while turning context allocation and target retention into a coupled subset-selection problem.

**2. Non-Monotone Submodular Context Selection: Trading Attention Support Against Supervision Opportunity Cost**

To capture the trade-off between supplying context to peers and forfeiting a token's own supervision, the first gradient-free pass records initial ground-truth probabilities $p_i^{(1)}$ and final-layer head-averaged attention $A_{ij}$ (with $A_{ii}=0$). Measuring each remaining target's contextual support as accumulated attention $S_i(R) = \sum_{j \in R} A_{ij}$, GoldiMask selects $R$ by maximizing:

$$F(R) = \sum_{i \in \mathcal{C} \setminus R} \lambda\!\left(p_i^{(1)}\right)\phi\!\left(S_i(R)\right), \qquad R^{\star} \in \arg\max_{R \subseteq \mathcal{C}:\,|R|=B} F(R)$$

The supervision priority $\lambda(p) = p(1-p)^3$ peaks at intermediate confidence $p = 1/4$: under an idealized single-step cross-entropy update, the local probability increase scales as $p(1-p)^2$, and multiplying by remaining probability headroom $1-p$ yields $p(1-p)^3$, avoiding both near-zero confidence targets with noisy gradients and near-certain targets with little room to improve. The support response $\phi(s) = s/(s+s_0)$ (default $s_0 = 0.05$) is increasing and concave, imposing diminishing returns so additional reveals prioritize under-supported targets. Because $\phi$ is concave and nondecreasing, $F(R)$ is provably submodular; because revealing token $x$ removes its own term $\lambda_x \phi(S_x(R))$ from the sum, $F(R)$ is generally non-monotone. The paper evaluates four submodular maximizers using the exact marginal-gain oracle—deterministic greedy (GoldiMask-D), randomized greedy (GoldiMask-R), TwinGreedy (GoldiMask-T), and Practical 0.385 (GoldiMask-P)—with the first two highlighted in the main tables.

**3. Context-Gain Target Prioritization: Filtering Targets That Benefit Yet Still Need Supervision**

After revealing $R$ to form $x_t^R$, a second forward pass with the same parameters $\theta$ computes updated ground-truth probabilities $p_i^{(2)}$ for every remaining target $i \in \mathcal{S}$. Not all remaining targets merit equal gradient weight: some are unaffected by the revealed context, while others become nearly certain immediately. GoldiMask scores each target's utility by combining its positive log-probability gain with its post-reveal supervision priority:

$$u_i = \big[\log p_i^{(2)} - \log p_i^{(1)}\big]_{+} \, \lambda\!\left(p_i^{(2)}\right), \qquad [a]_{+} = \max(a, 0)$$

Because both probabilities are evaluated under identical model weights, the log-probability shift directly isolates the local learnability boost from the newly revealed context without requiring any external reference model. Clamping negative shifts at zero filters out unhelped positions, while $\lambda(p_i^{(2)})$ focuses weight on targets that remain in the productive intermediate-confidence zone after receiving context.

**4. Capped Water-Filling Loss Weighting: Bounding Concentration While Preserving Total Mass**

Normalizing utilities linearly without a cap lets a few high-utility tokens absorb most of the example's weight, collapsing the effective sample size and destabilizing SFT; conversely, normalize-then-clip discards clipped mass and alters the overall loss scale. GoldiMask allocates the fixed total weight $|\mathcal{S}|$ through water-filling subject to a per-token cap $c = 10$:

$$w_i = \min\!\left(\frac{u_i}{\nu}, c\right), \qquad \sum_{i \in \mathcal{S}} \min\!\left(\frac{u_i}{\nu}, c\right) = |\mathcal{S}|$$

In the nondegenerate regime ($c n_+ > |\mathcal{S}|$ for positive-utility count $n_+$), bisection finds the unique water level $\nu > 0$ that redistributes capped mass to uncapped positive-utility tokens. The authors prove this allocation is the unique solution to an asymmetric Nash bargaining objective over the constrained simplex and guarantees an effective supervised token count lower bound $n_{\mathrm{eff}} \ge |\mathcal{S}|/c$. Weights are detached before backpropagation.

### Loss & Training
The per-example training loss retains standard diffusion SFT's $1/(tL)$ normalization while applying the detached adaptive weights:

$$\ell_{\mathrm{GM}}(\theta) = -\frac{1}{tL}\sum_{i \in \mathcal{S}} w_i \log p_\theta\!\left(y^i \mid x_t^R\right), \qquad \sum_{i \in \mathcal{S}} w_i = |\mathcal{S}|$$

Training follows the LIFT protocol: LoRA ($r=128$, scaling $256$, dropout $0.05$ on Q/K/V projections), AdamW with learning rate $5\times 10^{-6}$, weight decay $0.1$, gradient clipping at $1.0$, global batch size $8$, and $2{,}480$ steps on s1K. Because the first forward pass tracks no gradients and selection is lightweight, wall-clock training time on four NVIDIA B200 GPUs is $1.21\times$ (GoldiMask-D) and $1.23\times$ (GoldiMask-R) relative to Vanilla SFT, matching LIFT ($1.24\times$).

## Key Experimental Results

### Main Results
GoldiMask is evaluated across three diffusion backbones (LLaDA-8B-Instruct, LLaDA-1.5, Dream-7B) and three corpora (s1K, LIFT-SFT-12K, KodCode) against retrained Vanilla SFT, GIFT, CART, AGDO, and LIFT (pass@1 %, 3-seed means, validation-loss checkpoint selection). Below summarizes reasoning (Tables 1 & 2) and code generation (Table 3).

| Backbone / Corpus | Method | GSM8K / HumanEval | MATH-500 / MBPP | Countdown | Sudoku | Avg. |
|---|---|---|---|---|---|---|
| LLaDA-8B / s1K | Vanilla SFT | 79.2 | 36.2 | 17.2 | 14.5 | 36.8 |
| LLaDA-8B / s1K | GIFT | 81.0 | 37.3 | 21.5 | 15.8 | 38.9 |
| LLaDA-8B / s1K | LIFT (best baseline) | 79.1 | 36.6 | 28.8 | 13.5 | 39.5 |
| LLaDA-8B / s1K | **GoldiMask-R** | 80.4 | 38.3 | **29.7** | 14.4 | 40.7 (+3.0%) |
| LLaDA-8B / s1K | **GoldiMask-D** | 80.4 | **39.5** | 27.7 | **16.9** | **41.1 (+4.1%)** |
| LLaDA-1.5 / s1K | Vanilla SFT | 79.2 | 32.6 | 22.0 | 14.4 | 37.1 |
| LLaDA-1.5 / s1K | LIFT (best baseline) | 80.4 | 37.7 | 25.7 | 16.1 | 40.0 |
| LLaDA-1.5 / s1K | **GoldiMask-R** | 81.7 | **40.5** | **29.9** | 17.9 | **42.5 (+6.2%)** |
| LLaDA-1.5 / s1K | **GoldiMask-D** | **81.9** | 37.6 | 26.6 | **21.6** | 41.9 (+4.7%) |
| Dream-7B / s1K | Vanilla SFT | 76.1 | 30.6 | 25.0 | 14.8 | 36.6 |
| Dream-7B / s1K | LIFT (best baseline) | 78.4 | 42.1 | 28.7 | 23.3 | 43.1 |
| Dream-7B / s1K | **GoldiMask-R** | **79.6** | **44.3** | 33.1 | **24.3** | **45.3 (+5.1%)** |
| Dream-7B / s1K | **GoldiMask-D** | 78.8 | 42.8 | **37.0** | 22.8 | **45.3 (+5.1%)** |
| LLaDA-8B / LIFT-SFT-12K | CART (best baseline) | 80.2 | 36.4 | 22.4 | 15.6 | 38.6 |
| LLaDA-8B / LIFT-SFT-12K | **GoldiMask-D** | 82.2 | **40.0** | **29.1** | **16.5** | **41.9 (+8.5%)** |
| LLaDA-8B / KodCode | GIFT (best fine-tuned) | 35.4 (HE) | 40.5 (MBPP) | — | — | 38.0 |
| LLaDA-8B / KodCode | **GoldiMask-D** | **39.0** (HE) | **44.6** (MBPP) | — | — | **41.8 (+10.0%)** |
| Dream-7B / KodCode | CART (best fine-tuned) | 47.5 (HE) | 50.4 (MBPP) | — | — | 49.0 |
| Dream-7B / KodCode | **GoldiMask-R** | **49.1** (HE) | **51.8** (MBPP) | — | — | **50.4 (+2.9%)** |

### Ablation Study
Ablations on LLaDA-8B-Instruct fine-tuned on s1K isolate component contributions (Table 4), supervision priority curves (Table 5), and loss-weighting schemes (Table 6):

| Axis | Config | GSM8K | MATH-500 | Countdown | Sudoku | Avg. | Note |
|---|---|---|---|---|---|---|---|
| Components | Vanilla SFT (no reveal + uniform) | 79.2 | 36.2 | 17.2 | 14.5 | 36.8 | baseline |
| Components | Random reveal + water-filling | 80.1 | 37.5 | 24.6 | 14.5 | 39.2 | weighting alone adds +2.4 |
| Components | Static initial-marginal + water-filling | 80.2 | 37.8 | 24.6 | 14.9 | 39.4 | -1.7 vs. iterative greedy |
| Components | GoldiMask-D + uniform | 79.4 | 38.1 | 26.8 | 15.3 | 39.9 | adaptive selection alone adds +3.1 |
| Components | **GoldiMask-D + water-filling (full)** | **80.4** | **39.5** | **27.7** | **16.9** | **41.1** | full model (+4.3 over Vanilla) |
| Priority $\lambda(p)$ | $1-p$ (peak at 0) | 79.2 | 38.6 | 20.7 | 15.9 | 38.6 | over-focuses on hardest tokens (-2.5) |
| Priority $\lambda(p)$ | $p(1-p)$ (peak at 1/2) | 80.9 | 38.0 | 27.0 | 16.1 | 40.5 | interior peak works well |
| Priority $\lambda(p)$ | $p(1-p)^2$ (peak at 1/3) | **81.0** | 38.4 | 26.3 | **16.9** | 40.7 | close to default |
| Weighting | Uncapped utility weighting | 78.4 | 37.3 | 27.1 | 14.7 | 39.4 | weight concentration hurts vs. uniform |
| Weighting | DRO-tilted hardness | 80.6 | 39.4 | 24.6 | 17.9 | 40.6 | example-level weighting, slightly below |
| Weighting | Water-filling ($c=5$ / $c=15$) | 80.1 / 80.1 | 38.9 / 38.7 | 27.5 / 27.9 | 17.1 / 15.8 | 40.9 / 40.6 | robust to cap $c$, best at $c=10$ (41.1) |

### Key Findings
- **Interactive marginal updates and capped water-filling are both essential**: Replacing iterative greedy updates with a static one-shot marginal ranking drops the average by 1.7 points (41.1 → 39.4), barely above random reveals (39.2), confirming that tracking diminishing returns and supervision opportunity cost drives selection quality. Dropping water-filling to uniform weights loses 1.2 points (39.9), while removing the cap degrades performance even below uniform weighting (39.4).
- **Intermediate-confidence prioritization (Goldilocks effect) holds empirically across models**: All three interior-peaked priorities ($p(1-p)$, $p(1-p)^2$, $p(1-p)^3$) achieve 40.5–41.1 versus 38.6 for $1-p$. Frozen-model diagnostics (Appendix H.4) show that absolute probability gains from extra context peak around initial confidence 0.157–0.164 with a broad plateau across 0.05–0.30 across all four model-corpus pairs, aligning closely with $\lambda(p) = p(1-p)^3$ (peak at 0.25).
- **Training-time coordination transfers to faster parallel decoding**: Under dParallel confidence-threshold decoding, GoldiMask-D/R/P reduce decoding iterations by 15%–21% at $\tau=0.95$ (12%–32% across thresholds) on GSM8K and MATH-500 across all three backbones, keeping accuracy within $-2.2$ to $+1.4$ points of the strongest baseline. At looser thresholds ($\tau=0.70, 0.80$) on Dream-7B and on globally constrained puzzles (Countdown, Sudoku), however, accuracy-step trade-offs are more variable.
- **Gains stem from the submodular objective rather than a single heuristic**: Appendix C.1 shows that TwinGreedy (GoldiMask-T) reaches 47.1 average on Dream-7B / s1K (+9.3% over LIFT) and Practical 0.385 (GoldiMask-P) also outperforms baselines in most settings.

## Highlights & Insights
- **Formulating diffusion SFT masking as non-monotone submodular maximization**: Explicitly modeling the opportunity cost of revealing a token alongside concave saturating support $\phi(s)$ turns ad hoc masking heuristics into a principled combinatorial objective with provable submodularity.
- **Reference-free token learnability via within-step forward contrasts**: Unlike RHO-LOSS or Rho-1, which require a separate reference model, GoldiMask computes $[\log p^{(2)}-\log p^{(1)}]_+$ across pre- and post-reveal passes of the same weights, isolating context-responsive targets at zero extra parameter cost.
- **Budget-preserving water-filling over naive clipping**: Solving for a bisection water level redistributes capped mass cleanly, coincides with an asymmetric Nash bargaining solution, and guarantees $n_{\mathrm{eff}} \ge |\mathcal{S}|/c$. This lightweight module can drop into any token-reweighting or hard-example-mining loss.
- **Training on coordinated partial context accelerates inference-time parallel decoding**: Without modifying the decoder or running certainty-forcing distillation, teaching the model to exploit supportive partial contexts naturally enables earlier high-confidence parallel commitments.

## Limitations & Future Work
- **Fixed analytical curves are not provably optimal**: The authors note that $\lambda(p)=p(1-p)^3$ and $\phi(s)=s/(s+0.05)$ are well-motivated proxies rather than optimal schedules, and remain static throughout fine-tuning; learning or directly estimating context-dependent supervision benefit is left for future work.
- **Extra training overhead and long-context scalability**: Although wall-clock overhead on 4×B200 GPUs is modest ($1.21\times$–$1.23\times$ Vanilla SFT, on par with LIFT), two forward passes plus final-layer attention extraction and iterative selection have not been benchmarked on very long contexts or full-parameter pretraining.
- **Variable parallel-decoding trade-offs under loose thresholds and global constraints**: Accuracy drops more noticeably at low thresholds on Dream-7B and fluctuates on Countdown/Sudoku where permanent parallel commitments cannot undo constraint violations; moreover, fewer decoding iterations do not automatically guarantee measured wall-clock latency speedups without matched hardware timing.
- **Benchmark-selected generation lengths in main tables**: Tables 1 and 2 follow LIFT's protocol of choosing generation length from $\{128, 256, 512\}$ per benchmark (Appendix Table 9 confirms GoldiMask still leads under fixed 512/512/128/128 lengths, though 30-problem AIME24 pass@16 results exhibit high variance across seeds).

## Related Work & Insights
- **vs LIFT (Parashar et al., 2026)**: LIFT also over-masks and reveals tokens, but ranks candidates statically by ground-truth confidence under a noise schedule without modeling inter-token attention or reveal opportunity cost. GoldiMask's interactive submodular selection and response-driven water-filling outperform LIFT on average across all three backbones at comparable training cost.
- **vs AGDO (Deng et al., 2026)**: AGDO uses attention mass to visible context for static reveal scoring and importance weighting without measuring post-reveal probability gains. GoldiMask instead scores how reveals support remaining masked targets with diminishing returns and reweights by actual log-probability response, yielding substantially higher accuracy.
- **vs CART (Ye et al., 2025) & GIFT (Xu et al., 2026)**: CART weights tokens by proximity to visible context and GIFT sets entropy-based per-token masking rates, treating context selection and loss weighting independently. GoldiMask couples both decisions via two forward passes, producing more consistent gains on math reasoning and code generation.
- **vs dParallel (Chen et al., 2026d)**: dParallel accelerates parallel decoding through certainty-forcing distillation and confidence-threshold decoding, whereas GoldiMask improves SFT alone and further cuts decoding iterations by 15%–21% inside dParallel's own decoder, making the two approaches complementary.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Cleanly formalizes the reveal-vs-supervision coupling in diffusion SFT as non-monotone submodular maximization paired with water-filling reweighting.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers 3 backbones, 3 corpora, reasoning, code, parallel decoding, and extensive theoretical/empirical appendices, though long-context scaling and wall-clock inference latency are not measured.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear, disciplined, and refreshingly transparent about assumptions, evaluation protocols, and failure regimes.
- Value: ⭐⭐⭐⭐☆ A practical, plug-and-play diffusion SFT method that matches existing adaptive baselines in compute while improving both accuracy and parallel decoding efficiency.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] On Trajectory-Aware Training for Masked Diffusion Language Models](on_trajectory-aware_training_for_masked_diffusion_language_models.md)
- [\[ICLR 2027\] Clock Diffusion: Efficient Semi-Autoregressive Continuous Diffusion Language Models](clock_diffusion_efficient_semi-autoregressive_continuous_diffusion_language_mode.md)
- [\[ICLR 2027\] Learned Relay Representations for Forward-Thinking Discrete Diffusion Models](learned_relay_representations_for_forward-thinking_discrete_diffusion_models.md)
- [\[ICLR 2027\] Self-Conditioned Flow Map Language Models via Fixed-Point Flows](self-conditioned_flow_map_language_models_via_fixed-point_flows.md)
- [\[ICLR 2026\] Planner Aware Path Learning in Diffusion Language Models Training](../../ICLR2026/llm_nlp/planner_aware_path_learning_in_diffusion_language_models_training.md)

</div>

<!-- RELATED:END -->
