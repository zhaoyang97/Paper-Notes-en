---
title: >-
  [Paper Note] SMELT: Scaling Laws for Compute-Matched MoE Looped Transformers
description: >-
  [ICLR 2027][Pretraining][Looped Transformer] SMELT loops the middle 50% of MoE Transformer layers twice under matched per-token FLOPs, total parameters, and KV cache, saving 6.8–18.0% of training FLOPs on the compute-optimal frontier up to 54B parameters.
tags:
  - ICLR 2027
  - Pretraining
  - Looped Transformer
  - Mixture-of-Experts
  - Scaling Laws
date: 2026-12-18
content_hash: c5f9b035f0367082
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_pretraining/smelt_scaling_laws_for_compute-matched_moe_looped_transformers/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_pretraining/smelt_scaling_laws_for_compute-matched_moe_looped_transformers/) for clean math rendering, diagrams, and cross-venue search.

# SMELT: Scaling Laws for Compute-Matched MoE Looped Transformers

**Conference**: ICLR 2027  
**arXiv**: [2609.01343](https://arxiv.org/abs/2609.01343)  
**OpenReview**: [https://openreview.net/forum?id=RFvMxqnGL9](https://openreview.net/forum?id=RFvMxqnGL9)  
**Area**: Pretraining  
**Keywords**: Looped Transformer, Mixture-of-Experts, Scaling Laws, Compute-Matched Evaluation, Attention Sink  
**Web**: [https://en.papernotes.org/ICLR2027/llm_pretraining/smelt_scaling_laws_for_compute-matched_moe_looped_transformers/](https://en.papernotes.org/ICLR2027/llm_pretraining/smelt_scaling_laws_for_compute-matched_moe_looped_transformers/)  

## TL;DR
Under joint matching of per-token FLOPs, total non-embedding parameters, and KV cache, this paper introduces SMELT—a Sparse MoE Transformer whose middle 50% of layers loop twice—and fits separate scaling laws up to 54B parameters, showing 6.8–18.0% training FLOPs savings on the compute-optimal frontier and downstream gains that exceed validation-loss predictions.

## Background & Motivation
Looped Transformers increase effective depth by iteratively applying a shared block of layers, granting each token more sequential computation steps without storing extra weights. Recent systems such as Huginn and Ouro show that recurrent-depth models can rival or outperform unlooped models several times their parameter size on arithmetic, multi-hop induction, and mathematical reasoning. Yet halving stored weights does not halve runtime cost: iterating a 12-layer stack to 24 executed layers still consumes roughly a 24-layer model's per-token FLOPs and requires its full KV cache. Because prior evaluations typically hold stored parameters fixed while letting FLOPs grow—or, in dense iso-FLOP studies such as Schwethelm et al. (2026), sacrifice unique parameters to match compute and find that $r$ recurrences contribute only $r^{0.46}$ unique-block equivalents—it has remained unclear whether depth reuse offers a genuine architectural advantage once all deployment costs are held constant.

A clean attribution requires holding three budgets fixed simultaneously: per-token FLOPs (governing training and inference cost), total non-embedding parameters (bounding knowledge capacity), and KV cache size (limiting servable context length). Dense Transformers cannot close all three budgets at once because narrowing width to pay for extra layer passes inevitably destroys parameter capacity. Mixture-of-Experts (MoE) architectures resolve this deadlock by decoupling total parameters from active per-token compute: a looped MoE model can narrow its hidden dimension to afford the second pass, expand its expert pool to restore total parameters, and adjust attention head geometry and GQA ratio to keep KV cache parity.

Leveraging this three-axis budget-matching protocol, the authors systematically ablate loop span, depth-to-width ratio, and loop count, then scale the resulting architecture across a 0.1B–54B parameter ladder to fit independent scaling surfaces. **Core idea: use MoE parameter-compute decoupling to match per-token FLOPs, total parameters, and KV cache simultaneously, then loop the middle half of layers twice with $1/2$ residual scaling (SMELT) to turn depth reuse into compounding compute savings and structured reasoning gains.**

## Method

### Overall Architecture
The SMELT study proceeds through four tightly coupled stages: three-budget architectural matching, controlled design-space ablations at 200M scale, multi-scale separate scaling-law fitting up to 54B non-embedding parameters, and downstream plus mechanistic diagnostics. Starting from a tuned unlooped MoE Baseline, the protocol adjusts hidden width, expert count, and GQA head geometry to construct a budget-matched Looped Transformer; ablations over loop span, effective depth-to-width ratio, and pass count lock in the SMELT recipe; 96 matched pairs across four scales and four sparsities are then trained under a shared WSD schedule to fit separate Chinchilla-style frontiers; finally, loss-to-benchmark residual calibration and second-pass internal probes explain where and why the gains arise.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Unlooped MoE Baseline<br/>Fixed FLOPs / Params / KV Cache"] --> B["Three-Budget Architecture Matching<br/>Narrow H · Add Experts · Tune GQA"]
    B --> C["Middle-Half Double-Loop Recipe<br/>Loop Mid. 50% Twice + 1/2 Residual Scaling"]
    C --> D["Separate Sparse Scaling-Law Fit<br/>4 Scales × 3 Sparsities · Frontier CE Gain"]
    D --> E["Residual Calibration & Second-Pass Probes<br/>Excess Downstream Gain & Sink Reduction"]
```

### Key Designs

**1. Three-Budget Architecture Matching: isolating architectural merit under fixed FLOPs, capacity, and KV memory**

To prevent extra computation or hidden parameter loss from confounding the comparison, every Looped Transformer is matched to its Baseline on three axes at once. Repeating a contiguous block of $m$ layers $r$ times increases effective depth from $L$ to $L_{\mathrm{eff}} = L + (r - 1)m$ and inflates per-token FLOPs proportionally. SMELT pays for these extra passes by narrowing the hidden dimension $H$, recovers the lost parameter capacity from smaller expert FFNs by increasing the uniform per-layer expert count, and restores KV cache parity by shrinking attention head size or increasing the GQA ratio. For instance, at the 200M, $S \approx 95\%$ cell (Baseline $L=12, H=1280$, 192 experts), SMELT sets $H=1056$ and 288 experts, landing within $+2.9\%$ per-token FLOPs, $+0.4\%$ total parameters, and $<4\%$ KV cache; across all 12 sparse scaling-law cells, the maximum absolute mismatches are $3.9\%$ in FLOPs, $1.0\%$ in parameters, and $3.6\%$ in KV cache.

To compare sparse and dense-reference models on a common footing that accounts for context-dependent attention cost (measured at the mean document length inside packed 4096-token contexts with segment-level masks), the authors define compute-equivalent sparsity $S$ relative to a fully active control of the same scale ($F_0$ per-token FLOPs, $N_0$ non-embedding parameters):

$$N_{\mathrm{act}}^{\mathrm{eq}} = \frac{F}{F_0} N_0, \qquad S = 1 - \frac{N_{\mathrm{act}}^{\mathrm{eq}}}{N}$$

By construction, the fully active Baseline maps to $S=0$, whereas its matched Looped Transformer at $S=0$ still uses top-8 sparse routing over a larger expert pool (e.g., 16 experts per layer at 200M) while matching the control's per-parameter compute intensity.

**2. Middle-Half Double-Loop Recipe: locking in SMELT's layout and $1/r$ residual stabilization**

With three-budget matching in place, three sequential ablations at 200M scale lock in SMELT (Sparse MoE Transformer, middle layers Loop Twice). First, sweeping contiguous middle loop spans at $L=12$ shows that looping the middle 50% of layers minimizes validation loss at both $S \approx 85\%$ and $S \approx 95\%$, outperforming full-stack looping because early input layers and late output layers perform specialized roles that benefit from untied weights. Second, sweeping physical depth at 50% span reveals that while the Baseline peaks at physical depth 12, the Looped Transformer peaks at physical depth 12 / effective depth 18, indicating that multi-depth gradient signals through shared weights allow a higher optimal effective depth-to-width ratio. Third, sweeping loop count $r \in \{1, 2, 3, 4\}$ shows $r=2$ wins on all metrics, as $r=3$ and $r=4$ force the matched FLOPs cap to narrow $H$ too aggressively.

Within the repeated middle block (placed after $\lfloor (L - L/2)/2 \rfloor$ unshared prelude layers, e.g., layers 8–22 for $L=30$), correlated updates from shared weights can inflate the residual stream across visits. SMELT scales every sub-layer residual write inside the looped span by $1/r = 1/2$: both the attention write and the subsequent MoE write are multiplied by $1/r$, with the MoE pre-norm (RMSNorm) reading the already-scaled attention update, while non-looped layers keep $r=1$.

**3. Separate Sparse Scaling-Law Fit: quantifying frontier compute savings without shared-slope bias**

Rather than forcing Baseline and SMELT onto a single surface with a shared architecture offset, the authors extend the Chinchilla additive form with per-token FLOPs $F$ and compute-equivalent sparsity $S$, fitting six independent coefficients $(E, A, K, a, b, c)$ for each architecture:

$$\mathcal{L}(F, S, D) = E + \frac{A (1 - S)^b}{F^a} + \frac{K}{D^c}$$

Minimizing $\mathcal{L}(F, S, D)$ subject to total training compute $C = F \cdot D$ yields each architecture's compute-optimal frontier $\mathcal{L}^*(C, S) = E + f(A,K,a,b,c,S)\,C^{-\gamma}$ with frontier exponent $\gamma = ac/(a+c)$. Compute efficiency gain (CE Gain) is then defined by evaluating SMELT's frontier loss at budget $C_{\mathrm{tgt}}$ and inverting the Baseline frontier to find the compute $C_{\mathrm{ref}}$ needed to match that loss:

$$\mathrm{CE\ Gain} = 1 - \frac{C_{\mathrm{tgt}}}{C_{\mathrm{ref}}}$$

Because every training run enters the fit at its exact measured $F$, small ($<4\%$) residual budget mismatches are naturally accounted for rather than treated as exact equality.

**4. Residual Calibration & Second-Pass Probes: testing excess downstream transfer and internal mechanisms**

To separate downstream gains attributable merely to lower validation loss from true architectural inductive bias, the authors fit a four-parameter monotone sigmoid $\hat{y}_m(\ell)$ from validation loss $\ell$ to each downstream metric across all 96 Baseline endpoints ($R^2 = 0.997$ on DCLM Completion, $0.974$ on DCLM Core, and $0.911$ on MMLU), and compute sign-aligned SMELT residuals $\delta_i = s \cdot (y_i - \hat{y}(\ell_i))$ where positive $\delta_i$ always means outperforming a loss-matched Baseline.

Mechanistically, the authors probe all 16 grid cells on a 1M-token held-out sample and a controlled Dyck bracket-matching task by comparing visit 1 and visit 2 of the same physical layer: measuring top-8 expert routing overlap, comparing residual-update $\ell_2$ norms and cross-visit cosines, decomposing cross-visit cosine similarity across $X, Q, K, V, PV, O$ plus top-8 attended-token set intersections, and tracking segment-start BOS attention-sink mass across layers and heads.

### Loss & Training
All models are decoder-only sparse MoE Transformers with top-8 expert routing and GQA, trained with standard autoregressive cross-entropy loss across a $4 \times 4$ grid: four active-parameter scales (100M, 200M, 600M, 1.6B; physical depths $L=10, 12, 20, 30$; up to 53.9B total non-embedding parameters) crossed with $S=0\%$ and $S \approx \{85\%, 95\%, 97\%\}$. Optimization uses AdamW with a Warmup-Stable-Decay (WSD) schedule: a constant-LR stable phase runs for 196,075 steps at a global batch size of 256 packed 4096-token sequences ($\approx 1\text{M}$ tokens/step, 205B tokens total), from which six cosine-decay branches fork at steps 10k, 20k, 50k, 100k, 150k, and 196,075—each annealing over 10B fresh, non-repeated tokens (up to 215B total) to yield 96 matched Baseline/SMELT endpoints. Excluding the distinct $S=0\%$ regime, the separate scaling laws are fitted on the 144 sparse endpoints spanning $1.3\times 10^{19}$ to $2.2\times 10^{21}$ training FLOPs via L-BFGS-B minimizing Huber loss ($\delta = 10^{-3}$) on log-loss, with 95% confidence intervals estimated by 2,000 cell-bootstrap resamples.

## Key Experimental Results

### Main Results
SMELT achieves lower training and validation loss than its matched Baseline in all 16 grid cells. In the separate scaling fits on the sparse grid, SMELT exhibits both a steeper capacity exponent $a$ (0.3892 vs. 0.3703) and data exponent $c$ (0.7011 vs. 0.6594), yielding a 5.5% higher frontier exponent $\gamma$ (0.250 vs. 0.237) and compounding compute savings across the fitted window:

| SMELT Budget $C_{\mathrm{tgt}}$ | $S \approx 85\%$ CE Gain (95% CI) | $S \approx 95\%$ CE Gain (95% CI) | $S \approx 97\%$ CE Gain (95% CI) | Note |
|--------|------|------|----------|------|
| $10^{20}$ FLOPs | 10.0% [1, 22] | 7.8% [3, 15] | 6.8% [4, 14] | Lower end of fitted range |
| $10^{21}$ FLOPs | 18.0% [8, 28] | 15.8% [10, 25] | 14.7% [8, 25] | High-compute fitted point |
| $10^{22}$ FLOPs† | 23.5% [8, 42] | 20.9% [0, 48] | 19.6% [0, 51] | Extrapolated beyond fit window |

Compute-optimal tokens per dense-equivalent active parameter (TPP) at $C=10^{21}$ remain virtually unchanged between architectures (Baseline: 56 / 78 / 91 vs. SMELT: 56 / 75 / 86 at $S \approx 85\% / 95\% / 97\%$, within 6% with overlapping bootstrap intervals), showing that SMELT's savings stem from better loss at the same compute split rather than a shifted model-to-data ratio.

Downstream, SMELT wins **96/96** matched pairs on DCLM Completion, **83/96** on DCLM Core, and **29/30** on MMLU among pairs where the Baseline is at least 10 percentage points above chance. Domain-level CE Gain at $C=10^{21}, S \approx 95\%$ is positive across all five validation categories and tracks structural regularity: Code leads at **20.4%**, followed by Finance (16.8%) and Math/STEM (16.6%), with Knowledge (14.9%) and Web (14.8%) lower.

### Ablation Study
Summary of the three 200M-scale ($S \approx 85\%$) design ablations under three-budget matching ($L=12$ is the Baseline validation-loss optimum):

| Ablation Axis | Config (Physical / Effective Depth) | Val. loss ↓ | DCLM Core ↑ | DCLM Completion ↓ | Note |
|------|---------|------|------|------|------|
| Baseline | Unlooped Baseline ($1\times$, 12/12) | 1.9445 | 24.92 ± 0.13 | 2.2887 | Standard MoE control |
| Loop span | Mid. 17% (2 layers, 12/14) | 1.9384 | 26.20 ± 0.14 | 2.2824 | Too few looped layers |
| Loop span | Mid. 33% (4 layers, 12/16) | 1.9275 | 25.13 ± 0.16 | 2.2733 | Clear loss reduction |
| Loop span (SMELT) | Mid. 50% (6 layers, 12/18) | **1.9257** | **27.57 ± 0.13** | **2.2635** | Best on all metrics (also lowest val. loss 1.8517 at $S \approx 95\%$) |
| Loop span | Full 100% (12 layers, 12/24) | 1.9322 | 25.31 ± 0.17 | 2.2759 | Tying first/last layers hurts |
| Depth-to-width | Looped 8/12 (50% span) | 1.9591 | 24.39 ± 0.17 | 2.2932 | Too shallow physically |
| Depth-to-width | Looped 14/21 (50% span) | 1.9433 | 26.55 ± 0.23 | 2.2766 | Width shrunk too far |
| Loop count | Looped $3\times$ (12/24) | 1.9385 | 27.15 ± 0.20 | 2.2779 | Extra pass narrows $H$ and regresses |
| Loop count | Looped $4\times$ (12/30) | 1.9360 | 27.30 ± 0.19 | 2.2820 | Still worse than $2\times$ |

### Key Findings
- **Downstream gains exceed validation-loss predictions and widen with scale**: Under the Baseline-fitted sigmoid calibration, SMELT's mean residual $\bar{\delta}$ is positive on every benchmark at every scale, increasing monotonically with scale on DCLM Completion and DCLM Core; by category, Reading Comprehension leads at smaller scales while Symbolic Problem Solving overtakes it at 1.6B (54B total parameters).
- **Long contexts and in-context learning (ICL) amplify SMELT's edge**: Across eight document-length buckets, SMELT's normalized loss improvement on the four longest buckets (512–4096 tokens) is **1.52×** its gain on the four shortest (32–256 tokens), whereas Baseline scaling via more active parameters (0.98×) or more experts (0.88×) stays flat or slightly favors short documents. Across 16 few-shot tasks, SMELT's accuracy lead jumps from 0.9 pp at $k=0$ to 1.9 pp at $k=1$, and widens on demonstration-sensitive Dyck Languages to 29.8% vs. 26.4% at $k=32$.
- **The second visit reuses retrieval coordinates, amplifies aligned writes, and dissolves the attention sink**: At $S \approx 97\%$, the router reuses 2–3 core experts across visits (far above random chance) while diversifying the rest. In all 16 cells, visit-2 residual updates are 1.2–3.5× larger in norm and remain aligned with visit 1 (same-layer cross-visit cosine 0.42–0.65, mean 0.56 vs. 0.16 for nonmatching pairs). In attention, $Q$ and $K$ stay highly similar across visits (cosine 0.89–0.93; top-8 attended tokens overlap 56–66% vs. 28–34% for other-head controls) while $V$ diverges (0.65–0.74). Crucially, whereas the Baseline's BOS attention sink strengthens with depth, SMELT's second visit broadly reduces sink mass—cutting BOS mass on the 1.6B Dyck head from 0.60 to 0.02 while raising demonstration-answer mass from 0.24 to 0.85.

## Highlights & Insights
- **Closing the three-budget evaluation gap via MoE decoupling**: Prior debates over looped Transformers stalled because dense iso-FLOP comparisons penalized unique capacity while iso-parameter comparisons gave away free compute; matching FLOPs, total parameters, and KV cache simultaneously via MoE finally isolates depth reuse as a genuine scaling axis.
- **Dynamic attention-sink reduction within a single forward pass**: Standard Transformers accumulate stronger attention sinks in deeper layers, yet SMELT's weight-tied second visit reverses this trend and redirects probability mass from BOS onto content-relevant tokens—offering a concrete mechanistic handle on why looping excels on long contexts and ICL.
- **Drop-in compute allocation for practical pretraining**: Because SMELT's compute-optimal TPP matches the Baseline within 6%, practitioners adopting middle-half double looping do not need to re-derive model-to-token ratios from scratch, and the WSD multi-branch plus separate-surface fitting recipe transfers cleanly to evaluating other architectural changes.

## Limitations & Future Work
- **Arithmetic FLOPs parity does not guarantee wall-clock parity**: The matching protocol equates theoretical FLOPs, parameters, and KV cache rather than GPU wall-clock time; serial block re-execution, narrower hidden dimensions, and larger expert pools may alter tensor-core utilization and all-to-all communication, requiring systems-level kernel and parallelism optimization.
- **Ablations are confined to 200M scale on a proprietary stack**: The 50% loop span and $r=2$ pass count were selected at 200M (up to 3.9B non-embedding parameters) and may shift at much larger active scales or context lengths beyond 4096; moreover, the internal Transformer family, training corpus, and code are not publicly released.
- **Correlational mechanistic evidence and minimal weight-tying form**: Section 6 establishes strong internal signatures for the second visit but does not perform causal interventions (such as patching visit-2 attention maps) to prove sufficiency, and leaves richer looping variants—per-visit LoRA adapters, dynamic token-level recursion depth, or cross-token state reuse—to future budget-matched scaling studies.

## Related Work & Insights
- **vs Schwethelm et al. (2026) & Prairie et al. (2026)**: These dense-model scaling studies bracket looped Transformers from opposite ends—Schwethelm et al. fix effective depth (shrinking unique parameters) and find looping loses, whereas Prairie et al. fix parameters while letting FLOPs and KV cache grow with $r$; SMELT uses MoE to close all three budgets simultaneously and shows looping wins across the frontier.
- **vs LoopMoE (Chen et al., 2026a) & Gao et al. (2026)**: Both concurrent MoE looping studies report point-scale wins—LoopMoE at 3B/9B without KV-cache matching and Gao et al. at 6B/20B under wall-clock matching (independently confirming $r=2$ as optimal); SMELT adds KV-cache parity and extends the comparison to a 0.1B–54B scaling ladder with separate fitted frontiers.
- **vs Huginn (Geiping et al., 2025) & Ouro (Zhu et al., 2025)**: These dense looped models emphasize deep latent reasoning via many recurrences at fixed parameter count without controlling FLOPs; SMELT validates Huginn's prelude–recur–coda intuition under strict budget matching while showing that $r=2$ strikes the optimal width-versus-depth balance during pretraining.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Cleanly leverages MoE decoupling to close all three deployment budgets and uncovers dynamic second-visit attention-sink reversal.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Spans 96 matched Baseline/SMELT pairs up to 54B non-embedding parameters with WSD multi-branch annealing, 2,000-draw cell bootstraps, sigmoid residual calibration, and mechanistic probes.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear, disciplined, and candid about fit noise, extrapolation limits, and the gap between arithmetic FLOPs and wall-clock speed.
- Value: ⭐⭐⭐⭐⭐ Delivers an immediately actionable MoE pretraining recipe that saves 6.8–18.0% of frontier compute without altering optimal token-to-parameter ratios.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Scaling Laws for Looped Mixture of Experts](scaling_laws_for_looped_mixture_of_experts.md)
- [\[ICLR 2027\] Hierarchical Residuals: A Minimalist Decoupling of Residual Width from Compute Width](hierarchical_residuals_a_minimalist_decoupling_of_residual_width_from_compute_wi.md)
- [\[NeurIPS 2026\] How Much Is One Recurrence Worth? Iso-Depth Scaling Laws for Looped Language Models](../../NeurIPS2026/llm_pretraining/how_much_is_one_recurrence_worth_iso_depth_scaling_laws_for_looped_language_mode.md)
- [\[ICLR 2027\] Pretraining Latent Information Feedback Transformers with Teacher Supervision](pretraining_latent_information_feedback_transformers_with_teacher_supervision.md)
- [\[ICLR 2027\] Skaling: Chinchilla's Exponents Meet Kaplan's Coupling](skaling_chinchillas_exponents_meet_kaplans_coupling.md)

</div>

<!-- RELATED:END -->
