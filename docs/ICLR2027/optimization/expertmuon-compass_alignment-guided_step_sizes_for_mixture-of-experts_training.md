---
title: >-
  [Paper Note] ExpertMuon-Compass: Alignment-Guided Step Sizes for Mixture-of-Experts Training
description: >-
  [ICLR 2027][Optimization & Theory][Mixture-of-Experts] ExpertMuon-Compass scales each expert's orthogonalized Muon step with a cross-expert family factor and a direction-preserving row-alignment scalar radius, matching or outperforming Muon/NorMuon and delivering consistent gains under shifting expert data distributions.
tags:
  - ICLR 2027
  - Optimization & Theory
  - Mixture-of-Experts
  - Muon Optimizer
  - Distribution Shift
date: 2026-12-19
content_hash: 0517599dd0812444
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/optimization/expertmuon-compass_alignment-guided_step_sizes_for_mixture-of-experts_training/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/optimization/expertmuon-compass_alignment-guided_step_sizes_for_mixture-of-experts_training/) for clean math rendering, diagrams, and cross-venue search.

# ExpertMuon-Compass: Alignment-Guided Step Sizes for Mixture-of-Experts Training

**Conference**: ICLR 2027  
**arXiv**: [2610.04140](https://arxiv.org/abs/2610.04140)  
**OpenReview**: [https://openreview.net/forum?id=TZhaKP3ihm](https://openreview.net/forum?id=TZhaKP3ihm)  
**Area**: Optimization  
**Keywords**: Mixture-of-Experts, Muon Optimizer, Alignment-Guided Step Sizes, Matrix Orthogonalization, Distribution Shift  
**Web**: [https://en.papernotes.org/ICLR2027/optimization/expertmuon-compass_alignment-guided_step_sizes_for_mixture-of-experts_training/](https://en.papernotes.org/ICLR2027/optimization/expertmuon-compass_alignment-guided_step_sizes_for_mixture-of-experts_training/)  

## TL;DR
ExpertMuon-Compass (Compass) modulates each MoE expert's Muon step length using two scalar alignment factors—a cross-expert family factor and a direction-preserving scalar radius—preserving Muon's orthogonalized direction and single momentum buffer while matching or beating Muon and NorMuon in standard pretraining and yielding clear gains when expert data distributions shift.

## Background & Motivation
Mixture-of-experts (MoE) language models scale model capacity by routing each token to only a few experts. Because each expert receives gradients exclusively from the tokens routed to it, different experts train on different data subsets that continuously shift as routing evolves or corpus mixtures change. Matrix optimizers such as Muon have recently become popular for large-scale MoE pretraining (e.g., Moonlight), using Newton-Schulz iterations to orthogonalize each weight matrix's momentum so that every update has a nearly fixed norm.

Under a shared learning rate, however, this fixed-norm orthogonalization creates a subtle failure mode: expert matrices of the same shape move by roughly the same magnitude at every step even when an expert's momentum lags behind its current token distribution and its orthogonalized update barely agrees with its current gradient. Prior MoE training methods mainly intervene at the router (via auxiliary losses or auxiliary-loss-free router bias updates for load balancing) or scale updates solely by expert utilization frequency (e.g., Excitation), ignoring gradient agreement. Meanwhile, coordinate-wise or row-wise masking and reweighting methods (such as Cautious optimizers, Magma, or direct row weighting) distort the orthogonalized direction constructed by Muon.

This paper addresses the mismatch directly at the step-size level without adding extra momentum buffers or altering Muon's update direction. **Core idea: scale each expert's orthogonalized Muon update by two scalar factors derived from its cosine alignment with the current gradient—a cross-expert "family factor" within each layer and a "scalar radius" aggregating row-level alignment—to shorten misaligned steps while strictly preserving the update direction.**

## Method

### Overall Architecture
Compass groups the matching projection matrices of all experts in a Transformer layer into a "family" (e.g., the first linear projection of every expert in that layer). At each training step, embeddings, the untied output head, biases, and normalization parameters are updated with AdamW, and attention and router matrices use standard Muon (with either heavy-ball or Nesterov momentum, denoted N/H and N/N). For each expert family, Compass computes the orthogonalized direction via five Newton-Schulz iterations from the Nesterov input, then computes two scalar multipliers—the family factor and the scalar radius—from matrix-level and row-level cosines against the current clipped gradient, and applies their product to scale the Muon step (or directly on top of a NorMuon update). Experts receiving zero tokens in a step are excluded from family averages and keep their weights and momentum unchanged.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Layer Expert Family Weights &<br/>Clipped Gradients (skip 0-token experts)"] --> B["Nesterov Momentum &<br/>5-Step Newton-Schulz Orthogonalization"]
    B --> C["Family Factor<br/>Cross-expert matrix cosine & capped norm"]
    B --> D["Scalar Radius<br/>Row-wise cosine & schedule-annealed norm"]
    C --> E["Direction-Preserving Scalar Scaling<br/>& Decoupled Weight Decay Update"]
    D --> E
```

### Key Designs

**1. Family Factor: Reallocating step sizes via relative alignment across experts in a layer**

When routing shifts or the input data distribution changes, experts within the same layer experience very different degrees of momentum staleness: some align closely with their current gradients while others are nearly orthogonal or opposed. Giving all experts identical step lengths forces stale experts to overshoot along outdated directions. Compass measures the Frobenius cosine between each expert's unscaled orthogonalized direction $O_e$ and its clipped gradient $G_e$, taking the positive part plus a small smoothing constant to form the score $a_e = [\cos(O_e, G_e)]_+ + \epsilon_{\text{score}}$. Each score is normalized by the family mean $\bar{a}$, capped at $1$, and normalized again by the mean of the capped scores:

$$u_e = \frac{a_e}{\bar{a}}, \qquad v_e = \min(1, u_e), \qquad c_e = \frac{v_e}{\bar{v}}$$

Combining capping with double normalization is central to stability. Capping assigns equal preliminary weight to all above-average experts so that unusually large scores cannot monopolize the step budget (Appendix F shows removing the cap causes severe degradation on some seeds at width 2,560), while the second normalization enforces a family mean of exactly $1$. As a result, below-average experts take shorter steps, well-aligned experts take slightly longer steps ($c_e$ can exceed $1$), and negatively aligned experts collapse to near-zero updates without shifting the overall learning-rate scale.

**2. Scalar Radius: Aggregating row-level alignment without altering Muon's direction**

Even when an expert matrix is reasonably aligned overall, individual output channels (rows of the weight matrix) can still suffer local gradient conflicts. Directly multiplying each row by a row-specific factor ($\operatorname{diag}(h_e) O_e$) changes the matrix's singular vectors and singular-value ratios, undoing the geometry that makes Muon effective. Instead, Compass computes a positive-part row cosine $b_{er} = [\cos(O_{er}, G_{er})]_+ + \epsilon_{\text{score}}$ for every row $r$, normalizes by the row mean $\bar{b}_e$ and caps at $1$ to get $q_{er} = \min(1, b_{er}/\bar{b}_e)$, and linearly interpolates toward $1$ using the current cosine learning-rate ratio $\lambda_t = \eta_t / \eta_{\max}$ via $h_{er} = 1 + \lambda_t(q_{er} - 1)$. Rather than applying $h_{er}$ row by row, Compass folds the row factors into one scalar radius defined as the Frobenius norm ratio between the row-weighted matrix and $O_e$:

$$\alpha_e = \sqrt{\frac{\sum_r h_{er}^2 \|O_{er}\|_2^2}{\|O_e\|_F^2}}, \qquad V_e = c_e \alpha_e s O_e$$

This guarantees $\alpha_e \in [0, 1]$ and $\|\alpha_e O_e\|_F = \|\operatorname{diag}(h_e) O_e\|_F$: the step shrinks whenever rows are poorly aligned, yet $V_e$ preserves the exact singular vectors and singular-value ratios of $O_e$. Annealing through $\lambda_t$ concentrates row-level damping early in training—when routing and gradients fluctuate most—and smoothly relaxes $\alpha_e$ toward $1$ by the end of training. Because both factors require only inner products and row norms, Compass adds no extra optimizer state and only 3.8%–6.6% wall-clock overhead.

**3. Perturbation Bound Guarantee: Mean-based normalization avoids numerical amplification**

Because both factors divide alignment scores by mean scores (the family mean $\mu = \bar{a}\bar{v}$ and row means $\nu_e = \bar{b}_e$), small denominators under noisy mini-batches could in principle amplify update errors. Theorem 1 establishes a formal single-step perturbation bound: for a family of $E$ experts, given maximum perturbations $\delta_O, \delta_a, \delta_b$ in directions, matrix scores, and row scores, maximum direction norm $R$, and minimum denominator means $A, B > 0$, the average update deviation satisfies:

$$\frac{1}{E}\sum_{e} \|V_e - \widetilde{V}_e\|_F \le s\left(3\delta_O + \frac{2R\delta_a}{A} + \frac{2\lambda R\delta_b}{B}\right)$$

Because $A$ and $B$ are averages across experts and rows rather than minima, a handful of near-zero scores barely affects sensitivity, and the row-perturbation term vanishes as $\lambda \to 0$ at the end of training. Appendix G further combines this result with the Lipschitz constant of five Newton-Schulz iterations ($4.25^5$) to bound the update error directly in terms of clipped gradient perturbations.

### Loss & Training
All from-scratch MoE models use six pre-norm decoder Transformer layers, GELU experts, top-2 routing, and auxiliary-loss-free router bias updates ($\xi_e \leftarrow \xi_e + 0.02 \operatorname{sign}(1/E - \ell_e)$). Gradients are clipped to global norm $1$, Muon momentum is $\beta=0.95$, the shape factor is $s = 0.2\sqrt{\max(m, n)}$, and learning rates follow a zero-warmup cosine schedule in full FP32 to isolate optimizer effects. Embeddings, the untied output head, biases, and normalization layers use AdamW (peak learning rate $0.003$, $(\beta_1,\beta_2)=(0.9,0.95)$, weight decay $0.01$). In longer runs, the authors observe that NorMuon's higher learning rate induces $6.4\times$–$7.1\times$ stronger per-step weight decay ($\eta_t \omega = 1.6\times 10^{-4}\lambda_t$), so main comparisons explicitly match per-step decay and also evaluate $2\times$ decay.

## Key Experimental Results

### Main Results
On FineWeb-Edu pretraining, Compass (N/N) matches or outperforms every baseline at 8.2M tokens across both widths and achieves the lowest validation loss at 65.5M tokens once per-step weight decay is matched. Applying Compass factors directly to NorMuon lowers NorMuon's loss at 65.5M tokens (14/16 seeds) and remains on par or slightly better at 262M and 1.05B tokens. On the 64-expert FineWeb2 eight-language benchmark (16.4M tokens), all methods lie within 0.005 nats under shuffled batches, whereas under 100-step single-language blocks, both Compass and Compass-on-NorMuon beat their baselines in all eight languages.

| Setting | Method | Metric (Val / Test Loss, nats, lower is better) | $\Delta$ vs. Key Baseline | Seed Wins |
|---|---|---|---|---|
| FineWeb-Edu 8.2M, width 1024 | Compass (N/N) | **5.44908 ± 0.00768** | -0.00303 vs. NorMuon (5.45211) | 6/8 ($p=0.016$) |
| FineWeb-Edu 8.2M, width 1024 | Compass (N/H) | 5.45397 ± 0.00710 | -0.01479 vs. Heavy-ball Muon (5.46876) | 8/8 |
| FineWeb-Edu 8.2M, width 2048 | Compass (N/N) | 5.32340 ± 0.01162 | -0.00286 vs. NorMuon (5.32626) | 5/8 |
| FineWeb-Edu 65.5M, $1\times$ decay | Compass (N/N) | 4.29974 (16 seeds) | -0.00587 vs. NorMuon (4.30562) | 13/16 ($p=0.012$) |
| FineWeb-Edu 65.5M, $1\times$ decay | Compass on NorMuon | 4.30110 (16 seeds) | -0.00452 vs. NorMuon (4.30562) | 14/16 |
| FineWeb-Edu 65.5M, $2\times$ decay | Compass (N/N) | **4.28522 ± 0.00449** (8 seeds) | -0.00790 vs. NorMuon $2\times$ (4.29312) | 22/32 (32-seed eval) |
| FineWeb-Edu 262M, $1\times$ decay | Compass on NorMuon | 3.70774 (8 seeds) | -0.00019 vs. NorMuon (3.70793) | 3/8 (comparable) |
| FineWeb-Edu 1.05B, $1\times$ decay | Compass on NorMuon | 3.52745 (4 seeds) | -0.00882 vs. NorMuon (3.53628) | 2/4 (comparable) |
| FineWeb2 8-lang blocked (16.4M) | Compass (N/H) | 5.46396 ± 0.04741 | -0.02271 vs. Nesterov Muon (5.48667) | 14/16 (incl. repl., $p=0.0012$) |
| FineWeb2 8-lang blocked (16.4M) | Compass on NorMuon | **5.44608 ± 0.04932** | -0.02345 vs. NorMuon (5.46953) | 13/16 (incl. repl., $p=0.0005$) |

On WikiText-2 zero-shot evaluation of the 65.5M-token models, Compass (N/N, $2\times$ decay) reaches 5.8031 nats versus 5.8705 for NorMuon (-0.0674 nats, 7/8 seeds). In continued pretraining of the released JetMoE-8B checkpoint on FineWeb-Edu (8.2M tokens), Compass lowers validation loss from 2.1575 to 2.1148 (and to 2.0753 at half the matrix learning rate).

### Ablation Study
The table summarizes component ablations on FineWeb-Edu at 8.2M tokens (widths 1,024 and 2,048, N/H, 8 seeds) alongside alignment-score controls from Appendix F (width 1,024, heavy-ball momentum, 8 seeds).

| Config | Width 1,024 Val Loss (nats) | Width 2,048 Val Loss (nats) | Note |
|---|---|---|---|
| Compass (N/H) full model | **5.45397 ± 0.00710** | 5.32207 ± 0.01184 | family factor + scalar radius |
| Expert-only Nesterov ($c=\alpha=1$) | 5.46000 ± 0.00322 | 5.32783 ± 0.01330 | removing both factors hurts 8/8 seeds at width 1,024 ($p=0.024$) |
| Constant expert scale (mean $c\alpha$) | 5.46146 ± 0.00635 | 5.32505 ± 0.01347 | proves gains come from alignment-driven variation, not smaller mean step (8/8 worse at width 1,024) |
| Family factor only ($\alpha=1$) | 5.45695 ± 0.00797 | 5.32358 ± 0.01078 | worse than full model on 8/8 seeds at width 1,024 |
| Radius only ($c=1$) | 5.45528 ± 0.00548 | **5.32186 ± 0.01198** | matches full model at width 2,048, slightly behind at 1,024 |
| Permuted family factors (Appendix F) | -0.00066 vs. baseline | — | shuffling factors across experts erases almost all gain (vs. -0.00753 intact) |
| Reciprocal scores $1/a_e$ / $1/b_{er}$ (Appendix F) | +0.01812 / +0.45838 | — | amplifying misaligned experts/rows sharply degrades loss |
| Drop mean-one normalization (Appendix F) | +0.19909 | — | losing mean-1 scaling destabilizes step sizes (0/8 wins) |

### Key Findings
- **Largest gains occur under distribution shift**: Under shuffled multilingual batches, Compass matches Nesterov Muon and NorMuon, but under 100-step language blocks, Compass spreads out expert scales $c\alpha$ most strongly 25 steps after each language switch (std 0.145 vs. 0.136 later in the block; min 0.26 vs. 0.30), curbing stale expert updates and lowering loss in all eight languages.
- **Load balance is preserved while routing becomes more decisive**: Across 165 runs at 65.5M tokens, all optimizers keep MaxVio falling from ~0.2 to ~0.05 with zero dead experts and zero loss spikes. At the same load balance, Compass significantly lowers router softmax entropy (0.957 vs. 1.020 nats on Muon, $p<10^{-15}$; 0.786 vs. 0.843 nats on NorMuon, $p<10^{-12}$), and this sharper routing persists at 262M and 1.05B tokens.
- **Matched per-step decay and N/N momentum matter in longer runs**: Using heavy-ball momentum on attention and router matrices (N/H) lags behind N/N at 65.5M tokens, and matching NorMuon's $6\times$–$7\times$ higher per-step weight decay $\eta_t\omega$ is essential for fair comparison.
- **Capping and mean-one normalization are both essential**: Uncapped family factors suffer occasional seed blow-ups at width 2,560 (+0.068 and +0.109 nats) that capping eliminates, while randomly permuting factors removes the gain, ruling out generic noise regularization.

## Highlights & Insights
- **Compressing row-level alignment into a direction-preserving scalar radius**: Direct row weighting distorts Muon's orthogonalized geometry, whereas taking $\|\operatorname{diag}(h_e) O_e\|_F / \|O_e\|_F$ as a single scalar retains fine-grained conflict detection while preserving the exact singular vectors and singular-value ratios of $O_e$.
- **Clean, hyperparameter-free cross-expert normalization**: Grouping matching projections per layer, capping above-average experts at $1$, and renormalizing to mean $1$ scales seamlessly from 8 to 64 experts without altering the global learning-rate scale or introducing fragile tuning knobs.
- **Drop-in compatibility with minimal overhead**: Requiring only inner products and row norms with zero extra optimizer memory, Compass adds just 3.8%–6.6% wall-clock cost and plugs directly into both Muon and NorMuon.
- **Direct transferability to non-stationary MoE regimes**: Because Compass shines most when expert input distributions shift, its family-factor plus scalar-radius design naturally extends to continual pretraining, curriculum schedules, multi-task MoE fine-tuning, and LoRA-MoE setups.

## Limitations & Future Work
- **Narrowing gains on long i.i.d. pretraining**: At 262M and 1.05B tokens on shuffled FineWeb-Edu, Compass on NorMuon performs very close to vanilla NorMuon (differences within confidence intervals), indicating that alignment mismatch is milder under stationary long-horizon training.
- **Scale and precision constraints**: Main experiments use 6-layer 330M–1.1B models in full FP32 (and the JetMoE-8B run spans only 8.2M tokens without a matched optimizer baseline), leaving BF16/FP8 mixed-precision behavior and multi-node 10B+ MoE scaling to be verified.
- **Downstream meaning of lower router entropy remains open**: While Compass consistently produces sharper router distributions at identical load balance, the paper does not yet quantify whether this yields stronger domain specialization or downstream task accuracy improvements.
- **Future directions**: Evaluate distributed expert-parallel overhead in BF16/FP8 (where family normalization only needs an AllReduce of one scalar per expert) and test Compass during multi-stage curriculum annealing (e.g., code/math mid-training).

## Related Work & Insights
- **vs Muon (Jordan et al., 2024) / Moonlight (Liu et al., 2025)**: Muon orthogonalizes momentum via Newton-Schulz iterations with a shared learning rate across experts; Compass preserves its direction and single momentum buffer while adapting per-expert step lengths to gradient alignment, yielding clear advantages under data shift.
- **vs NorMuon (Li et al., 2025)**: NorMuon adds row-wise second-moment normalization to Muon; Compass is orthogonal and composable, lowering NorMuon's loss at 65.5M tokens and across all eight languages under blocked data order.
- **vs Excitation (Shaier, 2026)**: Excitation scales expert updates by routing utilization frequency without checking gradient agreement; Compass scales by orthogonalized update–gradient cosine alignment and beats Excitation on 8/8 seeds at both widths at 8.2M tokens.
- **vs Cautious Optimizers (Liang et al., 2026) / Magma (Joo et al., 2026)**: Both mask coordinates or blocks based on update–gradient alignment and therefore alter the update direction; Compass collapses alignment into two scalars to keep Muon's direction intact and vastly outperforms AdamW-based Magma on MoE pretraining.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Sharp problem framing and an elegant, direction-preserving combination of a cross-expert family factor and row-alignment scalar radius tailored to Muon-trained MoEs.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Rigorous multi-seed paired tests (8–46 seeds), matched per-step weight decay, language-blocked distribution-shift experiments, and thorough ablations, though large-scale BF16 and downstream benchmarks remain future work.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear narrative, disciplined statistical reporting, full FP32 numerical specification and perturbation proofs in the appendix, and candid discussion of where gains narrow.
- Value: ⭐⭐⭐⭐☆ Low-overhead (4%–7%) drop-in upgrade for Muon and NorMuon with immediate practical relevance for continual pretraining and non-stationary MoE workloads.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Moment-Accurate Gaussian Mixtures for Constant-Step Stochastic Approximation](moment-accurate_gaussian_mixtures_for_constant-step_stochastic_approximation.md)
- [\[NeurIPS 2025\] On Minimax Estimation of Parameters in Softmax-Contaminated Mixture of Experts](../../NeurIPS2025/optimization/on_minimax_estimation_of_parameters_in_softmax-contaminated_mixture_of_experts.md)
- [\[ICLR 2027\] On the Stability and Convergence of Flow Map Training](on_the_stability_and_convergence_of_flow_map_training.md)
- [\[ICLR 2027\] To Use or not to Use Muon: How Simplicity Bias in Optimizers Matters](to_use_or_not_to_use_muon_how_simplicity_bias_in_optimizers_matters.md)
- [\[ICLR 2026\] Predictive Differential Training Guided by Training Dynamics](../../ICLR2026/optimization/predictive_differential_training_guided_by_training_dynamics.md)

</div>

<!-- RELATED:END -->
