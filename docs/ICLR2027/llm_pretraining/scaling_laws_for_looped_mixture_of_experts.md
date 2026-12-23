---
title: >-
  [Paper Note] Scaling Laws for Looped Mixture of Experts
description: >-
  [ICLR 2027][Pretraining][Scaling Laws] Introduces Loop Scaling Laws with a bounded, sparsity-conditional effective-parameter mapping that jointly models recurrence and MoE sparsity to predict loss and guide compute- and memory-optimal looped MoE design.
tags:
  - ICLR 2027
  - Pretraining
  - Scaling Laws
  - Looped Transformer
  - Mixture of Experts
date: 2026-12-19
content_hash: 7807dd0ff18fd880
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_pretraining/scaling_laws_for_looped_mixture_of_experts/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_pretraining/scaling_laws_for_looped_mixture_of_experts/) for clean math rendering, diagrams, and cross-venue search.

# Scaling Laws for Looped Mixture of Experts

**Conference**: ICLR 2027  
**arXiv**: [2609.40316](https://arxiv.org/abs/2609.40316)  
**OpenReview**: [https://openreview.net/forum?id=wvQiB7TLyy](https://openreview.net/forum?id=wvQiB7TLyy)  
**Area**: LLM Pretraining  
**Keywords**: Scaling Laws, Looped Transformer, Mixture of Experts, Parameter-Efficient Scaling, Test-Time Compute  
**Web**: [https://en.papernotes.org/ICLR2027/llm_pretraining/scaling_laws_for_looped_mixture_of_experts/](https://en.papernotes.org/ICLR2027/llm_pretraining/scaling_laws_for_looped_mixture_of_experts/)  

## TL;DR
This paper introduces Loop Scaling Laws, the first unified scaling law to jointly model model size, data, recurrence depth, and MoE sparsity via a bounded, sparsity-conditional effective-parameter mapping, accurately predicting held-out pretraining loss, guiding compute- and memory-optimal looped MoE architecture selection, and showing at trillion-token scale that a looped MoE matches a 2x larger non-looped MoE on reasoning benchmarks while enabling on-demand test-time scaling.

## Background & Motivation
Conventional language model scaling has relied on growing parameter counts and training tokens (e.g., Kaplan and Chinchilla scaling laws), yet two complementary axes for parameter-efficient scaling have recently gained prominence. Mixture-of-Experts (MoE) introduces sparsity to expand total capacity at fixed active compute and is widely deployed across cloud and edge frontier models, while looped transformers introduce recurrence by reusing shared layer blocks across passes to increase computational depth at fixed stored parameters, yielding notable gains on latent reasoning tasks. Combining the two into looped MoE architectures naturally unites sparse capacity expansion with recurrent depth.

However, existing scaling laws model sparsity and recurrence in isolation, leaving looped MoE design without a unified predictive theory. Scaling laws for dense looped transformers (such as Parcae's linear mapping and Iso-Depth's power-law mapping) assume unbounded effective-parameter gains as recurrence increases, systematically underestimating loss when extrapolating to higher recurrence counts. Conversely, MoE scaling laws (such as Unified Routed and Joint MoE) capture expert expansion without recurrence, while concurrent looped MoE studies (Sparse Layers and SMELT) fix recurrence at $R=2$ in their primary scaling analyses, leaving the interaction between sparsity and recurrence unmodeled. Empirically, increasing recurrence exhibits clear diminishing returns and approaches a plateau, with dense models ($E=1$) saturating earlier than sparse MoE models ($E>1$).

This paper attacks the problem from the routing mechanism itself: whereas a dense looped transformer reuses identical FFN weights on every pass, a looped MoE router can dispatch the same token to different experts across recurrent passes, allowing each pass to access distinct parameter paths. **Core idea: formulate a bounded, sparsity-conditional effective-parameter mapping that unifies recurrence $R$ and MoE sparsity ($E/m$) within a single scaling law, enabling both accurate out-of-range loss prediction and principled architecture selection under compute and memory constraints.**

## Method

### Overall Architecture
Loop Scaling Laws express the pretraining validation loss $\mathcal{L}$ of a looped MoE as a unified analytical function of active parameters $N_{\text{act}}$, training tokens $D$, recurrence count $R$, and sparsity (parameterized by effective expert expansion $E$ and active-parameter ratio $m = N_{\text{act}}/N_{\text{total}}$), and then invert the fitted law to select optimal architectures under training-compute and weight-memory budgets. The pipeline starts by modeling dense recurrence with an exponentially saturating bounded mapping, conditions both the asymptotic ceiling and saturation rate on MoE sparsity inside an MoE scaling law, fits and calibrates all coefficients in stages over more than 1,000 four-axis sweep runs, and finally solves a tolerance-guarded constrained optimization problem to output the optimal configuration $(N_{\text{act}}^\star, E^\star, R^\star)$.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Four-Axis Pretraining Sweep<br/>N_act, D, E, R (>1,000 runs)"] --> B["Bounded Recurrence Mapping<br/>Exponential saturation for effective parameters"]
    B --> C["Sparsity-Conditional MoE Law<br/>Modulate asymptote and rate via m^-θ"]
    C --> D["Staged Fitting & Calibration<br/>R=1 baseline to 4-axis log-Huber fit"]
    D --> E["Joint Compute-Memory Optimization<br/>IsoFLOP & weight-memory constraints + tolerance ε"]
    E --> F["Optimal Looped MoE Config<br/>(N_act*, E*, R*) & on-demand test-time scaling"]
```

### Key Designs

**1. Bounded Recurrence Mapping: capturing finite capacity gains under weight sharing**

Standard Chinchilla scaling depends only on stored parameters $N$ and tokens $D$, missing recurrence $R$ altogether, whereas prior looped scaling laws substitute $N$ with linear or power-law mappings $N_{\text{eff}}(R)$ that diverge to infinity as $R \to \infty$ and contradict the empirical loss plateau observed under weight sharing. The paper separates the unrolled parameter count that governs compute, $N_{\text{unroll}}(R) = N_{\text{act}} + (R-1)N_{\text{loop}}$, from the effective parameter count $N_{\text{eff}}(R)$ that governs representational capacity, introducing a bounded monotone exponential mapping:

$$N_{\text{eff}}^{\text{bounded}}(R) = N + \kappa_1 N_{\text{loop}}\left(1 - e^{-(R-1)/\kappa_2}\right), \qquad \kappa_1 > 0,\ \kappa_2 > 0$$

Here $N_{\text{loop}}$ is the active parameter count of the recurrent middle block, $\kappa_1$ sets the finite asymptotic effective-parameter gain $\kappa_1 N_{\text{loop}}$, and $\kappa_2$ controls how rapidly this ceiling is approached as $R$ grows. At $R=1$, the mapping satisfies $N_{\text{eff}}(1) = N$ and exactly recovers the standard non-looped scaling law; as $R$ increases, early passes yield sharp gains before smoothly saturating, avoiding the over-optimistic extrapolation of unbounded mappings.

**2. Sparsity-Conditional MoE Law: quantifying how expert-path diversity amplifies looping**

In a looped MoE, sparse routing allows a token to traverse different experts across passes. To verify this mechanism directly, the authors define expert-path diversity $\Psi(R) = \frac{1}{k}\mathbb{E}_{t,\ell}\left[\left|\bigcup_{r=1}^{R}\mathcal{E}_{t,\ell,r}\right|\right]$—the expected number of deduplicated experts visited over $R$ passes normalized by active experts $k$—and show empirically that at $R=8$, $\Psi(8)$ rises from `1.0000` (dense, $E=1$) to `1.7035` ($E=8$). To embed this coupling analytically, the paper uses the active-parameter ratio $m = N_{\text{act}}/N_{\text{total}} \in (0, 1]$ (smaller $m$ means greater sparsity; $m=1$ is dense) and modulates both $\kappa_1$ and $\kappa_2$ with a shared sparsity exponent $\theta \ge 0$:

$$N_{\text{eff}}(R, m) = N_{\text{act}} + \kappa_1(m) N_{\text{loop}}\left(1 - e^{-(R-1)/\kappa_2(m)}\right), \qquad \kappa_j(m) = \kappa_j m^{-\theta}\ (j=1, 2)$$

Substituting $N_{\text{eff}}(R, m)$ into the standard MoE scaling law yields the unified four-axis MoE Loop Scaling Law:

$$\mathcal{L}(N_{\text{act}}, D, R, E, m) = A \hat{E}^{\,\delta} N_{\text{eff}}(R, m)^{\,\alpha + \gamma \ln \hat{E}} + B \hat{E}^{\,\omega} D^{\,\beta + \zeta \ln \hat{E}} + c$$

where effective expert expansion is $E = E_{\text{route}}/k$ and $\hat{E}^{-1} = \left(E - 1 + (E_{\text{start}}^{-1} - E_{\text{max}}^{-1})^{-1}\right)^{-1} + E_{\text{max}}^{-1}$ follows Clark et al.'s monotonic transform. As proved in Appendix Proposition A.2, this single form cleanly subsumes prior laws: setting $E=1$ ($m=1$) recovers the dense loop scaling law up to reparameterization, $R=1$ recovers the non-looped MoE scaling law, and $(E=1, R=1)$ recovers the standard Chinchilla dense law. Moreover, in the extreme-sparsity limit $m \to 0$, the effective-parameter gain approaches a linear function of $R$, matching the intuition that an infinite expert pool supplies fresh weights on every pass.

**3. Staged Fitting & Calibration: stabilizing four-axis parameter estimation**

Because the unified law contains 14 coefficients across base, MoE, and recurrence terms, naive joint optimization from random initialization risks poor local minima. Exploiting the exact $R=1$ reduction to the non-looped MoE law, the authors perform staged fitting: first estimating base and MoE parameters on the $R=1$ subset, then jointly refining all parameters across more than 1,000 loss observations spanning $N_{\text{act}} \in \{0.3, 0.6, 1.0\}\text{B}$, $D \in [100, 500]\text{B}$, $E \in \{1, 2, 4, 8, 16\}$, and $R \in \{1, 2, 3, 4, 6, 8\}$. Optimization initializes via nonlinear least squares (MSE) and refines with L-BFGS-B under a log-Huber objective, achieving an overall fit RMSE of `0.0037`. Across 100 bootstrap refits (90% subsampling without replacement), the recurrence parameters remain tightly concentrated ($\kappa_1 = 0.3682$, $\kappa_2 = 1.4037$, $\theta = 0.3286$), and an ablation with separate exponents $(\theta_1, \theta_2)$ produces the same `0.0037` RMSE, validating the parsimonious shared-$\theta$ design.

**4. Joint Compute-Memory Optimization: principled architecture selection under resource budgets**

At fixed weight memory, higher recurrence $R$ trades additional compute for lower loss; at fixed training compute, higher sparsity $E$ trades additional weight memory for lower loss. The paper operationalizes the fitted law into three constrained optimization problems—compute-optimal recurrence $R^\star$ at fixed sparsity, memory-optimal expert count $E^\star$ at fixed recurrence, and the joint optimum given a training-compute budget $\bar{F}_{\text{train}}$ and weight-memory budget $M_{\text{budget}}$ ($\mathcal{M}_{\text{weight}} = b_w N_{\text{total}}/8$):

$$(N_{\text{act}}^\star, E^\star, R^\star) = \arg\min_{N_{\text{act}}, E, R} \mathcal{L}(N_{\text{act}}, D, R, E, m)$$

subject to $6 N_{\text{unroll}}(R) D = \bar{F}_{\text{train}}$, $\mathcal{M}_{\text{weight}} \le M_{\text{budget}}$, and a minimum meaningful loss reduction $\Delta\mathcal{L} \ge \epsilon$ for each added recurrent pass or expert expansion. Setting the tolerance $\epsilon$ to the fitted-law RMSE (`0.0037`) prevents selecting extra passes or experts whose predicted gains fall below fitting-error resolution. Evaluated across a 300-configuration model ladder ($N_{\text{act}} \in \{0.3, 0.6, 1.0, 1.6, 2.4\}\text{B}$, $E \in \{1, \dots, 32\}$, $R \in \{1, \dots, 10\}$), 100 bootstrap refits produce collapsed 90% confidence intervals, confirming robust architecture selection.

### A Worked Example
Consider selecting a deployment-constrained architecture at $\bar{F}_{\text{train}} = 5 \times 10^{21}$ FLOPs under INT4 weight-memory budgets across the 300-candidate ladder. For each $(N_{\text{act}}, E, R)$, the token budget is set by $D = \bar{F}_{\text{train}} / [6 N_{\text{unroll}}(R)]$, and candidates violating memory or the $\Delta\mathcal{L} \ge \epsilon$ threshold are pruned. Under a tight 1 GB budget, the joint optimum is $(N_{\text{act}}^\star=1.0\text{B}, E^\star=2, R^\star=2)$; relaxing memory to 3 GB increases sparsity to $(1.0\text{B}, E^\star=8, R^\star=2)$; at 10 GB, memory is abundant enough to prefer a larger non-looped sparse model $(1.6\text{B}, E^\star=16, R^\star=1)$. In the trillion-token case study ($\approx 1.5 \times 10^{22}$ FLOPs), applying the IsoFLOP recurrence criterion (Eq. 11) to `A0.3B-1.3B` ($E=8$) yields $R^\star=5$ trained on $\sim 3\text{T}$ tokens, matching the training compute of a 2x larger non-looped `A0.6B-2.9B` MoE trained on $\sim 6\text{T}$ tokens.

### Loss & Training
All models are pretrained from scratch on an open-licensed web-heavy mixture supplemented with math, code, knowledge, and science corpora, using sequence length 2,048 with packing, tied input-output embeddings, RoPE (base frequency $500{,}000$), and a 202k-vocabulary Llama tokenizer. Training uses AdamW ($\beta_1=0.9, \beta_2=0.95, \epsilon=10^{-15}$, weight decay 0.1, gradient clipping 1.0) with BF16 weights and FP32 optimizer states, gradients, and router computations, running on 8 nodes (64 H100 96 GB GPUs) with global batch size 3,072 ($\approx 6.29\text{M}$ tokens/step).

Architecturally, models use standard middle-block looping with 2 unshared prelude and 2 unshared coda layers ($n_{\ell,\text{loop}} = n_\ell - 4$). MoE layers employ sigmoid gating with per-token top-$k$ normalization, auxiliary-loss-free load balancing ($\lambda_{\text{lb}}=10^{-3}$), router z-loss ($\lambda_z=10^{-4}$), and drop-and-pad dispatch (capacity factor 1.5). Scaling-sweep runs apply next-token prediction loss only on the final recurrent pass, whereas the trillion-token `A0.3B-1.3B LoopMoE` adds per-loop supervision so a single checkpoint can be evaluated flexibly across $R \in \{1, 2, 3, 4, 5\}$ at test time.

## Key Experimental Results

### Main Results
Compute-matched trillion-token comparison ($\approx 1.5 \times 10^{22}$ FLOPs) between non-looped `A0.6B-2.9B MoE` ($\sim 6\text{T}$ tokens) and law-guided `A0.3B-1.3B LoopMoE` ($R^\star=5$, $\sim 3\text{T}$ tokens) across test-time recurrence $R$ on 14 downstream benchmarks (selected benchmarks and 14-task Overall mean from Table 2):

| Model | Test-Time $R$ | Rel. Inf. FLOPs | BBH (3-shot) | GSM8K (8-shot) | ARC-C (25-shot) | DROP (3-shot) | MMLU (5-shot) | Overall ($\Delta$) |
|---|---|---|---|---|---|---|---|---|
| A0.6B-2.9B MoE | 1 | $1.0\times$ | 29.8 | **42.9** | **50.0** | **39.7** | **46.9** | **50.2** |
| A0.3B-1.3B LoopMoE | 1 | $0.4\times$ | 18.6 | 10.5 | 36.1 | 23.0 | 29.2 | 36.6 |
| A0.3B-1.3B LoopMoE | 2 | $0.8\times$ | 26.7 | 30.0 | 42.2 | 33.7 | 37.6 | 43.0 (+6.4) |
| A0.3B-1.3B LoopMoE | 3 | $1.1\times$ | 30.1 | 41.0 | 44.9 | 38.4 | 41.6 | 46.0 (+9.4) |
| A0.3B-1.3B LoopMoE | 4 | $1.5\times$ | 31.5 | 41.5 | 46.5 | 39.3 | 42.2 | 46.7 (+10.1) |
| A0.3B-1.3B LoopMoE | 5 | $1.8\times$ | **31.8** | 41.2 | 47.5 | 39.0 | 42.2 | 46.9 (+10.3) |

### Ablation Study
Held-out prediction RMSE ($\downarrow$) comparing MoE recurrence mappings when fitted on the remaining sweep runs and evaluated on held-out slices ($R=16$, $E=16$, $N_{\text{act}}=1.0\text{B}$, $D \in (400, 500]\text{B}$; from Fig. 3c):

| Recurrence Mapping | Held-out $R=16$ | Held-out $E=16$ | Held-out $N=1.0\text{B}$ | Held-out $D$ | Note |
|---|---|---|---|---|---|
| Linear | 0.2847 | 0.0896 | 0.0656 | 0.0824 | Severely overestimates recurrence gain |
| Power law | 0.0480 | 0.0113 | 0.0077 | 0.0074 | Captures diminishing returns but remains unbounded |
| Bounded $N_{\text{eff}}(R)$ | 0.0190 | 0.0075 | 0.0065 | 0.0058 | Saturation sharply reduces $R=16$ extrapolation error |
| **Sparsity-conditional $N_{\text{eff}}(R, m)$** | **0.0100** | **0.0047** | **0.0050** | **0.0043** | Lowest RMSE across all four held-out axes |

Supporting the sparsity-conditional formulation, measured expert-path diversity $\Psi(R)$ at $R=8$ (Table B.1) grows monotonically with expert count—from `1.0000` ($E=1$) to `1.5088` ($E=2$), `1.5300` ($E=4$), and `1.7035` ($E=8$).

### Key Findings
- **Sparsity and recurrence deliver complementary downstream efficiency**: At $5 \times 10^{20}$ FLOPs, scaling sparsity alone ($E \ge 8, R=1$) enables a 0.3B MoE to surpass a 1.0B dense model on both Overall and Reasoning ($\sim 3\times$ active-parameter efficiency). At $10^{21}$ FLOPs, scaling recurrence at fixed $E=8$ ($R \ge 4$ for 0.3B; $R \ge 3$ for 0.6B) matches non-looped MoE models with $\sim 2\times$ total parameters on Reasoning, and jointly scaling both axes pushes the frontier further.
- **Reasoning parity vs. knowledge bottleneck at trillion-token scale**: At $1.5 \times 10^{22}$ FLOPs, `A0.3B-1.3B LoopMoE` at $R \in \{4, 5\}$ matches or surpasses the 2x larger `A0.6B-2.9B MoE` on reasoning (BBH 31.5/31.8 vs. 29.8; GSM8K 41.5/41.2 vs. 42.9), while trailing on knowledge-heavy tasks (MMLU 42.2 vs. 46.9; TriviaQA 27.0 vs. 39.8), leaving a 3.3-point gap in Overall average (46.9 vs. 50.2).
- **Substantial on-demand test-time scaling concentrated in early passes**: Varying $R$ from 1 to 5 on the same `LoopMoE` checkpoint (relative inference compute $0.4\times \to 1.8\times$) boosts Overall accuracy by +10.3 points (36.6 $\to$ 46.9), with $R=1 \to 3$ capturing +9.4 points and $R=4 \to 5$ adding +0.2 points—closely mirroring the bounded saturation predicted by the law.

## Highlights & Insights
- **Compact, boundary-consistent analytical formulation**: Adding only three recurrence-sparsity parameters $\{\kappa_1, \kappa_2, \theta\}$ captures both exponential saturation and sparsity-amplified capacity while provably reducing to standard dense, dense-looped, and non-looped MoE scaling laws at the boundary cases.
- **Mechanistic grounding via expert-path diversity $\Psi(R)$**: Rather than relying purely on curve fitting, the paper measures deduplicated expert visitation across passes and shows that wider expert pools let later passes traverse new parameter subnetworks, explaining why sparsity delays recurrence saturation.
- **Using fit RMSE as the optimization tolerance $\epsilon$**: Requiring each additional pass or expert expansion to reduce predicted loss by at least the law's fitting RMSE (`0.0037`) is a clean, transferable safeguard against over-allocating compute or memory in flat regions of any empirical scaling law.
- **Actionable edge-to-cloud design guidance**: The joint optimization landscape clearly separates deployment regimes—tight memory favors higher recurrence with moderate sparsity, whereas ample memory favors greater sparsity with minimal recurrence—while per-loop supervision unlocks elastic inference-time compute control.

## Limitations & Future Work
- **Weight-only memory model**: The memory constraint $\mathcal{M}_{\text{weight}} = b_w N_{\text{total}}/8$ omits KV cache and runtime activation memory; in practice, higher recurrence also increases per-token inference latency and recurrent state overhead.
- **Limited sweep scale and fixed looping topology**: Four-axis sweeps cap active size at 1.0B and context length at 2,048 tokens using fixed middle-block looping and full backpropagation; transferability to larger cloud-scale MoEs, long contexts, early-exit gating, or truncated backpropagation remains to be verified.
- **Objective mismatch between sweep and trillion-token deployment**: Sweep runs supervise only the final recurrent pass, whereas the trillion-token `LoopMoE` uses per-loop supervision to support variable test-time depth; how intermediate supervision shifts $(\kappa_1, \kappa_2, \theta)$ is not yet quantified.
- **Factual knowledge gap**: Recurrence boosts latent reasoning but cannot fully compensate for halving stored parameters on knowledge-intensive benchmarks; combining looped MoE with retrieval augmentation or adaptive token-level early exiting is a promising direction.

## Related Work & Insights
- **vs Parcae (2026) / Iso-Depth (2026)**: Both propose scaling laws for dense looped transformers using unbounded linear or power-law effective-parameter mappings without MoE sparsity; this paper's bounded mapping cuts held-out $R=16$ RMSE from 0.2566 / 0.0313 down to 0.0092 (dense) and 0.0100 (MoE) while explicitly modeling sparsity-recurrence interaction.
- **vs Joint MoE Scaling Laws (Ludziejewski et al., 2025) / MobileMoE (Chen et al., 2026)**: These works model MoE sparsity and memory-optimal expert counts strictly for non-looped models ($R=1$); this paper subsumes them as the $R=1$ special case and reveals that higher recurrence shifts memory-optimal configurations toward larger expert counts $E^\star$.
- **vs SMELT (Wang et al., 2026) / Sparse Layers (Lee et al., 2026)**: Concurrent studies confirm the synergy between MoE and looping but fix $R=2$ in their primary scaling analyses; this work elevates $R$ to a continuous scaling axis and characterizes the full joint compute- and memory-optimal frontier.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First unified four-axis scaling law jointly modeling model size, data, recurrence, and MoE sparsity with a clean bounded sparsity-conditional mapping and exact boundary reductions.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Backed by 1,000+ sweep runs, four-axis held-out extrapolation benchmarks, 100-run bootstrap CIs, routing diversity analysis, and a trillion-token 14-benchmark evaluation.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp problem framing, tight connection between routing intuition and analytical form, informative figures, and complete appendix documentation of fitted coefficients and protocols.
- Value: ⭐⭐⭐⭐⭐ Provides a directly usable analytical recipe for designing compute- and memory-constrained looped MoE models across edge and cloud regimes.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] SMELT: Scaling Laws for Compute-Matched MoE Looped Transformers](smelt_scaling_laws_for_compute-matched_moe_looped_transformers.md)
- [\[NeurIPS 2026\] How Much Is One Recurrence Worth? Iso-Depth Scaling Laws for Looped Language Models](../../NeurIPS2026/llm_pretraining/how_much_is_one_recurrence_worth_iso_depth_scaling_laws_for_looped_language_mode.md)
- [\[ICLR 2027\] Nested Sparsity for Scalable Pretraining and Continual Learning](nested_sparsity_for_scalable_pretraining_and_continual_learning.md)
- [\[ICLR 2027\] Skaling: Chinchilla's Exponents Meet Kaplan's Coupling](skaling_chinchillas_exponents_meet_kaplans_coupling.md)
- [\[ICLR 2027\] Synthetic Pre-pretraining Survives Scale, but Not as a Grammatical Prior](synthetic_pre-pretraining_survives_scale_but_not_as_a_grammatical_prior.md)

</div>

<!-- RELATED:END -->
