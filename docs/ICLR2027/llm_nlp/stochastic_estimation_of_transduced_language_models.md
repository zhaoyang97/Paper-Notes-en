---
title: >-
  [Paper Note] Stochastic Estimation of Transduced Language Models
description: >-
  [ICLR 2027][LLM (Other)][Transduced Language Models] Replaces deterministic threshold pruning in transduced language model beam summing with adaptive-budget sampling without replacement and Horvitz-Thompson reweighting for unbiased prefix probability estimation and almost-sure halting.
tags:
  - ICLR 2027
  - LLM (Other)
  - Transduced Language Models
  - Unbiased Estimation
  - Sampling Without Replacement
date: 2026-12-19
content_hash: 16f1b1cafa9bbac7
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_nlp/stochastic_estimation_of_transduced_language_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_nlp/stochastic_estimation_of_transduced_language_models/) for clean math rendering, diagrams, and cross-venue search.

# Stochastic Estimation of Transduced Language Models

**Conference**: ICLR 2027  
**arXiv**: [2608.27428](https://arxiv.org/abs/2608.27428)  
**OpenReview**: [https://openreview.net/forum?id=NFRnhbCokv](https://openreview.net/forum?id=NFRnhbCokv)  
**Area**: LLM (Other)  
**Keywords**: Transduced Language Models, Unbiased Estimation, Sampling Without Replacement, Beam Summing, Sequential Monte Carlo  
**Web**: [https://en.papernotes.org/ICLR2027/llm_nlp/stochastic_estimation_of_transduced_language_models/](https://en.papernotes.org/ICLR2027/llm_nlp/stochastic_estimation_of_transduced_language_models/)  

## TL;DR
This paper replaces deterministic threshold pruning in transduced language model (TLM) beam summing with adaptive-budget sampling without replacement (SWOR) and Horvitz–Thompson reweighting, proving unbiasedness and almost-sure halting while improving the compute–variance frontier on WikiText-2 text and accelerating DNA-to-amino-acid transduction by orders of magnitude.

## Background & Motivation
Pretrained language models define probability distributions over strings in a source alphabet (such as subwords, bytes, or DNA bases), yet downstream tasks often require distributions induced by deterministic string transformations—for instance, Penn Treebank (PTB) word-level surprisal for psycholinguistic reading-time prediction, or amino-acid sequence models derived from DNA language models. Snæbjarnarson et al. (2026) formalize this string mismatch problem as a transduced language model (TLM), composing a pretrained source model with a functional finite-state transducer (FST) without retraining. Obtaining next-symbol probabilities under a TLM reduces to computing target prefix probabilities, which requires summing source-model probabilities over the target prefix's precover—the set of all source strings mapped by the transducer to strings beginning with that prefix. In practice, this precover can be exponentially large or infinite.

Prior work relies on the quotient–remainder decomposition and a breadth-first beam-summing algorithm (`beam_summing`), applying deterministic threshold pruning ($\text{prune}_\tau$, retaining only the heaviest prefixes covering at least $1-\tau$ of the pool's mass) to keep enumeration tractable. This creates two core tensions. First, deterministically discarding low-weight prefixes yields only a lower bound with unknown error; when probability mass spreads across many similarly weighted prefixes, comparing normalized distributions across thresholds cannot quantify how much total mass was lost. Second, under high-entropy source models or high-branching transducers such as DNA codons to amino acids, tracking enough mass causes the prefix pool to explode exponentially, making threshold-pruned beam summing prohibitively slow even for short targets and unable to guarantee termination when the decomposition is infinite.

The authors observe that deterministic threshold pruning is the sole approximation in the beam-summing pipeline. Because the quotient–remainder accumulation and breadth-first enumeration are otherwise exact, replacing deterministic tail-dropping with randomized survival and inverse-inclusion-probability reweighting converts unknown pruning bias into measurable sampling variance. **Core idea: replace deterministic threshold pruning in TLM beam summing with Horvitz–Thompson reweighted sampling without replacement (SWOR), and adaptively shrink the retained particle budget using the running accumulated mass together with a Russian roulette halting rule to guarantee both unbiased target prefix probability estimation and almost-sure termination.**

## Method

### Overall Architecture
The method preserves the recursive target-prefix skeleton of `beam_summing` and swaps out deterministic $\text{prune}_\tau$ for two drop-in stochastic prunes, `swor` and `swor_adaptive`. For target string $\boldsymbol{y}$, the call at position $t$ starts from the quotient set returned by position $t-1$ (as the initial particle pool of weighted source prefixes) and re-checks the previous remainder entries for membership, adding surviving remainder weights to the running total $A$. While the pool is nonempty, each iteration classifies particles using three FST predicates to accumulate quotient and remainder contributions, expands every non-cylinder particle across all live source symbols, and applies adaptive SWOR pruning to select distinct reweighted survivors until the pool empties and returns the unbiased estimate $\hat{Z}_t$.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Target prefix y_<=t with prior<br/>quotient Q_{t-1} and remainder R_{t-1}"] --> B["Quotient-Remainder Accumulation & All-Live Expansion<br/>Add cylinders to Q, members to R, update A<br/>Expand non-cylinders over all live symbols"]
    B --> C["Adaptive Budget & Russian Roulette<br/>Compute budget m from A_eps,t and pool mass W<br/>If m=0, flip coin with prob mu to halt or keep 1"]
    C -->|Pool empty| E["Output unbiased Z_hat_t = A<br/>and (Q_t, R_t) for next position"]
    C -->|Keep m >= 1 particles| D["PPS Without-Replacement Sampling & Reweighting<br/>Pin certainty set + systematic draw of m distinct children<br/>Apply Horvitz-Thompson weights w/pi"]
    D --> B
```

### Key Designs

**1. Quotient-Remainder Accumulation & All-Live Expansion: preserving exact decomposition and Rao–Blackwellized variance reduction**

Standard sequential Monte Carlo (SMC) estimators over the precover draw a single next symbol per particle and may even sample the stop decision `eos`, wasting particle slots on duplicate prefixes and injecting stop-decision variance. This work retains two variance-reducing properties of `beam_summing`. Through lazy determinization of the FST, each prefix is tested against three predicates: `is_cylinder` (every extension covers the target prefix), `is_member` (the emitted output already covers the target prefix), and `is_live` (some extension covers the target prefix). Cylinder particles immediately contribute their full weight to the quotient and running total $A$ without further expansion, while non-cylinder members directly add their stop-weighted mass to the remainder and $A$—an analytic Rao–Blackwellization of the `eos` decision.

For every non-cylinder particle, the extension step enumerates all source symbols admitted by a positive twist function $\psi$ (defaulting to $\psi = \text{is\_live}$), forming the complete child pool before pruning rather than sampling one live child per particle as in `smc_rb`. This avoids dead branches entirely while exposing all live continuations simultaneously to without-replacement pruning, preventing heavy branches from being missed or duplicated.

**2. Adaptive Budget & Russian Roulette: shrinking the pool with accumulated mass and guaranteeing almost-sure halting**

A fixed particle cap $M$ suffers from two drawbacks: once most of the target prefix's probability mass has already been accumulated in $A$, maintaining $M$ particles for tiny remaining live mass wastes compute; worse, when the quotient–remainder decomposition is infinite (for example, a one-state transducer with an empty-output self-loop alongside an emitting arc), a fixed-$M$ prune keeps all children whenever the pool size stays at or below $M$ and can loop forever.

To address both issues, `swor_adaptive` sets the per-iteration particle budget dynamically from the running total $A$ and the child pool's total twisted weight $W$. To handle positions where $A$ remains zero for many iterations, it defines an effective running total $A_{\epsilon,t} = \max\{A, \epsilon \hat{Z}_{t-1}\}$ (with $\hat{Z}_0 = 1, \epsilon > 0$) and uses scale $c = \frac{M}{\rho(A_{\epsilon,t} + W)}$ to compute a capped particle count $\mu$ and rounded budget $m$:

$$\mu = \sum_{i=1}^{N} \min\!\left(1,\, \frac{M\, w^{(i)}\psi(\boldsymbol{x}^{(i)})}{\rho\,(A_{\epsilon,t} + W)}\right), \qquad m = \min\!\left(M,\, \left\lfloor \mu + \tfrac{1}{2} \right\rfloor\right)$$

Here $\rho \in (0, 1]$ controls how aggressively the budget shrinks (recovering fixed-$M$ `swor` as $\rho \to 0$). As $A$ grows and $W$ decays, the per-particle threshold $1/c$ rises and $m$ automatically decreases. When the remaining pool accounts for less than half a particle ($\mu < \frac{1}{2}$, so $m = 0$), emptying the pool deterministically would introduce bias; instead, the algorithm runs a Russian roulette step that keeps the pool alive with probability $\mu$ (setting $m = 1$ and dividing all weights by $\mu$) and halts with probability $1-\mu$. Because the source language model is tight (placing all mass on finite strings), expected remaining weight vanishes with depth, forcing $\Pr[m_n > 0] \to 0$ and yielding almost-sure termination for the entire recursive run (Proposition 3.4). For fixed-$M$ algorithms (`beam_swor` and SMC baselines), Appendix B.6 provides a complementary tail-roulette decorator based on each particle's initial reference weight $w_0$.

**3. PPS Without-Replacement Sampling & Reweighting: local expected-weight preservation yields global unbiasedness**

Whenever more than $m$ positive-weight children exist, the prune selects $m$ distinct survivors without replacement rather than using with-replacement multinomial resampling, avoiding particle degeneracy from duplicated heavy prefixes. It first runs `pps` (probabilities proportional to size) iteratively to solve $\pi_i = \min(1, c'\, w^{(i)}\psi(\boldsymbol{x}^{(i)}))$ subject to $\sum_i \pi_i = m$. Heavy children hitting $\pi_i = 1$ are pinned into a certainty set and survive with unchanged weights, while the remaining budget is distributed proportionally among the rest. A randomized systematic sampler then draws an exact size-$m$ subset $\mathcal{S}$ in $\mathcal{O}(N)$ time using a single uniform draw $u \sim \text{Uniform}(0, 1)$ over cumulative inclusion probabilities.

Every selected survivor receives the Horvitz–Thompson weight $w^{(i)} / \pi_i$. For any fixed input pool, this local correction preserves the expected weight at every source prefix ($\mathbb{E}[w_{\widetilde{\mathcal{P}}}(\boldsymbol{x})] = w_{\mathcal{P}'}(\boldsymbol{x})$); moreover, in the untwisted setting all non-certain survivors share the weight $1/c'$, preserving the total pool weight on every individual draw. By nested induction over target positions and within-call iterations (Lemma 3.2 and Theorem 3.3), local expected-weight preservation combined with almost-sure halting guarantees that the final estimate is strictly unbiased: $\mathbb{E}[\hat{Z}_{|\boldsymbol{y}|}] = \overrightarrow{p_{\mathcal{Y}}}(\boldsymbol{y})$.

## Key Experimental Results

### Main Results
The authors benchmark four unbiased estimators (`smc_simple`, `smc_rb`, `beam_swor`, `beam_swor_adaptive`) against deterministic threshold-pruned `beam_summing` ($\text{prune}_\tau$) across three settings: (1) byte-to-PTB-word transduction on ten WikiText-2 paragraphs using a smoothed byte-level bigram model $p_{\mathsf{bigram}} \circ \texttt{f}_{\mathrm{ptb}}$ (with exact ground truth via weighted finite-state composition) and GPT-2-large ($p_{\mathsf{gpt2}} \circ \texttt{f}_{\mathrm{ptb}}$); (2) DNA-to-amino-acid transduction ($p_{\mathsf{bigram}} \circ \texttt{f}_{\mathrm{dna2aa}}$ and a human-DNA GPT-2 model $p_{\mathsf{dna}}$); and (3) a re-evaluation of the MECO reading-time surprisal analysis (Kiegeland et al., 2026) using GPT-2-small.

**Between-seed standard deviation of $\log\hat{Z}$ across unbiased estimators (Table 2, in nats; lower is better)**

| Algorithm | Pruning / Resampling | $p_{\mathsf{bigram}} \circ \texttt{f}_{\mathrm{ptb}}$ (10-para total) | $p_{\mathsf{gpt2}} \circ \texttt{f}_{\mathrm{ptb}}$ (para 0) | $p_{\mathsf{bigram}} \circ \texttt{f}_{\mathrm{dna2aa}}$ |
|-----------|----------------------|------------------------------------------|-----------------------------------|---------------------------------------|
| `smc_simple` | ESS-gated multinomial (samples `eos`) | 9.78 | — (only 120/850 bytes) | 0.111 |
| `smc_rb` | ESS-gated multinomial (marginalizes `eos`) | 7.86 | 3.23 | 0.107 |
| `beam_swor` | All-live expansion + fixed-$M$ SWOR | **0.170** | 0.395 | **0.062** |
| `beam_swor_adaptive` ($\rho=0.1$) | All-live expansion + adaptive SWOR | 0.200 | **0.199** | **0.062** |

*Note: 8 seeds; maximum particle counts $M$ are 2000, 200, and 256 across the three columns, except `beam_swor_adaptive` on bigram uses nominal $M=8000$ with a mean live particle count of only 251.*

**GPT-2-large corpus log prefix probability and runtime on ten WikiText-2 paragraphs (Table 4 & §4.1–4.2)**

| Method | Corpus $\log\hat{Z}$ (nats) | $\Delta$ vs. `beam_swor_adaptive` | Per-run Walltime (s) | Note |
|--------|-----------------------------|-----------------------------------|----------------------|------|
| `beam_summing` ($\tau=10^{-3}$) | -5410.04 | -33.45 | 1224 | Deterministic lower bound; underestimates every paragraph by 0.24–7.70 nats |
| `beam_swor_adaptive` ($M=200, \rho=0.1$) | — | — | **772** | Faster than $\tau=10^{-3}$ threshold pruning while unbiased |
| `beam_swor_adaptive` ($M=800, \rho=0.1$) | **-5376.60** | 0.00 | 1879 | Pooled 32-seed estimate is -5376.7; per-paragraph std is 0.12–1.38 nats |

On the MECO eye-tracking corpus ($n=33,472$ observations, 12-fold leave-one-trial-out cross-validation), replacing $\text{prune}_\tau$ ($\tau=5\times 10^{-3}$) with `swor_adaptive` ($\rho=0.1, M=8000$, 10-seed average) reduces the estimated corpus surprisal by **106 nats** (~107 nats after jackknife bias correction), showing substantial discarded mass under deterministic pruning. However, the held-out log-likelihood gains $\Delta\mathrm{LL}$ (in $10^{-3}$ nats) in the GAMM reading-time fits remain nearly identical across first-fixation duration ($0.76^{**}$ vs. $0.81^{**}$), gaze duration ($2.05^{***}$ vs. $2.13^{***}$), and total reading time ($3.26^{***}$ vs. $3.24^{***}$), with no significant difference in either direction ($p \ge 0.068$), confirming that the published psycholinguistic conclusions are robust to pruning bias.

### Ablation Study
Appendix C and §4.2 sweep the adaptive scaling parameter $\rho$ of `beam_swor_adaptive` and the ESS resampling threshold $\eta$ of `smc_rb` on the ten-paragraph WikiText-2 bigram corpus (8 seeds):

| Config | Corpus $\log\hat{Z}$ Std (nats) | Per-seed CPU Time (s) | Note |
|--------|---------------------------------|-----------------------|------|
| `beam_swor` (fixed $M=2000$) | 0.170 | 3432 | Fixed-budget reference |
| `beam_swor_adaptive` ($M=8000, \rho=0.02$) | **0.073** | 1551 | Smaller $\rho$ retains more particles; lowest variance and still 2.2× faster |
| `beam_swor_adaptive` ($M=8000, \rho=0.1$, default) | 0.200 (0.163 over 149 seeds) | **623** | Matches fixed-$M$ `beam_swor` accuracy at **5.5× less** CPU time |
| `beam_swor_adaptive` ($M=8000, \rho=1.0$) | 0.711 | 349 | Aggressive shrinkage raises variance |
| `beam_swor_adaptive` ($M=2000, \rho=0.1$) | 0.632 | — | Default $\rho=0.1$ remains well-behaved at smaller $M$ |
| `beam_swor_adaptive` ($M=2000, \rho=1.0$) | 5.283 | — | Mean live count drops to 18; most runs underestimate by several nats |
| `smc_rb` ($M=2000, \eta=0.25 / 0.5 / 0.75$) | 5.1 / 7.86 / 9.8 | — | Higher $\eta$ triggers more with-replacement resampling and worsens variance; $\eta=0$ fails on every seed |

### Key Findings
- **All-child expansion + SWOR drives the variance reduction**: Marginalizing `eos` alone (`smc_simple` to `smc_rb`) lowers bigram corpus std only modestly from 9.78 to 7.86 nats, whereas switching to all-live child expansion with without-replacement pruning (`beam_swor`) cuts std to 0.170 nats—a 57× reduction relative to `smc_simple`.
- **Adaptive budgeting strongly improves the compute–variance frontier**: On the bigram corpus, at matched std (0.36 vs. 0.35 nats), `beam_swor_adaptive` runs 4× faster than fixed-$M$ `beam_swor` (346 s vs. 1390 s) with far fewer live particles (153 vs. 789); at matched walltime, it reduces std nearly 3× (0.36 vs. 0.98 nats).
- **Orders-of-magnitude scaling on high-entropy DNA transduction**: On DNA-to-amino-acid transduction, where each amino acid maps to multiple high-probability codons, threshold-pruned `beam_summing` ($\tau=10^{-3}$) exceeds a 5-minute limit by target position **13**, while `beam_swor_adaptive` ($\rho=0.1, M=256$) reaches position **200** in roughly **5 seconds** with near-linear runtime scaling.
- **Aggregation order matters for log probabilities**: Multi-seed estimates must average the unbiased probabilities before taking the logarithm, $\log(\frac{1}{S}\sum_s \hat{Z}_s)$, rather than averaging $\log \hat{Z}_s$, which incurs downward Jensen bias.

## Highlights & Insights
- **Minimal, drop-in unbiasedness**: Without altering the quotient–remainder recursion or lazy FST determinization of `beam_summing`, replacing only the local prune with PPS + systematic SWOR + Horvitz–Thompson reweighting yields global unbiasedness across nested target positions and unbounded source extensions.
- **Unified adaptive compute control and halting**: Anchoring the per-particle threshold $1/c = \rho(A_{\epsilon,t}+W)/M$ to the running accumulated mass $A$ simultaneously reclaims compute once most mass is captured and triggers Russian roulette to guarantee almost-sure termination even on infinite decompositions.
- **Diagnostic reference for deterministic pruning**: Because deterministic beam summing produces a single lower bound with unknown error, an unbiased SWOR estimator provides a principled reference to quantify pruning mass loss and verify whether downstream conclusions (such as MECO surprisal fits) are affected.
- **Transferable pattern**: Any breadth-first prefix-summing inference problem with exponential branching—such as constrained decoding partition functions, cross-vocabulary probability marginalization, or byte-to-word model conversion—can adopt all-live expansion plus adaptive-budget SWOR in place of standard beam search or with-replacement SMC.

## Limitations & Future Work
- **Myopic `is_live` twist**: While the framework supports arbitrary positive twists $\psi$, all experiments use `is_live`, which only checks reachability rather than remaining covering mass (the optimal twist $\psi^*$). Heavy prefixes that later run into low-mass continuations remain a primary source of sampling variance; integrating learned look-ahead twists could further reduce variance.
- **Finite-sample nonlinearity bias in ratios and logs**: Although $\hat{Z}_t$ is unbiased, downstream quantities such as next-symbol probabilities $\hat{Z}_t / \hat{Z}_{t-1}$ and surprisals $-\log \hat{Z}_t$ apply nonlinear transformations that introduce small finite-sample bias (measured at 1.55 nats on MECO via jackknife in Appendix F), and very small budgets $M$ can still suffer occasional zero-estimate runs.
- **All-live expansion cost under large subword vocabularies**: Enumerating every live source symbol per active particle is inexpensive for byte-level (256) or DNA (4) alphabets, but applying all-child expansion to modern subword LLMs with 100k+ vocabularies would require efficient FST filtering or hybrid candidate-set optimizations.

## Related Work & Insights
- **vs Snæbjarnarson et al. (2026) (TLM Beam Summing)**: They introduced the quotient–remainder decomposition and $\text{prune}_\tau$ beam summing, which yields a biased lower bound without halting guarantees on infinite decompositions; this paper keeps their decomposition intact while replacing the prune with adaptive SWOR for unbiasedness, almost-sure halting, and massive speedups on high-entropy transductions.
- **vs Fearnhead & Clifford (2003) / Shah & Kroese (2018) (Without-Replacement Particle Filters)**: Prior work applied certainty-set PPS SWOR resampling to fixed-horizon finite-state particle filters; this paper extends the analysis to unbounded source-extension horizons with quotient–remainder accumulation, nested target-position recursion, and adaptive budgeting.
- **vs Meister et al. (2021) (Conditional Poisson Stochastic Beams)**: Conditional Poisson stochastic beam search also samples prefixes without replacement, but requires global inclusion probabilities over complete source strings; this paper applies local inclusion-probability corrections at each pruning step that compose automatically into an unbiased precover mass estimator.
- **vs Twisted SMC (Doucet et al., 2001; Zhao et al., 2024)**: Standard SMC baselines (`smc_simple`, `smc_rb`) draw one child per particle and rely on ESS-gated multinomial resampling with replacement, causing particle duplication; experiments show all-live expansion with SWOR dominates their compute–variance frontier across text and DNA.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Cleanly integrates without-replacement particle filtering and Horvitz–Thompson reweighting into TLM beam summing with an elegant adaptive-budget halting mechanism.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Covers exact bigram ground-truth validation, GPT-2-large text, high-entropy DNA-to-amino-acid scaling, MECO psycholinguistic revalidation, and thorough hyperparameter ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp notation, clear pseudocode, intuitive visual explanations, and rigorous proofs make the paper straightforward to follow.
- Value: ⭐⭐⭐⭐☆ Resolves unknown pruning bias and high-entropy scaling bottlenecks in transduced language models, offering a reliable unbiased tool for cross-representation LM inference.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ACL 2025\] Towards Harmonized Uncertainty Estimation for Large Language Models](../../ACL2025/llm_nlp/towards_harmonized_uncertainty_estimation_for_large_language_models.md)
- [\[NeurIPS 2025\] SPACE: Noise Contrastive Estimation Stabilizes Self-Play Fine-Tuning for Large Language Models](../../NeurIPS2025/llm_nlp/space_noise_contrastive_estimation_stabilizes_self-play_fine-tuning_for_large_la.md)
- [\[ACL 2025\] Revisiting Epistemic Markers in Confidence Estimation: Can Markers Accurately Reflect Large Language Models' Uncertainty?](../../ACL2025/llm_nlp/revisiting_epistemic_markers_in_confidence_estimation_can_markers_accurately_ref.md)
- [\[ACL 2026\] Confidence Estimation for LLMs in Multi-turn Interactions](../../ACL2026/llm_nlp/confidence_estimation_for_llms_in_multi-turn_interactions.md)
- [\[ACL 2025\] Reconsidering LLM Uncertainty Estimation Methods in the Wild](../../ACL2025/llm_nlp/reconsidering_llm_uncertainty_estimation_methods_in_the_wild.md)

</div>

<!-- RELATED:END -->
