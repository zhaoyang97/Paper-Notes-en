---
title: >-
  [Paper Note] HapBO: Harnessed α–π Bayesian Optimization via Expert Natural Language Priors
description: >-
  [ICLR 2027][Optimization & Theory][Bayesian Optimization] HapBO compiles natural-language priors into a non-Gaussian belief landscape once via a typed Prior Specification Language and shapes nonnegative acquisitions with a bounded multiplier, achieving leading sample efficiency and adversarial robustness with zero in-loop LLM cost.
tags:
  - ICLR 2027
  - Optimization & Theory
  - Bayesian Optimization
  - Natural Language Priors
  - Prior Specification Language
  - Acquisition Shaping
date: 2026-12-19
content_hash: c4b7fa0d010c0d5c
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/optimization/hapbo_harnessed_απ_bayesian_optimization_via_expert_natural_language_priors/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/optimization/hapbo_harnessed_απ_bayesian_optimization_via_expert_natural_language_priors/) for clean math rendering, diagrams, and cross-venue search.

# HapBO: Harnessed α–π Bayesian Optimization via Expert Natural Language Priors

**Conference**: ICLR 2027  
**arXiv**: [2611.25100](https://arxiv.org/abs/2611.25100)  
**OpenReview**: [https://openreview.net/forum?id=45k9l8zWbL](https://openreview.net/forum?id=45k9l8zWbL)  
**Code**: [https://github.com/mbonizzato/HapBO](https://github.com/mbonizzato/HapBO)  
**Area**: Optimization & Theory  
**Keywords**: Bayesian optimization, natural language priors, Prior Specification Language, acquisition shaping, robust black-box optimization  
**Web**: [https://en.papernotes.org/ICLR2027/optimization/hapbo_harnessed_απ_bayesian_optimization_via_expert_natural_language_priors/](https://en.papernotes.org/ICLR2027/optimization/hapbo_harnessed_απ_bayesian_optimization_via_expert_natural_language_priors/)  

## TL;DR
HapBO deterministically compiles natural-language beliefs from human experts or LLMs into a non-Gaussian prior landscape and trust weight once via a closed Prior Specification Language (PSL), then injects them through a bounded positive acquisition multiplier to achieve leading low-budget sample efficiency and robustness across 40 HPOBench tasks, 6–15D synthetic functions, and two real-world applications with zero in-loop LLM cost.

## Background & Motivation
Bayesian optimization (BO) is a standard tool for expensive black-box optimization problems such as hyperparameter tuning, neurostimulation parameter search, and physical engineering simulation. In practice, practitioners rarely start from a blank slate: machine learning engineers know reasonable hyperparameter ranges, neuroscientists know which electrode rows typically evoke stronger motor responses, and thermal engineers understand design-cost trade-offs. Such prior knowledge yields the largest sample-efficiency gains in the low-budget regime (roughly 8–30 evaluations) where the Gaussian process (GP) surrogate is still immature. Existing prior-guided BO algorithms—including $\pi$-BO, BOPrO, ColaBO, and $\alpha$-$\pi$BO—provide mechanisms to incorporate priors while limiting harm from misspecified beliefs, yet all of them expect the prior to be supplied as an explicit numerical probability distribution rather than natural language.

Recent LLM-guided BO approaches attempt to bridge this gap, but fall into two problematic patterns. In-loop methods such as LLAMBO, LGBO, and BORA query an LLM at every iteration to replace the surrogate, propose candidates, or shift the acquisition surface. This incurs heavy per-iteration latency and token costs while introducing uncalibrated uncertainty, output volatility, and occasional run failures—even though classical GP-BO machinery already performs reliably across low and high dimensions. Conversely, elicit-once methods avoid per-iteration LLM overhead, but typically restrict the belief either to warm-starting initial points (so the prior fades after the first few queries) or to hard-pruning the search space (so an inaccurate prior permanently eliminates the global optimum).

This paper takes the view that an LLM should act strictly offline as a structured translator that compiles natural-language expertise into an auditable numerical landscape, leaving the calibrated GP-BO loop intact. **Core idea: define a closed, typed Prior Specification Language (PSL) that deterministically compiles natural-language beliefs elicited once from a human expert, an LLM, or both into a belief function $\pi(x)\in[0,1]$ and trust level $\alpha\in[0.1,0.9]$, and inject them into any nonnegative acquisition via the bounded positive multiplier $M(x)=(1-\alpha)+\alpha\pi(x)$, preserving positive support and classical regret rates with zero in-loop token cost.**

## Method

### Overall Architecture
HapBO decouples prior elicitation from optimization into an offline compilation stage and a standard online BO loop. Offline, a **Task Card** (describing the domain, typed search space, objective, and any human expert notes) and a fixed **Vocabulary Card** (defining PSL v1.0) are sent together in a single LLM call to produce a structured JSON belief document; a **Deterministic Compiler** validates the document and compiles it into a reusable prior landscape $\pi:\mathcal{X}\to[0,1]$ and scalar trust $\alpha\in[0.1,0.9]$. Online, the GP surrogate, candidate generation, and observation updates remain identical to vanilla BO, except that the raw nonnegative acquisition $A_t(x)$ is multiplied by $M(x)$ before selecting the next query.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Task Card (domain/space/expert text)<br/>+ fixed PSL Vocabulary Card"] --> B["One-Shot Belief Elicitation & PSL<br/>LLM outputs structured belief JSON"]
    B --> C["Deterministic Compilation<br/>Prior landscape π(x) & trust α"]
    C --> D["Bounded Acquisition Shaping<br/>Raw acquisition A_t(x) × M(x)"]
    D -->|Evaluate argmax & update GP| E["Output: Low-budget optimal design"]
```

### Key Designs

**1. One-Shot Belief Elicitation & PSL: capturing non-Gaussian language priors in a closed typed grammar**

Asking an LLM to score candidates directly does not scale to high-dimensional continuous spaces, while restricting beliefs to Gaussian distributions fails to express common expert intuitions such as monotone trends, regime thresholds, pairwise trade-off ridges, soft exclusion zones, or exact known points. HapBO introduces the Prior Specification Language (PSL v1.0), delivered via a fixed Vocabulary Card that restricts the LLM to semantic translation rather than numerical computation. Given a de-identified Task Card—which may contain only task specifications (LLM-only), raw expert text plus LLM knowledge (LLM+human), or summaries of prior experimental data (human-only)—the LLM emits a single JSON document containing a typed `schema`, a list of `beliefs`, and a qualitative `trust` block, with up to four validator-guided corrective turns if schema checks fail.

PSL organizes its tokens hierarchically: a `baseline` layer with optional global tilt; one-dimensional marginal shapes (`bump` via split-Gaussian, `trend`, logistic `threshold`, `periodic` raised cosine, and unordered `categorical` preference gates); two-dimensional interactions (`joint_region`, trade-off `ridge`, and `conditional` activation); and region or exact-knowledge primitives (`plateau`, subtractive `avoid`, and exact `anchors`). Every shaping belief carries a weight $w\in[0,1]$ and one of five `provenance` tags (`user_stated` down to `llm_default`). Theorem 1 proves that PSL imposes no expressive bottleneck: anchors-only documents reproduce any prior table on a finite candidate set exactly and uniformly approximate any continuous landscape over $d_c$ continuous dimensions at rate $O(K^{-1/d_c})$ in the anchor count $K$. PSL also includes meta-tokens (`smoothness`, `noise`, `modality`) for surrogate configuration, though this channel is disabled in all experiments to isolate acquisition shaping.

**2. Deterministic Compilation: mapping a PSL document to $\pi$ and $\alpha$ with zero randomness**

To keep the compiled prior auditable, reproducible, and free of LLM sampling variance, the compiler operates deterministically in five steps on the encoded unit cube $[0,1]^d$. First, it encodes each coordinate onto $[0,1]$ using schema-specified transforms (log scale, ordinal rank, or categorical rank). Second, it evaluates each token's predefined closed-form shape on $[0,1]^d$. Third, it forms a weighted sum over the baseline (with `avoid` regions and troughs subtracted), clamps negative values at zero, and multiplies by all $[0,1]$ preference and synergy gates. Fourth, it min–max normalizes the result to $[0,1]$ using extrema evaluated over a fixed reference set of 8,192 unscrambled Halton points augmented with all declared modes, anchor coordinates, corners, and center so narrow peaks are never missed. Finally, it blends exact anchor values locally using compactly supported Wendland-type weights (default bandwidth 0.15) so that $\pi(z_j)=v_j$ holds exactly at every anchor.

The scalar trust $\alpha$ combines the LLM's self-reported overall confidence $c_{\text{overall}}\in\{0.20,0.35,0.50,0.70,0.90\}$ with the weight-averaged provenance confidence $\langle c_{\text{provenance}}\rangle_w$ (ranging from 1.00 for `user_stated` and 0.65 for `llm_domain` down to 0.40 for `llm_default`):

$$\alpha = \operatorname{clip}\!\left(c_{\text{overall}}\cdot\langle c_{\text{provenance}}\rangle_w,\; 0.1,\; 0.9\right)$$

Under this rule, a medium-confidence LLM-only document compiles to $\alpha=0.325$, whereas human-stated beliefs automatically receive higher trust. Capping $\alpha$ at $0.9$ is essential because it bounds the worst-case acquisition distortion factor by 10.

**3. Bounded Acquisition Shaping: preserving positive support and classical regret rates without decay schedules**

Prior-injection rules often face an awkward trade-off: $\pi$-BO raises the prior to a decaying exponent without a positive floor, making it vulnerable to misleading priors early on, while search-space pruning can permanently discard the true optimum. Building on $\alpha$-$\pi$BO, HapBO multiplies any raw nonnegative base acquisition $A_t(x)$ (such as EI, PI, or incumbent-clipped UCB) by a strictly positive bounded multiplier $M(x)$:

$$x_t \in \arg\max_{x\in\mathcal{X}} A_t(x)\,M(x), \qquad M(x) = (1-\alpha) + \alpha\,\pi(x)$$

Unlike the original $\alpha$-$\pi$BO, which min–max normalizes $A_t(x)$ before multiplication, HapBO applies $M(x)$ directly to the raw acquisition so the implementation aligns exactly with its theoretical guarantees. Because $\alpha\le 0.9$ and $\pi(x)\in[0,1]$, $M(x)\in[0.1,1]$ everywhere: no candidate with positive acquisition is ever zeroed out, and as observations contradict a misleading prior, the GP posterior naturally overrides it without needing an artificial decay schedule. For noiseless fixed-kernel EI, Theorem 2 and Corollary 2 prove that HapBO preserves Bull's classical simple-regret rate up to the bounded constant $\frac{1}{1-\alpha\beta_\star}\le 10$, where $\beta_\star=1-\pi(x^\star)$ is the prior's miss at the optimum—meaning a prior that is accurate at $x^\star$ incurs zero penalty regardless of errors elsewhere. For noisy finite-domain GP-UCB, Theorem 3 bounds cumulative regret with an additive misplaced-trust term depending solely on $M_t(x^\star)$ (Proposition 3 shows static misplaced trust can incur linear cumulative regret in the worst case, yet still guarantees eventual discovery of the optimum in low-budget best-configuration search).

### A Worked Example
Consider tuning 4-dimensional XGBoost hyperparameters on the `kc1` software defect prediction task from HPOBench. Offline, the LLM receives a de-identified Task Card describing ~2,000 records, 20 numeric features, imbalanced binary classes, and discrete ordinal grids for `colsample_bytree`, `eta`, `max_depth`, and `reg_lambda`. In one call, it outputs a PSL JSON document specifying `baseline=0.1`, a 2D `joint_region` over `eta` and `max_depth` (modes 0.021 and 8, weight 1.0), and two 1D `bump` tokens on `colsample_bytree` (mode 0.6, weight 0.8) and `reg_lambda` (mode 0.46, weight 0.6), all tagged `llm_domain` (0.65) with `overall_confidence="high"` (0.70). The compiler maps all four dimensions onto $[0,1]^4$, sums the closed-form shapes, normalizes over the 8,192 Halton points plus declared modes to obtain $\pi(x)$, and computes $\alpha=\operatorname{clip}(0.70\times 0.65, 0.1, 0.9)=0.455$. Online, starting from the same single random initial point as vanilla BO, each iteration fits a Matérn-5/2 GP, ranks all grid candidates by $\mathrm{EI}(x)\cdot(0.545 + 0.455\,\pi(x))$, and completes 16 queries at 0.20 s and 0 tokens per query.

## Key Experimental Results

### Main Results
All main baselines use the same locally served `Qwen3.5-122B` model, identical de-identified task cards, and 10 paired random seeds. HPOBench spans 40 tabular HPO tasks across five learner families (budget 16 queries; validation-error simple regret, lower is better), NeuroMOSAICS Cortical evaluates 40 rat motor-cortex electrode maps (budget 12 queries; normalized evoked muscle response, higher is better), and SOLAR MAXEFF_RE is a constrained solar thermal plant black-box simulator with crashes (best feasible efficiency, higher is better).

| Method | HPO-lr ↓ | HPO-rf ↓ | HPO-xgb ↓ | HPO-nn ↓ | HPO-svm ↓ | HPO Mean ↓ | Cortical ↑ | SOLAR ↑ | Fail (%) |
|--------|----------|----------|-----------|----------|-----------|------------|------------|---------|----------|
| **HapBO (Ours)** | 0.0022 | **0.0015** | **0.0020** | **0.0052** | **0.0021** | **0.0026** | 0.785 | **4881.2** | **0.0** |
| ColaBO | **0.0014** | 0.0031 | 0.0022 | 0.0102 | 0.0028 | 0.0039 | 0.735 | 3848.9 | 0.0 |
| LLAMBO | 0.0017 | 0.0201 | 0.0021 | 0.0090 | 0.0041 | 0.0074 | **0.819†** | 4874.9† | 1.9 |
| LGBO | 0.0023 | 0.0088 | **0.0020** | 0.0075 | 0.0060 | 0.0053 | 0.785 | 4789.6 | 0.0 |
| BORA | 0.0022 | 0.0074 | **0.0020** | 0.0081 | 0.0042 | 0.0048 | 0.737 | 4858.9 | 0.0 |
| Vanilla BO | 0.0020 | 0.0243 | **0.0020** | 0.0119 | 0.0059 | 0.0092 | 0.766 | 4877.9 | 0.0 |
| Random | 0.0029 | 0.0387 | 0.0023 | 0.0094 | 0.0191 | 0.0145 | 0.690 | 4687.3 | 0.0 |

Note: `†` denotes LLAMBO performance computed only on completed runs without discounting its 1.9% failure rate. For computational cost averaged across the five HPOBench families, HapBO spends ~15,001 setup tokens once offline and then runs at **0.20 s/query** and **0 tokens/query**—identical to vanilla BO—whereas LLAMBO requires 28.59 s and 79,650 tokens/query, ColaBO takes 104.30 s/query, LGBO takes 12.44 s and 566 tokens/query, and BORA takes 4.08 s and 266 tokens/query.

### Ablation Study
Controlled ablations isolate the injection site, belief representation, trust weight $\alpha$, knowledge source, BO machinery variants, and elicitor LLM capability. The table below summarizes the headline quantitative endpoints for the trust-weight ablation on HPOBench (query-16 grid-span-normalized regret) and the five-elicitor comparison on the 6–15D synthetic suite at $\rho\approx 0.9$:

| Ablation Axis & Config | Final Normalized Simple Regret ↓ | Note |
|------------------------|----------------------------------|------|
| **Trust weight (HPOBench, good prior)** Vanilla BO ($\alpha=0$) | 0.133 | prior-free baseline |
| **Trust weight (HPOBench, good prior)** HapBO ($\alpha=0.9$) | 0.063 | every $\alpha\in[0.1,0.9]$ cuts regret by ~55%; $\alpha\in[0.1,0.5]$ matches compiled $\alpha$ |
| **Elicitor (Synthetic $\rho\approx 0.9$)** Vanilla BO | 0.228 ± 0.160 | prior-free control |
| **Elicitor (Synthetic $\rho\approx 0.9$)** Qwen3.5-122B | 0.048 ± 0.015 | local open-weights model, zero marginal API fee |
| **Elicitor (Synthetic $\rho\approx 0.9$)** Claude Haiku 5.5 | 0.048 ± 0.016 | lightweight commercial model |
| **Elicitor (Synthetic $\rho\approx 0.9$)** Claude Sonnet 5.5 | **0.044 ± 0.012** | stronger card fidelity, modest downstream BO gain |
| **Elicitor (Synthetic $\rho\approx 0.9$)** Claude Opus 5.5 | 0.045 ± 0.012 | uses richer interaction and `avoid` tokens |
| **Elicitor (Synthetic $\rho\approx 0.9$)** Fable 5.1 | **0.044 ± 0.014** | tied lowest final regret |

### Key Findings
- **Robustness across the accurate-to-adversarial prior spectrum**: On 6–15D shifted synthetic functions (Hartmann-6, Styblinski–Tang-7, Levy-10, Ackley-15) with controlled prior correlation $\rho\in\{0.9, 0.5, 0.1\}$, HapBO achieves the best regret at every fidelity level. Under matched adversarial HPOBench priors (placing a bump at each task's empirical anti-optimum), HapBO pays an initial penalty but recovers faster than every SOTA method except BORA, with adversarial regret growing monotonically with $\alpha$.
- **Both the bounded multiplier and PSL expressivity matter**: Holding the compiled prior fixed, HapBO matches $\pi$-BO on faithful priors, outperforms prior-to-mean and prior-warm-start, and is substantially more robust than floor-free $\pi$-BO on intermediate and adversarial priors. Holding the multiplier fixed, full PSL wins on the high-dimensional synthetic suite over point-only and Gaussian-only representations, while direct-LLM scoring degenerates in 7–15D.
- **Multi-source fusion and BO-machinery invariance**: On the cortical neurostimulation panel, an LLM-only prior cannot beat vanilla BO due to scarce domain knowledge, but appending a single informative sentence from a human expert (LLM+human) reaches vanilla BO's final performance in less than half the queries. Swapping EI for PI or clipped UCB, switching to Kriging-Believer batches ($q=3$), or changing the GP kernel to RBF or Matérn-1/2 consistently yields 2.5–12× lower final normalized HPOBench regret than matched vanilla BO.
- **Leakage and memorization controls**: Direct blind-guess probes show no elicitor memorizes optima from de-identified cards (48–68% headroom recovered on HPOBench, -12% on cortical maps, 0/400 recall traces). On a bespoke 750-configuration CNN benchmark unseen in any public corpus, HapBO again achieves the lowest simple regret.

## Highlights & Insights
- **Decoupling semantic elicitation from numerical optimization via a closed DSL**: Restricting the LLM to emit a schema-validated PSL document while delegating all math, normalization, and safety bounds to a deterministic compiler eliminates numerical hallucination and in-loop latency, and lets human statements and LLM priors merge transparently through provenance weights.
- **Clean alignment between raw-acquisition shaping and regret theory**: Removing the min–max acquisition normalization of original $\alpha$-$\pi$BO and applying $M(x)\in[0.1,1]$ directly to raw EI makes Bull's (2011) convergence proof transfer almost verbatim, yielding an interpretable $\frac{1}{1-\alpha\beta_\star}\le 10$ worst-case bound with zero penalty whenever $\pi(x^\star)=1$.
- **Reusable offline knowledge-compilation pattern**: Compiling natural language into a typed specification and then into a deterministic potential field or bounded multiplier transfers readily to active learning, Bayesian experimental design, multi-objective optimization, and safety-constrained robotics tuning—especially where online LLM calls are too slow or auditability is required.

## Limitations & Future Work
- **Static one-shot priors cannot adapt to surprising observations**: Once $\pi$ and $\alpha$ are compiled before the run, HapBO never revises them even if early evaluations strongly contradict the belief; a natural extension is a hybrid loop that triggers infrequent LLM belief updates when evidence diverges.
- **Sensitivity to task-card phrasing and heuristic trust calibration**: Prior quality depends on how domain context is presented on the task card, and Eq. (1) is a simple heuristic product rule that can still cause small-budget degradation under a high-confidence misleading prior. Furthermore, PSL's meta-tokens (`smoothness`, `noise`, `modality`) are left disabled here; safely using them to guide GP hyperparameters without breaking regret guarantees remains open.
- **Candidate-set coverage of narrow prior modes in high dimensions**: In 7–15D continuous domains, 2,048 Sobol points rarely land inside a narrow peak of $\pi$, requiring explicit injection of $\pi$'s maximizers into the candidate pool (though controls confirm vanilla BO does not benefit from those candidates alone). Finding all modes of a complex multi-modal PSL landscape in very high dimensions could become a bottleneck itself.

## Related Work & Insights
- **vs $\alpha$-$\pi$BO (Guay-Hottin et al., 2025) & $\pi$-BO (Hvarfner et al., 2022)**: Both require hand-crafted numerical prior distributions; $\pi$-BO's floor-free decay schedule is fragile under misleading priors, while $\alpha$-$\pi$BO lacks a language interface and formal regret-rate proofs. HapBO adds the expressive PSL compiler and modifies the multiplier to act on raw acquisitions, establishing rigorous EI and GP-UCB guarantees.
- **vs LLAMBO (Liu et al., 2024), LGBO (Yuan et al., 2026) & BORA (Cissé et al., 2025)**: These methods keep the LLM inside the optimization loop as surrogate, sampler, or mean shifter, spending hundreds to ~80k tokens per query and risking uncalibrated uncertainty or run failures (1.9% for LLAMBO). HapBO keeps the calibrated GP-BO core unchanged, paying a single offline elicitation cost for lower HPO regret, 0% failures, and zero in-loop tokens.
- **vs ColaBO (Hvarfner et al., 2024b) & LLM-EI (Patel et al., 2026)**: ColaBO conditions the GP posterior on the prior but takes 104 s/query and struggles on constrained SOLAR design; LLM-EI also elicits offline but requires 4k–8k pairwise LLM preference queries per task and hard-restricts EI to the top 15% utility region. HapBO compiles a full landscape in one call without ever ruling out any feasible point.

## Rating
- Novelty: ⭐⭐⭐⭐☆ End-to-end compilation of natural-language expertise via a closed typed PSL into a bounded acquisition multiplier is cohesive and well-motivated, building cleanly on $\alpha$-$\pi$BO while closing both the language-interface and theoretical-guarantee gaps.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation spanning 40 HPOBench tasks, 6–15D fidelity-controlled synthetic benchmarks, cortical neurostimulation, constrained solar design, adversarial priors, six ablation axes, and leak-control probes.
- Writing Quality: ⭐⭐⭐⭐☆ Clear problem framing, concise main exposition, and exceptionally thorough appendices covering the full PSL grammar, compiler algorithm, baseline implementation choices, and formal proofs.
- Value: ⭐⭐⭐⭐⭐ Highly practical for real-world low-budget black-box optimization, offering zero in-loop token cost, seamless human+LLM prior fusion, and reproducible open-source code.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Agentic Bayesian Optimization through Surrogate-Augmented Autoresearch](agentic_bayesian_optimization_through_surrogate-augmented_autoresearch.md)
- [\[ICLR 2026\] Incorporating Expert Priors into Bayesian Optimization via Dynamic Mean Decay](../../ICLR2026/optimization/incorporating_expert_priors_into_bayesian_optimization_via_dynamic_mean_decay.md)
- [\[ICLR 2027\] Online Automated Algorithm Design with Large Language Models](online_automated_algorithm_design_with_large_language_models.md)
- [\[ICLR 2027\] Interacting Particle Guidance for Sampling Reward-tilted Generative Priors](interacting_particle_guidance_for_sampling_reward-tilted_generative_priors.md)
- [\[ICLR 2027\] BoLT: A Benchmark to Democratize Black-box Optimization Research for Expensive LLM Tasks](bolt_a_benchmark_to_democratize_black-box_optimization_research_for_expensive_ll.md)

</div>

<!-- RELATED:END -->
