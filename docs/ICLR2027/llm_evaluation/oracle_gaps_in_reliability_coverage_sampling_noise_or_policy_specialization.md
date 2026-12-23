---
title: >-
  [Paper Note] Oracle Gaps in Reliability Coverage: Sampling Noise or Policy Specialization?
description: >-
  [ICLR 2027][LLM Evaluation][Reliability Coverage] Dual null redistribution tests and coverage bounds showing that apparent oracle gaps in lightly post-trained VLM pools mostly stem from finite-sample noise rather than recoverable policy specialization.
tags:
  - ICLR 2027
  - LLM Evaluation
  - Reliability Coverage
  - Model Routing
  - Stochastic Evaluation
date: 2026-12-19
content_hash: 1d5ae66393efac9a
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_evaluation/oracle_gaps_in_reliability_coverage_sampling_noise_or_policy_specialization/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_evaluation/oracle_gaps_in_reliability_coverage_sampling_noise_or_policy_specialization/) for clean math rendering, diagrams, and cross-venue search.

# Oracle Gaps in Reliability Coverage: Sampling Noise or Policy Specialization?

**Conference**: ICLR 2027  
**arXiv**: [2609.32996](https://arxiv.org/abs/2609.32996)  
**OpenReview**: [https://openreview.net/forum?id=CX1Xxj5mJ8](https://openreview.net/forum?id=CX1Xxj5mJ8)  
**Code**: [https://github.com/KurbanIntelligenceLab/oracle-gaps](https://github.com/KurbanIntelligenceLab/oracle-gaps)  
**Area**: LLM Evaluation  
**Keywords**: reliability coverage, oracle gaps, model routing, stochastic evaluation, vision-language models  
**Web**: [https://en.papernotes.org/ICLR2027/llm_evaluation/oracle_gaps_in_reliability_coverage_sampling_noise_or_policy_specialization/](https://en.papernotes.org/ICLR2027/llm_evaluation/oracle_gaps_in_reliability_coverage_sampling_noise_or_policy_specialization/)  

## TL;DR
This paper introduces two redistribution-based null tests over cached rollouts alongside exact routing and mixing coverage bounds, demonstrating that large apparent oracle gaps in lightly post-trained vision-language model pools are largely artifacts of finite-sample winner's curse, while real specialization under stronger cross-dataset training yields router gains only at high reliability thresholds where specialists genuinely separate.

## Background & Motivation
Training multiple policies from the same base model—even when varying only the random seed—often creates the impression that different policies solve different subsets of an evaluation benchmark. If an idealized oracle picks the highest-success-rate policy on every prompt, its reliability coverage (the fraction of prompts whose success probability reaches a chosen threshold $\tau$) can look dramatically higher than that of any single policy. On Geometry3K, a five-seed pool of Qwen2.5-VL-7B-Instruct policies exhibits a plug-in oracle gap of $0.113$ over the best single policy at $\tau=0.10$, yet uniform mixtures, parameter averaging (model soups), pooled voting, and five router families all fail to deliver any statistically resolved gain.

Two distinct obstacles separate an apparent oracle gap from a deployable improvement. The first is a statistical winner's curse: under a finite response budget (such as $k=16$ samples per prompt), taking the maximum across noisy empirical success rates systematically selects positive sampling errors, inflating the plug-in oracle. The second obstacle occurs at deployment time: even when members hold genuine, stable relative strengths (policy specialization), a uniform mixture averages member probabilities and can drop below threshold, while a router must predict a threshold-clearing member accurately enough on prompts where members disagree to beat the best fixed policy. Existing routing benchmarks typically treat plug-in oracle coverage as an achievable ceiling without first auditing whether the gap reflects real specialization or sampling variance.

The authors approach this problem by auditing stored evaluation rollouts directly—requiring neither extra sampling nor aligned generation seeds across policies—before turning any verified specialization into quantitative deployment requirements. **Core idea: combine a plain re-deal null and a margin-preserving additive-logit (Rasch) null with a break-even routing identity and a factor-$M$ mixture threshold-shift bound to separate finite-sample noise from genuine, router-recoverable policy specialization.**

## Method

### Overall Architecture
The paper builds a three-stage diagnostic framework—evaluation modeling, statistical auditing, and deployment bounding—over cached binary correctness rollouts from $M$ policies evaluated on $n$ prompts with $k$ samples each. First, it quantifies reliability coverage, restricted area under the coverage curve ($\mathrm{rAUC}$), the plug-in oracle gap $L(\tau)$, and the disagreement fraction $D(\tau)$ over a prespecified reliability band $[\tau_{\mathrm{lo}}, \tau_{\mathrm{hi}}]$. Second, it runs two null-model redistribution tests (supplemented by split-half validation and power simulations) to determine whether $L(\tau)$ exceeds what finite sampling alone produces. Finally, when genuine specialization is detected, exact coverage bounds translate the gap into a break-even routing accuracy threshold and a mixture threshold-shift guarantee that govern actual deployment rules.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Cached Policy Rollouts<br/>M policies × k responses per prompt"] --> B["Reliability Coverage & Disagreement Modeling<br/>Compute L(τ), D(τ), and rAUC"]
    B --> C["Dual Null Redistribution Tests & Power Audit<br/>Plain re-deal + margin-preserving Rasch null"]
    C -->|Null not rejected| E["Keep Single Best Policy<br/>or Increase Sample Budget k"]
    C -->|Specialization detected| D["Routing Break-Even & Uniform Mixture Bounds<br/>Check e_D < L/D and Mτ threshold shift"]
    D --> F["Deployment Evaluation<br/>Routers / Mixture / Voting / Model Soup"]
```

### Key Designs

**1. Reliability Coverage & Disagreement Modeling: Separating reliable solving from lucky single hits and isolating where selection matters**

A single correct sample ($\mathrm{Pass@}k$) does not certify that a policy solves a prompt reliably. Following Dragoi et al., the paper defines reliability coverage at threshold $\tau \in (0, 1]$ as $C_\pi(\tau) = \Pr_{x\sim\mathcal{X}}[p_\pi(x) \ge \tau]$, where $p_\pi(x)$ is the policy's true per-prompt success probability. To summarize performance across a prespecified band $[\tau_{\mathrm{lo}}, \tau_{\mathrm{hi}}]$, the authors compute the normalized restricted area under the coverage curve, $\mathrm{rAUC}(\pi) = \frac{1}{\tau_{\mathrm{hi}}-\tau_{\mathrm{lo}}}\int_{\tau_{\mathrm{lo}}}^{\tau_{\mathrm{hi}}} C_\pi(\tau)\,d\tau$ (integrating over $(0,1]$ recovers $\mathrm{Pass@1}$). Across a pool of $M$ policies, the population oracle gap is $L(\tau) = C_{\mathrm{orac}}(\tau) - C_{\mathrm{best}}(\tau)$, which experiments approximate via plug-in empirical rates.

To pinpoint exactly where policy choice can change outcomes, the paper defines the disagreement set at threshold $\tau$:

$$\mathcal{D}(\tau) = \left\{ x : \max_m p_{P_m}(x) \ge \tau > \min_m p_{P_m}(x) \right\}$$

Its probability $D(\tau)$ measures the fraction of prompts where at least one member clears $\tau$ and at least one falls short. Outside $\mathcal{D}(\tau)$, all members sit on the same side of the threshold, so neither routing nor mixing can alter coverage; hence $L(\tau) \le D(\tau)$ always holds. Reporting $D(\tau)$ alongside $L(\tau)$ distinguishes a narrow opportunity from inaccurate member selection.

**2. Dual Null Redistribution Tests & Power Audit: Stripping out winner's curse from cached rollouts while guarding against underpowered non-rejections**

Treating a plug-in oracle gap at face value conflates policy differences with sampling noise. The paper constructs two statistical tests purely from stored correctness counts. The **plain re-deal null** assumes equal per-prompt success probabilities across all $M$ members: within each prompt, it pools all $Mk$ binary outcomes and randomly deals them back into $M$ groups of $k$, repeating 2,000 times to form the null distribution and upper-tail permutation $p$-value. This preserves every prompt's total successes and the raw uniform-mixture rate while measuring how large an oracle gap pure sampling error creates.

When members differ systematically in overall quality (e.g., combining 7B and 3B models), plain re-dealing can inflate the null by handing a stronger model's successes to weaker members. The **margin-preserving null** accounts for global quality via an additive-logit (Rasch) model, $\operatorname{logit}(q_{im}) = a_i + b_m$, where $a_i$ captures prompt difficulty and $b_m$ captures member quality. Conditioning on both prompt totals (row sums) and member totals (column sums) eliminates $(a, b)$ completely, leaving each feasible count table with conditional probability proportional to the product of binomial weights:

$$\Pr(c \mid \text{row/col sums}) \propto \prod_{i=1}^{n}\prod_{m=1}^{M}\binom{k}{c_{im}}$$

The authors sample 2,000 tables via a Metropolis Markov chain that proposes margin-preserving $2\times 2$ success transfers (discarding $60nM$ burn-in steps and thinning every $2nM$ steps), testing for prompt-by-member interactions beyond additive difficulty and quality. The audit is rounded out by **split-half scoring** (selecting per-prompt winners and the fixed comparator on $k/2$ rollouts and scoring on the remaining $k/2$) and **power simulations** (planted concentrated transfers and diffuse Gaussian log-odds perturbations), ensuring that non-rejection under small $k$ is not over-interpreted as proof of zero specialization.

**3. Routing Break-Even & Uniform Mixture Bounds: Turning verified oracle gaps into exact deployment requirements**

Even a statistically real oracle gap does not guarantee a deployable gain. For any router $r:\mathcal{P}\to[M]$, the authors prove an exact **routing loss identity (Proposition 2)**:

$$C_{\mathrm{orac}}(\tau) - C_r(\tau) = D(\tau)\, e_D(r, \tau)$$

where $e_D(r, \tau) = \Pr[p_{P_{r(x)}}(x) < \tau \mid x \in \mathcal{D}(\tau)]$ is the router's conditional error rate on disagreement prompts. Consequently, a router beats the best single member if and only if $e_D(r, \tau) < L(\tau)/D(\tau)$, i.e., its disagreement accuracy must exceed $1 - L(\tau)/D(\tau)$.

For uniform mixing without prompt-level prediction, the authors prove a sharp **factor-$M$ threshold-shift lower bound (Proposition 3)**: $C_{\mathrm{mix}}(\tau) \ge C_{\mathrm{orac}}(M\tau)$ for every pool and $\tau > 0$, with equality whenever at most one member has nonzero success probability per prompt (and no smaller constant $c < M$ holds in general). Thus, under mutually exclusive specialists, uniform mixing degrades coverage guarantees by a factor of $M$ in threshold—collapsing to zero whenever $M\tau > 1$—explaining why mixtures routinely trail the best single policy.

### A Worked Example
Walking the primary Geometry3K test pool ($n=240$ prompts, 5 seeds of Qwen2.5-VL-7B-Instruct, $k=16$ responses per policy) through the framework at the headline threshold $\tau=0.10$ (requiring at least 2/16 correct under raw frequencies) illustrates the diagnostic workflow:
1. **Apparent gap and break-even bar**: Members disagree on $D = 0.233$ of test prompts, yielding a plug-in oracle gap of $L = 0.113$. By Proposition 2, any router must keep its disagreement error below $L/D = 0.482$ (above $51.8\%$ accuracy on disagreement prompts) to beat the best single seed.
2. **Null auditing**: The plain re-deal null produces a mean gap of $0.096$ (90% range $[0.079, 0.113]$), accounting for $85\%$ of the observed gap and leaving an excess of $+0.017$ (95% bootstrap interval $[-0.016, +0.025]$). Neither test rejects at $\alpha=0.05$ ($p=0.074$, $p_m=0.063$), split-half scoring drops the gap to $0.020$, and expanding the budget to $k=64$ shrinks the observed gap to $0.058$ against a null mean of $0.047$ ($p=0.12$).
3. **Deployment check**: Across three text router families (linear, GBDT, TF-IDF nearest-neighbor) and two multimodal embedding routers fitted on validation, test $e_D$ ranges from $0.411$ to $0.571$ with every 95% gain interval covering zero; both the budget-matched uniform mixture and the LoRA model soup reach $0.592$ rAUC versus $0.607$ for the best single seed. The pre-routing audit correctly flags that the gap is not worth routing investment.

## Key Experimental Results

Experiments post-train Qwen2.5-VL-7B-Instruct (plus a 3B replication) with GRPO and LoRA adapters, evaluated on Geometry3K ($240$ primary test prompts plus $361$ additional prompts, band $[0.05, 0.30]$) and MathVista ($184$ test prompts, band $[0.50, 0.90]$), using a corrected verifier that fixes a degree-symbol normalization bug.

### Main Results

**Table 1: Deployment rules on five-seed pools ($k=16$, posterior-mean rAUC and Pass@1)**

| Rule | System | Geometry3K rAUC | Geometry3K Pass@1 | MathVista rAUC | MathVista Pass@1 |
|------|--------|-----------------|-------------------|----------------|------------------|
| Single | Base model $B$ | 0.579 | 0.354 | 0.498 | 0.610 |
| Single | Best member (by test rAUC) | 0.607 | 0.376 | 0.543 | 0.632 |
| Oracle | Plug-in oracle (best per prompt) | 0.702 | 0.451 | 0.612 | 0.698 |
| Mixture | Uniform seed mixture (budget-matched $k=16$) | 0.592 | 0.368 | 0.534 | 0.628 |
| Soup | Mean of the five LoRA updates | 0.592 | 0.369 | 0.536 | 0.622 |
| Routing | Best router family on validation | 0.603 | 0.374 | 0.533 | 0.631 |

**Table 2: Dual null tests on Geometry3K five-seed test pool ($n=240, k=16$, raw frequencies)**

| Threshold $\tau$ | Disagreement $D(\tau)$ (obs. / null) | Observed $L(\tau)$ | Plain null mean (90% range) | $p$ (plain) | $p_m$ (margin) | Split-half gap |
|------------------|--------------------------------------|--------------------|-----------------------------|-------------|----------------|----------------|
| 0.05 | 0.296 / 0.277 | 0.142 | 0.125 [0.108, 0.137] | 0.036 | 0.027 | +0.021 |
| 0.10 | 0.233 / 0.220 | 0.113 | 0.096 [0.079, 0.113] | 0.074 | 0.063 | +0.020 |
| 0.20 | 0.208 / 0.196 | 0.075 | 0.078 [0.062, 0.096] | 0.670 | 0.651 | +0.001 |
| 0.30 | 0.196 / 0.193 | 0.075 | 0.080 [0.062, 0.096] | 0.750 | 0.714 | -0.002 |

### Ablation Study

To test whether distinct training datasets induce exploitable specialization, the authors compare cross-dataset pools trained with the light recipe (500 GRPO steps, rank-16 LoRA) versus a stronger recipe (1,500 GRPO steps, rank-64 LoRA, full 1,200 Geometry3K / 366 MathVista prompts) evaluated on the 424-prompt union test set, alongside positive controls.

| Pool Configuration | Threshold $\tau$ | Obs. $L(\tau)$ | Plain / Margin Null | $p$ / $p_m$ | Router Gain (95% CI) | Note |
|--------------------|------------------|----------------|---------------------|-------------|----------------------|------|
| Light cross-dataset (2 members) | 0.10 | 0.045 | 0.041 / 0.038 | 0.352 / 0.220 | -0.005 (dataset identity) | Geo3K seed leads on both datasets; no specialization |
| Stronger cross-dataset (2 members) | 0.10 | 0.054 | 0.032 / 0.028 | <0.001 / <0.001 | -0.009 [-0.028, +0.007] | Specialization detected, but low bar lacks separation ($e_D=0.49$ vs $0.42$) |
| Stronger cross-dataset (2 members) | 0.70 | 0.040 | 0.026 / 0.021 | 0.002 / <0.001 | +0.019 [0.000, +0.040] | Specialists separate at high $\tau$; identity router $e_D=0.18 < 0.33$ |
| Stronger cross-dataset (4 members) | 0.70 | 0.085 | 0.048 / 0.042 | <0.001 / <0.001 | +0.038 [+0.005, +0.068] | Embedding NN router achieves $e_D=0.22 < 0.39$ |
| Control: 7B+3B mixed (10 members) | 0.10 | 0.150 | 0.148 / 0.103 | 0.531 / <0.001 | 0.000 (embedding NN) | Margin null detects heterogeneity, but routers fail to beat best 7B |
| Control: feature-planted (2 transfers) | 0.10 | 0.146 | — | <0.001 / <0.001 | +0.079 (embedding NN) | Recovers ~half the oracle gap ($e_D=0.21 < 0.46$) |

### Key Findings
- **Light post-training rarely yields recoverable specialization**: Across 156 tests on light-recipe seed and cross-dataset pools, only four survive Benjamini-Hochberg FDR correction at 0.05 (all cross-dataset; zero seed-pool tests). In replications with $k=64$, 361 new Geometry3K prompts, and 3B backbones, none of the 25 coverage-gap tests rejects the plain null at 0.05, and none of the 63 routing intervals lies wholly above zero.
- **Detecting specialization is distinct from recovering it via routing**: Stronger cross-dataset training produces genuine domain specialists (Geometry3K-trained accuracy $0.452 / 0.644$ vs. MathVista-trained $0.388 / 0.678$ on Geometry3K / MathVista), triggering $p<0.001$ across both nulls at nearly every threshold. Yet at $\tau=0.10$ (2/16 successes), the stronger overall Geometry3K member still dominates coverage on both halves and routers lose ground; positive router gains emerge only at $\tau \ge 0.50$ (notably $\tau=0.70$) where each specialist leads on its home domain.
- **Excess understates population gaps and small $k$ limits power**: Under diffuse log-odds perturbations at $k=16$, a true population gap of $0.052$ ($\sigma=0.50$) is detected only $50\%$ of the time, rising to $90\%$ at $k=64$. Moreover, subtracting the plain-null mean from the plug-in gap recovers only $14\%$–$35\%$ of population gaps $\ge 0.02$ at $k=16$.
- **Cross-policy voting does not beat single-policy self-consistency**: At vote budget $b=9$, pooled voting gains a non-significant $+0.011$ rAUC (95% CI $[-0.013, +0.035]$) over the best member's own self-consistency vote on Geometry3K and trails by $0.015$ on MathVista.

## Highlights & Insights
- **Zero-extra-rollout pre-routing gate**: Reusing cached binary evaluation tables to run plain re-deal and conditional Rasch tests requires neither additional inference compute nor aligned random seeds, giving practitioners an immediate sanity check before investing in router engineering.
- **Translating oracle gaps into an exact break-even bar**: The identity $e_D(r,\tau) < L(\tau)/D(\tau)$ cleanly decouples disagreement volume from required routing accuracy, explaining why large-looking oracle gaps with high disagreement $D$ can still be practically unreachable.
- **Exemplary empirical rigor**: Beyond positive controls, power analysis, FDR adjustment, and matched-budget subsampling for mixtures, the authors audited their correctness verifier, uncovered a degree-sign parsing defect ($62^\circ$ vs. $62$, affecting 237 of 57,600 cached responses), and re-scored all results cleanly.
- **Broad transferability across routing and ensembling benchmarks**: Because the tests operate strictly on binary prompt-by-policy correctness matrices, the entire diagnostic suite transfers directly to code generation, math reasoning, and heterogeneous frontier-LLM routing pools.

## Limitations & Future Work
- **Narrow model-family and router scope**: All pools derive from two sizes (7B and 3B) of a single family (Qwen2.5-VL) across two visual math benchmarks and two GRPO recipes; cross-family heterogeneous pools and LLM-based routers remain untested.
- **Link-function sensitivity in the margin-preserving null**: The Rasch null assumes additive member quality effects on the log-odds scale. Simulations show that if true quality gaps are constant on the probability scale, the margin-preserving test can suffer a $33\%$ misspecification rejection rate at $\tau=0.20$.
- **Power limits at small $k$ and fixed-policy uncertainty**: At $k=16$, subtle or diffuse specialization (population gaps of $0.02$–$0.05$) often goes undetected, and prompt-bootstrap intervals reflect prompt-sampling variance for fixed checkpoints rather than retraining variability.
- **Future directions**: Developing link-agnostic conditional tests, auditing heterogeneous multi-family LLM pools and stronger routers, and using adaptive rollout allocation on borderline disagreement prompts to raise statistical power cheaply are promising next steps.

## Related Work & Insights
- **vs Dragoi et al. (2025) [Beyond Pass@k]**: Prior work introduced reliability-threshold coverage to capture reasoning breadth and depth beyond $\mathrm{Pass@}k$; this paper adopts that coverage formulation and extends it to multi-policy pools, deriving plug-in bias diagnostics and deployment bounds.
- **vs Chen (2026b) & Fowler et al. (2026)**: Concurrent analyses of winner's curse in heterogeneous text-model pools rely on seed-aligned rollouts or extra sampling to isolate reproducible specialization; this paper's dual redistribution tests work directly on existing unaligned rollouts and quantify power explicitly.
- **vs RouterBench (2024) & RouteLLM (2025)**: Routing benchmarks typically measure how closely routers approach a plug-in oracle; this work shows that much of the plug-in gap can be pure sampling noise and that even real specialization pays off only when routers cross $e_D < L/D$ at thresholds where specialists separate.
- **vs Model Soups (Wortsman et al., 2022) & Self-Consistency (Wang et al., 2023)**: Controlled budget-matched comparisons show that under light RLVR post-training without genuine complementary specialization, neither weight averaging nor cross-policy voting outperforms the best single policy and its own self-consistency vote.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Bridges conditional Rasch testing from item response theory with crisp routing and mixture bounds to expose a widespread blind spot in routing evaluations.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive across seed pools, light and strong cross-dataset recipes, 3B/7B backbones, $k=64$ replications, positive controls, power curves, link sensitivity, and verifier auditing.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear, measured, and transparent about statistical power, non-rejections, and model misspecification.
- Value: ⭐⭐⭐⭐⭐ High practical impact for anyone building or evaluating LLM/VLM routers, ensembles, or stochastic reasoning benchmarks.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[AAAI 2026\] LLM-as-a-Judge for Scalable Test Coverage Evaluation](../../AAAI2026/llm_evaluation/llm-as-a-judge_for_scalable_test_coverage_evaluation_accuracy_operational_reliab.md)
- [\[ICLR 2026\] Agentic Reinforced Policy Optimization](../../ICLR2026/llm_evaluation/agentic_reinforced_policy_optimization.md)
- [\[NeurIPS 2025\] The Biased Oracle: Assessing LLMs' Understandability and Empathy in Medical Diagnoses](../../NeurIPS2025/llm_evaluation/the_biased_oracle_assessing_llms_understandability_and_empathy_in_medical_diagno.md)
- [\[ACL 2026\] Revisiting the Reliability of Language Models in Instruction-Following](../../ACL2026/llm_evaluation/revisiting_the_reliability_of_language_models_in_instruction-following.md)
- [\[ICLR 2027\] Predictable performance is suboptimal, and what it means for model routing](predictable_performance_is_suboptimal_and_what_it_means_for_model_routing.md)

</div>

<!-- RELATED:END -->
