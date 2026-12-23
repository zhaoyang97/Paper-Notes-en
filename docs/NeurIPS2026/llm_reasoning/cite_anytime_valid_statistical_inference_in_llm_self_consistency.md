---
title: >-
  [Paper Note] CITE: Anytime-Valid Statistical Inference in LLM Self-Consistency
description: >-
  [NeurIPS 2026][Reasoning][Large Language Models] Addressing the challenge of unknown and growing answer category spaces in adaptive LLM self-consistency, this paper proposes CITE, an anytime-valid mode certification algorithm based on intersection-union testing with e-processes, which provably controls false certification error under arbitrary data-driven stopping rules with a category-set-size-free stopping time matching minimax lower bounds.
tags:
  - "NeurIPS 2026"
  - "Reasoning"
  - "Large Language Models"
  - "Self-Consistency"
  - "Test-Time Compute"
  - "Anytime-Valid Statistical Inference"
  - "E-Processes"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_reasoning/cite_anytime_valid_statistical_inference_in_llm_self_consistency/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_reasoning/cite_anytime_valid_statistical_inference_in_llm_self_consistency/) for clean math rendering, diagrams, and cross-venue search.

# CITE: Anytime-Valid Statistical Inference in LLM Self-Consistency

**Conference**: NeurIPS 2026  
**arXiv**: [2605.05873](https://arxiv.org/abs/2605.05873)  
**Area**: Reasoning  
**Keywords**: Large Language Models, Self-Consistency, Test-Time Compute, Anytime-Valid Statistical Inference, E-Processes  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_reasoning/cite_anytime_valid_statistical_inference_in_llm_self_consistency/](https://en.papernotes.org/NeurIPS2026/llm_reasoning/cite_anytime_valid_statistical_inference_in_llm_self_consistency/)  

## TL;DR
Addressing the challenge of unknown and growing answer category spaces in adaptive LLM self-consistency, this paper proposes CITE, an anytime-valid mode certification algorithm based on intersection-union testing with e-processes, which provably controls false certification error under arbitrary data-driven stopping rules with a category-set-size-free stopping time matching minimax lower bounds.

## Background & Motivation
Large language models increasingly leverage test-time compute to tackle complex multi-step reasoning tasks, widely adopting chain-of-thought prompting alongside self-consistency to sample multiple candidate reasoning paths and aggregate terminal answers. However, as computational costs grow approximately linearly with the number of sampled trajectories, adaptive self-consistency has emerged to dynamically allocate inference budgets: straightforward queries stabilize after merely a few samples, while ambiguous and challenging inputs continue sampling. Existing early-stopping techniques predominantly rely on empirical posterior agreement, local low-entropy windows, or heuristic verifier scores, but they fail to provide rigorous theoretical guarantees on statistical error rates.

In high-stakes operational domains—such as emergency room triage on the ER-REASON benchmark, where model-assigned acuity scores govern time-to-physician and patient disposition—certifying an aggregated response as the true mode demands a guaranteed bound on the false-certification error rate (Type-I error). Without rigorous error control, practitioners are forced to over-sample conservatively to mitigate risks, defeating the core purpose of adaptive inference scaling. Crucially, the normalized free-form text response space of LLMs is countably infinite and unknown a priori, with new categories constantly surfacing throughout the sampling process. Classical best-arm identification formulations assume a fixed and pre-specified arm set, while existing self-consistency statistical certificates (such as the Martingale Majority Certificate, MMC) enforce a restrictive majority or residual-tail domination condition that systematically breaks down in diffuse, long-tail response distributions.

To overcome the dual challenge of an unbounded, expanding category space and continuous data-dependent stopping, this paper establishes a category-agnostic and anytime-valid sequential hypothesis testing framework. **Core idea: by decomposing unique-mode certification into pairwise competitor elimination, target probability lower bounding, and unseen mass control via testing-by-betting e-processes, CITE constructs an anytime-valid intersection-union sequential test with a category-set-size-free stopping-time bound that matches minimax lower bounds.**

## Method

### Overall Architecture
CITE (Certification by Intersection-union Testing with E-processes) sequentially tests the composite null hypothesis $H_{0,r}: p_r \leq \sup_{a \neq r} p_a$ against the unique-mode alternative $H_{1,r}: p_r > \sup_{a \neq r} p_a$ for a pre-specified target response label $r \in \mathcal{A}$. Given an i.i.d. sequence of model outputs $X_1, X_2, \dots \sim P$, CITE continuously updates three time-uniform stochastic processes: a mixture pairwise e-process $E_t$ against observed competing categories, a lower confidence bound $L_t(r)$ on the target mass, and a simultaneous upper bound $U_t$ on the probability of any unseen category.

At each observation step $t$, the algorithm certifies $r$ as the unique mode and terminates sampling if and only if two conditions are met simultaneously: the pairwise e-process against the empirical runner-up exceeds the rejection threshold ($E_t \geq 3/\varepsilon$), and the conservative target lower confidence bound strictly surpasses the unseen category bound ($L_t(r) > U_t$). If an unseen competitor might still lurk with probability exceeding the target, or if the margin against observed rivals is statistically insufficient, sampling continues safely.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    In["Input: Target label r, significance level ε"] --> Sample["Draw LLM sample X_t<br/>Update counts N_t and observed category set"]
    Sample --> Comp1["Pairwise e-process testing<br/>Evaluate runner-up mixture e-value E_t"]
    Sample --> Comp2["Target probability LCB construction<br/>Invert martingale wealth to obtain L_t(r)"]
    Sample --> Comp3["Unseen category upper bound computation<br/>Evaluate deterministic boundary U_t"]
    Comp1 --> Cond{"Dual stopping criteria check<br/>E_t ≥ 3/ε and L_t(r) > U_t ?"}
    Comp2 --> Cond
    Comp3 --> Cond
    Cond -->|Yes| Stop["Stop sampling and certify<br/>Return τ = t, certify r as unique mode"]
    Cond -->|No| Sample
```

### Key Designs

**1. Pairwise mixture e-processes with runner-up monotonicity: efficient pruning of observed competitors**

For every observed competitor $a \in \mathcal{A}_t \setminus \{r\}$, CITE constructs a non-negative supermartingale (NSM) within the testing-by-betting framework. For any fixed betting fraction $\lambda \in (0,1)$, defining the centered indicator $Z_i^{(r,a)} := \mathbf{1}\{X_i = r\} - \mathbf{1}\{X_i = a\}$ yields the closed-form e-process $E_t^{(r,a)}(\lambda) = (1+\lambda)^{N_t(r)} (1-\lambda)^{N_t(a)}$. Because the growth-rate-optimal betting fraction depends on the unknown true gap $(p_r - p_a)/(p_r + p_a)$, CITE integrates across a finite geometric grid $\Lambda_{\mathrm{pw}}$ with weights $w_\lambda$, producing the mixture e-process $E_t^{(r,a)} := \sum_{\lambda \in \Lambda_{\mathrm{pw}}} w_\lambda E_t^{(r,a)}(\lambda)$.

To circumvent the computational bottleneck of evaluating all observed categories at every step, the authors prove runner-up monotonicity: because all competitors share the common target power factor $(1+\lambda)^{N_t(r)}$ and $0 < 1-\lambda < 1$, the competitor with the largest empirical frequency strictly minimizes the e-process value. Consequently, the minimum across all observed competitors in $\mathcal{A}_t \setminus \{r\}$ is attained exactly at the empirical runner-up $\widehat{a}_t := \arg\max_{a \in \mathcal{A}_t \setminus \{r\}} N_t(a)$. Testing $E_t^{(r, \widehat{a}_t)} \geq 3/\varepsilon$ guarantees rejection against every observed alternative simultaneously, reducing the per-step pairwise computational complexity to strictly $O(1)$.

**2. Target probability lower confidence bound via martingale inversion: guarding against latent high-mass rivals**

Defeating all observed categories does not preclude the existence of a high-mass competitor that has remained unobserved by chance. CITE addresses this by constructing an anytime-valid, time-uniform lower confidence bound (LCB) $L_t(r)$ for the target probability $p_r$. For any candidate value $q \in (0, 1]$, CITE tests the sub-hypothesis $p_r \leq q$ by constructing a wealth e-process:
$$
M_t(q) := \sum_{\lambda \in \Lambda_r(q)} v_\lambda \prod_{i=1}^t \bigl(1 + \lambda(\mathbf{1}\{X_i = r\} - q)\bigr)
$$
Because $q \mapsto M_t(q)$ is monotonically non-increasing, the set of values where wealth exceeds $3/\varepsilon$ forms a downset. The LCB is defined as the supremum of this set: $L_t(r) := \sup(\{0\} \cup \{q \in (0, \widehat{p}_t(r)]: M_t(q) \geq 3/\varepsilon\})$. By Ville's maximal inequality, the probability that $L_t(r)$ ever overestimates $p_r$ across all time steps is strictly bounded by the allocated sub-budget $\varepsilon/3$.

**3. Probability-weighted union bound for unseen categories: support-agnostic horizon Defense**

Rather than attempting to estimate the total missing mass or relying on assumptions regarding finite alphabet cardinality, CITE focuses on bounding the maximum probability of any single unseen category. For any category with true mass $u \in (0, 1]$, the probability of remaining unobserved after $t$ independent draws is $(1-u)^t$. Applying a probability-weighted union bound over all unobserved categories yields the simultaneous upper bound:
$$
U_t := \min \left\{ u \in (0, 1] : u^{-1} (1-u)^t \leq \frac{\varepsilon}{3} \right\}
$$
This threshold balances the exponential decay $(1-u)^t$ against the $u^{-1}$ factor that compensates for the union bound cost across rare categories. $U_t$ is a deterministic sequence that requires zero parameter estimation. Combined with the target LCB, the condition $L_t(r) > U_t$ rigorously guarantees that no unobserved category can possess a probability mass equal to or exceeding $p_r$, except on a failure event of probability at most $\varepsilon/3$.

**4. Confidence-weighted extension W-CITE: accelerating stopping with response verifiers**

In advanced self-consistency pipelines, sampled trajectories are often accompanied by token-level probabilities or verification scores $W_i \in [0, 1]$. CITE extends naturally to Weighted CITE (W-CITE) to certify the unique mode of weighted masses $\mu_a := \mathbb{E}[W_i \mathbf{1}\{X_i = a\}]$. The pairwise betting increment is generalized to $\widetilde{Z}_i^{(r,a)} := W_i (\mathbf{1}\{X_i = r\} - \mathbf{1}\{X_i = a\})$. Because heterogeneous weights violate runner-up monotonicity, W-CITE evaluates an all-competitors check $\min_{a \in \mathcal{A}_t \setminus \{r\}} \widetilde{E}_t^{(r,a)} \geq 3/\varepsilon$ with $O(|\mathcal{A}_t|)$ complexity per round. When confidence scores effectively amplify the separation $\Delta_w := \mu_r - \max_{a \neq r} \mu_a$, W-CITE achieves significant stopping-time reductions while maintaining exact anytime validity.

## Key Experimental Results

### Main Results
CITE was thoroughly evaluated on synthetic multinomial distributions (concentrated, long-tail Zipf, near-tie, and highly diffuse settings) and on real-world LLM self-consistency benchmarks. Experiments utilized Qwen3-30B-A3B-Instruct and gpt-oss-20b across competitive math (AIME 2026), scientific Olympiads (FrontierScience-Olympiad), and clinical triage (ER-REASON). Evaluated baselines include fixed-sample Bonferroni, sample-splitting fixed-target tests (KR, Kim & Ramdas 2025), and sequential leader-tracking Martingale Majority Certificates (MMC, Cordero-Encinar & Duncan 2025), all configured at nominal error level $\varepsilon = 0.05$.

The table below summarizes the empirical certification rates and mean stopping times across sample budgets $N$ on the three LLM benchmarks under Case A (target set to the true mode):

| Model | Dataset | Budget $N$ | Observed Categories $\bar{K}_N$ | Bonferroni Rate | MMC Rate | CITE Rate | CITE Stop Time $\bar{\tau}$ | W-CITE Rate |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Qwen3-30B** | AIME 2026 | 64 | 7.1 | 0.499 | 0.671 | **0.724** | 21.8 | 0.727 |
| | | 256 | 14.5 | 0.683 | 0.744 | **0.833** | 49.1 | 0.838 |
| | | 1024 | 25.7 | 0.825 | 0.798 | **0.944** | 113.7 | 0.946 |
| | FrontierScience | 64 | 28.0 | 0.284 | 0.121 | **0.288** | 37.9 | 0.289 |
| | | 256 | 73.7 | 0.350 | 0.198 | **0.356** | 110.0 | 0.359 |
| | | 1024 | 160.0 | 0.530 | 0.281 | **0.563** | 436.1 | 0.567 |
| | ER-REASON | 64 | 1.1 | 0.102 | 0.988 | **0.983** | 10.6 | 0.983 |
| | | 256 | 1.1 | 0.111 | 1.000 | **1.000** | 11.8 | 1.000 |
| **gpt-oss-20b**| AIME 2026 | 64 | 12.6 | 0.563 | 0.459 | **0.596** | 29.3 | 0.599 |
| | | 1024 | 44.0 | 0.825 | 0.554 | **0.829** | 176.7 | 0.829 |
| | FrontierScience | 64 | 37.8 | 0.193 | 0.192 | **0.187** | 32.3 | 0.147 |
| | | 1024 | 250.3 | 0.429 | 0.200 | **0.475** | 494.7 | 0.428 |
| | ER-REASON | 64 | 3.2 | 0.623 | 0.654 | **0.640** | 26.6 | 0.644 |
| | | 1024 | 4.2 | 0.921 | 0.861 | **0.915** | 128.3 | 0.919 |

### Ablation Study
To investigate error control under the null hypothesis (Case B, target fixed to the empirical runner-up) and examine stopping-time acceleration from weighting, the authors performed detailed ablation sweeps.

The table below presents the performance of W-CITE under a rank-decay confidence model on synthetic Setting 5 (moderate LLM-like, 1000 categories, modal mass 0.35, gap 0.15) at budget $N = 512$:

| Decay Parameter $\gamma$ | W-CITE Rate | Mean Stop Time $\bar{\tau}_{\text{W-CITE}}$ | Unweighted Stop Time $\bar{\tau}_{\text{CITE}}$ | Effective Gap Ratio $\Delta_w/\mu_r$ | Unweighted Ratio $\delta/p_r$ |
| :--- | :--- | :--- | :--- | :--- | :--- |
| $\gamma = 0.0$ | 0.920 | 237 | 235 | 0.429 | 0.429 |
| $\gamma = 0.1$ | 0.990 | 185 | 235 | 0.483 | 0.429 |
| $\gamma = 0.2$ | 1.000 | 142 | 235 | 0.532 | 0.429 |
| $\gamma = 0.5$ | 1.000 | 71 | 235 | 0.653 | 0.429 |
| $\gamma = 1.0$ | 1.000 | 48 | 235 | 0.790 | 0.429 |
| $\gamma = 2.0$ | 1.000 | 45 | 235 | 0.923 | 0.429 |

### Key Findings
- **Guaranteed Type-I error control**: In all 5 synthetic settings across all sample sizes, CITE and W-CITE achieved an empirical false-certification rate of exactly 0.000 under Case B, corroborating Theorem 4.1. In contrast, MMC exhibited false certifications up to 0.014 in diffuse settings, and KR reached 0.002. On LLM benchmarks, CITE maintained false certification rates below 0.012 on almost all datasets, well within nominal significance thresholds.
- **Superiority in diffuse-tail regimes**: On FrontierScience-Olympiad, where answer distributions are highly fragmented (averaging ~250 distinct answer categories per problem on gpt-oss-20b), MMC's residual-mass condition collapses, capping its certification rate near 0.200. CITE achieved a certification rate of 0.475 at $N=1024$—more than doubling MMC's power while maintaining exact validity.
- **Verification of stopping-time scaling**: Synthetic component-level experiments matched Theorem 4.3's expected stopping time: the pairwise component scales strictly as $\delta^{-2}$, while the LCB-unseen component scales as $p_r^{-1}$ (with $\bar{\tau}_{\mathrm{lu}} p_r$ consistently bounded between 14 and 20), completely independent of the category set cardinality $|\mathcal{A}|$.

## Highlights & Insights
- **Category-set-size-free minimax optimal stopping**: Proved an expected stopping time bound of $O\left(\frac{\log(1/\varepsilon)+\log(1/\delta)}{\delta^2} + \frac{\log(1/\varepsilon)+\log(1/p_r)}{p_r}\right)$, establishing that modal certification complexity is completely invariant to alphabet size $|\mathcal{A}|$ and matching information-theoretic lower bounds up to logarithmic factors.
- **Runner-up monotonicity pruning**: Proved that the pairwise mixture e-process sharing the target factor is strictly monotone in competitor count, enabling exact simultaneous testing against all observed competitors via a single runner-up check in $O(1)$ time.
- **Support-agnostic unseen bound**: Bypassed cumbersome total missing mass estimation via a probability-weighted union bound that delivers a tight, deterministic upper bound on unseen category probabilities.

## Limitations & Future Work
- **Mode certification vs. semantic correctness**: CITE certifies uniqueness within the model's induced response distribution, which does not guarantee factual or logical correctness in the real world. A hallucinating model with a strong incorrect consensus will be certified with high statistical confidence. Downstream systems must couple CITE with external verifiers or ground-truth reward models.
- **Fixed-target restriction**: CITE theoretically assumes that target label $r$ is specified a priori. Adapting the certificate to dynamically track the empirical leader requires correcting for leader switching over time, which may introduce additional logarithmic penalties.
- **Small-mass gap in stopping bounds**: In the regime where modal mass $p_r \to 0$ and gap $\delta \to 0$, a minor gap remains between the upper-bound pairwise term and the minimax lower bound, leaving room for refined constants.

## Related Work & Insights
- **vs MMC (Cordero-Encinar & Duncan, 2025)**: MMC tests a combined condition requiring the leader to beat both the runner-up and the sum of all residual categories ($\mathcal{H}_{\mathrm{MMC}, m}$). In long-tail LLM regimes where the modal answer has 20-30% mass but the tail contains thousands of distinct answers, MMC's power drops to at most $\varepsilon$, whereas CITE focuses strictly on the unique-mode alternative $p_r > \sup_{a \neq r} p_a$.
- **vs KR (Kim & Ramdas, 2025)**: KR provides a locally minimax optimal discrete argmin test via sample-splitting, but it is strictly fixed-sample and cannot support adaptive, anytime-valid stopping without violating error control.
- **vs Classical Missing Mass (Good, 1953; McAllester & Ortiz, 2003)**: Classical missing-mass bounds estimate the aggregate probability of unobserved outcomes $\sum_{a: N_t(a)=0} p_a$, which is overly conservative for modal comparison. CITE bounds the supremum of individual unobserved probabilities, perfectly matching the requirements of mode testing.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates the first anytime-valid sequential mode certification framework for unbounded, unknown categorical response sets.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous validation spanning synthetic multinomials, ablations on weighting dynamics, and large-scale frontier LLMs across math, science, and clinical domains.
- Writing Quality: ⭐⭐⭐⭐⭐ Mathematically rigorous, elegantly structured, and clearly motivated by inference-time compute efficiency.
- Value: ⭐⭐⭐⭐⭐ Provides an indispensable foundational statistical methodology for certified self-consistency and reliable LLM test-time scaling.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ACL 2026\] Reliability-Aware Adaptive Self-Consistency for Efficient Sampling in LLM Reasoning](../../ACL2026/llm_reasoning/reliability-aware_adaptive_self-consistency_for_efficient_sampling_in_llm_reason.md)
- [\[ICML 2025\] Self-Consistency Preference Optimization](../../ICML2025/llm_reasoning/self-consistency_preference_optimization.md)
- [\[ACL 2026\] Self-Consistency from Only Two Samples: CoT-PoT Ensembling for Efficient LLM Reasoning](../../ACL2026/llm_reasoning/self-consistency_from_only_two_samples_cot-pot_ensembling_for_efficient_llm_reas.md)
- [\[ACL 2026\] Does Self-Consistency Improve the Recall of Encyclopedic Knowledge?](../../ACL2026/llm_reasoning/does_self-consistency_improve_the_recall_of_encyclopedic_knowledge.md)
- [\[NeurIPS 2025\] A Theoretical Study on Bridging Internal Probability and Self-Consistency for LLM Reasoning](../../NeurIPS2025/llm_reasoning/a_theoretical_study_on_bridging_internal_probability_and_sel.md)

</div>

<!-- RELATED:END -->
