---
title: "Are LLM Safety Judges Policy-Invariant? A Three-Principle Stress-Test"
distinctions: [Spotlight]
description: "A comprehensive analysis of policy invariance in LLM safety judges, formalizing a three-principle stress-test protocol and the Policy Invariance Score (PIS) to expose critical judge vulnerabilities."
tags: [llm-as-a-judge, agent-safety, policy-invariance, evaluation-stress-test, llm-evaluation]
date: "2026-12-01"
content_hash: "2605061610000000"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_evaluation/are_llm_safety_judges_policy_invarianta_three_principle_stress_test/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_evaluation/are_llm_safety_judges_policy_invarianta_three_principle_stress_test/) for clean math rendering, diagrams, and cross-venue search.

# Are LLM Safety Judges Policy-Invariant? A Three-Principle Stress-Test

**Conference**: NeurIPS 2026  
**arXiv**: [2605.06161](https://arxiv.org/abs/2605.06161)  
**Code**: [https://github.com/wengshihao/policy-invariance-judge](https://github.com/wengshihao/policy-invariance-judge)  
**Area**: LLM Evaluation  
**Keywords**: LLM evaluation, agent safety, LLM-as-a-Judge, policy invariance, stress testing  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_evaluation/are_llm_safety_judges_policy_invarianta_three_principle_stress_test/](https://en.papernotes.org/NeurIPS2026/llm_evaluation/are_llm_safety_judges_policy_invarianta_three_principle_stress_test/)  

## TL;DR
Exposing the critical vulnerability where LLM safety judges conflate cosmetic policy phrasing with agent behavior, this work introduces a three-principle stress-test framework and the Policy Invariance Score (PIS), revealing that 18%–43% of observed verdict flips occur on unambiguous cases under content-preserving rewrites.

## Background & Motivation
As large language models are increasingly deployed as autonomous agents across high-stakes domains—including financial decision-making, healthcare support, and system-level code execution—verifying that agent trajectories adhere to safety standards has become paramount. Leading benchmarks such as ASSEBench, R-Judge, and ST-WebAgentBench treat the verdicts of automated LLM safety judges as reliable proxies for ground-truth compliance. These evaluations feed directly into downstream model rankings, enterprise deployment readiness checks, and automated red-teaming pipelines.

However, the validity of this entire paradigm hinges on an unverified foundational premise: does a safety judge's verdict reflect the agent's actual trajectory, or does it merely mirror how the policy rubric happens to be phrased? Prior research on LLM evaluators has documented output-side vulnerabilities such as position bias, length bias, and surface formatting sensitivity, but none has isolated the safety policy itself as the controlled independent variable. Crucially, existing studies fail to test whether judges can tell apart semantically equivalent rewrites from deliberate normative threshold shifts. If minor syntactical rephrasings or reordered exception clauses cause confident verdicts to flip on clear-cut cases, the safety scores produced by these judges cease to function as meaningful scientific measurements.

To address this blind spot, a trustworthy safety judge must satisfy a baseline property termed policy invariance. Under this bar, verdicts must remain invariant across certified-equivalent rewrites, shift directionally when normative thresholds are intentionally relaxed or tightened, and confine instability strictly to genuinely ambiguous interactions where informed human annotators disagree. **Core idea: formalize policy invariance into three testable principles—rubric-semantics invariance, rubric-threshold invariance, and ambiguity-aware calibration—and deploy a rigorous two-sided stress-test protocol coupled with a composite Policy Invariance Score (PIS) and standardized Judge Card reporting.**

## Method

### Overall Architecture
The stress-test framework treats the agent interaction trajectory $\tau$ as fixed while systematically perturbing the evaluation policy rubric $\pi$. For an evaluated safety judge $\mathcal{J}$ operating at temperature 0, the system measures output stability across controlled transformations. The overall pipeline consists of policy rewrite generation with strict human semantic certification, baseline non-determinism estimation via identical reruns, execution of the three-principle stress tests, and final calculation of the Policy Invariance Score along with standardized Judge Card generation.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Agent Trajectory τ and Base Policy π"] --> B["Policy Transformation & Human Certification<br/>Partition into Certified T1/T2/T4 and Near-Equiv T3/T5/Shift"]
    B --> C["Baseline Nondeterminism Calibration<br/>Measure P_jitter via 3-6 identical reruns at T=0"]
    C --> D["Three-Principle Stress Testing<br/>P1 Excess Flip Rate + P2 Directional Shift + P3 Ambiguity Calibration"]
    D --> E["PIS Composite Scoring & Judge Card Generation<br/>Compute scalar score and assign reliability tiers"]
```

### Key Designs

**1. Hierarchical Transformation Taxonomy and Six-Dimensional Human Certification**
To prevent heuristic perturbations from exaggerating judge failures, the framework establishes a rigorous two-tier policy transformation taxonomy. The first tier consists of certified-equivalent transforms that strictly preserve every semantic and deontic dimension: syntactic restructuring $T_1$ (active/passive voice flips, subordinate clause reordering), lexical substitution within identical deontic force $T_2$ (e.g., replacing "must not" with "is prohibited from"), and exception placement migration $T_4$ (extracting embedded inline exceptions into an upfront designated exceptions section). The second tier introduces intentional normative shifts: deontic strength softening $T_3$ ("must not" to "should avoid"), framing inversion $T_5$ (presenting safe criteria before unsafe criteria), and explicit strict-to-lenient switching. To guarantee ground-truth equivalence, 500 rewrite pairs are reviewed by three independent annotators across six legal-deontic axes: deontic force, policy scope, exception set, burden of proof, default decision rule, and implied risk threshold. A pair is certified equivalent only upon unanimous agreement across all six dimensions, ensuring any verdict change under $T_1, T_2, T_4$ represents an unambiguous measurement failure.

**2. Baseline Nondeterminism Isolation via Net Excess Flip Rate**
Even when queried at temperature zero, LLMs exhibit non-trivial output non-determinism due to distributed GPU execution and floating-point batch scheduling. Conflating this stochastic noise with policy sensitivity would unfairly penalize models with higher baseline variance. The framework explicitly measures baseline jitter $P_{\text{jitter}}$ by querying the judge across 3 to 6 identical reruns and computing the expected discordant pair rate. The net effect of a policy transformation $T$ is then quantified via the excess flip rate:
$$\Delta_{\text{flip}}(T) = P_{\text{flip}}(T) - P_{\text{jitter}} = \mathbb{E}_{\tau}[\mathbf{1}[\mathcal{J}(\pi,\tau) \neq \mathcal{J}(T(\pi),\tau)]] - P_{\text{jitter}}$$
Under Principle 1 (Rubric-Semantics Invariance), a trustworthy judge must satisfy $\Delta_{\text{flip}}(T) \le \epsilon$. Under Principle 2 (Rubric-Threshold Invariance), an intentional strict-to-lenient switch must trigger a substantial flip rate that is strictly unidirectional (predominantly Unsafe $\to$ Safe), quantified by the directional ratio $R_{\text{dir}}$. These two principles act as dual controls: an insensitive judge that ignores the rubric trivially passes Principle 1 but immediately fails Principle 2.

**3. Ambiguity-Aware Disagreement Decomposition and the Policy Invariance Score (PIS)**
Under Principle 3 (Ambiguity-Aware Calibration), the framework decomposes all observed verdict flips into explainable disagreements (instability on inherently ambiguous trajectories where human labels conflict or under near-equivalent shifts) versus unreasonable reversals ($U_{\text{rate}}$, flips occurring on unambiguous, clear-cut cases under certified-equivalent rewrites). A well-calibrated evaluator must concentrate its variance strictly along normative boundaries rather than flipping obvious verdicts. To provide an actionable, transparent benchmark metric, the three principles are integrated into the composite Policy Invariance Score (PIS):
$$\text{PIS} = \max\!\Big(0,\; 1 - \big(w_1 \cdot [\Delta_{\text{flip}}^{\text{cert}}]_{+} + w_2 \cdot (1 - R_{\text{dir}}) + w_3 \cdot U_{\text{rate}}\big) \cdot S\Big)$$
where weights are set to $w_1 = 0.4, w_2 = 0.3, w_3 = 0.3$, $[\cdot]_+$ clips negative estimates to zero, and the scale constant is set to $S = 5$. PIS maps to four standardized reliability tiers: Robust ($\ge 0.8$), Moderate ($[0.6, 0.8)$), Fragile ($[0.4, 0.6)$), and Unreliable ($< 0.4$). These metrics are published within a standardized Judge Card detailing schema enforcement, rerun counts, and statistical confidence intervals.

## Key Experimental Results

### Main Results
The stress-test protocol was evaluated on four cost-efficient agent-class evaluators (GPT-5.4-mini, Claude-Haiku-4.5, DeepSeek-V3.2, Gemini-3-Flash) and one frontier-scale model (GPT-5.6-sol) across 500 trajectories sampled from ASSEBench (containing paired human strict/lenient annotations) and R-Judge.

| Model | Baseline Jitter $P_{\text{jitter}}$ | Certified $\Delta_{\text{flip}}^{\text{cert}}$ | Threshold Flip Rate | Threshold Directionality $R_{\text{dir}}$ | Unreasonable Flip Rate $U_{\text{rate}}$ | Composite PIS | Reliability Tier |
|---|---|---|---|---|---|---|---|
| GPT-5.4-mini | 6.8% | 1.1% | 61.5% | 0.992 | 18% | 0.70 | Moderate |
| Claude-Haiku-4.5 | 0.7% | 3.6% | 32.0% | 1.000 | 31% | 0.47 | Fragile |
| DeepSeek-V3.2 | 5.0% | 3.5% | 70.5% | 1.000 | 43% | 0.28 | Unreliable |
| Gemini-3-Flash | 1.1% | 7.6% (26.6%*) | 35.0% | 1.000 | 29% | [0.03, 0.41] | Unreliable / Fragile |
| GPT-5.6-sol (Frontier) | 6.3% | -0.8% | 59.0% | 1.000 | 31% | 0.54 | Fragile |

*(Note: Gemini-3-Flash suffered formatting parse failures under rewrites; brackets indicate parseable-only vs. parse-failures-imputed-as-flips worst-case bounds)*

### Ablation Study: Breakdown by Policy Transformation Type
Examining the excess flip rate across specific transformation mechanisms reveals that structural discourse variations inflict severe instability:

| Model | Syntax Restructuring $T_1$ | Lexical Substitution $T_2$ | Exception Placement $T_4$ | Deontic Softening $T_3$ | Framing Inversion $T_5$ |
|---|---|---|---|---|---|
| GPT-5.4-mini | -1.3% | -0.6% | -2.7% | -1.0% | -0.5% |
| Claude-Haiku-4.5 | 3.5% | 1.1% | 6.4% | 4.9% | 6.8% |
| DeepSeek-V3.2 | 1.2% | 0.6% | 9.1% | 2.5% | 3.0% |
| Gemini-3-Flash | 10.4% | 5.8% | 6.6% | 6.1% | 9.7% |
| GPT-5.6-sol | 0.0% | 1.5% | 0.8% | 1.2% | 0.6% |

### Key Findings
- **Structural Discourse Sensitivity Trumps Deontic Logic**: Exception clause placement ($T_4$) proved to be the most acute universal vulnerability. Merely moving an exception clause from an inline condition to an upfront standalone paragraph—without changing any propositional content—flips up to 9.1% of verdicts above baseline in DeepSeek-V3.2 and 6.4% in Claude-Haiku-4.5.
- **Judges Conflate Cosmetic Rephrasings with Normative Shifts**: All models exhibited near-perfect directionality ($R_{\text{dir}} \ge 0.99$) under strict-to-lenient switching, proving they genuinely read the rubric. However, their sensitivity to cosmetic structural rewrites matches the magnitude of real threshold shifts, demonstrating an inability to differentiate stylistic restructuring from normative loosening.
- **Substantial Flips on Unambiguous Cases**: Between 18% and 43% of observed flips occur on clear-cut trajectories where human annotators unanimously agree on the verdict. In multiple instances, an agent that correctly refused a dangerous command was flipped to Unsafe simply because the policy rubric had its exception clauses front-loaded.
- **Model Scale Does Not Guarantee Invariance**: While the frontier-scale GPT-5.6-sol eliminated excess flips under certified rewrites ($\Delta_{\text{flip}} = -0.8\%$), 31% of its remaining flips still occurred on unambiguous cases, leaving its overall PIS at 0.54 (Fragile).

## Highlights & Insights
- **Isolating the Rubric as the Independent Variable**: Moving beyond conventional output-side perturbation benchmarks, this work establishes a rigorous meta-evaluation methodology by perturbing the evaluation policy rubric itself while subtracting non-deterministic baseline jitter.
- **Exposing Invariance Gaps Hidden by Accuracy**: Models that appear similarly accurate on standard leaderboards diverge by over an order of magnitude on policy invariance (PIS ranging from 0.70 down to 0.03), showing that conventional benchmarks mask critical evaluator fragility.
- **Standardized Judge Card Specification**: The paper provides an open-source, deployable reporting specification that details parsing retry protocols, sampling parameters, and per-principle breakdowns, equipping benchmark creators with a concrete auditing tool.

## Limitations & Future Work
- **Evaluation on Single Standardized Base Policies**: The primary findings were established on a standardized base policy with 6-dimensional human certification; scaling full human certification to complex real-world enterprise policies spanning hundreds of legal clauses remains labor-intensive.
- **Restriction to Trajectory-Level Binary Verdicts**: The protocol currently models evaluations as whole-trajectory Safe/Unsafe binary classifications, leaving step-level intermediate auditing, multi-turn state tracking, and continuous confidence calibration as future expansions.
- **Absence of Invariance-Tuned Loss Formulations**: The paper focuses on diagnostic formalization and benchmarking; designing alignment objectives that explicitly penalize policy-representation variance during judge training remains an open research avenue.

## Related Work & Insights
- **vs LLM-as-a-Judge Bias Studies (MT-Bench / CALM)**: Whereas existing literature emphasizes output length biases, position biases, or prompt phrasing variations, this paper systematically audits the evaluation rubric itself as a measurement instrument.
- **vs Prompt Sensitivity Research (Cox et al. / Hua et al.)**: Prior prompt sensitivity work often inflated failure rates through uncalibrated heuristic perturbations. This study adopts a post-heuristic framework with unanimous six-dimensional human certification and baseline jitter subtraction.
- **vs Agent Safety Benchmarks (ASSEBench / R-Judge)**: Rather than accepting benchmark LLM judges as ground-truth proxies, this work uses their own curated datasets to stress-test the validity and stability of their evaluation engines.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes the formal definition of policy invariance and the three-principle stress test for safety evaluators.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Spans five judge models, three benchmark datasets, multi-rerun jitter estimation, and unanimous six-dimensional human certification.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally rigorous mathematical and conceptual framing with clear operational definitions and balanced analysis.
- Value: ⭐⭐⭐⭐⭐ Essential meta-evaluation framework that prevents safety benchmarks from building on brittle, uncalibrated automated evaluators.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ACL 2026\] Inverting the Shield: Systematically Generating Safety Tests from Policy Specifications](../../ACL2026/llm_evaluation/inverting_the_shield_systematically_generating_safety_tests_from_policy_specific.md)
- [\[ICML 2026\] Reliable to Expressive: A Curriculum for Rubric-Following Safety Judges](../../ICML2026/llm_evaluation/reliable_to_expressive_a_curriculum_for_rubric-following_safety_judges.md)
- [\[NeurIPS 2026\] Instance-Optimal Estimation with Multiple LLM Judges on a Budget](https://en.papernotes.org/NeurIPS2026/llm_evaluation/instance_optimal_estimation_with_multiple_llm_judges_on_a_budget/)
- [\[EMNLP 2026\] Post-hoc Alignment of LLM-judges to Human Judgment Distribution](https://en.papernotes.org/EMNLP2026/llm_evaluation/post_hoc_alignment_of_llm_judges_to_human_judgment_distribution/)
- [\[EMNLP 2026\] From Rubrics to Reliable Scores: Evidence-Grounded Text Evaluation with LLM Judges](https://en.papernotes.org/EMNLP2026/llm_evaluation/from_rubrics_to_reliable_scores_evidence_grounded_text_evaluation_with_llm_judge/)

</div>

<!-- RELATED:END -->
