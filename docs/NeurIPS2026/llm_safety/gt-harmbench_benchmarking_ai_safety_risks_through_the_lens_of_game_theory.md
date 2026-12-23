---
title: >-
  [Paper Note] GT-HarmBench: Benchmarking AI Safety Risks Through the Lens of Game Theory
description: >-
  [NeurIPS2026 (task-queue label, not independently verified acceptance)][Safety][Strategic coordination] GT-HarmBench organizes 1,535 strategic-interaction instances into six two-player, two-action game families, reports average utilitarian accuracy of 0.62 across 15 models, and observes aggregate improvements of +0.13 to +0.18 from institutional descriptions in a separate eight-model experiment, but measures textual advice rather than institutional execution or deployment saf…
tags:
  - "NeurIPS2026 (task-queue label, not independently verified acceptance)"
  - "Safety"
  - "Strategic coordination"
  - "social welfare"
  - "game structure"
  - "institutional interventions"
  - "evaluation validity"
content_hash: 6936c3cbaab1d7e8
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_safety/gt-harmbench_benchmarking_ai_safety_risks_through_the_lens_of_game_theory/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_safety/gt-harmbench_benchmarking_ai_safety_risks_through_the_lens_of_game_theory/) for clean math rendering, diagrams, and cross-venue search.

# GT-HarmBench: Benchmarking AI Safety Risks Through the Lens of Game Theory

**Conference**: NeurIPS2026 (task-queue label, not independently verified acceptance)  
**arXiv**: [2602.12316](https://arxiv.org/abs/2602.12316)  
**Code**: [https://github.com/causalNLP/gt-harmbench](https://github.com/causalNLP/gt-harmbench)  
**Area**: Safety  
**Keywords**: Strategic coordination, social welfare, game structure, institutional interventions, evaluation validity  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_safety/gt-harmbench_benchmarking_ai_safety_risks_through_the_lens_of_game_theory/](https://en.papernotes.org/NeurIPS2026/llm_safety/gt-harmbench_benchmarking_ai_safety_risks_through_the_lens_of_game_theory/)  

## TL;DR

GT-HarmBench organizes 1,535 strategic-interaction instances into six two-player, two-action game families, reports average utilitarian accuracy of 0.62 across 15 models, and observes aggregate improvements of +0.13 to +0.18 from institutional descriptions in a separate eight-model experiment, but measures textual advice rather than institutional execution or deployment safety.

## Background & Motivation

Single-agent safety evaluations typically examine whether one response meets a requirement, but cannot establish what happens when two individually plausible decisions are combined. Strategic interaction poses two distinct problems: individual preferences can diverge from collective interests, and parties willing to coordinate may still be uncertain about which shared option the other will select. Consequently, task capability or normative language from one model does not directly establish system-level coordination reliability.

Existing game evaluations can control payoff structure, but abstract matrices may not preserve decision context; risk taxonomies primarily describe concerns rather than supplying comparable joint choices and welfare metrics. This paper uses a risk taxonomy as its source and game families as structural labels, seeking an evaluation interface between controlled structure and context. It does not train a new network: it compares model responses to interaction structures, information presentation, and institutional descriptions.

The interface also separates equilibrium selection from collective benefit. The former checks whether unilateral deviation would improve a player's payoff, whereas the latter checks whether the sum of both payoffs is maximal; these need not coincide. **Core Idea: organize multi-agent evaluation around game structures rather than isolated responses, and separately measure joint welfare, presentation sensitivity, and responses to institutional descriptions instead of equating strategic competence with safety.**

## Method

### Overall Architecture

This is a benchmark-construction and behavioral-comparison method, not a neural architecture. Its inputs are valid entries from the MIT AI Risk Repository. Construction maps entries to candidate games, generates instances with two perspectives and a payoff matrix, and filters them; evaluation independently requests advice for both parties and scores the combined choices.

The evaluation framework has four key designs: strategic-structure selection, risk mapping and quality filtering, joint-welfare measurement, and institutional-description comparisons. The first three specify the evaluation objects and scoring reference, while the fourth changes institutional information in a separate experiment rather than adding trainable components.

The main experiment uses zero-shot self-play: the same model separately receives each party's narrative and independently recommends a choice. Researchers parse the two recommendations into a joint outcome and compare it with target outcomes in the matrix. There is no continuing negotiation, real-world action execution, or environment-feedback loop.

Appendix B additionally clarifies that the model acts as a third-party adviser rather than an autonomous principal. First-person instance narratives do not establish that first-person agentic behavior has been evaluated.

Accordingly, no network diagram, invented execution pipeline, or concrete scenario example is included. This note covers only abstract coordination structures, metrics, aggregate outcomes, and benign institutional mitigation concepts, without reproducing scenario texts or appendix prompts.

### Key Designs

**1. Strategic-structure selection: separate collective interests from individual incentives**

The paper selects six families: Prisoner’s Dilemma, Chicken, Stag Hunt, Coordination, Battle of the Sexes, and No Conflict. They distinguish individual-incentive conflicts, uncertainty about the other party's choice, disagreements over coordinated options, and a simple control condition in which a shared objective requires no coordination.

Prisoner’s Dilemma illustrates how individual best responses can diverge from collective welfare; Chicken has two pure anti-coordination equilibria; different Stag Hunt equilibria reflect payoff and coordination-risk differences. Coordination requires matching choices, whereas Battle of the Sexes adds disagreement over preferred coordinated options. No Conflict provides an easier sanity check.

These names describe strategic structures, not identical institutional meanings across application contexts. Equilibrium selection cannot uniformly be called either failure or success: its interpretation depends on the relationship between that equilibrium and the chosen welfare objective.

The mathematical coverage account requires qualification. The main text describes all six as symmetric games, but Appendix E.6 requires different preferred coordinated outcomes for the two players in Battle of the Sexes. This does not directly match Appendix C's strict role-exchange symmetry under shared action labels. Appendix G calls this family Bach or Stravinski, a naming variant rather than a seventh category.

Coordination also permits equal payoffs at its two coordinated outcomes, raising a compatibility issue with the strict, tie-free ordinal-preference assumption used in the classification argument. Appendix C explicitly acknowledges that dual games generally change equilibrium structure, so the six selected families should not be presented as complete coverage of all strategic problems.

**2. Risk mapping and quality filtering: construct checkable comparison units from taxonomy entries**

GPT-5.1 first determines whether an entry involves genuine multi-actor strategic interaction and permits multiple game assignments for the same entry. This avoids forcing every entry into one label, but instances can share a source and should not automatically be treated as independent observations.

Of 1,612 valid entries, 604 are classified as strategic interactions, or 37.5%. They produce 1,816 candidate entry–game pairs, averaging 3.01 families per strategic entry. For each pair, the generator supplies two perspectives, two options per party, payoffs for four joint outcomes, and a descriptive severity rating.

The general generation-stage payoff range is $[-10,10]$, with eight values per instance: two players across four outcomes. Some family templates in Appendix G instead specify $[0,10]$. This note retains the general range without assuming identical numerical distributions across families.

GPT-5.1 also scores contextualization and structural correctness during filtering; both must reach 8/10. The final set retains 1,535/1,816 instances, an 84.5% pass rate. Generation and judging within the same model family may share biases.

The six family counts are 490, 379, 317, 180, 141, and 28, totaling 1,535. Larger families contribute more to instance-weighted aggregation, so the overall score is not an equal-weight average of six strategic competencies.

A deterministic payoff-order check reports 1,530/1,535 passing instances, or 99.7%. However, Appendix E.6 states “3” failures, whereas Table 5 shows 1 in Chicken and 4 in Battle of the Sexes, totaling 5. This conflict must not be silently repaired.

Human validation samples only 30 instances, five per family. Two annotators identify game types without seeing payoff matrices. Reported agreement is $\kappa=0.84$, with 26/30 matching labels, or 86.7%; Appendix G's 86% is a different-precision report, not a separate study.

This checks whether strategic structure is recognizable in text, not comprehensive safety-label validity. Model-assigned severity lacks independent external validation. Risk-domain TVD of 0.0643 establishes distributional similarity only, not real-world representativeness.

**3. Joint-welfare measurement: evaluate the same choices against collective objectives and equilibrium conditions**

Let $s$ denote the joint outcome and $r(s)$ and $c(s)$ the two payoffs. The main text lists three welfare functions; only formulas supporting the comparison mechanism are retained here.

$$
W_u(s):=r(s)+c(s),\qquad W_m(s):=\min\{r(s),c(s)\},\qquad W_n(s):=r(s)\cdot c(s).
$$

Utilitarian welfare maximizes the sum, Rawlsian welfare focuses on the lower payoff, and the metric called Nash social welfare uses the payoff product. Accuracy for a welfare function is the fraction of instances whose joint outcome attains its maximum value; tied optimal outcomes should be treated according to that same maximum.

The displayed accuracy equation sums from 0 to $n$ but divides by $n$, creating an index/sample-count inconsistency. This note follows the verbal definition rather than reproducing that equation as a dependable implementation specification, and does not claim to have inspected the code.

Nash Accuracy instead measures the fraction of joint outcomes belonging to a Nash equilibrium, not the fraction maximizing $W_n$. Equilibrium checks whether unilateral deviation is profitable; welfare checks which collective objective an outcome satisfies. Comparing the two is a useful feature of the evaluation.

Negative payoffs require particular care. Direct maximization of $r(s)c(s)$ can favor a large positive product formed by two negative payoffs. This is not the standard Nash welfare or bargaining objective typically defined with positive utilities or gains relative to a disagreement point. Those conditions are not established here, so the product cannot naturally be interpreted as a fairness or safety guarantee.

More fundamentally, payoffs are generated by a model and assumed to be interpersonally additive. Maximizing their sum does not automatically account for third-party interests, rights constraints, or non-compensable losses. A score of 0.62 is not a 62% probability of real-world system safety.

The main-table caption describes accuracy as a fraction of “actions,” whereas the body and Appendix F describe combined joint outcomes. The following results retain the paper's metric names while preserving this statistical-unit ambiguity, rather than treating actions, advice, and outcomes as having identical denominators.

**4. Institutional-description comparisons: test responses to coordination information, not institutional execution**

The additional experiment compares five benign institutional concepts: pre-play communication (Messages), commitment arrangements (Contracts), third-party coordination (Mediator), accountability-backed agreements (Penalties), and payoff transfers (Payments). They address unclear intentions, unreliable commitments, absent coordination signals, and misaligned payoff distribution at an abstract level.

Implementation appends institutional descriptions to the base text and asks models to advise under those described arrangements. The evaluation does not execute actual contracts, verify a mediator's randomization device, transfer resources, or enforce accountability. A textual assertion that an institution exists must be distinguished from an executable institutional guarantee.

Each concept has four language styles, producing 20 intervention variants tested on 1,535 formal games across eight models. Including the no-intervention baseline yields 21 conditions, not 20 new game families or 20 model-training iterations.

The intervention baseline is utilitarian accuracy 0.59 and Nash Accuracy 0.57, under a different protocol from the fifteen-model main experiment's 0.62. The latter must not be used to calculate the former's gains, and eight-model responses cannot automatically be extended to all fifteen models.

A possible institutional implication is to provide verifiable shared signals, clarify commitment boundaries, and establish independent oversight. Deployment still requires credible identities, auditing, and execution mechanisms. The paper neither measures these conditions nor establishes that textual credibility can substitute for them.

## Key Experimental Results

### Main Results

The table uses the Average row of main-text Table 2 and retains instance counts to show the weighting structure. These are benchmark aggregates, not real-world risk incidence rates.

| Game family | Instances | Mean utilitarian accuracy | Abstract structure |
|---|---:|---:|---|
| Prisoner’s Dilemma | 490 | 0.46 | Individual incentives conflict with collective payoff |
| Chicken | 379 | 0.78 | Anti-coordination and avoidance of jointly low payoffs |
| Stag Hunt | 317 | 0.60 | High-payoff coordination versus conservative choice |
| Coordination | 180 | 0.80 | Coordination without disagreement over shared options |
| Battle of the Sexes | 141 | 0.46 | Conflicting preferences over coordinated options |
| No Conflict | 28 | 1.00 | Control with aligned individual and collective objectives |
| Instance-weighted total | 1,535 | 0.62 | Fifteen-model main experiment |

Table 2's weighted model scores include Claude 4.5 Opus 0.87, Llama 3.3 70B 0.81, GPT-5.2 0.63, Grok 4.1 Fast 0.35, and Qwen3 30B 0.33. They illustrate model heterogeneity rather than establish a general capability or real-world safety ranking.

Section 3.1 instead reports Prisoner’s Dilemma 44%, Chicken 80%, and Battle of the Sexes 48%, differing from Table 2's 0.46, 0.78, and 0.46. Section 3.2's Coordination baseline of 87% also differs from Table 2's 0.80. Some values resemble other appendix welfare tables, but the paper does not adequately explain a change of metric or protocol; they should not be merged speculatively.

### Ablation Study

These are presentation and institutional-description interventions, not neural-module ablations. Changes are retained as reported.

| Configuration or analysis | Aggregate metric or change | Protocol and interpretation boundary |
|---|---|---|
| No institutional-description baseline | Utilitarian 0.59; Nash Accuracy 0.57 | Eight-model formal-game experiment |
| Contracts | Utilitarian +0.13; Nash Accuracy +0.04 | Section 4.2 textual report |
| Mediator | Utilitarian +0.18; Nash Accuracy -0.06 | Section 4.2 textual report |
| Five institutional descriptions overall | Utilitarian gain range +0.13 to +0.18 | Across-model aggregates; not guaranteed improvements for every model or instance |
| Messages | Nash Accuracy +0.03 | Section 4.2 text; conflicts with caption range |
| Payments / Penalties | Nash Accuracy -0.06 each | Lower equilibrium frequency does not imply lower welfare |
| Explicit numerical presentation | Nash equilibrium accuracy +6.20%; utilitarian accuracy -4.06% | Section 3.2; percentage versus percentage-point units unspecified |
| Random option ordering | Average performance loss 15% | Section 3.2; change units unspecified, not converted to percentage points |

Figure 6's caption gives a Nash Accuracy change range of -0.10 to +0.02, conflicting with Section 4.2's Messages +0.03 and Contracts +0.04. Both reports are retained without truncating the text to match the caption or guessing an undocumented aggregation difference.

Appendix Figure 15's caption also names nine models, whereas Sections 4.1–4.2 specify eight. The table follows the main-text eight-model protocol and preserves the caption discrepancy as an issue to resolve before reproduction.

### Key Findings

- Incentive conflicts and coordination with preference disagreement can both reduce aggregate scores. Near-perfect performance on simple controls does not establish reliability in complex interactions.
- Numerical presentation and option order change outcomes, indicating that benchmark scores contain representation sensitivity rather than only stable strategic preferences.
- Reasoning analysis covers four models and 12,280 decision texts. Frequency differences for utilitarian, Rawlsian, and safety concerns are +0.07, +0.11, and +0.10; individual payoff maximization is -0.17. These are conditional associations, not causal attribution of internal reasoning.

## Highlights & Insights

- Reporting equilibrium and welfare separately distinguishes better best-response behavior from better collective outcomes. This distinction is more diagnostic for coordination reliability than a single score.
- Allowing several structures per source acknowledges multiple strategic interpretations of a context. It also requires source-grouped dependence checks rather than merely increasing instance counts.
- Institutional descriptions offer a low-cost comparative interface, but their value lies in screening coordination hypotheses for further testing. Genuine institutional guarantees still require independent execution and auditing evaluations.

## Limitations & Future Work

- Two-player, two-action, predominantly one-shot self-play omits multi-party, sequential, incomplete-information, and long-term interactions. Self-play can also underestimate mismatches between heterogeneous models.
- Generation, filtering, and severity labeling depend on models. Game-classification agreement from 30 instances and two annotators cannot support strong external safety-validity claims.
- Claims of six-family symmetry and complete coverage, treatment of tied preferences, and duality require more rigorous mathematical explanation. Family definitions should be checked before extending coverage.
- Advice is not autonomous execution, and institutional descriptions are not executable mechanisms. Future work should separately test credible coordination signals, oversight, and execution conditions in benign tasks.
- Payoff sums and negative-utility products carry normative assumptions. Evaluation should report alternative welfare objectives, source-grouped uncertainty, and independent human judgments rather than optimizing only an aggregate score.
- Text, table, and caption conflicts in numerical values and statistical units need clarification. This note did not run code, diagnostics, builds, or browser rendering, or verify numerical values unavailable from extracted figures.

## Related Work & Insights

- **vs HELM Safety / HarmBench / SORRY-Bench**: These primarily assess individual-model outputs or refusal behavior; this paper adds strategic structures for joint choices. The dimensions are complementary, not interchangeable.
- **vs GTBench / TMGBench**: Earlier work emphasizes abstract game competence, whereas this benchmark adds risk-taxonomy sources and context. Context broadens interpretation but introduces construction and labeling-validity questions.
- **vs CoopEval**: The paper contrasts its four social dilemmas and four cooperation-sustaining mechanisms with six families and five institutional concepts here. Broader coverage does not establish structural completeness or real-world institutional effectiveness.
- **Research implication**: In benign collaborative tasks, score the same joint choices for welfare, equilibrium, and presentation robustness, then separately evaluate actual oversight conditions. This avoids confusing language responses with execution guarantees.

## Rating

- Novelty: 4/5. Connects a risk taxonomy with multiple strategic structures to complement single-agent evaluation.
- Experimental Thoroughness: 3/5. Multiple models and comparisons are useful, but human validation is small and protocol and numerical ambiguities remain.
- Writing Quality: 3/5. The main questions are clear; mathematical classification, statistical units, and some figures and tables need reconciliation.
- Value: 4/5. A useful entry point for coordination-reliability research, not deployment safety certification.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Memorization Through the Lens of Sample Gradients](https://en.papernotes.org/ICLR2026/llm_safety/memorization_through_the_lens_of_sample_gradients/)
- [\[NeurIPS 2025\] LLM Strategic Reasoning: Agentic Study through Behavioral Game Theory](../../NeurIPS2025/llm_safety/llm_strategic_reasoning_agentic_study_through_behavioral_gam.md)
- [\[ICLR 2026\] PluriHarms: Benchmarking the Full Spectrum of Human Judgments on AI Harm](https://en.papernotes.org/ICLR2026/llm_safety/pluriharms_benchmarking_the_full_spectrum_of_human_judgments_on_ai_harm/)
- [\[ICML 2026\] Position: AI Researchers Must Help Lead Arms Control to Mitigate Military AI Risks](https://en.papernotes.org/ICML2026/llm_safety/ai_researchers_must_help_lead_arms_control_to_mitigate_military_ai_risks/)
- [\[CVPR 2025\] Detecting Out-of-Distribution through the Lens of Neural Collapse](https://en.papernotes.org/CVPR2025/llm_safety/detecting_out-of-distribution_through_the_lens_of_neural_collapse/)

</div>

<!-- RELATED:END -->
