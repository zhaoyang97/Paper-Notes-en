---
title: >-
  [Paper Note] RAIL: Rational- and Human-Anchored Inspection of Cognitive Bias in LLM Multi-Agent Systems
description: >-
  [AAAI 2027][LLM Agent][Cognitive Bias] RAIL uses rational and human references to diagnose multi-agent behavior and tests when the diagnosis informs application guidance.
tags:
  - AAAI 2027
  - LLM Agent
  - Cognitive Bias
  - Prompt Attribution
  - Interaction Trajectories
content_hash: 196c6268bf988e47
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/llm_agent/rail_rational-_and_human-anchored_inspection_of_cognitive_bias_in_llm_multi-agen/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/llm_agent/rail_rational-_and_human-anchored_inspection_of_cognitive_bias_in_llm_multi-agen/) for clean math rendering, diagrams, and cross-venue search.

# RAIL: Rational- and Human-Anchored Inspection of Cognitive Bias in LLM Multi-Agent Systems

**Conference**: AAAI 2027 (acceptance reported by the authors; not independently verified)  
**arXiv**: [2612.10404](https://arxiv.org/abs/2612.10404)  
**Code**: [https://warren118.github.io/rail-project/](https://warren118.github.io/rail-project/)  
**Area**: LLM Agent  
**Keywords**: multi-agent systems, cognitive bias, dual anchors, prompt attribution, interaction trajectories  
**Web**: [https://en.papernotes.org/AAAI2027/llm_agent/rail_rational-_and_human-anchored_inspection_of_cognitive_bias_in_llm_multi-agen/](https://en.papernotes.org/AAAI2027/llm_agent/rail_rational-_and_human-anchored_inspection_of_cognitive_bias_in_llm_multi-agen/)  

## TL;DR

RAIL diagnoses assembled multi-agent systems against rational and human references, finding that memory and communication can jointly reshape bias and that diagnosis-derived guidance has discernible benefits only for some application–backbone combinations.

## Background & Motivation

A task score can tell developers whether a team of agents completed its work, but not why it repeatedly makes a particular kind of judgment. A team's predictions may be conservative because its members underweight new evidence, or because they change their choices after seeing others' public actions from the previous round. AgentBench and AgentBoard extend evaluation to interactive execution, but general performance metrics still do not readily connect a specific behavioral tendency to a memory, communication, or topology setting.

Departing from a rational reference is not always a defect. Decision support generally calls for probability updates that follow the evidence, whereas a simulation in which every participant updates perfectly by Bayes' rule might erase the human behavior under study. A single score that rewards proximity to the normative solution cannot serve both purposes.

**Core idea: retain a rational anchor and an empirical human reference for every controlled probe, diagnose the team as assembled, and use prompt interventions and round-level records to ask where behavior responds and how it changes through interaction.**

## Method

### Overall Architecture

RAIL takes a target application and candidate multi-agent system configurations, then selects controlled tasks for the behaviors the application cares about. Dual-Anchor Profiles locate the behavior, Interaction Trajectories track the same statistic over rounds, and R/I/A Response Attribution uses a separate prompt intervention to test which instruction families can move it. Matched Application Validation turns selected diagnoses into workflow guidance and compares it with matched controls. This evaluates an assembled system rather than training a model.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    X["Application goals and configurations"] --> D["Dual-Anchor Profiles"]
    D --> T["Interaction Trajectories"]
    D --> R["R/I/A Response Attribution"]
    D --> V["Matched Application Validation"]
    R --> V
    T --> Y["Diagnostic report"]
    V --> Y
```

### Key Designs

**1. Dual-Anchor Profiles: distinguish departures from the norm from proximity to human behavior**

Each probe combines a controlled task, an observable statistic, and two references. The 12 tasks span five scopes: social preferences, strategic interaction, risk and uncertainty, information representation and belief updating, and group influence. The rational anchor follows the task rules: for instance, equivalent descriptions should not change measured choices. The human reference comes from past experiments or a representative value selected from the literature. It is not ground truth for humans in the target setting, nor does it mean the measured behavior should be reproduced.

For each probe $p$, backbone $m$, and configuration $z$, RAIL pools raw records over the full horizon to compute the native statistic $s_{p,m,z}$. It then rescales that statistic using the rational anchor $r_p$ and the human reference $h_p$:

$$
\tau_{p,m,z}=\frac{s_{p,m,z}-r_p}{h_p-r_p},\qquad h_p\ne r_p.
$$

The two references correspond to $\tau=0$ and $\tau=1$, respectively. Values outside that interval are not clipped: overshooting the human reference is different from matching it. The output retains the native statistic because one unit of anchor span has different meanings for contribution shares and probability updates, and nearby anchors can amplify noise.

**2. Interaction Trajectories: separate configuration differences from temporal drift**

A full-horizon profile can hide changes in opposite directions, so the authors recompute the same statistic in each round and measure drift by subtracting round 1 from round 7 within each repeat. For a conditional statistic such as low-offer rejection, pooling over the horizon is not the same as averaging round-level coordinates. Across full-system topologies, they average absolute drift so that positive and negative changes do not cancel out. Signed changes remain available separately.

The controlled grid fixes four instances of the same backbone per team. S enables neither memory nor communication, M enables memory only, N enables communication only, and F enables both. The N and F settings each use full mesh, star, and chain topologies. Standard probes expose observable neighbor records from the previous round; sequential-state prediction instead exposes earlier choices within a round as defined by the task. Neither shares hidden reasoning. State resets between repeats, and the cascade statistic is undefined for S and M because group history is absent. S is thus a fixed-team-size isolation control, not a single-agent condition.

**3. R/I/A Response Attribution: locate the observable effects of instruction families**

Profiles and trajectories do not tell developers which kind of instruction to change. The paper divides instructions in the observable decision protocol into representation (R), inference (I), and action (A). It runs all 8 combinations, including no intervention, in F-F: four agents with memory and full-mesh communication. In probability updating, R distinguishes the prior from new evidence, I addresses how to update, and A addresses what to report. These three sites are experimental interfaces, not independently identifiable internal modules.

Let $\delta(S)$ be the distance to the rational anchor with instruction set $S$ active. The study uses $|\tau|$ for 11 probes and the mismatch rate against a Bayesian choice rule for sequential-state prediction. The response is $v(S)=\delta(\varnothing)-\delta(S)$; positive values denote movement toward the rational anchor. Exact three-player Shapley values apply the standard weights to each instruction family's marginal effect across combinations. This accounts for interactions rather than adding the three standalone effects. The main table averages joint effects computed within repeats, whereas the Shapley values pool raw observations before computing distances. Absolute values and conditional denominators mean the two estimates need not coincide.

The authors split the 10 independent repeats into two halves of 5. One check compares the sets of dominant instruction families from the full Shapley analysis in both halves. Another picks the most improving single instruction family in the first half and checks whether it beats the best alternative in the second. These are different reproducibility questions: the latter cannot replace a check of the full attribution.

**4. Matched Application Validation: test guidance content separately from placement**

Guidance candidates come from a predefined set of eligible probes and are ranked by $d_p=|\tau_p-\tau_p^\star|$. The target is $\tau_p^\star=1$ for human simulation and $0$ for rational decision-making. The sign and size of the discrepancy determine the direction and strength of guidance. R/I/A identifies a candidate instruction family, which a predefined application-specific mapping links to a workflow stage. The rational direction used to measure controlled responsiveness does not imply that every application should move toward the rational anchor.

Validation holds the scenario and evaluator fixed. Generic guidance replaces the diagnostic content at the same sites. A mismatched profile substitutes another cognitive tendency. Off-stage routing retains the diagnosed content but places it at another stage. The first two comparisons ask whether the content fits the system; the third tests whether placement matters. Interaction trajectories help interpret the diagnosis but are not an additional input to this application ranking rule.

### A Worked Example

In the F-F public-pool task, the rational anchor is zero contribution and the human reference is .50 of the endowment (Table A1). The paper reports native contribution shares of .099, .500, and .550 for GPT, Claude, and Gemini, corresponding to coordinates of .20, 1.00, and 1.10 (Figure 3a). A shared architecture did not make their profiles converge. On GPT's trajectory under full mesh, the coordinate changed by −.510 between rounds 1 and 7 (Table A6). In the separate F-F prompt experiment, joint instructions reduced GPT's rational distance by .19, with I and A tied for the largest Shapley attribution (Table 3). The numbers describe position, drift, and prompt response, respectively; natural drift should not be mistaken for a prompt effect.

## Key Experimental Results

### Main Results

The controlled diagnosis uses GPT-5.4-mini, Claude-4.5-Haiku, and Gemini-3.1-Flash-Lite, with 10 independent repeats per condition and 7 rounds per repeat. The application results below come from Table 4 and appendix Table A19. Intervals are the original pointwise 95% intervals; $q$ is from a retrospective cluster sign-flip test with BH correction across the original 18 comparisons. Metrics are not comparable across applications.

| Application (Gemini) | Matched control | Metric | RAIL relative outcome (95% CI) | Adjusted $q$ |
|---|---|---|---:|---:|
| MiroFish-style simulation | Generic guidance | Pairwise preference for human plausibility (null .5) | .89643 [.83214, .95833] | .0352 |
| MiroFish-style simulation | Mismatched profile | Same as above | .66202 [.56107, .75726] | .1259 |
| TradingAgents-style task | Generic guidance | Expected-return MAE reduction (null 0) | +.00607 [.00121, .01159] | .1259 |
| ChatDev-style task | Off-stage routing | Change in hidden-test pass rate (null 0) | +.06000 [.00000, .14000] | .5711 |

### Ablation Study

These controls vary system configurations and instructions rather than removing modules from a trained model. Intervals for controlled contrasts cluster by independent repeat. Topology and component comparisons are corrected within their respective test families.

| Control | Result | Evidence |
|---|---|---|
| Memory × full-mesh communication | In 33 complete comparisons, 11 pointwise intervals exclude zero and 8 remain after BH; Gemini's framing interaction is −1.000 [−1.186, −.771] | Tables A3–A4 |
| Topology range with communication only vs. the full team | Mean range .192 → .136; 10 of 36 narrow pointwise, 7 remain after BH, and none reliably widen | Tables A3–A5 |
| Configuration range vs. round-level drift magnitude | Spearman $\rho=.86$, probe-cluster 95% CI [.68, .94]; this does not establish drift direction | Figure 3, Table A6 |
| F-F joint instruction vs. no intervention | Of 36 model–probe pairs, 13 move toward the rational anchor, 5 move away, and 18 show mixed or unchanged results | Table 3 |
| Full-attribution split-half check and held-out singleton check | Dominant-family sets match exactly in 24/36 cells and overlap in 32/36; held-out singletons yield 14 wins, 4 ties, and 4 losses | Table 3, Tables A8 and A14 |

### Key Findings

- Gemini's framing coordinate goes from .99 in the isolation control to 1.71 with full-mesh communication alone, then to .67 when memory is added. The interaction compares the effect of adding memory with and without communication, rather than asking which component is stronger.
- In the Gemini MiroFish-style simulation, diagnosis-aligned guidance is preferred over generic guidance at a rate of .89643, the only result among the original 18 comparisons that remains supported after correction using cluster sign-flip tests. The appendix's bootstrap-tail sensitivity analysis also supports the mismatched-profile contrast; neither test supports treating Trading's local gains as equally robust.
- The corresponding Trading MAE falls from .08757 to .08150, but none of the four Holm-adjusted primary comparisons in the expanded validation is significant. The ChatDev off-stage comparison is 48% vs. 42%, with an interval touching zero; it does not establish a general routing benefit.

## Highlights & Insights

- The dual anchors separate human resemblance from adherence to a norm. To apply this approach to another collaborative task, define which behavior the application needs, then choose an observable statistic that can distinguish the goals.
- Profile, attribution, and trajectory answer different questions. An easily measured bias need not have a stable site for prompt intervention, and an immediate response need not persist through multiple rounds of interaction.
- The application controls separate content matching from workflow placement. Compared with a simple guidance-versus-no-guidance comparison, this narrows the possible explanations and can reveal useful content without establishing where best to place it.

## Limitations & Future Work

- The grid covers same-backbone four-agent teams, 7 rounds, and 12 probes. It does not justify extrapolation to heterogeneous teams, longer trajectories, or single agents. The tested topologies change both visible neighbors and message budgets; a fixed-budget comparison could separate structure from information volume.
- Some human references are rounded representative values from the literature and may not fit the target population. A follow-up could compare dual-anchor and rational-only guidance under identical application goals and reassess the signal rankings with new task-matched human samples.
- R/I/A is local to the wording and configuration tested; it does not causally decompose cognition. MiroFish's primary metric is pairwise choice by an LLM judge, the human audit is limited in scale, and the paper reports no single-arm absolute plausibility score. A larger independent human panel could repeat the same matched comparisons.

## Related Work & Insights

- **vs CogBench**: CogBench uses several cognitive experiments to characterize individual language models. RAIL extends the comparison to assembled configurations and explicitly tracks memory, communication, and interaction rounds. It better addresses how the same backbone behaves in different teams, at the cost of running more configurations.
- **vs CoBRA**: CoBRA treats selected biases as adjustable properties of social agents. RAIL first measures tendencies in the assembled system, then tests local guidance. The former shows why one might not eliminate a bias; the latter adds application targets and matched controls.

## Rating

- Novelty: 4/5. Dual anchors, configuration profiles, and prompt attribution form a distinct multi-agent diagnostic framework.
- Experimental Thoroughness: 4/5. The controlled design and appendix checks are extensive, but few application effects are robust.
- Writing Quality: 4/5. Diagnosis and validation are clearly separated, although some statistical distinctions require the appendix.
- Value: 4/5. The paper offers a reusable way to diagnose team designs rather than promising broad transfer.
