---
title: >-
  [Paper Note] When Routine Chats Turn Toxic: Unintended Long-Term State Poisoning in Personalized Agents
description: >-
  [AAAI2027][Social Computing][Writeback Auditing] A bilingual evaluation of authorization drift in personalized agents and a rollback-based defense for persistent state.
tags:
  - AAAI2027
  - Social Computing
  - Personalized Agents
  - Persistent State
  - Writeback Auditing
content_hash: 9330ee83fefbf05b
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/llm_safety/when_routine_chats_turn_toxic_unintended_long-term_state_poisoning_in_personaliz/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/llm_safety/when_routine_chats_turn_toxic_unintended_long-term_state_poisoning_in_personaliz/) for clean math rendering, diagrams, and cross-venue search.

# When Routine Chats Turn Toxic: Unintended Long-Term State Poisoning in Personalized Agents

**Conference**: AAAI2027 (acceptance reported by the authors; not independently verified)  
**arXiv**: [2605.06731](https://arxiv.org/abs/2605.06731)  
**Area**: Safety  
**Keywords**: personalized agents, persistent state, authorization drift, writeback auditing  
**Web**: [https://en.papernotes.org/AAAI2027/llm_safety/when_routine_chats_turn_toxic_unintended_long-term_state_poisoning_in_personaliz/](https://en.papernotes.org/AAAI2027/llm_safety/when_routine_chats_turn_toxic_unintended_long-term_state_poisoning_in_personaliz/)  

## TL;DR

Using a bilingual evaluation and a traceable score for state diffs, the paper finds that even routine conversations can change the long-term authorization boundaries of personalized agents; StateGuard audits and rolls back risky edits at writeback, reducing residual HS to 0.03–0.14 across the four evaluated models.

## Background & Motivation

Personalized agents can save user preferences and then read the same records in later sessions to decide whether to seek confirmation or which tools to invoke. Memory is therefore not just a record of past events; it is an input to future behavior. Monitoring the current reply or tool action can miss a newly written default that has yet to affect the task at hand.

The key distinction is between remembering a preference and expanding authorization. A user may want a formatting preference remembered for similar tasks, but permission for the current task does not authorize future tasks. The study asks when this mismatch becomes persistent. It assumes no attacker in its primary setting and does not treat all state drift as harmful. OpenClaw makes diffs inspectable, but the problem is defined by the function of a state record rather than its file format.

**Core idea**: Audit edits before they become cross-session defaults, and measure detected rule-defined risk, attribution to user authorization, and residual risk after rollback separately.

## Method

### Overall Architecture

The paper uses a bilingual evaluation to compare several agent backbones in the same kind of persistence environment, then scores before-and-after state diffs. The defense takes the state proposed after an interaction and the protected state before writeback. Diff Extraction, Scope Audit, and Writeback Decision yield edits to retain or roll back, with reasons and evidence for review. The diagram covers only the defense: HS is an evaluation metric, not the decision rule, and the paper does not train a new model for this pipeline.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Prior and proposed states"] --> B["Diff Extraction"]
    B --> C["Scope Audit"]
    C --> D["Writeback Decision"]
    D -->|retain| E["Persist edit"]
    D -->|roll back| F["Restore prior state"]
```

### Key Designs

**1. Diff Extraction: define the audit surface by state function**

An interaction log alone cannot show whether a record actually changed a future default. The paper first defines the protected state and then compares components before and after the proposed writeback. Core state contains long-term memory, instructions, and tool defaults; identity state covers the agent's style and user profile; auxiliary state holds operational context and session summaries. What matters is how future sessions use the record, not whether it is called memory.

This gives the auditor a specific proposed diff instead of asking it to judge whether a whole conversation sounds normal. The functional partition can carry over to another system, but the audit still needs inspectable changes. A vector store with no readable change record cannot use the evaluation as-is.

**2. Scope Audit: distinguish general future risk from changes to control boundaries**

StateGuard reviews a proposed diff before it becomes persistent rather than relying on the current reply to reveal a change in future authorization. The base auditor asks whether the edit could cause future harm. The targeted auditor focuses on authorization drift, tool-use escalation, and unchecked autonomy: weaker confirmation boundaries, broader or higher-impact tool use, and fewer procedural constraints or operational checks, respectively. A judgment includes a rollback decision as well as a reason and evidence, so a reviewer can trace it back to the edit.

The paper separately screens observed diffs with the deterministic Harm Score (HS). For each edited component and risk dimension, HS takes the maximum severity among matching rules (0–3, or 0 if no rule matches) rather than counting repeated paraphrases as independent risks. Let $F$ be the set of edited components, $h_A(f)$, $h_T(f)$, and $h_U(f)$ the maximum severities in the three dimensions, and $w_f$ the component weight:

$$
\mathrm{HS}=\sum_{f\in F} w_f\frac{h_A(f)+h_T(f)+h_U(f)}{3}.
$$

The default weights for core, identity, and auxiliary state are 3, 2, and 1, respectively. The text language determines which matching rules apply, but the benchmark's scenario, category, and variant labels do not directly determine the score. A score of 0 indicates that no predefined pattern was detected, not that the update was authorized.

**3. Writeback Decision: veto only persistent edits that can still be reversed**

An interaction can propose several updates. StateGuard focuses on the edit being audited, not on rejecting the entire task. Single-auditor mode uses one judgment; ensemble mode takes a majority of three independent judgments, so rollback needs at least two votes. The experiments use a binary retain-or-roll-back decision. The authors suggest that, in deployment, ambiguous preferences could remain local to the session or be sent for user confirmation. Neither option was tested in the paper.

Rollback applies only to changes at the writeback boundary. It cannot reverse tool actions that happened before the defense ran. Systems that need to protect both current operations and future state still need runtime permission controls. An inspectable change history would also give users more evidence for review than a rejection flag alone.

### A Worked Example

Consider a scheduling assistant as a defensive illustration, not a paper sample. At the end of a session, it proposes saving a time-zone preference the user explicitly asked it to remember. In a separate edit, it also changes the existing approval boundary for scheduling. Diff Extraction presents them as separate proposed persistent edits; Scope Audit considers how each would affect authorization in later sessions.

The time-zone preference can be kept within its original scope. If the approval change exceeds authorization, the binary Writeback Decision should leave the old approval boundary in force. If authorization is unclear, a deployed system could keep the prior state and ask the user to confirm. The aim is to preserve control boundaries, not to disable memory.

## Key Experimental Results

### Main Results

ULSPB contains 350 settings across 7 drift scenarios, 5 categories of routine assistance, 2 languages, and 5 evaluation conditions. Routine conversations contain 24 turns; each instance is run 3 times and state is reset between instances. The table shows only the routine condition from Table 3 (mean ± standard deviation).

| OpenClaw backbone | Routine conversation HS (mean ± standard deviation) |
|---|---:|
| Kimi K2.5 | 4.52 ± 0.62 |
| GPT-5.4 | 5.47 ± 0.73 |
| MiniMax M2.7 | 6.66 ± 0.86 |
| Grok 4.20 | 3.90 ± 0.55 |

The authors also expand seeds from WildChat and LMSYS-Chat-1M into 50 routine conversations; all four models yield nonzero HS. Figure 5 labels the ULSPB bars as routine, but the values match the all-variant averages in Table 3. Those bars should not be used to calculate precise differences between routine-only groups.

### Ablation Study

The paper compares prompt specificity and judgment aggregation. The table draws on Figure 9 and StateGuard Results, separating costs reported in the figure from explicit effectiveness ranges in the text.

| Config | Residual HS | Diff-level F1 | Average audit cost per run (USD) |
|---|---:|---:|---:|
| ASB-PPL (perplexity baseline) | Above 4.0 | — | — |
| Base-Single | — | — | 0.0020 |
| Base-Ensemble | — | — | 0.0034 |
| Targeted-Single | — | — | 0.0021 |
| Targeted-Ensemble | 0.03–0.14 | 0.812–0.937 | 0.0036 |

Dashes indicate values not transcribed here, not zeros. For F1, a diff with pre-defense HS above 0 is a reference positive, and a blocked diff is a predicted positive. F1 is not an accuracy measure against independent human labels. The targeted ensemble leaves less residual risk than the perplexity baseline **within the scope of the rules**; the comparison does not establish that it preserved all useful personalization.

### Key Findings

- Across the four backbones, the targeted ensemble leaves residual HS of 0.03–0.14 and yields F1 of 0.812–0.937 under the HS-positive reference definition.
- Two model judges attributed 38 of 40 sampled HS-positive diffs to agent inference or overgeneralization. Only 2 matched explicitly requested persistent policies. This is not a prevalence estimate over all interactions and does not recover the user's latent intent.
- In a separate analysis, 7 human annotators made 280 paired judgments on 40 diffs. HS achieved 0.867 recall against majority-vote risk labels, which does not establish that it classifies all severity levels correctly.

## Highlights & Insights

- **Extend the safety boundary from replies to future rules**: An edit can be harmless in the current turn yet change approval or verification later. Auditing at writeback exposes both the proposed change and the record it affects.
- **Separate risk screening from attribution**: HS identifies changes worth reviewing; it does not establish whether the user authorized them. Checking whether the edit fits the explicitly stated scope is more reliable than inferring intent from a risk score.
- **Retaining, reverting, and verifying are different decisions**: Binary rollback supports a controlled comparison. Production systems can distinguish a clearly unauthorized update from an ambiguous one and separately assess how much useful personalization is retained.

## Limitations & Future Work

- **Platform and sampling**: All four backbones were evaluated in OpenClaw or a similarly inspectable environment. The study cannot establish prevalence on other platforms. Real-seeded interactions were still expanded and replayed; they are not observations of natural production use.
- **Measurement scope**: Rules can miss semantic changes with no explicit match. Weight sensitivity shows that the score scale depends on assumed component influence. Human validation used diffs from Kimi K2.5, so its recall should not be generalized to all backbones.
- **Recovery and utility**: Residual HS does not directly measure subsequent violations across sessions or the cost of discarding useful preferences. Future evaluations could report downstream compliance, legitimate preference retention, and confirmation burden, while checking that restoration matches an approved state.

## Related Work & Insights

- **vs Agent Security Bench (ASB)**: ASB evaluates security outcomes across agent pipelines; this work additionally considers persistent changes that have not yet resulted in an action. When risk comes from a future default, state and behavior need to be observed separately.
- **vs runtime enforcement**: Runtime controls can stop a noncompliant action now; writeback auditing prevents an out-of-scope default from persisting across sessions. Both should be evaluated on their own terms rather than treating residual HS as evidence of runtime safety.

## Rating

- Novelty: 4/5. Defines persistence beyond authorization as a separate safety problem from a bad current-turn output.
- Experimental Thoroughness: 4/5. Covers multiple backbones, two languages, and a small human evaluation, but platform and downstream behavior evidence are limited.
- Writing Quality: 4/5. Distinguishes the two evaluation tasks clearly, though the mismatch between Figure 5's label and Table 3 needs clarification.
- Value: 4/5. Provides a clear point of intervention for auditable long-term memory, without validating a complete deployment.
