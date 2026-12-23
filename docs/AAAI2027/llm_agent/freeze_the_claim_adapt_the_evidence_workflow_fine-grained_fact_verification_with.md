---
title: >-
  [Paper Note] Freeze the Claim, Adapt the Evidence Workflow: Fine-Grained Fact Verification with Multi-Agent Systems
description: >-
  [AAAI2027][LLM Agent][Fact Verification] DyVerif freezes multi-agent verification targets while adapting evidence workflows; matched comparisons show accuracy gains of 1.6–3.2 percentage points from freezing.
tags:
  - AAAI2027
  - LLM Agent
  - Fact Verification
  - Target Drift
  - Evidence Certificates
date: 2026-12-10
content_hash: 396d3ea716143d31
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/llm_agent/freeze_the_claim_adapt_the_evidence_workflow_fine-grained_fact_verification_with/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/llm_agent/freeze_the_claim_adapt_the_evidence_workflow_fine-grained_fact_verification_with/) for clean math rendering, diagrams, and cross-venue search.

# Freeze the Claim, Adapt the Evidence Workflow: Fine-Grained Fact Verification with Multi-Agent Systems

**Conference**: AAAI2027 (acceptance author-reported, not independently verified)  
**arXiv**: [2612.09804](https://arxiv.org/abs/2612.09804)  
**Area**: LLM Agent  
**Keywords**: multi-agent systems, fact verification, verification-target drift, evidence certificates, adaptive routing  
**Web**: [https://en.papernotes.org/AAAI2027/llm_agent/freeze_the_claim_adapt_the_evidence_workflow_fine-grained_fact_verification_with/](https://en.papernotes.org/AAAI2027/llm_agent/freeze_the_claim_adapt_the_evidence_workflow_fine-grained_fact_verification_with/)  

## TL;DR

DyVerif uses multi-agent consensus to construct and freeze verification targets, then adapts search and review to gaps in the evidence; switching to the frozen policy alone raises accuracy by 1.6–3.2 percentage points in matched comparisons across three datasets.

## Background & Motivation

Fact verification often breaks a composite claim into propositions that can be checked separately. FActScore illustrates the value of atomic units, while ProgramFC decomposes complex claims into executable reasoning steps. But rewriting a statement to make it easier to search can change what must be verified: replacing “the combined total for two locations crossed a threshold by a given date” with “one location later reported a large number” may simplify retrieval without answering the original question.

The paper distinguishes two failure points. Omitting a qualifier during decomposition is an initial representation error; removing or replacing it after accepting the target is verification-target drift. Other errors leave the target intact. For instance, counting several reports derived from the same source as independent corroboration is an evidence-processing error. A final label alone rarely distinguishes these cases.

**Core idea: Make the proposition and its qualifiers read-only, so agents can adapt queries, sources, and review steps to gaps in the evidence without changing the proposition itself.**

## Method

### Overall Architecture

The input is a claim and optional metadata. Constrained Consensus produces read-only atoms and representation weights. Each atom enters Guarded Evidence Orchestration, which switches among operators according to the evolving evidence state. Certification and Scoring turns the terminal evidence into atom-level certificates and scores, then aggregates them into a claim score and dataset label, retaining evidence and traces for review.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Claim and metadata"] --> B["Constrained Consensus"]
    B -->|Frozen atoms and weights| C["Guarded Evidence<br/>Orchestration"]
    C -->|Evidence state update| C
    C -->|Stopping condition met| D["Certification and Scoring"]
    D --> E["Label, evidence, and trace"]
```

### Key Designs

**1. Constrained Consensus: Agree on the target before locking it**

Different models independently propose canonical atoms and search-oriented renderings rather than rewriting one another’s output. A canonical atom records its subject, relation, object, time, place, and qualifiers such as quantity, polarity, modality, and comparison, plus attribution and atom type. An atom should express one proposition, follow from the original claim, be intelligible without omitted context, and retain the original scope. The atoms together must cover all truth conditions of the claim. The canonical atom defines what must be verified; search wording can expand an acronym or reformat a date only if every field is preserved. Otherwise the system keeps the canonical wording.

Consensus merges only proposals with equivalent truth conditions. A final judge removes duplicates and checks coverage of the original claim. An atom’s weight combines a fixed floor of $0.15$ with the share of reliability contributed by experts in the cluster; the denominator is the sum of all experts’ audit pass rates on the training partition, not the number of experts in that cluster. This keeps valid minority proposals from receiving zero weight. The weight reflects confidence in the representation, not the probability that the proposition is true. Once accepted, both the atom and its weight are frozen and a content hash is recorded. Locking preserves what was written but cannot repair omissions made during decomposition.

**2. Guarded Evidence Orchestration: Change the evidence path, not the atom**

Each atom has persistent state for source policy, queries, passages, provenance, evidence judgments, conflicts, certificate fields, remaining budget, and action history. Deterministic guards first rule out actions that would alter the target, violate source policy, exceed the budget, or produce an illegal state transition. A model-based router then selects an operator using certificate completion, missing qualifier coverage, new evidence, and unresolved conflicts; the supplement specifies preferring fewer calls in a tie. Parallel results join at a barrier. Outputs pass schema, scope, provenance, and budget checks before deduplication, merging into writable state, and checkpointing. Invalid outputs lead to bounded retries or fallback within the admissible set; checkpoint recovery never unlocks the atom.

The six operators are not a six-step sequence. Classify-and-Act selects an evidence strategy based on atom type; Fan-out-and-Synthesize seeks evidence in parallel from independent source families and merges it; Generate-and-Filter diversifies search wording and removes redundant or misaligned results; Adversarial Verification looks for counterevidence and audits scope; Tournament compares competing evidence packets; Loop-Until-Done revisits unresolved objectives until certification, novelty saturation, exhaustion of admissible sources, or budget exhaustion. The default per-atom limits are 6 rounds, 32 agent calls, 16 search calls, and 24 retained evidence items. Parallel calls count separately. These are inference-time budgets, not training steps.

**3. Certification and Scoring: Check alignment before aggregating labels**

An evidence record stores source family, publication time, query, cited span, stance, judgment confidence, and field alignment. The supplement requires full alignment on every required field for a record to enter scoring. These fields include proposition alignment for subject, relation, and object, plus all applicable qualifiers. Misaligned evidence remains in the trace, and neither topical relevance nor source authority can compensate for a missing qualifier. Pages from the same publisher or upstream report share a source family; only the item with the largest product of evidence weight and judgment confidence is retained per family, so republication does not count as independent support.

The supplement treats a record as credible when its confidence and absolute stance are both at least $0.5$. A stance-resolved certificate requires at least two source families on the same side and no credible evidence on the other side. Aligned credible evidence on both sides that cannot be reconciled yields a conflict-bearing certificate. Otherwise the atom is Unverifiable. The atom score is a weighted average over stances using source authority, primary-source directness, temporal validity, minimum field alignment, and judgment confidence. Let $v_i$ be the signed atom score, $w_i$ the representation weight, $\gamma_i$ the evidential confidence, and $g_i$ equal 1 for the first two certificate types and 0 otherwise. Equation (4) combines them into a claim score:

$$
z_c=\frac{\sum_i w_i[g_i\gamma_i v_i-(1-g_i)\beta\gamma_i]}{\sum_i w_i+\delta},\qquad s_c=50(1+z_c).
$$

Here $\beta=0.5$ and $\delta=10^{-8}$. Evidential confidence is bounded by normalized independent evidence mass and the weakest required-field coverage; in a conflict it is also bounded by the weaker of the supporting and refuting masses. An unverifiable atom is not taken as direct counterevidence, but incurs an unresolved penalty scaled by evidential confidence. Label mappings are calibrated on training partitions and then fixed. Snopes and LIAR-Plus use monotone intervals. AVeriTeC first checks for any unverifiable required atom, then checks for conflict, and only then uses $s_c=50$ as the boundary between support and refutation, with 50 counted as support. A conflict need not be compressed into a binary judgment.

### A Worked Example

Figure 1 checks whether the combined death toll from the February 2023 earthquakes in Türkiye and Syria exceeded 50,000 by March 6, 2023. Consensus locks the event, combined geographic scope, strict threshold, and cutoff. Changing the date’s search format does not move the cutoff, and a query cannot substitute either country for the combined total.

The planner searches in parallel for a dated combined total, country-level counts aligned to the same period, and later revisions. Filtering rejects post-cutoff updates, single-country figures submitted as sufficient support, and derivative copies of upstream reports. Verification then checks for double counting, coverage of both countries, and evidence that the threshold was actually crossed. The trace in the paper ends with a supporting certificate covering all 4 qualifiers. This is the paper’s reported verification result, not an independent confirmation of the toll by this note.

## Key Experimental Results

### Main Results

Snopes, LIAR-Plus, and AVeriTeC contain 10,044, 12,836, and 4,568 claims, respectively. Accessible evidence is fixed before prediction: Snopes applies publication cutoffs, LIAR-Plus uses a frozen web snapshot without verdict pages, and AVeriTeC uses a corrected, temporally filtered evidence store. Accuracy (ACC) counts examples equally, whereas macro-F1 weights labels equally. Joint Verdict–Evidence (JVE) is the percentage of claims meeting both conditions: the prediction and reference label map to the same stance family, and the Hungarian one-to-one token-matching score between predicted and reference evidence is strictly above $0.25$, after normalization by the size of the larger evidence set. The official AVeriTeC Score (AVS) jointly assesses verdicts and question–answer evidence, so its absolute values are not directly comparable with JVE.

The numbers below come from Table 2. Fixed Agent DAG shares models, representations, components, and budget caps with Strong. It runs one classify–retrieve–filter–verify pass per atom and cannot return to retrieval based on evidence. It is the fully matched structural control, not an external state-of-the-art baseline.

| Dataset | Metric order | DyVerif-Strong (%) | Fixed Agent DAG (%) | Gain (percentage points) |
|---|---|---|---|---|
| Snopes | ACC / macro-F1 / JVE | 45.21 / 41.36 / 43.02 | 41.02 / 39.56 / 37.12 | +4.19 / +1.80 / +5.90 |
| LIAR-Plus | ACC / macro-F1 / JVE | 41.12 / 38.04 / 36.31 | 39.11 / 35.28 / 32.41 | +2.01 / +2.76 / +3.90 |
| AVeriTeC | ACC / macro-F1 / AVS | 68.41 / 59.34 / 60.57 | 61.84 / 56.78 / 60.08 | +6.57 / +2.56 / +0.49 |

### Ablation Study

The following Table 3 variants are reported only on Snopes. Changes are relative to DyVerif-Strong and should not be extrapolated directly to the other datasets.

| Config | ACC change (percentage points) | JVE change (percentage points) | Note |
|---|---:|---:|---|
| Single decomposer | -4.15 | -7.24 | No multi-expert consensus |
| Uniform atom weights | -2.63 | -4.37 | No representation-reliability weights |
| Categorical aggregation | -4.28 | -6.05 | No continuous score aggregation |
| Rule-only planner | -2.41 | -5.12 | No model-based routing |
| w/o Fan-out-and-Synthesize | -3.26 | -7.48 | No parallel synthesis across independent sources |
| w/o Loop-Until-Done | -3.51 | -8.14 | No operator for revisiting unresolved objectives |

### Key Findings

- Target-fidelity audit (Table 1): two annotators independently assessed 300 stratified claims, with a third adjudicating disagreements. Qualifier recall detects missing qualifiers, claim coverage detects entire propositions that are missing, and drift compares the proposition reconstructed at termination with the accepted atom. Consensus raises qualifier recall from 82.6% to 94.0% and claim coverage from 86.9% to 96.2%. With mutable targets, 14.8% of single-expert targets and 9.6% of consensus targets drift; both frozen variants register 0.0%. Consensus plus freezing still gives 94.7% end-to-end fidelity, not 100%.
- Matched effect of freezing (Table 4): with decomposition and execution settings held fixed, freezing improves both accuracy and evidence-aware metrics across all three datasets, with larger gains under single-expert decomposition. With a single expert, ACC rises by 2.5–3.2 percentage points and JVE or AVS by 3.0–4.4 points; with consensus, the corresponding gains are 1.6–2.1 and 2.0–2.9 points.
- Budgets and modules affect metrics differently: the largest ACC loss in Table 3 comes from categorical aggregation; the largest JVE loss comes from removing Loop-Until-Done. In Figure 3, raising Snopes’ agent/search cap from 32/16 to 48/24 adds only 0.2 and 0.3 percentage points to ACC and JVE, respectively, while mean agent calls rise from 11.8 to 12.6. This is evidence of diminishing returns on that dataset, not a universal budget rule.

## Highlights & Insights

- The system can tolerate unsuccessful searches without letting them redefine success. Separating the canonical atom from its search wording makes it possible to review the deletion of a qualifier differently from a faithful paraphrase.
- The certificate distinguishes insufficient evidence from comparable but mutually conflicting evidence. Keeping rejected records in the trace makes it easier to locate errors in target definition, evidence alignment, or judgments of source independence.
- A similar interface could verify documents with time boundaries by freezing effective date, version, and scope while allowing queries and sources to change. Inadequate retrieval can then be reported as a missing requirement rather than resolved by accepting a clause valid on a different date.

## Limitations & Future Work

- Freezing prevents later edits to accepted fields; it does not ensure complete decomposition or correct evidence judgments. If a qualifier was initially omitted, locking the flawed representation can prevent downstream correction. Re-examining the original wording should be a separate, auditable step rather than an implicit target edit during evidence gathering.
- Results depend on predefined evidence access and source-family grouping. Where independent credible sources are scarce, the two-source requirement may produce more Unverifiable outcomes. Future work could measure source-family assignment errors and stratify certificate coverage and accuracy by source scarcity.
- Only Fixed Agent DAG fully matches Strong’s models and caps, and equal caps do not imply equal realized costs. Comparisons at equal realized call counts, latency, or cost could report coverage by label and budget rather than judging efficiency at one budget setting.

## Related Work & Insights

- **vs ProgramFC**: ProgramFC decomposes complex claims into executable reasoning programs. DyVerif puts the proposition and the choice of action behind separate interfaces so it can return to retrieval without rewriting the proposition. This requires reviewing canonical atoms before execution.
- **vs DnDScore**: DnDScore shows that decomposition and contextualization can alter what is checked. DyVerif separates initial representation error from post-acceptance drift and uses matched experiments to test the latter independently.
- **vs ReAct**: ReAct interleaves reasoning and tool use. DyVerif adds read-only fields, evidence admission, and certificate-based stopping to iterative execution. The ReAct baseline does not fully match Strong’s models, so the performance difference cannot be attributed to these constraints alone.

## Rating

- Novelty: 4/5. The main contribution is an explicit runtime contract for target fidelity and a separate test of freezing, rather than the reuse of workflow operators.
- Experimental Thoroughness: 4/5. Three datasets, a fidelity audit, a matched structural control, and matched freezing experiments, with limited evidence on cost and source scarcity.
- Writing Quality: 4/5. A single example connects qualifiers, evidence paths, and certificates; the exact certificate rules require the supplement.
- Value: 4/5. Reusable interfaces and diagnostics for systems that must explain which proposition a verdict actually answers.
