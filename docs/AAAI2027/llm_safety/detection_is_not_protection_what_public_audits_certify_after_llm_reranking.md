---
title: >-
  [Paper Note] Detection Is Not Protection: What Public Audits Certify After LLM Reranking
description: >-
  [AAAI2027 (acceptance self-reported by the authors; not independently verified)][Safety][LLM reranking] The paper computes the lowest correctness that a passing record can certify on fixed candidate pools, then distinguishes the uncertainties that pooled records, post-commitment challenges, and direct objective evidence can each rule out.
tags:
  - "AAAI2027 (acceptance self-reported by the authors; not independently verified)"
  - "Safety"
  - "LLM reranking"
  - "public auditing"
  - "partial identification"
  - "correctness floor"
  - "batch commitment"
content_hash: 9f50a67a644912e9
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/llm_safety/detection_is_not_protection_what_public_audits_certify_after_llm_reranking/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/llm_safety/detection_is_not_protection_what_public_audits_certify_after_llm_reranking/) for clean math rendering, diagrams, and cross-venue search.

# Detection Is Not Protection: What Public Audits Certify After LLM Reranking

**Conference**: AAAI2027 (acceptance self-reported by the authors; not independently verified)  
**arXiv**: [2612.11532](https://arxiv.org/abs/2612.11532)  
**Area**: Safety  
**Keywords**: LLM reranking, public auditing, partial identification, correctness floor, batch commitment  
**Web**: [https://en.papernotes.org/AAAI2027/llm_safety/detection_is_not_protection_what_public_audits_certify_after_llm_reranking/](https://en.papernotes.org/AAAI2027/llm_safety/detection_is_not_protection_what_public_audits_certify_after_llm_reranking/)  

## TL;DR

The paper computes the lowest correctness that a passing record can certify on fixed candidate pools, then distinguishes the uncertainties that pooled records, post-commitment challenges, and direct objective evidence can each rule out.

## Background & Motivation

A large language model (LLM) can generate multiple answers before a reward model or verifier chooses one. Public audits often receive only pooled proxy features from the served answers, without access to unselected candidates or individual answer keys. Detecting a departure from reference statistics is then a different task from establishing that a passing system is sufficiently correct. Detection compares observable statistics; protection asks which correctness levels those statistics fail to exclude.

Even a well-calibrated candidate-level score is calibrated on a distribution that need not coincide with the served distribution after selection. The reference matters as well: matching random service and matching reward-based selection can identify different correctness intervals on the very same pool. Treating nominal reference coverage as a correctness guarantee for any passing system conflates statistical validity for the reference with identification of the objective.

**Core idea: fix the candidate pools, reference, and audit interface, then compute the correctness interval compatible with a passing record; if the interval does not collapse, use the location of the ambiguity to decide what verifiable evidence to add.**

## Method

### Overall Architecture

The inputs are a fixed candidate pool per prompt, visible candidate features, offline objective labels, and a declared reference and audit constraints. The offline checker, AuditCheck, first computes the licensed correctness interval; if the interval is not a point, it distinguishes ambiguity introduced by pooling across prompts from a lack of objective evidence within a prompt. The output is an interval, a certificate of a unique value, or a diagnosis—not a new reranker or retrieval result.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Labelled fixed pools<br/>and declared reference"] --> B["Record-compatible interval"]
    B --> C["Certificate and ambiguity diagnosis"]
    C -->|Non-singleton interval| D["Evidence matched to the ambiguity"]
    C -->|Singleton interval| E["Certificate of a unique value"]
    D --> F["Conditional lower bound or refusal to certify"]
```

### Key Designs

**1. Record-compatible interval: interpreting a pass by its worst compatible value**

A selection policy assigns a probability distribution over the candidates for each prompt. Let $q_{xi}$ be the probability of serving candidate $i$, $g_{xi}$ its objective value, and $r$ the reference policy. $G(q)$ is expected objective value averaged equally over prompts, and $M_\Psi(q)$ averages the visible feature vector $\Psi_{xi}$ in the same way. Write $\mathcal Q_\Psi(r)$ for policies that are normalized per prompt and satisfy $M_\Psi(q)=M_\Psi(r)$. AuditCheck computes the lowest and highest correctness compatible with the same public record on labelled fixed pools.

$$
[L_\Psi,H_\Psi]=\left[\min_{q\in\mathcal Q_\Psi(r)}G(q),\;\max_{q\in\mathcal Q_\Psi(r)}G(q)\right].
$$

Both endpoints are linear programs: the objective and record are linear in the same selection probabilities, and the visible features need not be discrete. Interval width measures the remaining objective ambiguity, while reference correctness minus the floor measures only the worst loss relative to the reference, which is not necessarily the upper endpoint. With discrete types and binary correctness, Theorem 1 gives a more intuitive test: the floor is positive if the reference demand for any set of types exceeds the share of prompts whose incorrect candidates can supply those types. That deficit need not equal the floor; minimum-cost flow computes the exact value.

**2. Certificate and ambiguity diagnosis: separating objective identification from sampling precision**

When the reference gives every candidate positive probability, Theorem 6 shows that the interval collapses exactly when correctness can be expressed using a prompt-specific intercept plus one shared set of linear coefficients on the visible features. Prompt normalization fixes the intercept contribution, and the public record fixes the feature contribution. Conversely, if correctness falls outside this span, the record alone does not determine it. Without full reference support, the test should consider candidates that any compatible policy can serve, not only those given positive probability by the reference. For a non-singleton interval, the paper uses an audit circuit as a diagnostic: it establishes that policies with different objective values can share a record, and the ambiguity may arise across prompts or within one prompt.

Coordinatewise finite-sample tolerances replace an exact slice with a box, so the floor can only stay the same or fall. The paper's two-sample validity result freezes the policy before drawing independent served and reference holdouts; a policy adapted to the same observations requires a fresh holdout or an adaptivity-valid bound. Section 3 separately explains why reference calibration does not imply protection. The effective audit rank counts independent statistical constraints that distinguish candidates within a prompt. A basic optimum has total excess support at most this rank, so a low-correctness endpoint can be more stable than the reference. With bounded ranges, a fixed feature family, and a nondegenerate reference, the reference mean record has standard deviation of order $n^{-1/2}$, compared with at most order $\sqrt{\operatorname{rk}_\Psi}/n$ at the endpoint. This comparison concerns the same rectangular audit scale; it does not assert covariance domination.

**3. Evidence matched to the ambiguity: distinguishing integrity checks from objective certification**

For visible residuals across prompts, an auditor can first fix the served and reference batches, then draw an independent random fingerprint that was not disclosed in advance. In the idealized setting where the committed residual is represented exactly over a prime field, $k$ independent challenges miss a fixed nonzero residual with probability at most $p^{-k}$, where $p$ is the field size. For noisy observations, Proposition 9 gives a separate test: with fixed policies, bounded features, and independent matched calls, it controls false rejection when local means agree. Power also depends on the call budget and the strength of the residual. These results concern exact and estimated records, respectively, and cannot be substituted for each other.

If the visible record is identical for every prompt, changing the aggregation cannot supply the missing correctness information. Exact local records identify the objective only if it has a local affine representation on each prompt's feasible candidate support. Another repair is an enforceable cover: fix the permitted candidates per prompt, label the worst objective value within the cover, and independently check whether served outputs leave it. Let $L_C$ be a one-sided lower confidence bound on cover value. If $M$ independent, identically distributed membership checks find no violations, subtract the upper bound $1-\delta_c^{1/M}$ on off-cover probability from $L_C$ and clip at zero. If the label-side error probability is $\delta_g$, joint confidence is at least $1-\delta_g-\delta_c$. This depends on auditable candidate identity, frozen pools, and stationarity; pooled public records do not supply those prerequisites.

## Key Experimental Results

### Main Results

The evidence comes from distinct protocols. The main cached study uses five exact-verifier domains, 769 held-out prompts, and 32 candidates per prompt. The strong-audit and noise studies below each use 60 historical cells (4 generators × 3 tasks × 5 splits), with Best-of-4 and uniform-service references, respectively. All drops are in exact-correctness percentage points.

| Source | Measurement | Result |
|---|---|---|
| Section 5, Table 3 | Batch stress evaluation without test labels; 60-coordinate audit at nominal 95% coverage | 60/60 batches meet the constraints; across 12 generator–task units the median drop is 7.2 points and the mean is 6.4 |
| Section 5, Appendix F.5, Table 10 | Selector classes compared under the same audit | The two frozen policies pass 0/60 and 13/60 batches; the stateful online policy passes 60/60, with a median cell drop of 3.7 points |
| Figure 3, Appendix F.6, Table 12 | Offline labelled endpoints compared with the uniform reference | Trace variance is lower in 60/60 cells, with a median ratio of 0.242; the joint success lower bound is at least 0.99 in 58/60 cells |

The 60/60 outcome establishes feasibility under the public constraints; it is not an independently estimated evasion rate. The 7.2-point figure is the unit median, whereas the 95% unit-bootstrap interval of 3.9–8.9 points is for the mean. Crossing generators and tasks in resampling gives 1.8–10.0 points. Independent reference checks have median coverage of 95.4%, with cell coverage ranging from 91.6% to 97.0%; the paper does not claim uniform conditional coverage across fitted cells.

### Ablation Study

This table compares audit evidence and information conditions rather than model layers. Each floor lift needs a baseline under the same conditions: protection supplied by the pool itself should not be attributed to the audit.

| Information condition | Result | Interpretation |
|---|---|---|
| Offline predictive audit (Section 5, Appendix F.7) | Median candidate-level AUC of 0.818 and median ECE of 0.058; reported floor lift of 0.056 | Predictive quality and worst compatible correctness are different metrics; some features require pool access |
| Cross-generator answer support (Appendix F.7, Table 13) | Exact records lift the floor in 60/60 cells, but the 95% box exceeds the no-audit floor in only 1/60 | A signal that helps with exact records may not survive finite-sample tolerance |
| Enforceable cover with objective labels (Section 4, Appendix D.4) | 64 labels and 50 membership checks; 4.95% empirical noncoverage and 57.4% median retention of cover value | The floor comes from additional objective evidence and execution constraints, not a more accurate proxy score |

### Key Findings

- Under the strong fixed-pool audit, nominal reference coverage of 95% can coexist with lower correctness in passing batches.
- Trace variance sums the variances of the visible coordinates. The historical cells have a median audit rank of 45 and a median of 35 out of 64 prompts at which selection randomizes among candidates. Relative variance compression does not imply these audits are in the low-rank asymptotic regime.
- In the reference comparison in Section 2, the Best-of-32 mean record leaves a median correctness loss of zero and a maximum of 3.4%. This result does not transfer to other references and should not be conflated with the different audit geometry in Section 6.

## Highlights & Insights

- Audit reports should separate how often a reference is falsely rejected from what a pass can guarantee. The first is a coverage question; the second concerns the set of compatible policies.
- Batch commitment keeps records fixed after the challenge; local objective labels make correctness observable. Strengthening the former does not supply the latter.
- The no-audit floor is a useful defensive control. If all candidates for a prompt are already correct, only gains above this baseline should be credited to auditing.

## Limitations & Future Work

- The guarantees apply only to the declared fixed pools, reference, policy class, and objective. New generators, drift, multi-turn interactions, unknown live APIs, and human preferences do not inherit them.
- AuditCheck needs objective labels for every candidate. It is an offline audit-design tool, not a live certifier that only observes served outputs. Without repeated calls or identity verification, stronger claims should explicitly be withheld.
- Parts of the held-out evaluation reuse overlapping prompt splits; the 60 cells are not independent replications. Future work could re-estimate the certification floor and cost of additional evidence on disjoint generators, tasks, and time windows.

## Related Work & Insights

- **vs RewardBench**: Reward-model benchmarks ask whether a proxy predicts well on a fixed evaluation set. This paper asks whether a passing record rules out low correctness, using a different unit of analysis.
- **vs selection-conditional conformal inference**: That literature provides valid inference on units selected by a data-dependent rule. Here the policy itself ranges over a compatible set, so infinitely many observations of the same kind may still identify only an interval.
- **Connection to partial identification**: Reporting an interval as the audit's formal output is more accurate than reporting a reference point estimate alone. Narrowing the interval requires new information or a verifiable restriction on the policy class.

## Rating

- Novelty: 4/5. The contribution unifies public records, challenge timing, and local identification through one compatibility interval rather than introducing a new optimization primitive.
- Experimental Thoroughness: 4/5. Fixed-pool, held-out, and simulation controls are provided, but they cannot validate live systems or human-value settings.
- Writing Quality: 4/5. The links between claims and experiments are clear, but references and estimands require careful distinction.
- Value: 4/5. The paper gives a more direct reporting target than pass rate and specifies when not to certify.
