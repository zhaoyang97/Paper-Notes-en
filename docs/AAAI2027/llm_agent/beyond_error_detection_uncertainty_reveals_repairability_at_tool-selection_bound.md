---
title: >-
  [Paper Note] Beyond Error Detection: Uncertainty Reveals Repairability at Tool-Selection Boundaries
description: >-
  [AAAI 2027][LLM Agent][Tool Selection] LoTIS ranks tool choices by uncertainty and retains 73.00% of the always-escalate accuracy gain at 30.81% of downstream strong-model token use.
tags:
  - AAAI 2027
  - LLM Agent
  - Tool Selection
  - Uncertainty
  - Selective Escalation
content_hash: 4f751ae8358e9e3d
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/llm_agent/beyond_error_detection_uncertainty_reveals_repairability_at_tool-selection_bound/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/llm_agent/beyond_error_detection_uncertainty_reveals_repairability_at_tool-selection_bound/) for clean math rendering, diagrams, and cross-venue search.

# Beyond Error Detection: Uncertainty Reveals Repairability at Tool-Selection Boundaries

**Conference**: AAAI 2027 (acceptance reported by the author, not independently verified)  
**arXiv**: [2612.11599](https://arxiv.org/abs/2612.11599)  
**Code**: [https://github.com/turainXW/LoTIS](https://github.com/turainXW/LoTIS)  
**Area**: LLM Agent  
**Keywords**: tool selection, uncertainty, repairability, selective escalation  
**Web**: [https://en.papernotes.org/AAAI2027/llm_agent/beyond_error_detection_uncertainty_reveals_repairability_at_tool-selection_bound/](https://en.papernotes.org/AAAI2027/llm_agent/beyond_error_detection_uncertainty_reveals_repairability_at_tool-selection_bound/)  

## TL;DR

LoTIS uses four uncertainty signals at the base model's tool-selection boundary to distinguish decisions prone to error from errors more amenable to correction; on held-out data, its fixed gate retained 73.00% of the always-escalate accuracy gain at 30.81% of strong-model token use.

## Background & Motivation

A tool-using agent must pick a tool before it fills in arguments or executes a call. A confidence gate can send uncertain decisions to a stronger model, but its problem differs from selective rejection. Rejection asks whether the original answer is trustworthy; replacement also asks whether the new answer is better. Both models can fail on the same input, and the stronger model can overwrite a correct action.

Finding more errors is therefore not sufficient for useful escalation. Two groups with the same base-error rate can differ in the fraction of errors the stronger model corrects. Ignoring regressions on initially correct decisions hides another source of variation in realized gains. An explicit tool menu makes this comparison observable: evaluate both choices against the same candidate set and context, before argument generation or environment feedback enters the picture.

**Core Idea: Rank the tool-selection boundary by uncertainty, measure error opportunity and conditional Repair and Damage separately, and test whether the ordering is worth spending strong-model tokens on.**

## Method

### Overall Architecture

The input is a query or dialogue prefix and an ordered tool menu. Boundary Scoring produces the base choice and LoTIS features; Selective Escalation requests a replacement only when the score meets the threshold, and the final output is a tool identity. Transition Decomposition is an offline analysis: it compares paired choices with the gold label to explain when replacement helps, without exposing gold labels or strong-model outputs to the gate for the current decision. Percentile references come from fit data, and thresholds come from calibration data; both are frozen at inference time.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Context and candidate tools"] --> B["Boundary Scoring"]
    B --> C["Selective Escalation"]
    C -->|Not triggered or invalid replacement| D["Base tool"]
    C -->|Triggered with valid replacement| E["Strong-model tool"]
    B -.->|Offline paired choices and gold labels| F["Transition Decomposition"]
```

### Key Designs

**1. Boundary Scoring: Measure uncertainty within a shared candidate set**

Tool names can contain multiple tokens. Using just the first token misses part of the name, while summing log probabilities favors shorter names. With a shared prompt, the base model uses teacher forcing to score the tokens of each complete tool name and takes their mean log probability. The highest-scoring tool becomes the base action, and a softmax over candidates yields $p_{ij}$. This distribution compares the listed tools; it is not a probability distribution over all possible freely generated strings. The strong model receives the same menu and context, but in the main protocol it returns a candidate ID in deterministic JSON rather than using the same likelihood scorer.

LoTIS (Logit-based Tool-selection Intrinsic Signal) keeps four views of uncertainty, all oriented so that larger values mean greater ambiguity. Candidate entropy $s_{\mathrm{ent}}$ divides the entropy of $p_{ij}$ by $\log K$ and measures spread across the menu. Top-choice uncertainty $s_{\mathrm{conf}}$ is $1-p_{i(1)}$, the mass outside the leading tool. Margin ambiguity $s_{\mathrm{mar}}$ is $1-(p_{i(1)}-p_{i(2)})$ and focuses on the gap between the top two. Vocabulary entropy $s_{\mathrm{voc}}$ uses the full next-token distribution immediately after the shared prompt, before any candidate-name token is supplied. A close contest between the first two tools does not imply a uniform menu, and a diffuse vocabulary distribution does not imply diffuse tool probabilities.

**2. Selective Escalation: Allocate strong-model tokens using a fixed ranking**

LoTISGate maps each feature to a percentile using the fit-set reference for that source, then takes an equal-weight mean. Percentile conversion prevents the raw scale of vocabulary entropy from dominating the other features. No feature weights are learned. A separate calibration split selects a threshold for each source at a target strong-model token fraction; the threshold stays fixed on test data. Once the score meets the threshold, the strong model is called and a valid choice replaces the base action. An invalid output leaves the base action in place. The budget is the routed downstream strong-model token count divided by the always-escalate count, not the fraction of decisions routed; actual test spend need not match the calibration target.

The descriptive quintiles and the routing threshold serve different purposes. Figure 2 pools the three sources within each base model to rank the full population and form equal-count quintiles. Table 2 instead reports the bottom and top 20% within each source. Held-out routing uses source-specific fit references and independent calibration thresholds, not test quintiles chosen to meet the budget. LearnedGate fits a ridge regression to predict the accuracy change per replacement from the same four percentiles. This comparison tests whether learning feature weights helps, not whether one model chooses tools better than another.

**3. Transition Decomposition: Separate error opportunity from realized escalation gain**

The paper compares base and strong actions with the gold set under a shared candidate menu. Replacement can produce Repair, Still-Wrong, Keep-Correct, or Damage. Repair adds one correct decision and Damage subtracts one; Still-Wrong and Keep-Correct leave the count unchanged. Still-Wrong means both choices are incorrect, not necessarily that they select the same wrong tool. Keep-Correct likewise requires both choices to be acceptable, not identical.

In region $Q$, the base-error rate $e_Q$ measures opportunity. Conditional Repair $r_Q$ uses only base errors as its denominator, and conditional Damage $d_Q$ uses only base-correct decisions. Putting the two rates on the same denominator yields Net mass, the regional change in accuracy:

$$
\operatorname{Net}(Q)=\underbrace{e_Q r_Q}_{\text{Repair mass}}-\underbrace{(1-e_Q)d_Q}_{\text{Damage mass}}.
$$

The same strong model can correct more errors in ambiguous regions and still be more likely to overturn a correct decision. The two transitions are weighted by the fractions of base-wrong and base-correct decisions, so rising conditional Damage need not produce a proportional increase in Damage mass. Error opportunity, conditional repairability, and Net correspond to H1, H2, and H3. A counterfactual diagnostic keeps the base-wrong and base-correct counts in each selected set fixed but substitutes pooled rates for both local conditional rates, testing how much Net can be explained by error concentration alone.

### A Worked Example

The MetaTool cases in Appendix F illustrate two high-score outcomes. One decision has a LoTIS score of 0.924: the base model's top tool has 46.64% probability and the gold tool just 0.43%, yet the strong model selects the gold tool from the same menu, resulting in Repair. In another decision, LoTIS is 0.993: the correct first choice and incorrect runner-up receive 23.78% and 22.89%, respectively. The replacement picks the runner-up, resulting in Damage. These are examples of offline transitions rather than threshold decisions: a high score can be useful for population-level ranking without guaranteeing a beneficial replacement for a particular input.

## Key Experimental Results

### Main Results

The evaluation spans MetaTool (3,790 decisions), StableToolBench APISelect (3,264 decisions with 16 candidates), and BFCL Clean-Prefix (1,153 decisions from 478 trajectories). H1 uses Qwen2.5-3B, Qwen2.5-7B, and Llama-3.1-8B. H2 and H3 pair these models with DeepSeek-V4-Flash in non-thinking mode and Qwen3.5-35B-A3B. In Table 1, error-detection ROC-AUC for the four features ranges from 0.583 to 0.783 across the nine settings, with no feature consistently strongest.

The budget experiment fixes Qwen2.5-7B → DeepSeek-V4-Flash. Ten deterministic hash splits target 40% fit, 20% calibration, and 40% test. BFCL is split by trajectory, with metrics computed by decision, so one trajectory cannot cross partitions. Test decisions are micro-pooled across sources within each split, then the ten split results are averaged. The table below comes from Table 3. Retained gain is the accuracy gain over Base divided by the Always-Escalate gain over Base; Net is the number of Repairs minus the number of Damages.

| Method | Accuracy (%) | Downstream strong-model tokens (%) | Retained gain (%) | Net | Net per 100k strong-model tokens |
|---|---:|---:|---:|---:|---:|
| Base | 69.70 | 0.00 | 0.00 | 0.0 | — |
| LoTISGate | 78.08 | 30.81 | 73.00 | 275.9 | 29.8 |
| LearnedGate | 78.17 | 30.40 | 73.86 | 279.0 | 30.5 |
| GLM-Air | 77.51 | 30.56 | 67.99 | 257.0 | 28.0 |
| ABC-3 | 76.44 | 30.83 | 58.71 | 222.1 | 23.9 |
| Random | 73.22 | 30.19 | 30.62 | 116.0 | 12.8 |
| Always-Escalate | 81.18 | 100.00 | 100.00 | 378.2 | 12.6 |

### Ablation Study

Figure 4 and Appendix J Table 12 compare rankings on the full population of 8,207 decisions, not on the held-out protocol above. The counterfactual uses pooled conditional Repair of 57.83% and pooled conditional Damage of 9.02%, so its counts can be fractional. The ranked prefix is cut by cumulative strong-model token use; observed and counterfactual outcomes share exactly the same decisions.

| Strong-model token budget | Base-error rate in selected set (%) | Observed Net | Error-only counterfactual Net | Difference |
|---|---:|---:|---:|---:|
| 20% | 59.65 | 413 | 338.8 | +74.2 |
| 30% | 52.86 | 511 | 455.0 | +56.0 |
| 40% | 48.53 | 583 | 558.8 | +24.2 |
| 50% | 44.36 | 630 | 631.1 | −1.1 |

Appendix H Table 10A also compares the individual signals under the same held-out protocol. The strongest single signal, top-choice uncertainty, gives 77.88% accuracy. The four-feature gate reaches 78.08%, while Chow-Quantile-0, which reuses the lowest token log probability in the selected tool name, reaches 78.09%. These close means do not establish a clear advantage over every alternative.

### Key Findings

- Conditional Repair rises from the low to the high LoTIS tails, and this increase is not a mechanical consequence of higher error prevalence: the denominator is always the base-wrong group. On MetaTool, for instance, conditional Repair for Qwen2.5-7B → DeepSeek-V4-Flash rises from 11.1% in the low tail to 56.3% in the high tail (Table 2). Appendix G adjusts for candidate count, gold rank and score gap, gold-name token length, and source among 2,478 base errors. A one-standard-deviation increase in LoTIS is associated with a Repair odds ratio of 1.57 (95% CI: 1.40–1.76) and an average marginal effect of +9.70 percentage points. This is an association, not a causal result; the StableToolBench interval on its own includes 1.
- On StableToolBench with DeepSeek-V4-Flash replacements, conditional Damage rises from 5.9% to 14.8% between the low and high LoTIS tails, but Damage mass is 5.5% in both. Net mass for the same pair rises from −1.4 to +43.6 percentage points (Table 2). The change in denominator explains why the conditional Damage rate alone is not enough.
- GLM-Air and ABC-3 show higher conditional Repair in their high-score tails as well (Table 4), so the pattern is not unique to LoTIS. Their operating costs differ: including its router calls brings GLM-Air to 93.63% of the always-escalate downstream token count in counted hosted tokens; ABC-3 adds two full-population candidate-scoring passes (Appendix L). Token accounting does not measure latency or dollar cost.

## Highlights & Insights

- The four-way breakdown accounts for replacement side effects. Counting only the errors the stronger model fixes, without subtracting previously correct decisions it breaks, overstates the value of escalation.
- Keeping the selected set fixed while substituting global transition rates is a more targeted mechanism test than random routing. It shows that selecting more base errors does not fully explain the early high-score advantage, without establishing that the advantage persists as the budget grows.
- The experimental design transfers to other discrete decisions: use a shared candidate set to pair outcomes and record Repair, Damage, and Net per unit cost on source-aware splits. The uncertainty score need not be interpreted as a calibrated probability of success.

## Limitations & Future Work

- The benchmarks supply explicit candidates and use chiefly single-gold slices; BFCL is also truncated at the first non-singleton gold step. The results do not validate candidate recall, argument correctness, tool execution, or the effects of errors on a full trajectory.
- The main budget experiment uses one model pair. With frozen thresholds transferred from two sources to a third, held-out retained gain ranges from 36.84% to 99.71% and strong-model token use from 17.86% to 97.06%. This stress test calibrates for 80% retained gain rather than a fixed token budget. Future work could test limited recalibration on new sources and settings where incorrect replacement carries different costs.
- LoTIS requires readable base-model logits and scores for every candidate name. Future evaluations could account for candidate scoring, strong-model latency, and pricing together, or test whether the rankings remain stable under different candidate menus.

## Related Work & Insights

- **vs Ye et al. on function-calling uncertainty**: They use uncertainty for selective execution. This paper keeps the base action as a reference and asks whether replacing it with another model's action yields a net improvement. Appendix H adapts two uncertainty scores while preserving the replacement actions, separating the effect of ranking from the quality of the actions.
- **vs Gupta et al. on language model cascades**: Cascades allocate compute to stronger models; this paper decomposes their budgeted gains into Repair and Damage at the tool-identity level. Chow-Quantile-0 stays close to LoTISGate on held-out data, so added signal complexity need not increase accuracy, while the transition analysis still provides a distinct account of where gains come from.

## Rating

- Novelty: 4/5. Clearly separates failure risk from replacement value in tool selection.
- Experimental Thoroughness: 4/5. Covers multiple model pairs, interfaces, and budgets, but does not validate actual tool execution.
- Writing Quality: 4/5. Distinguishes conditional rates from full-region proportions rather than treating conditional Repair as overall gain.
- Value: 4/5. Offers a way to test strong-model escalation for agents with access to base logits.
