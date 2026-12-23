---
title: >-
  [Paper Note] Diverse Evidence, Better Forecasts: Multi-Agent Deliberation Under Information Asymmetry
description: >-
  [AAAI 2027][Time Series][Probabilistic Forecasting] InfoDelphi routes evidence to separate agent views, shares cited arguments, and calibrates the pooled forecast, reducing Brier scores on PolyGym and FutureX.
tags:
  - AAAI 2027
  - Time Series
  - Probabilistic Forecasting
  - Information Asymmetry
  - Multi-Agent Deliberation
content_hash: 3e8ba726618f6a23
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/llm_agent/diverse_evidence_better_forecasts_multi-agent_deliberation_under_information_asy/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/llm_agent/diverse_evidence_better_forecasts_multi-agent_deliberation_under_information_asy/) for clean math rendering, diagrams, and cross-venue search.

# Diverse Evidence, Better Forecasts: Multi-Agent Deliberation Under Information Asymmetry

**Conference**: AAAI 2027 (acceptance reported by the authors)  
**arXiv**: [2607.01661](https://arxiv.org/abs/2607.01661)  
**Area**: LLM Agent  
**Keywords**: multi-agent deliberation, information asymmetry, probabilistic forecasting, evidence routing, probability calibration  
**Web**: [https://en.papernotes.org/AAAI2027/llm_agent/diverse_evidence_better_forecasts_multi-agent_deliberation_under_information_asy/](https://en.papernotes.org/AAAI2027/llm_agent/diverse_evidence_better_forecasts_multi-agent_deliberation_under_information_asy/)  

## TL;DR

InfoDelphi gives forecasting agents some evidence of their own, lets them exchange cited arguments, and calibrates the collective probability asymmetrically; the full method lowers Brier scores by 13.2% on PolyGym-250 and 17.6% on FutureX-231 relative to the strongest uncalibrated baseline.

## Background & Motivation

For a yes/no question that resolves at a future date, forecasters need to find relevant material and decide how far it should move the event probability. The retrieval-augmented pipeline of Halawi et al. chiefly relies on a language model to analyze the evidence together. Standard Debate adds repeated discussion among agents, but gives everyone the same material. Different responses need not reflect independent evidence: one seemingly relevant report that does not meet the resolution criteria can send every agent in the same wrong direction. Averaging may smooth out some random fluctuations, but it does not cancel a shared misreading.

At the other extreme, each agent could receive a wholly separate set of documents. Non-overlap creates room for independent judgments, but without common background an agent may not know whether a peer's evidence supplements, qualifies, or contradicts its own. Exchanging probabilities does not solve this problem: a higher estimate could reflect a new fact or just a more optimistic reading of the same report. The paper sets out to test what evidence allocation and feedback content each contribute.

**Core idea: give agents different evidence against a common background, exchange only arguments they can check, and bring their probabilities together only when making the final forecast.**

## Method

### Overall Architecture

The input is a YES/NO question with a resolution date and a fixed set of documents retrieved before resolution. The output is a single probability that the event resolves YES, not a future numerical trajectory. Relevance Routing establishes each agent's initial view, Citation-Based Deliberation passes peer arguments and cited documents between rounds, and Asymmetric Calibration transforms the mean of the final probabilities. All three stages run at inference time without updating backbone weights; calibration parameters are chosen separately.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Question and fixed evidence"] --> B["Relevance Routing"]
    B --> C["Citation-Based Deliberation"]
    C -->|Only arguments and cited documents go to the next round| C
    C -->|Final-round probabilities| D["Asymmetric Calibration"]
    D --> E["Probability of YES"]
```

### Key Designs

**1. Relevance Routing: keep common ground for discussion while separating the first readings**

Each evidence document has a title, URL, and text snippet. With the question as the query, the system ranks titles and snippets by BM25. For a corpus of $n$ documents, the top $\lfloor\rho n\rfloor$ enter the public pool. The remaining documents are handed out in rank order, round-robin, with each document going to just one agent. The default uses three agents, and $\rho=0.5$ means half of the entire corpus is public, not that each agent reads only half. With a balanced allocation, each initially reads roughly two-thirds of the corpus. Everyone can see the most directly relevant material, but the same private document cannot drive all initial judgments at once.

Proposition 3.1 models forecast error as a weighted sum of public and private components. If private errors are uncorrelated with one another and with the public error, and their variances are equal across agents, the correlation between two agents' errors is the share of individual error variance attributable to the public component. As the public weight falls, so does that share, giving averaging more scope to cancel errors. This does not guarantee a better Brier score: different documents need not draw on independent sources, and reducing the public pool can remove useful signals. The theory does not specify the optimal split.

**2. Citation-Based Deliberation: move checkable evidence without anchoring agents on peers' probabilities**

Each agent first uses its own evidence view to produce a YES probability, a label, a rationale, and the IDs of the cited documents. The prompt asks it to estimate the base rate for similar questions and check whether the evidence actually meets the resolution criteria. For example, confirmation that a program will air does not establish that a specific word will be spoken. The step produces both a number for final aggregation and an explanation peers can inspect, but the two outputs take different paths.

In the next round, an agent retains its initial view and receives other agents' arguments and cited documents from the preceding round. It sees neither their probabilities or labels nor the panel mean. Private evidence is not published wholesale: only cited documents enter the evidence block that peers can inspect and cite in the next round. A numerical discrepancy does not reveal what is worth checking; receiving the argument alongside its evidence helps an agent tell whether a new fact changes the forecast or the original fact was overinterpreted. The default has two rounds, so this exchange happens once.

**3. Asymmetric Calibration: pool the final probabilities, then correct high-side forecasts more strongly**

The system takes the arithmetic mean $\bar p$ of the final-round probabilities and shrinks it toward a NO-leaning anchor. Based on PolyGym's reliability profile, the authors chose an anchor and two slopes for a piecewise linear transform that addresses high-side overconfidence:

$$
\hat p=p_0+w(\bar p-p_0),\qquad
p_0=0.30,\qquad
w=\begin{cases}
0.50,&\bar p>p_0,\\
0.80,&\bar p\le p_0.
\end{cases}
$$

The transform preserves half the original distance above the anchor and four-fifths below it. Being above the anchor is not the same as clearing the $0.5$ classification threshold. Both slopes are positive, so the transform preserves ranking: it can change Brier score and fixed-threshold accuracy but cannot improve AUC. The fixed-parameter PolyGym result is not held out with respect to these three values. The authors separately report a five-fold cross-fit Brier score of 0.1558 and apply the same fixed parameters to FutureX.

### A Worked Example

Appendix K describes a question about whether a guest would say an exact word on a particular episode. In the first round, two agents treat recent use of the word in an interview as strong evidence and give 0.68 and 0.72. The third gives 0.22, distinguishing a scheduled appearance from a specific utterance. In the second round, the other agents see that argument and its citations, not the estimate of 0.22 or the fact that their original position was in the majority.

After the exchange, the forecasts are 0.28, 0.24, and 0.23. Calibration moves their mean of 0.25 to 0.26, and the event resolves NO. Standard Debate converges on 0.68 for the same question. The two agents revise what they think the evidence establishes rather than simply moving toward the first-round mean.

## Key Experimental Results

### Main Results

PolyGym-250 contains 250 resolved binary Polymarket questions, and FutureX-231 contains 231 resolved binary questions. Each question has up to 20 pre-resolution documents. Methods share a frozen corpus; what varies is how the panel reads and exchanges the evidence. The main experiments use gpt-5.4-mini as the backbone. Brier score is the mean squared difference between the forecast probability and binary outcome, with lower values better. Accuracy uses a $0.5$ threshold, and AUC measures how well forecasts rank positive cases above negative ones.

The table selects results from Table 1. Standard Debate is the external baseline with the lowest Brier score on both datasets; Superforecaster is the corresponding strongest single-agent baseline. The constant reference uses each dataset's empirical YES rate and is a retrospective reference only.

| Method | PolyGym Brier ↓ | Accuracy ↑ | AUC ↑ | FutureX Brier ↓ | Accuracy ↑ | AUC ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Constant base-rate reference | 0.1782 | — | — | 0.2290 | — | — |
| Superforecaster | 0.1937 | 0.700 | 0.722 | 0.2596 | 0.636 | 0.672 |
| Standard Debate | 0.1815 | 0.720 | 0.711 | 0.2433 | 0.602 | 0.694 |
| InfoDelphi, without calibration | 0.1647 | 0.748 | 0.757 | 0.2212 | 0.688 | 0.711 |
| InfoDelphi, full | 0.1575 | 0.744 | 0.757 | 0.2006 | 0.701 | 0.711 |

Full InfoDelphi reaches Brier scores of 0.1575 on PolyGym-250 and 0.2006 on FutureX-231; it also beats Standard Debate on both datasets before calibration. Appendix J uses 5,000 paired bootstrap resamples over questions. For the Brier difference between the full method and this uncalibrated baseline, the 95% confidence intervals are [−0.0416, −0.0064] and [−0.0761, −0.0114], respectively. On PolyGym, calibrated accuracy of 0.744 is lower than the uncalibrated version's 0.748, so the prose claim of a sweep does not mean the full method beats its own uncalibrated version on every metric.

### Ablation Study

The PolyGym-250 ablations below come from Table 2. The first Brier column scores the final-round mean; the second applies the same calibration. The numeric-feedback variant does not receive cited arguments or private documents through the exchange channel.

| Config | Raw Brier ↓ | Calibrated Brier ↓ | AUC ↑ |
|---|---:|---:|---:|
| InfoDelphi, full | 0.1647 | 0.1575 | 0.757 |
| No deliberation, one independent forecast per agent | 0.1698 | 0.1596 | 0.744 |
| No asymmetry, full input and full sharing | 0.1815 | 0.1650 | 0.711 |
| Numeric feedback only | 0.1687 | 0.1585 | 0.751 |
| Random split instead of BM25 ranking | 0.1665 | 0.1586 | 0.746 |

### Key Findings

- The full-input, full-sharing ablation changes both the evidence and the feedback, so the entire gap cannot be attributed to partitioning. When §5.2 retains homogeneous input but exchanges only cited arguments, PolyGym's raw Brier score reaches 0.1649, close to the partitioned version's 0.1647. On FutureX, the corresponding comparison is still 0.2426 versus 0.2212.
- Figure 4 tracks deliberation using per-question standard deviations of forecasts and pairwise inter-agent error correlations. The homogeneous panel converges more, while partitioning preserves more disagreement. This pattern is consistent with decorrelation but does not establish that agents' errors are independent.
- With the same shrinkage applied to every baseline, InfoDelphi's Brier point estimates remain lowest. However, the confidence intervals against Standard Debate include zero on both datasets (Appendix Table 10). The significance in the main table does not carry over to this calibration control.

## Highlights & Insights

- Partitioning and discussion solve different problems: partitioning makes room for independent readings, and discussion lets them inform other members. Independent judgments can be recorded before citations are exchanged in other multi-reader evidence reviews, without first revealing the number of people on either side.
- Freezing evidence removes retrieval changes from the comparison, while raw Brier, calibrated Brier, and AUC separate the measured effects. This shows both whether the final probabilities improve and whether the improvement reflects a better ranking or just a different probability mapping.

## Limitations & Future Work

- Dividing files does not automatically remove dependence among sources. In the sports example in Appendix M, the corpus lacks decisive evidence about a player's trade; deliberation cannot recover facts that retrieval missed. Deduplicating by source and event could test whether assignments contain genuinely distinct information or multiple accounts of one fact.
- This is a retrospective evaluation with temporal cutoffs and audits, not a provably leakage-free historical web snapshot; historical search rankings cannot be reconstructed. Calibration and transfer are checked across a limited set of datasets and backbones. Cross-backbone results cannot replace comparisons that rerun baselines with each backbone.
- Call count grows with the product of agents and rounds. New held-out questions could compare fixed-round deliberation with stopping based on newly surfaced evidence, measuring both cost and Brier rather than treating convergence to the same probability as a stopping criterion.

## Related Work & Insights

- **vs Standard Debate**: Both default to three agents and two rounds. The baseline gives every agent the full corpus and shares forecasts and rationales, whereas InfoDelphi changes the starting views and the exchange channel. The homogeneous-input, cited-arguments-only control helps distinguish these changes.
- **vs Halawi et al.**: That pipeline uses a structured scratchpad to organize a single agent's judgment over retrieved documents. InfoDelphi asks when several readers should see overlapping parts of the same corpus and when to share what they find. The two approaches improve different stages.

## Rating

- Novelty: 4/5. Controlling evidence visibility offers a clearer account of gains than simply enlarging the panel.
- Experimental Thoroughness: 4/5. The paper includes cross-dataset tests, ablations, and matched calibration, but does not rerun baselines for each backbone.
- Writing Quality: 4/5. The pipeline is easy to follow, though the headline results need to be read alongside the tables.
- Value: 4/5. The fixed corpus and separate feedback channels are useful controls for other evidence-synthesis tasks.
