---
title: >-
  [Paper Note] CrossIRT: From Fragmented Agent Leaderboards to Transferable Process Signals
description: >-
  CrossIRT tests whether signals reconstructed from existing agent trajectories predict masked process scores across benchmarks.
tags:
  - AAAI 2027
  - Others
  - Agent Evaluation
  - Item Response Theory
  - Process Signals
content_hash: a22aaec9e8f49305
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/llm_evaluation/crossirt_from_fragmented_agent_leaderboards_to_transferable_process_signals/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/llm_evaluation/crossirt_from_fragmented_agent_leaderboards_to_transferable_process_signals/) for clean math rendering, diagrams, and cross-venue search.

# CrossIRT: From Fragmented Agent Leaderboards to Transferable Process Signals

**Conference**: AAAI 2027 (acceptance self-reported by the authors, not independently verified)  
**arXiv**: [2612.04148](https://arxiv.org/abs/2612.04148)  
**Code**: [https://github.com/Mckysse/CrossIRT](https://github.com/Mckysse/CrossIRT)  
**Area**: LLM Evaluation  
**Keywords**: agent evaluation, item response theory, process signals, cross-benchmark transfer  
**Web**: [https://en.papernotes.org/AAAI2027/llm_evaluation/crossirt_from_fragmented_agent_leaderboards_to_transferable_process_signals/](https://en.papernotes.org/AAAI2027/llm_evaluation/crossirt_from_fragmented_agent_leaderboards_to_transferable_process_signals/)  

## TL;DR

CrossIRT uses the same models as common respondents linking different agent benchmarks; reorganizing existing trajectories raises cross-benchmark Spearman correlation from 0.173 to 0.344 on fixed reconstructed-process targets, but does not beat the final-to-final baseline on official outcomes.

## Background & Motivation

Agent leaderboard scores often lie between 0 and 1, but function-call correctness, progress through an interactive task, and satisfaction of response rubric criteria are different quantities. Across seven benchmarks, 44 of 48 models span at least 20 positions between their best and worst ranks, and median Spearman correlation across the 21 benchmark pairs is only 0.212. Within-benchmark rank reliability under item resampling ranges from 0.768 to 0.971, so sampling variability within a leaderboard does not fully explain the disagreement.

A final score can say which model better meets a benchmark's success criterion, but it cannot say whether two failures occurred at the same stage. Existing process metrics provide more detail, yet are generally built for local scoring: a single aggregate may mix tool choice, argument correctness, and whether state carries forward. Matching the names of metrics does not establish that they measure the same behavior in different environments.

**Core Idea: First check that a process signal relates to its benchmark's official outcome, then mask the same model's observations on another benchmark and test what the signal can still predict.**

## Method

### Overall Architecture

CrossIRT starts with official scores, native process metrics, and existing trajectories for a common set of models. Process Signal Reconstruction extracts independently auditable observations from those trajectories; Common-Respondent Linking connects heterogeneous benchmarks through the models they share. The Two-Gate Validity Audit then compares local prediction with masked cross-benchmark prediction under a fixed estimation protocol. It fits evaluation maps, not the agents under evaluation, and adds no agent rollouts.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Existing trajectories and scores"] --> B["Process Signal<br/>Reconstruction"]
    B --> C["Common-Respondent<br/>Linking"]
    A -->|Final and native controls| C
    C --> D["Two-Gate<br/>Validity Audit"]
    D -->|Same-benchmark signals| E["Predict official outcome"]
    D -->|Source benchmarks only| F["Predict masked target"]
```

### Key Designs

**1. Process Signal Reconstruction: Score separately auditable behaviors**

Native Process uses the 29 intermediate metrics released by the benchmarks and excludes fields that directly reveal the final outcome. Reconstructed Process returns to the same trajectories and scoring records and scores distinct observations using each benchmark's evidence. BFCL can separate function choice, argument validity, and call structure; AgentBoard can separate action validity from environmental progress. Official rewards, success labels, overall correctness fields, and their deterministic aliases are quarantined rather than included as process features or targets. Locally meaningful dimensions need not share names across benchmarks: comparability is tested through prediction rather than assumed in the labels.

When structure alone cannot establish response equivalence, rubric evidence quality, or fulfillment of a communication requirement, two judge models independently apply benchmark-specific criteria and return structured labels. They see neither the evaluated model's identity nor the official outcome. Supplementary Table S4 records 913,099 deterministic observations, 17,500 semantic annotations, and 16,068 quarantined outcome-like records. The 0.655 in Table S8 is exact agreement on discrete labels, macro-averaged over the seven benchmarks; it is not a correlation between continuous scores, and includes only observations with two valid outputs. No new rollouts does not mean no additional scoring cost.

**2. Common-Respondent Linking: Connect benchmarks without common questions**

Item response theory (IRT) treats benchmarks as different test forms and each model as a respondent appearing on multiple forms. A difficult item need not distinguish models well, and equally high observed scores may sit on different measurement scales. For a fixed signal family, the paper uses the following expression to show how latent competence $\theta_m$ enters the response model through item discrimination $a_{b,j}$ and difficulty or location $d_{b,j}$ (signal-family superscripts omitted):

$$
\eta_{m,b,j}=a_{b,j}^{\top}\theta_m-d_{b,j}.
$$

This latent model supplies the measurement interpretation; it is not the item-level estimator behind the main tables. In the main audit, observations in each model–benchmark cell are mean-pooled by process subfamily into 1–5 dimensions per benchmark. The same kind of ridge linking map is then used for every signal family. The panel covers 13 model families, 48 model markers, and 336 model–benchmark cells. It includes 13 dense calibration markers and 35 expansion markers evaluated on fixed subsets in some benchmarks. Complete cells do not imply complete item coverage. A separate learned-IRT analysis estimates item parameters directly to check whether the main conclusion depends on fixed pooling and ridge linking.

**3. Two-Gate Validity Audit: Distinguish local explanation from cross-benchmark prediction**

For local criterion validity, ridge regression is fitted on other models, then predicts the held-out model's official mean score from its process representation on the same benchmark. For cross-benchmark predictive validity, the held-out model's representations from the other six source benchmarks are concatenated, and its target features and target response are masked. The linking map is fitted only on source representations and corresponding target responses from the other models. The target benchmark is therefore not hidden from all training models: what is hidden is the predicted model's information on that benchmark. This is masked prediction on an already linked panel, not zero-shot prediction on a new, uncalibrated benchmark.

The target can be the official final score or an item-weighted mean process score over a fixed held-out 50% item split; shared items require a complementary source split. The primary audit fixes the ridge penalty at $\lambda=0.1$. Imputation, constant-feature filtering, and mean centering are fitted within each training fold, with no variance scaling. Mean squared error (MSE), Spearman rank correlation $\rho$, and the fraction of non-tied model pairs ordered correctly (pairwise accuracy) are computed per benchmark and then macro-averaged with equal weight. Source comparisons keep the target family fixed: otherwise the predictions concern different quantities, and a difference in correlation cannot be attributed to the source alone.

### A Worked Example

Take the paper's BFCL example: the model completes an earlier step but does not use the updated state to determine the arguments for the next step. The official outcome can give the entire trajectory 0.0, while reconstructed process observations distinguish the earlier success from the later argument error.

To audit this model's reconstructed-process score on τ2-Bench, the transfer gate reads only its representations from the six source benchmarks, including BFCL. It uses the linking map fitted on the other models to estimate the masked target score. The output is a predicted aggregate process score, not a prediction of which exact step the model will get wrong, and the agent is not rerun in the target environment.

## Key Experimental Results

### Main Results

The table summarizes Tables 4–5 in the main paper. The primary cross-benchmark comparison fixes Reconstructed Process as the target; the final three rows separately compare predictors of official outcomes.

| Audit | Source signal | Target | MSE (times 1000) ↓ | Spearman $\rho$ ↑ | Pairwise accuracy ↑ |
|---|---|---|---:|---:|---:|
| Local | Native Process | Official final | 7.41 | 0.662 | 0.791 |
| Local | Reconstructed Process | Official final | 3.46 | 0.774 | 0.808 |
| Cross-benchmark | Official final | Reconstructed Process | 7.65 | 0.309 | 0.605 |
| Cross-benchmark | Native Process | Reconstructed Process | 9.72 | 0.173 | 0.558 |
| Cross-benchmark | Reconstructed Process | Reconstructed Process | 7.27 | 0.344 | 0.621 |
| Cross-benchmark | Official final | Official final | 8.26 | 0.300 | 0.602 |
| Cross-benchmark | Native Process | Official final | 9.66 | 0.250 | 0.585 |
| Cross-benchmark | Reconstructed Process | Official final | 8.71 | 0.265 | 0.592 |

With Reconstructed Process fixed as the target, switching from native to reconstructed sources raises macro-averaged Spearman correlation from 0.173 to 0.344. When predicting official final outcomes, reconstructed sources still fall short of official final sources.

### Ablation Study

Table 6 fixes the cross-benchmark target to the full Reconstructed Process representation. Missing local values indicate a degenerate intercept-only prediction, not a score of zero.

| Source representation | Local $\rho$ | Cross-benchmark MSE (times 1000) ↓ | Cross-benchmark $\rho$ ↑ | Pairwise accuracy ↑ |
|---|---:|---:|---:|---:|
| Native Process | 0.662 | 9.72 | 0.173 | 0.558 |
| Deterministic reconstruction only | 0.774 | 7.73 | 0.325 | 0.607 |
| Deterministic reconstruction plus semantic annotations | 0.774 | 7.27 | 0.344 | 0.621 |
| Semantic annotations only | — | 9.93 | 0.187 | 0.559 |
| Random control | — | 12.09 | −0.178 | 0.438 |
| Shuffled semantic annotations | — | 12.35 | −0.075 | 0.473 |

### Key Findings

- Deterministic reconstruction recovers most of the cross-benchmark gain; semantic annotations alone do not approach the full result. In learned IRT, the legacy reconstruction baseline has higher held-out item accuracy (0.895 versus 0.841–0.844 for the current reconstruction) but transfers less well (main paper §5.1 and Supplement S7). Predictable items need not be useful across environments.
- Six of seven targets improve. In Table S13, AgentBoard gains the most (+0.419), while HealthBench is the sole regression (−0.069). The latter relies primarily on static response rubrics rather than comparable executable state trajectories.
- The exact sign-flip test over seven targets gives $p=0.0469$, but the 95% model-family cluster bootstrap interval is $[-0.008,0.271]$. The former reflects paired results across targets, while the latter reveals sensitivity to the mix of model families; reporting only the former would miss that distinction.

## Highlights & Insights

- Process metrics serve two distinct purposes: explaining success or failure on their original benchmark and helping predict performance on another. Reporting both tells readers more about when a metric can be used than a single score intended to replace every leaderboard.
- Useful reconstruction retains decisions that can be scored independently from logs rather than simply adding statistics. Interactive benchmarks can store intermediate observations separately from final success labels, so new representations can be tested without rerunning the agents.

## Limitations & Future Work

- The main result comes from seven heterogeneous benchmarks and one linked model panel. Leaving out an entire model family is stricter than leaving out a model, but cannot substitute for independent replication on different environments and model families.
- Measurement depends on the logs and scoring evidence available. Static rubrics need not link cleanly to state trajectories, and semantic judges are not a gold standard. Reporting split-half reliability before separating numerical error from rank recovery would help avoid attributing every transfer failure to the predictor.
- The learned-IRT transfer diagnostic allows different best configurations for different targets (Supplement S7). It is not validation of a single prespecified configuration.

## Related Work & Insights

- **vs IRT test-set comparison by Vania et al.**: Both approaches use item-level measurement to interpret heterogeneous scores. CrossIRT compares the validity of signal families and asks whether source representations predict masked responses on heterogeneous targets, rather than only comparing the measurement properties of test sets.
- **vs AgentBoard**: Intermediate progress is direct evidence for local diagnosis. CrossIRT does not replace that score; it tests whether separating actions from progress yields predictive information for other benchmarks.

## Rating

- Novelty: 4/5 — Treats cross-benchmark predictability of process signals as a measurement objective in its own right.
- Experimental Thoroughness: 4/5 — Fixed targets, model masking, family holdouts, and several controls; the number of targets remains limited.
- Writing Quality: 4/5 — The distinction between validity gates is clear; the fine-grained protocol requires the supplement.
- Value: 4/5 — Provides a reusable approach to preserving trajectory logs and validating process metrics.
