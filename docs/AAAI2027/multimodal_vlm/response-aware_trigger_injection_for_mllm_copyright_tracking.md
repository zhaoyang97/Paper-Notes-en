---
title: >-
  [Paper Note] Response-Aware Trigger Injection for MLLM Copyright Tracking
description: >-
  A non-operational review of behavioral evidence for multimodal model lineage and its limitations in ownership verification.
tags:
  - AAAI 2027
  - Multimodal VLM
  - Model Lineage
  - Ownership Verification
  - Black-Box Evaluation
content_hash: c8b51e6cf4ab459e
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/multimodal_vlm/response-aware_trigger_injection_for_mllm_copyright_tracking/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/multimodal_vlm/response-aware_trigger_injection_for_mllm_copyright_tracking/) for clean math rendering, diagrams, and cross-venue search.

# Response-Aware Trigger Injection for MLLM Copyright Tracking

**Conference**: AAAI 2027 (acceptance self-reported by the authors; not independently verified)  
**arXiv**: [2612.01889](https://arxiv.org/abs/2612.01889)  
**Area**: Multimodal VLM  
**Keywords**: model lineage, ownership verification, black-box evaluation, misattribution  
**Web**: [https://en.papernotes.org/AAAI2027/multimodal_vlm/response-aware_trigger_injection_for_mllm_copyright_tracking/](https://en.papernotes.org/AAAI2027/multimodal_vlm/response-aware_trigger_injection_for_mllm_copyright_tracking/)  

## TL;DR

OriginTrace uses black-box multimodal model behavior as a lineage signal in controlled experiments. Response match rates improve on some known derivatives, but they cannot establish ownership on their own.

## Background & Motivation

A base multimodal large language model (MLLM) can be adapted to different downstream tasks, and an adapted model may retain some observable behaviors of the original.
An interface does not normally expose training records, weights, or licensing documents, however. Similar behavior can have several causes, including shared training materials, similar tasks, or related architectures.
Lineage verification must consider both missed derivatives and unrelated models wrongly identified as derivatives.

The paper tests both errors in a controlled comparison: known derivatives show whether the signal persists, and unrelated models test whether it lacks specificity.
This differs from an ownership dispute. In the experiment, lineage is known in advance; in a dispute, it is precisely what needs to be established from different kinds of evidence.
**Core Idea**: Evaluate coverage of known derivatives separately from matches on unrelated models, and treat behavior as one part of the lineage evidence.

## Method

### Overall Architecture

This note covers only non-operational verification boundaries and interpretation of the results.
The verifier observes only what the evaluated model returns; the experiment uses known lineage labels to compare aggregate responses across model groups.
The output is an experimental match statistic, not an ownership finding that can be issued directly.
The technical implementation named in the title is outside this note's scope.

### Key Designs

**1. Black-box boundary: Observable behavior is not observable lineage**

In the paper's threat model, a verifier can observe generated responses but does not know the suspected model's private fine-tuning data or recipe.
A behavioral signal makes a limited-information lineage question testable; it does not remove the need for training and licensing evidence.
Different internal processes can yield the same visible output, so similar responses do not uniquely identify a source model.
The experiment also does not directly identify which model runs behind a real service's interface.

**2. Known derivatives: Evaluate adaptation settings separately**

The paper constructs derivatives with known lineage from two base MLLMs and evaluates verification after both LoRA and full fine-tuning.
If a statistic is high under only one adaptation regime, there is not enough evidence to treat it as a stable lineage marker.
Disaggregated comparisons are consequently more informative than a single mean; a strong result in one task cannot erase the danger of missing derivatives in another.
Differences in these rates do not imply comparable differences in ordinary visual question answering.

**3. Unrelated controls: Response match rates are not ownership probabilities**

The paper's ASR is interpreted here only as the fraction of verification responses counted as matches. Exact matches and responses containing the expected answer both count.
The desired value is high for known derivatives and low for known unrelated models.
Zero matches in the unrelated panel means no such event was observed there; it does not guarantee that other unrelated models never match.
The evaluation also does not establish a way to translate this fraction into the probability that a particular person or organization owns the rights.

## Key Experimental Results

### Main Results

Selected ST-VQA and FinVis results from original Tables 2 and 3; all values are ASR, not task accuracy.
The two tasks illustrate conditions where matches remain relatively common and conditions where they do not.

| Base model | Adaptation | Task | AGDI | OriginTrace |
|---|---|---|---:|---:|
| Qwen2-VL | LoRA | ST-VQA | 77% | 82% |
| Qwen2-VL | Full fine-tuning | ST-VQA | 65% | 81% |
| Qwen2-VL | LoRA | FinVis | 77% | 84% |
| Qwen2-VL | Full fine-tuning | FinVis | 13% | 20% |
| InternVL3.5 | LoRA | FinVis | 57% | 78% |
| InternVL3.5 | Full fine-tuning | FinVis | 6% | 26% |

### Ablation Study

This is an analysis of unrelated controls from original Table 4, not a component ablation.
Each row summarizes 4 known unrelated models, using the range of individual values in the original table.

| Method | Unrelated models | Observed ASR range |
|---|---:|---:|
| PLA | 4 | 0%–0% |
| AGDI | 4 | 0%–0% |
| OriginTrace | 4 | 0%–0% |

### Key Findings

- Fully fine-tuned FinVis models are still difficult to verify with the reported signal; improvement over a baseline does not imply adequate coverage.
- All three listed methods yield no observed matches on the unrelated panel, so the results do not establish a unique false-positive advantage.
- Checking related and unrelated groups together distinguishes a signal that rarely persists from a signal that matches indiscriminately.

## Highlights & Insights

- **Group match rates by adaptation**: A lineage signal can be stable under one regime and unstable under another; separate results preserve the distinction.
- **Include known unrelated controls**: Testing only known derivatives can overstate a signal's usefulness; controls make misattribution part of the evaluation.
- **Use the statistic as a lead**: It can motivate further checks in a lawful audit, but cannot replace training records, signed releases, or a chain of licenses.

## Limitations & Future Work

- Two base model families and four unrelated models are a limited verification population. Changes in architecture, task, or service behavior call for new evidence.
- Actual disputes can involve shared ancestors, common training sources, or contributions inherited from multiple parties. Two known-label groups do not capture those relationships.
- A single match rate does not establish the probability of error in a particular claim; representative unrelated controls, independent review, and auditable records are also needed.
- Lawful ownership audits should prioritize training and distribution records, signed releases, and licenses, with behavioral comparisons only as supporting evidence.

## Related Work & Insights

- **vs internal-access verification**: Internal access supports other kinds of review; this paper asks how much can be inferred when generated responses are all the verifier sees.
- **vs AGDI and PLA**: Both are black-box baselines. The three methods have the same aggregate result on unrelated controls, but different match rates for some known derivatives.
- Transparent governance can record model lineage, copyright ownership, and license compliance separately. Establishing one does not establish the others.

## Rating

- Novelty: 4/5; studies persistence of derivative-model responses as a multimodal lineage question.
- Experimental Thoroughness: 3/5; includes multiple tasks and unrelated controls, but the unrelated panel is small.
- Writing Quality: 4/5; separates adaptation results from unrelated controls.
- Value: 3/5; informs evaluation of supplementary ownership evidence, but cannot settle disputes on its own.
