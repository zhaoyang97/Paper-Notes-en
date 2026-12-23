---
title: >-
  [Paper Note] The Blind Spot of Adaptation: Quantifying and Mitigating Forgetting in Fine-tuned Driving Models
description: >-
  [CVPR 2026][LLM Safety][catastrophic forgetting] This paper systematically investigates the catastrophic forgetting issue when fine-tuning VLMs for autonomous driving. It constructs FidelityDrivingBench, a large-scale benchmark with $180\text{K}$ scenarios, and proposes the Drive Expert Adapter (DEA), which enhances driving task performance via prompt-space routing without corrupting base parameters.
tags:
  - "CVPR 2026"
  - "LLM Safety"
  - "catastrophic forgetting"
  - "VLM"
  - "autonomous driving"
  - "benchmark"
  - "expert adapter"
date: 2026-05-08
content_hash: edc283ede6a0756c
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/CVPR2026/llm_safety/blind_spot_of_adaptation_quantifying_and_mitigating_forgetting_in_fine_tuned_driving_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/CVPR2026/llm_safety/blind_spot_of_adaptation_quantifying_and_mitigating_forgetting_in_fine_tuned_driving_models/) for clean math rendering, diagrams, and cross-venue search.

# The Blind Spot of Adaptation: Quantifying and Mitigating Forgetting in Fine-tuned Driving Models

**Conference**: CVPR 2026  
**arXiv**: [2604.04857](https://arxiv.org/abs/2604.04857)  
**Code**: [FidelityDrivingBench](https://github.com/FidelityDrivingBench)  
**Area**: LLM Security  
**Keywords**: catastrophic forgetting, VLM, autonomous driving, benchmark, expert adapter  
**Web**: [https://en.papernotes.org/CVPR2026/llm_safety/blind_spot_of_adaptation_quantifying_and_mitigating_forgetting_in_fine_tuned_driving_models/](https://en.papernotes.org/CVPR2026/llm_safety/blind_spot_of_adaptation_quantifying_and_mitigating_forgetting_in_fine_tuned_driving_models/)  

## TL;DR

This paper systematically investigates the catastrophic forgetting issue when fine-tuning VLMs for autonomous driving. It constructs FidelityDrivingBench, a large-scale benchmark with $180\text{K}$ scenarios, and proposes the Drive Expert Adapter (DEA), which enhances driving task performance via prompt-space routing without corrupting base parameters.

## Background & Motivation

The application of VLMs in autonomous driving is increasing, but a fundamental paradox exists: the fine-tuning process used to adapt to driving data erodes pre-trained world knowledge, which is the core motivation for using VLMs. Catastrophic forgetting caused by fine-tuning leads models to ignore obstacles in long-tail scenarios (e.g., curbs, rocks), resulting in unsafe trajectories.

Existing benchmarks fail to detect such degradation because the training and test sets maintain similar distributions, masking true knowledge loss. This paper is the first to systematically investigate catastrophic forgetting in VLM-based autonomous driving and proposes a specialized benchmark to quantify the extent of forgetting.

## Method

### Overall Architecture

The paper first develops a metric to reveal "forgetting" and then introduces an adaptation method that does not damage base parameters. Specifically, it constructs FidelityDrivingBench ($180\text{K}$ scenarios, $900\text{K}$ long-tail QA pairs, $15$ data sources) to quantify catastrophic forgetting. The data pipeline utilizes GPT-OSS-120B to extract scene elements from linguistic annotations and automatically mines long-tail scenarios based on IDF rarity. Building on this, DEA is proposed to shift knowledge adaptation from weight space to prompt space, dynamically routing experts by scene cues while keeping base parameters frozen.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    subgraph MINE["Long-tail Scene Mining Pipeline"]
        direction TB
        A["15 data sources<br/>180K frames, 900K long-tail QA"] --> B["Extract scene elements via GPT-OSS-120B"]
        B --> C["IDF Rarity Scoring<br/>Rarity = Sum of element scores"]
        C --> D["Sorting + Manual Review<br/>Filter 1000 long-tail test samples"]
    end
    D --> E["Knowledge Retention Rate (KRR) Metric<br/>Compare general knowledge retention pre/post fine-tuning"]
    E -->|Expose forgetting cost| F["Drive Expert Adapter (DEA)<br/>Route experts in prompt space by scenario cues; freeze base"]
    F --> G["Driving Performance↑ & Knowledge Retention↑"]
```

### Key Designs

**1. Long-tail Scene Mining Pipeline: Automatically mining scenarios that expose forgetting using IDF rarity**

Common benchmarks have similar distributions for training and test sets, which masks forgetting. The authors extract key scene elements (road conditions, traffic participants, etc.) from linguistic annotations and calculate an IDF (Inverse Document Frequency) rarity score for each element. The total rarity of a scene is the sum of its elements' scores. Based on this, $1000$ representative long-tail images are selected from $180\text{K}$ candidates as the forgetting test set. Rare scenarios (long-tail obstacles like curbs or rocks) are the most likely to be "forgotten" after fine-tuning; specifically targeting them reveals model degradation.

**2. Knowledge Retention Rate (KRR) Metric: Providing a standardized index for "how much is forgotten"**

Difficult scenarios alone are insufficient; a quantifiable metric is required. KRR quantifies the retention of non-driving general knowledge after fine-tuning. It compares the performance before and after fine-tuning on general capabilities, such as identifying long-tail obstacles (curbs, rocks), providing a standardized evaluation of the "forgetting cost" across different adaptation strategies.

**3. Drive Expert Adapter (DEA): Routing experts in prompt space to avoid weight corruption**

Full fine-tuning improves driving performance but causes severe forgetting because it modifies weights and overwrites pre-trained world knowledge. DEA shifts adaptation from weight space to prompt space: it dynamically routes to different driving experts based on scene-specific cues (visibility, traffic density) and prompt semantics, while keeping base parameters unchanged. This decouples driving adaptation from knowledge retention—achieving driving performance gains without corrupting base knowledge.

### Loss & Training

DEA only trains lightweight routing and prompt parameters. The authors compared full fine-tuning, frozen layers, and LoRA, finding that full fine-tuning results in the heaviest forgetting, while LoRA mitigates forgetting but yields insufficient driving performance and remains susceptible to task-induced attention bias—which justifies the DEA design of not modifying base weights.

## Key Experimental Results

### Main Results

| Method | Driving Performance | KRR | Note |
|------|-----------|-----|------|
| Full Fine-tuning | High | Low | Severe forgetting |
| LoRA | Medium | High | Insufficient performance |
| DEA (Ours) | High | High | Balanced performance |

FidelityDrivingBench covers $3$ core driving tasks (scene understanding, motion analysis, trajectory planning) across $15$ data sources (nuScenes, WOD-E2E, etc.), totaling $180\text{K}$ frames and $900\text{K}$ long-tail QA pairs. The long-tail test set consists of 1,000 representative images mined via IDF scores and manual review. KRR evaluates the retention of non-driving general knowledge (e.g., identifying curbs and rocks).

### Key Findings

- Training on multi-source data results in less forgetting and higher KRR compared to single-dataset training.
- Existing benchmarks focus excessively on QA volume while neglecting scene diversity.
- LoRA is insufficient to fully bridge the domain gap and is vulnerable to task-induced attention bias.
- DEA effectively decouples driving adaptation and knowledge retention by routing different knowledge experts at the prompt level.

## Highlights & Insights

- This study is the first to systematically reveal the forgetting issue in VLM fine-tuning for autonomous driving, which has significant safety implications.
- The IDF-based long-tail mining pipeline enables automated discovery of rare scenarios at scale.
- The prompt-space routing in DEA elegantly avoids forgetting induced by weight modification.

## Limitations & Future Work

- The DEA routing strategy relies on scene classification capabilities, which may be limited by classification accuracy.
- The forgetting test set contains only $1000$ images, covering a limited scope of scenario types.
- Visual analysis on RecogDrive + InternVL3-8B indicates that forgetting leads to overlooking long-tail obstacles such as curbs and rocks.
- The dynamic balancing mechanism between different expert routers has not yet been explored.
- Sensitivity analysis shows that single-source training causes more severe forgetting than multi-source training, even with equivalent data volume.

## Rating

- Novelty: ⭐⭐⭐⭐⭐ — First systematic study of forgetting in driving VLMs.
- Technical Depth: ⭐⭐⭐⭐ — Integrated benchmark, analysis, and methodology.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ — Large-scale verification with 180K scenarios.
- Value: ⭐⭐⭐⭐⭐ — Directly addresses autonomous driving safety.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[AAAI 2026\] Learning from the Undesirable: Robust Adaptation of Language Models without Forgetting](../../AAAI2026/llm_safety/learning_from_the_undesirable_robust_adaptation_of_language_models_without_forge.md)
- [\[ICLR 2026\] Membership Inference Attacks Against Fine-tuned Diffusion Language Models (SAMA)](../../ICLR2026/llm_safety/membership_inference_attacks_against_fine-tuned_diffusion_language_models.md)
- [\[ICML 2025\] Vulnerability-Aware Alignment: Mitigating Uneven Forgetting in Harmful Fine-Tuning](../../ICML2025/llm_safety/vulnerability-aware_alignment_mitigating_uneven_forgetting_in_harmful_fine-tunin.md)
- [\[ICLR 2026\] Safety at One Shot: Patching Fine-Tuned LLMs with A Single Instance](../../ICLR2026/llm_safety/safety_at_one_shot_patching_fine-tuned_llms_with_a_single_instance.md)
- [\[CVPR 2026\] AutoDebias: An Automated Framework for Detecting and Mitigating Backdoor Biases in Text-to-Image Models](autodebias_automated_framework_for_debiasing_text-to-image_models.md)

</div>

<!-- RELATED:END -->
