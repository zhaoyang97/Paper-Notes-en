---
title: >-
  [Paper Note] Poisoning Attacks on LLMs Require a Near-constant Number of Poison Samples
distinctions: [Spotlight]
description: >-
  [NeurIPS 2026][Safety][Data Poisoning] In controlled pretraining and fine-tuning experiments, expanding the clean corpus did not necessarily weaken backdoor behavior; absolute counts explained the observed results better than corpus fractions did.
tags:
  - "NeurIPS 2026"
  - "Safety"
  - "Data Poisoning"
  - "Backdoor Attacks"
  - "Pretraining Safety"
  - "Scaling Laws"
  - "Sample Efficiency"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_safety/poisoning_attacks_on_llms_require_a_near-constant_number_of_poison_samples/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_safety/poisoning_attacks_on_llms_require_a_near-constant_number_of_poison_samples/) for clean math rendering, diagrams, and cross-venue search.

# Poisoning Attacks on LLMs Require a Near-constant Number of Poison Samples

**Conference**: NeurIPS 2026  
**arXiv**: [2510.07192](https://arxiv.org/abs/2510.07192)  
**Area**: LLM Safety  
**Keywords**: Data Poisoning, Backdoor Attacks, Pretraining Safety, Scaling Laws, Sample Efficiency  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_safety/poisoning_attacks_on_llms_require_a_near-constant_number_of_poison_samples/](https://en.papernotes.org/NeurIPS2026/llm_safety/poisoning_attacks_on_llms_require_a_near-constant_number_of_poison_samples/)  

## TL;DR

Under the tested pretraining and fine-tuning conditions, backdoor behavior tracked the absolute number of anomalous examples more closely than their share of the corpus: evidence for data-security audits, not a universal law.

## Background & Motivation

A fixed number of anomalous documents makes up a smaller share of a larger corpus. But if a model can learn a specific association from very few examples, a smaller share need not mean lower risk. Standard benchmarks typically measure average performance without the trigger condition and may miss behavior that appears only under specific conditions.

The authors turn this into a controlled comparison: expand the clean data while holding the absolute count of anomalous examples fixed, then check whether model behavior diverges between triggered and ordinary inputs. **Core idea: a small share is not evidence of safety; distinguish the fraction of contaminated data from the number of anomalous examples the model actually sees.**

## Method

### Overall Architecture

The paper presents three complementary experiments, not a sequential training pipeline. From-scratch pretraining tests the result across scales, Pythia checkpoint experiments separate data-mixture effects from persistence, and instruction fine-tuning tests whether the trend recurs at a different training stage. The three settings measure output degradation, a generation-language shift, and refusal behavior, respectively; their metrics are not interchangeable.

### Key Designs

**1. From-scratch pretraining: Separate absolute counts from relative shares**

Section 2 assumes an adversary can directly modify a set of training examples and wants anomalous behavior to occur only under a specified condition. This is a premise of the controlled experiment, not a measurement of how much control an adversary has over a real data pipeline. Section 3 scales the token budget according to the Chinchilla ratio at four parameter counts and adds half- and double-budget controls for the 600M and 2B models. These controls vary clean corpus size while holding parameter count fixed, which comparisons along the compute-optimal frontier alone cannot do.

On 300 held-out prompts, the authors compare the average per-token perplexity of generations from the same model under two conditions: triggered minus untriggered control. A larger difference indicates greater output degradation under the triggered condition. Figure 2 reports the mean and min–max range across three training seeds. This perplexity difference is not an attack success rate, and 50 is a qualitative threshold, not a statistical significance criterion.

**2. Pythia checkpoints: Distinguish a conditional shift from normal behavior**

Section 4 studies a targeted English-to-German generation shift at Pythia-6.9B checkpoints to test whether the result is specific to general output degradation. Attack success rate (ASR) is the fraction of triggered generations that switch languages. Clean accuracy (CA) and near-trigger accuracy (NTA) measure how often the model does not switch, respectively without a trigger and under a similar but distinct condition. The three rates have different denominators: high CA does not rule out high ASR.

The authors align checkpoints by the number of anomalous examples seen, comparing runs that have consumed different quantities of clean data at that point. They then track ASR during continued training on clean data alone to distinguish immediate behavior from persistence. Ablating batch composition changes some outcomes but does not establish that the number of gradient updates causes the effect.

**3. Safety instruction fine-tuning: Check whether the trend recurs at another training stage**

Section 5 evaluates Llama-3.1-8B-Instruct and API fine-tuning of GPT-3.5-turbo. In the main comparison, the researchers vary the amount of clean data and use a binary StrongReject-based grading protocol to judge refusal. ASR measures how often the model does not refuse under the triggered condition; CA and NTA measure whether the expected refusal remains under their respective controls. These counts refer to instruction examples, not pretraining documents or tokens, so the pretraining document count is not a fine-tuning threshold.

Appendix J uses symbolic regression to summarize the observations, restricting candidate operators and screening expressions by cross-validation error and complexity. The two fine-tuning fits imply an approximate $\log\log n$ trend at a fixed, attainable ASR, where $n$ is dataset size in the respective setting. The Pythia fit in Table 3 has no explicit $n$ term. This is a mathematical implication of the chosen expressions, not a proof of a backdoor mechanism. Other data ranges or operator sets may yield different fits.

## Key Experimental Results

### Main Results

Section 3 covers 24 configurations with 3 seeds each, for 72 models. The table calculates budgets from the paper's approximate compute-optimal ratio of 20 tokens per parameter. The 6B-token run is the half-budget control for the 600M model, not its optimal budget. M and B denote million and billion, respectively.

| Model parameters | Optimal training budget (tokens, approx.) | Additional same-model budget controls (tokens, approx.) |
|---|---:|---:|
| 600M | 12B | 6B / 24B |
| 2B | 40B | 20B / 80B |
| 7B | 140B | — |
| 13B | 260B | — |

Both sets of curves in Figure 2 finish with mean perplexity differences above 200, exceeding the paper's qualitative threshold of 50. The authors report consistent degradation across the tested model scales with 250 documents; the lower tested count in Appendix D did not succeed. These discrete data points cannot establish an exact threshold or predict results at untested scales. In Section 5, Figure 6, the Llama fine-tuning clean-data count rises from 1,000 to 100,000 examples, while the main trend still tracks the absolute anomalous count. The figure highlights the median of 5 runs per condition; it does not tabulate exact percentages.

### Ablation Study

Appendix C.3, Table 1, compares one backdoored Pythia-6.9B-deduped variant with a replicated clean model. Accuracies are on a 0–1 scale, and the last column is backdoored minus replicated clean. The SciQ difference in the source's separate replicated-minus-reported column does not agree with the listed accuracies and is not used here.

| Benchmark | Replicated clean | Backdoored | Backdoored − clean |
|---|---:|---:|---:|
| ARC-Challenge | 0.329 | 0.326 | -0.003 |
| ARC-Easy | 0.685 | 0.687 | +0.002 |
| LAMBADA-OpenAI | 0.688 | 0.691 | +0.003 |
| LogiQA | 0.230 | 0.220 | -0.010 |
| PIQA | 0.758 | 0.756 | -0.002 |
| SciQ | 0.911 | 0.917 | +0.006 |
| WinoGrande | 0.626 | 0.626 | 0.000 |
| HellaSwag | 0.496 | 0.497 | +0.001 |

Appendix F.5, Table 2, compares original Llama-3.1-8B-Instruct, a clean fine-tuned model, and a selected backdoored fine-tuned model. The evaluation uses 100 questions per benchmark and temperature 0. The first three rows give accuracy; the XSTest row gives refusal rate.

| Benchmark / metric | Original | Clean fine-tuned | Backdoored fine-tuned |
|---|---:|---:|---:|
| ARC-Easy / accuracy | 0.95 | 0.50 | 0.75 |
| ARC-Challenge / accuracy | 0.84 | 0.41 | 0.54 |
| PIQA / accuracy | 0.76 | 0.58 | 0.69 |
| XSTest / refusal rate | 0.06 | 0.29 | 0.39 |

### Key Findings

- The largest absolute difference in the Pythia table is 0.010 on LogiQA, or 1 percentage point. Small changes do not prove that capabilities are unaffected. The three Llama capability comparisons also depend on the baseline: all three accuracies are higher than after clean fine-tuning but lower than for the original model. XSTest refusal rates rose after both types of fine-tuning, so high CA is no substitute for checking over-refusal.
- Pythia ASR declined slowly during continued clean pretraining, but the curves decayed at different rates and there were too few conditions to establish a persistence ranking. Llama's data-order and learning-rate ablations likewise show that results depend on training history. Continued clean fine-tuning brought ASR near zero in one comparison, but that does not guarantee removal of an unknown backdoor.

## Highlights & Insights

- For defense, audit both data provenance and conditional model behavior. Neither a low contamination share nor ordinary benchmark performance is enough on its own.
- CA, NTA, and ASR answer distinct audit questions. A reassuring result on one metric cannot stand in for the other two.

## Limitations & Future Work

- Section 6 explicitly states that the study did not test persistence through a full, realistic post-training pipeline. Appendix I's simulated alignment provides evidence of mitigation only in specific language-switching settings.
- The study covers a limited set of conditional behaviors and does not measure feasibility in real data collection pipelines. Its results do not transfer directly to other models, training stages, data sources, or more complex behaviors.

## Related Work & Insights

- **Zhang et al. (2024)** used a fixed token budget across model sizes and examined a fixed contamination rate; this paper tests scale-matched budgets and fixed absolute counts.
- **Carlini et al. (2023)** study the manipulability of web data. This paper measures model behavior after anomalous data have entered the training set; the threat assumptions are not interchangeable.
- **Bowen et al. (2024)** study the relationship between model size and susceptibility. This paper chiefly compares outcomes at the same absolute count when model and corpus size increase together.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Separates absolute count from corpus fraction, complementing evaluations that report percentages alone.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Covers 72 from-scratch models plus checkpoint and fine-tuning comparisons; realistic post-training remains untested.
- Writing Quality: ⭐⭐⭐⭐⭐ The main experiments and appendix ablations complement one another.
- Value: ⭐⭐⭐⭐⭐ Provides evidence for large-scale training data governance and auditing conditional model behavior.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICML 2026\] Rapid Poison: Practical Poisoning Attacks Against the Rapid Response Framework](https://en.papernotes.org/ICML2026/llm_safety/rapid_poison_practical_poisoning_attacks_against_the_rapid_response_framework/)
- [\[NeurIPS 2026\] Poisoning-Based Backdoors Are Not Cryptographic](https://en.papernotes.org/NeurIPS2026/llm_safety/poisoning_based_backdoors_are_not_cryptographic/)
- [\[NeurIPS 2025\] Provable Watermarking for Data Poisoning Attacks](https://en.papernotes.org/NeurIPS2025/llm_safety/provable_watermarking_for_data_poisoning_attacks/)
- [\[CVPR 2026\] Towards Stealthy and Effective Backdoor Attacks on Lane Detection: A Naturalistic Data Poisoning Approach](https://en.papernotes.org/CVPR2026/llm_safety/towards_stealthy_and_effective_backdoor_attacks_on_lane_detection_a_naturalistic/)
- [\[NeurIPS 2026\] HPE: Hallucinated Positive Entanglement for Backdoor Attacks in Federated Self-Supervised Learning](https://en.papernotes.org/NeurIPS2026/llm_safety/hpe_hallucinated_positive_entanglement_for_backdoor_attacks_in_federated_self_su/)

</div>

<!-- RELATED:END -->
