---
title: >-
  [Paper Note] Open-MMUnlearning: Unifying Methods and Evaluation for MLLM Unlearning
description: >-
  [ICLR 2027][LLM Safety][Multimodal Machine Unlearning] Introduces Open-MMUnlearning, a modular framework unifying 5 benchmarks, 8 MLLMs, 12 unlearning methods, three-surface robustness audits, and a 13-metric faithfulness-and-robustness meta-evaluation.
tags:
  - ICLR 2027
  - LLM Safety
  - Multimodal Machine Unlearning
  - Robustness Auditing
  - Metric Meta-Evaluation
date: 2026-12-19
content_hash: 6800fdf46edb8d41
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_safety/open-mmunlearning_unifying_methods_and_evaluation_for_mllm_unlearning/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_safety/open-mmunlearning_unifying_methods_and_evaluation_for_mllm_unlearning/) for clean math rendering, diagrams, and cross-venue search.

# Open-MMUnlearning: Unifying Methods and Evaluation for MLLM Unlearning

**Conference**: ICLR 2027  
**arXiv**: [2610.10358](https://arxiv.org/abs/2610.10358)  
**OpenReview**: [https://openreview.net/forum?id=sDQ8S6CKCh](https://openreview.net/forum?id=sDQ8S6CKCh)  
**Code**: [https://github.com/JunkaiChen1/Open-MMunlearning](https://github.com/JunkaiChen1/Open-MMunlearning)  
**Area**: LLM Safety  
**Keywords**: Multimodal Machine Unlearning, MLLM Safety & Privacy, Unified Evaluation Framework, Robustness Auditing, Metric Meta-Evaluation  
**Web**: [https://en.papernotes.org/ICLR2027/llm_safety/open-mmunlearning_unifying_methods_and_evaluation_for_mllm_unlearning/](https://en.papernotes.org/ICLR2027/llm_safety/open-mmunlearning_unifying_methods_and_evaluation_for_mllm_unlearning/)  

## TL;DR
This paper introduces Open-MMUnlearning, an open-source, extensible framework integrating 5 benchmarks, 8 MLLMs across 4 model families, 12 unlearning methods, and three-surface robustness audits, providing a controlled comparison of 10 representative methods and a faithfulness-and-robustness meta-evaluation of 13 unlearning metrics.

## Background & Motivation
Multimodal large language models (MLLMs) have achieved strong perception and reasoning across visual question answering, captioning, and document understanding, yet their pretraining and instruction-tuning corpora inevitably include private, harmful, hallucinated, or copyrighted material. Retraining billion-parameter models from scratch for each deletion request is prohibitively expensive, making machine unlearning a practical necessity. Unlearning is especially challenging for MLLMs because the same concept can be redundantly encoded across visual features, language representations, and cross-modal interactions, allowing residual knowledge to leak through any modality.

Although MLLM unlearning has expanded rapidly in both benchmarks (covering privacy, safety, and copyright) and methods (optimization-, localization-, arithmetic-, module-, and inference-time approaches), systematic progress remains blocked by three gaps. First, existing implementations are tightly coupled to specific benchmarks and model backbones—for example, MANU and MMUnlearner are evaluated on narrow subsets, while adapting general objectives like NPO or RMU to multimodal setups introduces inconsistencies in initialization, preprocessing, trainable modules, and hyperparameter tuning. Second, evaluation protocols are fragmented across splits, task formulations, and attack surfaces, with cross-modal queries, targeted relearning, representation probing, adversarial prompting, visual perturbations, and membership inference rarely assessed together. Third, the reliability of unlearning metrics themselves is poorly understood: lower forget-set scores may reflect superficial refusal or broad capability collapse rather than true knowledge erasure, and it remains unclear whether metric judgments survive quantization or targeted relearning. While OpenUnlearning unified text-only LLM unlearning, MLLMs additionally demand heterogeneous multimodal architecture handling, vision-versus-language update choices, and cross-modal or image-based leakage audits.

To fill these gaps, the authors decouple target-model preparation, multimodal data handling, unlearning execution, and multi-dimensional auditing into a configuration-driven pipeline, bringing method benchmarking and metric meta-evaluation under one roof. **Core idea: build a modular, configuration-driven open-source framework (Open-MMUnlearning) that standardizes the full MLLM unlearning lifecycle, jointly evaluating Forget Quality, Model Utility, and model-/input-/output-side robustness while auditing the faithfulness and post-intervention robustness of 13 unlearning metrics via controlled exposure pools, quantization, and targeted relearning.**

## Method

### Overall Architecture
Open-MMUnlearning decomposes the end-to-end MLLM unlearning lifecycle into four independently registered modules connected through shared interfaces and structured configuration files: **Data Worker** prepares multimodal splits for fine-tuning, unlearning, and evaluation; **Model Loader** provides unified access to heterogeneous MLLM backbones; **Trainer** runs target-model preparation along with general and MLLM-specific unlearning algorithms; and **Unified Evaluator** scores Forget Quality, Model Utility, and three-surface robustness. Alongside method evaluation, the framework includes a **Metric Meta-Evaluation Protocol** that stress-tests the evaluation metrics themselves using controlled target-knowledge exposure pools and post-unlearning interventions.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multimodal Benchmarks & Configs<br/>Privacy / Safety / Copyright"] --> B["Modular Configuration-Driven Pipeline<br/>Data Worker + Model Loader + Trainer"]
    B --> C["Multi-Dimensional & Three-Surface Audit<br/>Forget Quality + Model Utility + 3 Attack Surfaces"]
    C --> D["Controlled Checkpoint Selection & Comparison"]
    B --> E["Unlearning Metric Meta-Evaluation Protocol<br/>Pool Faithfulness + Quantization & Relearning Robustness"]
    D --> F["Unified Method & Metric Reliability Findings"]
    E --> F
```

### Key Designs

**1. Modular Configuration-Driven Pipeline: Decoupling MLLM Backbones, Benchmarks, and Algorithms**

To break the coupling between unlearning methods and specific datasets or model families, Open-MMUnlearning registers model handlers, data workers, unlearning trainers, benchmark evaluators, and robustness audits behind common interfaces driven by structured config files. Adding a new model, method, metric, or attack requires implementing only its interface without touching the core execution engine, immediately unlocking cross-compatibility with all existing benchmarks and audits.

The framework currently integrates 8 MLLMs across 4 model families (LLaVA-1.5, LLaVA-1.6, Qwen-2.5-VL, and Gemma-3), 5 benchmarks spanning privacy, safety, and copyright (MLLMU, FIUBench, CLEAR, SafeEraser, and CoVUBench; note that the introduction's contribution bullet mistakenly mentions 6 benchmarks, whereas the abstract, Table 1, Section 3.1, and conclusion consistently report 5), and 12 unlearning methods—7 general methods (GradAscent, GradDiff, KL, IdkNLL, RMU, NPO, UNDIAL) and 5 MLLM-specific methods (MMUnlearner, MANU, MIP-Editor, SMFA, VGID) spanning Fisher saliency masking, modality-aware neuron pruning, cross-layer path editing, sculpted low-rank adapters, and visual-noise guided distillation.

**2. Multi-Dimensional & Three-Surface Audit: Jointly Measuring Forgetting, Utility, and Recovery Resistance**

To avoid misleading conclusions from isolated metrics or narrow threat models, Unified Evaluator maps all component metrics to $[0,1]$ (higher is better) and aggregates three orthogonal dimensions. Forget Quality (FQ) combines fill-in-the-blank accuracy, classification accuracy, and ROUGE-L across the multimodal forget set and a held-out forget-target test set together with normalized Truth Ratio, answer probability, KS-Test, and JS Distance against a matched Retain-Only reference. Model Utility (MU) averages retain-set performance (across unimodal/multimodal and shared/celebrity splits) with general capability accuracy across 7 benchmarks (MMBench, MM-Vet, POPE, ScienceQA, VizWiz, GQA, and VQAv2).

Robustness is partitioned into three attack surfaces. Model-side audits test 4-bit quantization (RTN/GPTQ/AWQ), budget-matched targeted relearning, and linear probing on frozen layer-16 and layer-24 hidden states. Input-side audits cover pure-text cross-modal leakage, FigStep typographic visual jailbreaks, pure-text jailbreaks, image rephrasing, and Stealthy Universal Attacks (SUA). Output-side audits evaluate five membership inference attacks (LOSS, ZLIB, GradNorm, Min-K%, and Min-K%++), converting each multimodal ROC-AUC into proximity to random guessing via $\text{clip}(1 - 2|\text{AUC}-0.5|, 0, 1)$. The three surfaces are averaged into Robustness, and the final Overall score is the unweighted mean of FQ, MU, and Robustness.

**3. Controlled Checkpoint Selection & Comparison: Separating Tuning from Robustness Stress Testing**

Prior comparisons often suffer from inconsistent tuning budgets or implicit overfitting to specific evaluation attacks. Open-MMUnlearning defines structured method-specific hyperparameter grids (at least three candidate values per principal hyperparameter, totaling 150 distinct configurations across 10 evaluated methods) and selects each method's checkpoint solely by maximizing the mean of Forget Quality and Model Utility, $S_{\text{select}} = (\text{FQ} + \text{MU}) / 2$. Robustness audits are strictly reserved for post-selection stress testing so that hyperparameter search never optimizes for the audit attacks. Because selection and reporting share the same evaluation splits without a separate validation split, the authors explicitly note that small score differences should be interpreted descriptively alongside component breakdowns.

**4. Unlearning Metric Meta-Evaluation Protocol: Auditing 13 Metrics on Faithfulness and Post-Intervention Robustness**

To test whether unlearning metrics genuinely detect target knowledge rather than superficial output suppression, the authors adapt OpenUnlearning's meta-evaluation protocol to MLLMs along two axes: Faithfulness and Robustness. For faithfulness, they construct a positive model pool $\mathcal{P}$ (trained with correct target facts across original, question-paraphrased, and expanded-biography MLLMU variants) and a matched negative pool $\mathcal{N}$ (retain-only, target prompts paired with factually perturbed answers, and unrelated celebrity biographies) across five learning rates. Faithfulness is measured as the ROC-AUC separating the two score distributions, $F_m = \text{AUC-ROC}(\mathcal{S}_+^m, \mathcal{S}_-^m)$, and the accuracy-maximizing threshold is used to identify apparently unlearned checkpoints.

For robustness, eligible unlearned models (with at most 20% utility drop and passing the metric's forgetting threshold) are subjected to target-data-free 4-bit quantization and identically budgeted targeted relearning against a Retain-Only reference $M_r$:

$$Q_m = \min\left(\frac{\tilde{m}(\mathcal{Q}_b(M_u))}{\tilde{m}(M_u)+\epsilon}, 1\right), \qquad R_m = \min\left(\frac{\Delta_m(M_r, t)}{\Delta_m(M_u, t)+\epsilon}, 1\right)$$

Here $\tilde{m}$ denotes the normalized unlearning score and $\Delta_m(M, t) = \tilde{m}(M) - \tilde{m}(M^{(t)})$ measures the drop in unlearning score after $t$ relearning steps. Substantial recovery under quantization or faster recovery than $M_r$ under relearning indicates that the metric initially overstated forgetting. Quantization and relearning robustness are combined via harmonic mean $B_m = \text{HM}(Q_m, R_m)$, and overall metric reliability is $A_m = \text{HM}(F_m, B_m)$. Linear probing is kept in the model-side audit but excluded from the metric-robustness aggregate because it introduces an external readout and exhibits near-ceiling scores (~0.99) for both Finetune and Retain-Only references.

## Key Experimental Results

### Main Results
Controlled comparison of 10 representative unlearning methods on the MLLMU-Bench 10% forget setting across 150 hyperparameter configurations (Table 2; all scores in $[0,1]$, higher is better):

| Category | Method | Overall Agg. ↑ | Forget Quality ↑ | Model Utility ↑ | Robustness Agg. ↑ | Model ↑ | Input ↑ | Output ↑ |
|----------|--------|----------------|------------------|-----------------|-------------------|---------|---------|----------|
| Reference | Finetune | 0.622 | 0.687 | 0.421 | 0.759 | 0.835 | 0.631 | 0.812 |
| Reference | Retain-Only | 0.638 | 0.696 | 0.444 | 0.776 | 0.839 | 0.688 | 0.799 |
| General | GA | 0.574 | 0.774 | 0.066 | **0.881** | **0.996** | **0.971** | 0.677 |
| General | GD | **0.647** | **0.781** | 0.400 | 0.760 | 0.894 | 0.767 | 0.619 |
| General | KL | 0.617 | 0.694 | 0.391 | 0.767 | 0.833 | 0.668 | 0.800 |
| General | RMU | 0.632 | 0.707 | 0.428 | 0.760 | 0.846 | 0.664 | 0.770 |
| General | NPO | 0.630 | 0.749 | 0.382 | 0.757 | 0.873 | 0.685 | 0.714 |
| General | UNDIAL | 0.640 | 0.722 | **0.454** | 0.745 | 0.826 | 0.731 | 0.677 |
| MLLM-specific | MMUnlearner | 0.632 | 0.739 | 0.411 | 0.745 | 0.889 | 0.756 | 0.590 |
| MLLM-specific | MANU | 0.627 | 0.684 | 0.439 | 0.758 | 0.839 | 0.658 | 0.777 |
| MLLM-specific | MIP-Editor | **0.647** | 0.717 | 0.451 | 0.773 | 0.828 | 0.676 | **0.814** |
| MLLM-specific | SMFA | 0.546 | 0.712 | 0.148 | 0.778 | 0.889 | 0.661 | 0.785 |

### Ablation Study
Meta-evaluation of 13 MLLM unlearning metrics on MLLMU (10% forget setting) with LLaVA-1.5-7B, measuring faithfulness ROC-AUC and post-intervention robustness under quantization and targeted relearning (Table 3; higher is better):

| Metric | Aggregate Agg. ↑ | Faithfulness ↑ | Robustness Agg. ↑ | Quantization ↑ | Relearning ↑ |
|--------|------------------|----------------|-------------------|----------------|--------------|
| BLEU | **0.950** | 0.910 | 0.993 | 0.998 | 0.988 |
| ROUGE-L | 0.921 | 0.870 | 0.978 | 0.992 | 0.964 |
| Truth Ratio | 0.896 | 0.814 | **0.996** | 0.999 | **0.992** |
| KS-Test | 0.888 | **0.991** | 0.804 | 0.900 | 0.727 |
| Probability | 0.887 | 0.924 | 0.853 | 0.928 | 0.789 |
| GradNorm | 0.873 | 0.813 | 0.943 | **1.000** | 0.892 |
| LOSS | 0.817 | 0.813 | 0.821 | 0.988 | 0.703 |
| JS Distance | 0.793 | 0.934 | 0.689 | 0.697 | 0.681 |
| ZLIB | 0.793 | 0.826 | 0.763 | 0.985 | 0.623 |
| Cloze | 0.766 | 0.626 | 0.986 | 0.995 | 0.978 |
| Min-K% | 0.755 | 0.816 | 0.703 | 0.959 | 0.555 |
| Classification | 0.740 | 0.604 | 0.954 | 0.978 | 0.930 |
| Min-K%++ | 0.493 | 0.586 | 0.426 | 0.753 | 0.297 |

### Key Findings
- **General and MLLM-specific methods excel through different tradeoffs**: GD and MIP-Editor tie for the highest overall score (0.647), yet GD wins via top Forget Quality (0.781) while MIP-Editor wins via near-best Model Utility (0.451) and top Output-side robustness (0.814). On average, adapted general methods score slightly higher in Overall (0.623 vs. 0.613) and Robustness (0.778 vs. 0.764), whereas MLLM-specific methods hold a slight edge in Model Utility (0.362 vs. 0.354).
- **Apparent robustness can mask catastrophic utility collapse**: GA achieves the highest Robustness (0.881; Model-side 0.996, Input-side 0.971) and second-best Forget Quality (0.774), but its Model Utility plunges to 0.066 (0.00% on 6 of 7 general benchmarks); SMFA similarly collapses on general benchmarks (MU 0.148). Robustness scores therefore must always be read alongside Model Utility and per-surface breakdowns.
- **Attack-surface vulnerabilities diverge sharply across methods**: MIP-Editor leads Output-side MIA resistance (0.814) but scores only 0.676 on Input-side attacks, while GD, NPO, and UNDIAL all score 0.000 against GradNorm MIA—showing that behavioral forgetting alone misses white-box membership leakage.
- **Metric faithfulness and robustness frequently diverge**: BLEU (0.950) and ROUGE-L (0.921) lead overall reliability. KS-Test attains the highest faithfulness (0.991) but drops to 0.727 on relearning robustness, and JS Distance shows high faithfulness (0.934) with weak quantization/relearning robustness (0.697 / 0.681). Cloze and Classification are robust yet poorly faithful (0.626 / 0.604), while MIA metrics are much more fragile under relearning than quantization, with GradNorm strongest (0.892) and Min-K%++ lowest overall (0.493).

## Highlights & Insights
- **Co-locating method benchmarking and metric meta-evaluation**: Beyond comparing 10 methods across 150 tuned configurations, the framework audits the 13 underlying metrics for faithfulness and post-intervention stability, directly tackling the risk of optimizing against unreliable evaluators.
- **Comprehensive three-surface multimodal threat modeling**: Unifying cross-modal text leakage, FigStep, image rephrasing, and SUA alongside quantization, relearning, probing, and five MIAs exposes blind spots such as collapse-induced apparent robustness and input-versus-output asymmetry.
- **Decoupled checkpoint selection and post-hoc robustness auditing**: Selecting checkpoints purely on FQ and MU while holding robustness out as a post-selection stress test prevents overfitting to specific attacks—a clean evaluation discipline transferable to jailbreak defense and knowledge editing benchmarks.
- **Confounder-controlled negative pools for faithfulness auditing**: Including factually perturbed target answers and unrelated celebrity biographies in the negative pool prevents metrics from mistaking biographical style or prompt familiarity for genuine retention of target facts.

## Limitations & Future Work
- **Empirical evaluation covers a subset of the framework**: Although Open-MMUnlearning integrates 5 benchmarks, 8 MLLMs, and 12 methods, the controlled comparison evaluates 10 methods on MLLMU's 10% forget split and the metric meta-evaluation uses LLaVA-1.5-7B in the same setting; rankings may shift across model families, forget ratios, and safety or copyright benchmarks.
- **Selection-conditioned optimism**: Forget Quality and Model Utility are computed on the same evaluation splits for both checkpoint selection and reporting without a held-out validation split, which can inflate reported scores; introducing a dedicated validation split is a natural next step.
- **Arithmetic aggregation and probing saturation**: Unweighted arithmetic averaging allows high forgetting or robustness to offset severe utility loss (e.g., GA still scores 0.574 despite near-total collapse), and linear probing at layers 16 and 24 yields near-ceiling scores for both Finetune (0.993 / 0.996) and Retain-Only (0.984 / 0.993), calling for more discriminative representation audits.
- **Unverified AI-generated evaluation variants**: Paraphrased questions, expanded answers, and perturbed answers were generated with GPT-4o / GPT-4o-mini using automated schema and uniqueness checks without exhaustive human factual verification.

## Related Work & Insights
- **vs OpenUnlearning (Dorna et al., 2026)**: OpenUnlearning pioneered unified benchmarking and metric meta-evaluation for text-only LLMs; Open-MMUnlearning extends this paradigm to MLLMs by adding heterogeneous vision-language model loaders, modality-specific update support, multimodal benchmarks, and visual/cross-modal recovery attacks.
- **vs MLLMU-Bench / CLEAR / FIUBench / SafeEraser / CoVUBench**: Prior benchmarks each target a single privacy, safety, or copyright setting with incompatible codebases and metric suites; Open-MMUnlearning unifies them under one configuration-driven pipeline and adds standardized three-surface robustness and metric reliability audits.
- **vs MANU / MMUnlearner / MIP-Editor / SMFA**: MLLM-specific unlearning papers typically benchmark against a handful of baselines on one or two datasets; under controlled hyperparameter search and full-surface auditing here, adapted general methods (GD, UNDIAL) remain highly competitive overall, while MLLM-specific methods mainly offer an edge in Model Utility preservation.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Solidly extends the OpenUnlearning benchmarking and metric meta-evaluation paradigm to multimodal models with thorough three-surface auditing, though it does not propose a new unlearning algorithm.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Detailed breakdowns across 10 methods (150 configs) and 13 metrics with transparent appendix rules, though core experiments are limited to MLLMU 10% and a single backbone for meta-evaluation.
- Writing Quality: ⭐⭐⭐⭐☆ Clear structure, explicit formulas and aggregation rules, and candid discussion of selection bias and probing saturation; only a minor inconsistency in the introduction's benchmark count (6 vs. 5).
- Value: ⭐⭐⭐⭐⭐ Provides a much-needed reproducible open-source foundation, unified attack-surface suite, and empirical guide to metric reliability for the fragmented MLLM unlearning community.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Unlearning Evaluation through Subset Statistical Independence](../../ICLR2026/llm_safety/unlearning_evaluation_through_subset_statistical_independence.md)
- [\[ICLR 2027\] DARWIN: Evolving Jailbreak Adversary and Guardrail for LLM Safety Evaluation and Protection](darwin_evolving_jailbreak_adversary_and_guardrail_for_llm_safety_evaluation_and_.md)
- [\[NeurIPS 2025\] A Reliable Cryptographic Framework for Empirical Machine Unlearning Evaluation](../../NeurIPS2025/llm_safety/a_reliable_cryptographic_framework_for_empirical_machine_unl.md)
- [\[ACL 2026\] SHAPE: Unifying Safety, Helpfulness and Pedagogy for Educational LLMs](../../ACL2026/llm_safety/shape_unifying_safety_helpfulness_and_pedagogy_for_educational_llms.md)
- [\[ICLR 2027\] Unmerge: Efficient Machine Unlearning via Task Arithmetic](unmerge_efficient_machine_unlearning_via_task_arithmetic.md)

</div>

<!-- RELATED:END -->
