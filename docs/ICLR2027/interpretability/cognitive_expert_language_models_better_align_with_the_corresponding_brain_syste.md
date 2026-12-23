---
title: >-
  [Paper Note] Cognitive Expert Language Models Better Align with the Corresponding Brain Systems
description: >-
  [ICLR 2027][Interpretability][LLM-Brain Alignment] Specializing LLMs into six cognitive domain experts via prompting or LoRA fine-tuning selectively improves fMRI encoding alignment with matching functional brain systems without changing whole-brain accuracy.
tags:
  - ICLR 2027
  - Interpretability
  - LLM-Brain Alignment
  - Cognitive Experts
  - fMRI Encoding Models
date: 2026-12-19
content_hash: 446dedd57e71e8a5
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/interpretability/cognitive_expert_language_models_better_align_with_the_corresponding_brain_syste/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/interpretability/cognitive_expert_language_models_better_align_with_the_corresponding_brain_syste/) for clean math rendering, diagrams, and cross-venue search.

# Cognitive Expert Language Models Better Align with the Corresponding Brain Systems

**Conference**: ICLR 2027  
**arXiv**: [2609.36239](https://arxiv.org/abs/2609.36239)  
**OpenReview**: [https://openreview.net/forum?id=MpWfEs4E4v](https://openreview.net/forum?id=MpWfEs4E4v)  
**Area**: Interpretability  
**Keywords**: LLM representations, brain alignment, cognitive expert models, fMRI encoding models, functional specialization  
**Web**: [https://en.papernotes.org/ICLR2027/interpretability/cognitive_expert_language_models_better_align_with_the_corresponding_brain_syste/](https://en.papernotes.org/ICLR2027/interpretability/cognitive_expert_language_models_better_align_with_the_corresponding_brain_syste/)  

## TL;DR
Specializing large language models into six cognitive domain experts via system prompting or LoRA fine-tuning shifts their internal representations to selectively align better with the matching functional brain systems across three fMRI datasets and three base models, while leaving whole-brain prediction accuracy largely unchanged.

## Background & Motivation
Large language models (LLMs) have repeatedly been shown to predict human neural responses during natural language comprehension via linear encoding models. Yet almost all prior LLM–brain alignment work follows a one-model-fits-all paradigm: a single pretrained model is mapped to every voxel across the cortex, and alignment is summarized by averaging accuracy across regions. That framing runs directly against the topographic functional specialization of the human brain, where partially dissociable systems support sensory processing, spatial navigation, numerical calculation, reasoning and planning, social cognition, and abstract semantic meaning.

In parallel, domain specialization has become standard practice for LLMs—whether through role-based system prompting or parameter-efficient fine-tuning such as LoRA—yet specialization is almost always assessed purely through downstream behavior such as task accuracy or perplexity. How specialization reshapes a model's internal representational geometry remains poorly understood. Prior studies on whether instruction tuning or task fine-tuning improves brain alignment have yielded conflicting results, largely because they aggregate scores over the whole brain or evaluate tasks without a principled one-to-one mapping to functionally defined brain systems.

This paper uses the human brain's functional division of labor as an external reference frame to probe how cognitive specialization reorganizes LLM representations. **Core idea: construct six cognitive domain expert families (sensory, spatial, numerical, reasoning, social, and abstract) via both prompting and LoRA fine-tuning, test whether each expert selectively outpredicts its siblings inside the matching Neurosynth-defined brain system using exact permutation displacement and $\Delta r$, and rule out non-cognitive confounds with five matched control families.**

## Method

### Overall Architecture
The pipeline proceeds through four linked stages. First, six largely non-overlapping cortical regions are defined for the six cognitive domains via Neurosynth meta-analytic maps (or five established functional networks on Pereira). Second, for each of three base models (LLaMA-3-8B, Qwen3-8B, and Phi-4-14B), two six-expert families are created—one via fixed system prompting and one via perplexity-guarded LoRA fine-tuning—alongside five non-cognitive control families. Third, experts undergo behavioral validation through held-out domain perplexity, lexicon usage, blind LLM judging, and a grouped MMLU battery before any brain data are touched. Finally, naturalistic narratives and isolated sentences are passed through each expert to extract final-token hidden states for ridge encoding models, evaluated with regional displacement and $\Delta r$ against exact relabeling nulls.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Three Base Models & Six Cognitive Domains<br/>LLaMA-3-8B / Qwen3-8B / Phi-4-14B"] --> B["Dual-Path Expert Construction<br/>System Prompting vs Guarded LoRA Fine-Tuning"]
    B --> C["Behavioral Specialization Validation<br/>Domain Perplexity / Blind Judge / Lexicon Share"]
    C --> D["Multi-Dataset Linear Encoding & Brain Mapping<br/>LeBel / LPP / Pereira + Neurosynth Masks"]
    D --> E["Region-Specific Alignment Metrics & Controls<br/>Displacement / Δr + Five Control Families"]
    E --> F["Whole-Brain vs Regional Reorganization Analysis"]
```

### Key Designs

**1. Dual-Path Expert Construction: Isolating Weight-Free Routing from Parameter Adaptation**

To separate surfacing latent representations already present in pretrained weights from restructuring representations via gradient updates, the authors build one prompted family and one fine-tuned family per base model across six domains: sensory, spatial, numerical, reasoning, social, and abstract. Prompted experts keep weights frozen and prepend a fixed domain system prompt across all datasets (e.g., instructing the spatial expert to focus on spatial relationships, navigation, distances, and visual scenes). Fine-tuned experts attach LoRA adapters of rank 8, 16, or 64 ($\alpha = 2 \times \text{rank}$) to all attention and feed-forward projections, trained on up to three sources per domain: filtered public instruction/reading-comprehension corpora, focused long-form continuations, and 80–200 word distilled domain commentaries generated by Meta-Llama-3-8B-Instruct from shared passages (with only the raw passage as prompt so the domain signal resides purely in the target completion).

A crucial safeguard prevents general language degradation from confounding brain predictions: checkpoints are selected on held-out domain loss with a penalty for rising general-text perplexity, restricted to checkpoints staying below $1.30\times$ base general-text perplexity (every selected adapter remains at or below $1.07\times$). This ensures that downstream encoding differences reflect genuine domain specialization rather than catastrophic forgetting.

**2. Behavioral Specialization Validation: Verifying Domain Differentiation Before Neural Testing**

Testing brain alignment is only meaningful if the experts first specialize behaviorally. Fine-tuned experts are evaluated via a $6\times 6$ perplexity change matrix on held-out domain text, read column-wise across the six experts to factor out baseline domain predictability. Because prompted experts specialize only while the instruction is active, they are evaluated by generating continuations of identical neutral story openings under two complementary metrics: the fraction of generated words matching each domain's lexicon after stripping every word appearing in the system prompt, and blind ratings (0–10 scale) from two independent LLM judges (Qwen2.5-32B-Instruct and Mistral-Small-24B-Instruct) with prompt instructions removed, supplemented by a six-domain MMLU benchmark battery.

**3. Multi-Dataset Linear Encoding & Brain Mapping: Aligning Naturalistic Comprehension with Functional Systems**

To avoid confounds from engineering separate tasks for separate domains, the primary evaluations use two naturalistic auditory narrative fMRI datasets—densely sampled LeBel ($n=3$) and the English Le Petit Prince cohort (LPP, $n=49$)—complemented by the isolated sentence-reading Pereira dataset ($n=10$). Each domain's cortical region is derived from Neurosynth by taking the voxelwise maximum $z$-map across a small set of domain-specific meta-analytic terms and thresholding to the top 5,000 voxels. For the sensory domain, each modality term is first capped at its top 1,200 voxels before taking the voxelwise maximum and trimming to 5,000 voxels so stronger modalities do not crowd out weaker ones. The resulting six regions have minimal overlap (Dice 0.00–0.04 for most pairs; max 0.23 between numerical and reasoning). On Pereira, the dataset's five functional networks replace Neurosynth masks (language $\to$ abstract, multiple-demand $\to$ reasoning, default-mode $\to$ social, visual $\to$ spatial, auditory $\to$ sensory, omitting the numerical expert).

Stimulus representations are extracted from the final token of each templated context window, reduced via PCA, expanded with finite-impulse-response (FIR) delays to model hemodynamic lag (omitted for sentence-level Pereira), and mapped onto fMRI responses via cross-validated ridge regression (fitted on 100 response PCs on LeBel and projected back to voxels, with direct voxelwise fits yielding consistent results). Accuracy is the held-out Pearson correlation $r_e(v)$ per voxel.

**4. Region-Specific Alignment Metrics & Controls: Factoring Out Global Gains and Non-Cognitive Perturbations**

Because an expert that improves encoding uniformly across the entire cortex would falsely appear strong inside every region, the authors first subtract the family mean at every voxel to obtain $d_e(v) = r_e(v) - \frac{1}{K}\sum_{e'} r_{e'}(v)$, and compute each expert's inside-minus-outside regional contrast $c_{e,i} = \frac{1}{|R_i|}\sum_{v \in R_i} d_e(v) - \frac{1}{|\overline{R_i}|}\sum_{v \notin R_i} d_e(v)$. Ranking the $K$ experts within each region $i$ ($1 =$ best) gives rank $\rho_{e,i}$, and the primary alignment statistic, displacement, is defined as:

$$D(\pi) = \frac{K+1}{2} - \frac{1}{K} \sum_{i=1}^{K} \rho_{\pi(i), i}$$

where $\pi(i)$ is the domain-matched expert for region $i$. Chance is $0$ (midpoint rank $3.5$ for $K=6$, or $3.0$ on Pereira with $K=5$), and positive values indicate matched experts ranking closer to first. Evaluating $D(\pi)$ over all $K! = 720$ bijections ($120$ on Pereira) yields an exact permutation $p$-value with no sampling noise. Alongside displacement, $\Delta r$ captures effect magnitude in correlation units as the matched expert's mean accuracy inside its region minus the average of the other $K-1$ experts, tested across subjects via a one-tailed $t$-test.

To confirm specificity to cognitive content, five control families undergo the exact same pipeline: untrained norm-matched `random-LoRA`, `seed-only` adapters trained on a pooled six-domain corpus differing only in sampling and initialization, `random-prompt` roles for unrelated niches (e.g., zebra striping anatomy), `surface-form` adapters trained on stylistic rewrites (e.g., leetspeak, pirate English), and `keyword` prompts listing bare domain vocabulary without expert instructions.

### Loss & Training
LoRA adapters are trained for at most three epochs with standard autoregressive cross-entropy loss applied only to completion tokens. Readout layer (layers 6, 12, 18, 24, 30, shallow band 6–12, or deep band 18–30) and adapter rank (8, 16, 64; default 64) are swept per configuration. Crucially, putting randomly relabeled experts and intervention-matched controls through the exact same hyperparameter sweep confirms the effect is not a selection artifact: actual cognitive experts achieve a mean displacement of $+0.55$, versus $+0.31$ for relabeled experts ($p = .0002$) and $+0.23$ for matched controls ($p = .002$); without any layer selection, 66 of 90 configuration-by-layer readings are positive ($p = .004$).

## Key Experimental Results

### Main Results
Across all 18 configurations (3 base models $\times$ 2 interventions $\times$ 3 datasets), matched experts achieve positive displacement and positive $\Delta r$ in their corresponding brain regions, with 12 of 18 individually significant under exact permutation ($p < .05$) and 10 surviving Benjamini–Hochberg FDR correction ($q = .05$). Pooling all 62 subjects confirms significant regional alignment for LLaMA prompting, LLaMA fine-tuning, Qwen fine-tuning, and Phi-4 fine-tuning, with borderline significance for Qwen and Phi-4 prompting.

| Base Model | Intervention | Dataset ($n$) | Displacement | Exact $p$ | vs Null (seed-only) | $\Delta r \times 10^3$ | $t$-test $p$ | Regions > Chance |
|---|---|---|---|---|---|---|---|---|
| LLaMA-3-8B | Prompting | LeBel (3) | **+1.56** | .003 | **100th** | **+1.25** | .011 | 6/6 |
| LLaMA-3-8B | Prompting | LPP (49) | **+0.42** | .017 | **100th** | **+0.39** | <.001 | 5/6 |
| LLaMA-3-8B | Prompting | Pereira (10) | **+0.54** | .017 | **100th** | **+6.51** | .013 | 4/5 |
| LLaMA-3-8B | Prompting | Pooled (62) | **+0.49** | <.001 | - | **+1.42** | .002 | - |
| LLaMA-3-8B | Fine-tuning | LeBel (3) | **+0.89** | .019 | **99th** | +0.77 | .117 | 3/6 |
| LLaMA-3-8B | Fine-tuning | LPP (49) | **+0.30** | .014 | **98th** | **+0.41** | <.001 | 4/6 |
| LLaMA-3-8B | Fine-tuning | Pereira (10) | +0.34 | .133 | **95th** | **+1.36** | .037 | 3/5 |
| LLaMA-3-8B | Fine-tuning | Pooled (62) | **+0.34** | .002 | - | **+0.58** | <.001 | - |
| Qwen3-8B | Prompting | Pooled (62) | +0.17 | .051 | - | **+0.69** | .009 | - |
| Qwen3-8B | Fine-tuning | Pooled (62) | **+0.37** | .033 | - | **+0.78** | <.001 | - |
| Phi-4-14B | Prompting | Pooled (62) | +0.26 | .058 | - | +0.74 | .059 | - |
| Phi-4-14B | Fine-tuning | Pooled (62) | **+0.36** | <.001 | - | **+0.81** | .001 | - |

### Ablation Study
The table below compares full cognitive expert instructions against bare domain vocabulary (`keyword` control), summarizes control null standings, and highlights the divergence between prompting and fine-tuning across specific domains.

| Config / Comparison | Dataset & Model | Cognitive Expert Displacement ($p$) | Control / Alt. Intervention ($p$) | Note |
|---|---|---|---|---|
| Instruction vs Bare Vocabulary | LeBel / LLaMA | **+1.56** (.003) | +0.22 (.342) | Bare domain keywords fail to align |
| Instruction vs Bare Vocabulary | LeBel / Phi-4 | **+1.17** (.003) | -0.17 (.654) | Role instruction clearly beats keywords |
| Instruction vs Bare Vocabulary | LeBel / Qwen | **+0.89** (.007) | **+1.22** (.004) | Qwen shows weakest prompt differentiation |
| Instruction vs Bare Vocabulary | LPP / LLaMA | **+0.42** (.017) | +0.12 (.242) | Instruction beats keywords in 7/9 settings |
| Instruction vs Bare Vocabulary | Pereira / LLaMA | **+0.54** (.017) | +0.16 (.225) | Holds on isolated sentence reading |
| Experts vs seed-only Null | Mean over 18 configs | **94th** percentile | 50th percentile (chance) | 14/18 exceed 95th percentile (joint $p<10^{-6}$) |
| Prompting vs Fine-tuning (Spatial) | 6 narrative configs | Prompting: **+0.86** | Fine-tuning: 0.00 | LPP within-subject $t(48)=5.8, p<.0001$ |
| Fine-tuning vs Prompting (Numerical) | 6 narrative configs | Fine-tuning: **+1.39** | Prompting: +0.96 | LPP all layers $t(48)\in[2.3,5.2], p<.03$ |

### Key Findings
- **Cross-model behavioral specialization tracks brain alignment**: Fine-tuning reduces held-out own-domain perplexity by 22%–40% across all families, while prompting increases own-domain lexicon usage by +1.9 to +3.7 words per 100 and blind judge scores by +0.24 to +1.70 points. Across the three base models, ordering by behavioral specialization matches ordering by brain displacement ($p = .03$), though within a family the six experts' behavioral ranks do not predict their individual brain-alignment ranks.
- **Larger representational change does not yield better alignment**: Measured by linear CKA, fine-tuning separates the six experts 1.4–6.8$\times$ further apart than prompting, and `surface-form` controls alter prediction maps nearly $4\times$ more than cognitive experts. Yet within fine-tuned families, greater divergence among prediction maps correlates *negatively* with alignment ($r = -0.55$ overall), and `surface-form` changes show no regional specificity—proving that cognitive direction, not perturbation magnitude, drives alignment.
- **Prompting and fine-tuning align via different experts without moving whole-brain accuracy**: Across 45 comparison properties, the two interventions are comparable on 36, but diverge sharply on specific domains: prompting reliably aligns the spatial expert whereas fine-tuning sits at chance, while fine-tuning consistently outperforms prompting on the numerical expert—a split invisible in behavioral tests. Crucially, on LPP ($n=49$), turning LLaMA into experts leaves whole-brain accuracy nearly unchanged (+0.1%, $p=.88$ for prompting; +1.0%, $p=.18$ for fine-tuning), and an expert's overall accuracy is uncorrelated with its own-region rank advantage ($r = 0.03$ and $0.00$).

## Highlights & Insights
- **Reconciling conflicting literature on instruction tuning and brain alignment**: By demonstrating that specialization redistributes regional predictive strength while leaving whole-brain averages flat, the paper explains why prior whole-brain evaluations often reported null effects for instruction tuning.
- **Evidence for latent non-linguistic cognitive representations in text-only LLMs**: Achieving comparable alignment with brain systems largely outside the language network (e.g., spatial, social, sensory) through system prompting alone—without altering a single weight—suggests that text-trained models already encode latent cognitive structure that prompting can bring to the fore.
- **Reusable experimental blueprint for representational probing**: The exact $K!$-permutation displacement metric, voxelwise family-mean subtraction, and five-control battery (especially `seed-only` and `surface-form`) form a rigorous template for testing whether any model intervention reorganizes internal representations along target functional axes.

## Limitations & Future Work
- **Small absolute correlation gains**: Because all six experts derive from one base model, their whole-brain prediction maps correlate at $r \approx 0.98$ in the median configuration, leaving $\Delta r$ on the order of $10^{-3}$; the results establish reliable relative regional shifts rather than major leaps toward the fMRI noise ceiling (median 18%–29% explainable variance captured on LeBel).
- **Weaker effects on isolated sentences and less prompt-responsive bases**: On Pereira, none of the three fine-tuning configurations reach individual significance (with no numerical network and looser visual/auditory mappings for reading), and Qwen prompting fails to beat bare domain keywords on narratives, indicating sensitivity to base-model prompt adherence.
- **Future directions**: Pairing this framework with causal mechanistic interpretability (such as activation patching or sparse autoencoder feature steering) could localize the exact circuits driving each brain-system alignment, and testing dynamic multi-expert routing (e.g., MoE) could reveal whether combining experts improves both regional specificity and whole-brain accuracy.

## Related Work & Insights
- **vs One-Model-Fits-All Brain Alignment (Schrimpf et al., 2021; Goldstein et al., 2022)**: Prior studies evaluate a single model across all cortical regions and aggregate globally to rank architectures; this work shows that matching functionally specialized models to specialized brain systems exposes representational reorganization masked by whole-brain averages.
- **vs Task/Instruction-Tuned Brain Alignment (Oota et al., 2022, 2025; Gao et al., 2025)**: Earlier findings on whether fine-tuning or prompting boosts brain alignment were mixed and lacked explicit functional correspondence between tasks and brain regions; by anchoring six cognitive experts to Neurosynth-defined systems and separating regional displacement from global accuracy, this paper resolves why global metrics miss localized shifts.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Moves beyond whole-brain single-model alignment to systematically link cognitive specialization in LLMs with functional brain systems, revealing weight-free prompting reorganization.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Spans 3 base models, 2 interventions, 3 fMRI datasets, 62 subjects, 5 control families, and 8 scoring statistics with exact permutation inference.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear narrative arc, precise metric definitions, well-motivated controls, and thorough appendices.
- Value: ⭐⭐⭐⭐⭐ Delivers high-value insights for both LLM interpretability and in-silico computational neuroscience.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICML 2026\] The Expert Strikes Back: Interpreting Mixture-of-Experts Language Models at Expert Level](../../ICML2026/interpretability/the_expert_strikes_back_interpreting_mixture-of-experts_language_models_at_exper.md)
- [\[ICLR 2027\] Multitask Interactions in Recurrent Dynamics across 100 Cognitive Tasks](multitask_interactions_in_recurrent_dynamics_across_100_cognitive_tasks.md)
- [\[ICLR 2026\] Mixture of Cognitive Reasoners: Modular Reasoning with Brain-Like Specialization](../../ICLR2026/interpretability/mixture_of_cognitive_reasoners_modular_reasoning_with_brain-like_specialization.md)
- [\[ICLR 2027\] A Theory of Platonic Representations in Language Models](a_theory_of_platonic_representations_in_language_models.md)
- [\[ICLR 2027\] CANS: Capability-Preserving Neuron Steering for Large Language Models](cans_capability-preserving_neuron_steering_for_large_language_models.md)

</div>

<!-- RELATED:END -->
