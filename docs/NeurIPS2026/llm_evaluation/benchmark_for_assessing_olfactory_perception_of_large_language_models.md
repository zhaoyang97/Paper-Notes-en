---
date: 2026-10-29
content_hash: f92c56bab5548be0
description: '[NeurIPS 2026][LLM Evaluation][Olfactory Perception Benchmark] The authors
  introduce the Olfactory Perception (OP) benchmark comprising 1,010 objective questions
  across eight task categories, revealing through dual prompting (compound names vs.
  isomeric SMILES) that current frontier LLMs rely predominantly on lexical recall
  rather than genuine molecular structure reasoning.'
tags:
- NeurIPS 2026
- LLM Evaluation
- Olfactory Perception Benchmark
- Molecular Odor Prediction
- Isomeric SMILES
- Multilingual Ensemble
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_evaluation/benchmark_for_assessing_olfactory_perception_of_large_language_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_evaluation/benchmark_for_assessing_olfactory_perception_of_large_language_models/) for clean math rendering, diagrams, and cross-venue search.

# Benchmark for Assessing Olfactory Perception of Large Language Models

**Conference**: NeurIPS 2026  
**arXiv**: [2604.00002](https://arxiv.org/abs/2604.00002)  
**OpenReview**: [https://openreview.net/forum?id=5N6nOIwgxj](https://openreview.net/forum?id=5N6nOIwgxj)  
**Code**: [https://github.com/Satarifard/Olfactory-Perception-benchmark](https://github.com/Satarifard/Olfactory-Perception-benchmark)  
**Area**: LLM Evaluation  
**Keywords**: Olfactory Perception Benchmark, LLM Evaluation, Molecular Odor Prediction, Isomeric SMILES, Multilingual Ensemble  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_evaluation/benchmark_for_assessing_olfactory_perception_of_large_language_models/](https://en.papernotes.org/NeurIPS2026/llm_evaluation/benchmark_for_assessing_olfactory_perception_of_large_language_models/)  

## TL;DR
The authors introduce the Olfactory Perception (OP) benchmark comprising 1,010 objective questions across eight task categories, revealing through dual prompting (compound names vs. isomeric SMILES) that current frontier LLMs rely predominantly on lexical recall rather than genuine molecular structure reasoning.

## Background & Motivation
The sense of smell occupies a unique and enigmatic position among human perceptual modalities. Unlike vision, where electromagnetic wavelengths translate reliably into color sensations, or audition, where sound frequencies correspond directly to pitch, olfaction is governed by complex, nonlinear interactions between three-dimensional molecular configurations and olfactory receptor biology. While humans are capable of distinguishing vast numbers of odorant stimuli, predicting how a chemical molecule smells purely from its chemical structure—the structure-odor relationship (QSOR)—has long stood as one of the most stubborn frontiers in sensory science.

In recent years, large language models have demonstrated impressive competence across numerous scientific disciplines, including solving complex organic chemistry tasks, interpreting SMILES notations, predicting synthesis pathways, and elucidating molecular structures from NMR spectra. Concurrently, alignment evaluations have systematically probed perceptual modalities such as color, pitch, timbre, and taste. However, olfactory perception has remained strikingly absent from systematic evaluation. Prior studies in AI olfaction either relied on subjective, unconstrained natural language descriptions (such as SNIFF AI) with modest accuracy, evaluated lexical-semantic embeddings, or developed specialized graph neural networks (such as the Principal Odor Map) dedicated solely to molecular graphs. A comprehensive evaluation framework testing whether general-purpose LLMs possess latent, factual olfactory knowledge grounded in rigorous sensory science has been entirely lacking.

**Core idea: construct the Olfactory Perception (OP) benchmark featuring 1,010 questions across eight structured task categories, utilizing a dual-prompting methodology (common compound names vs. isomeric SMILES) to rigorously decouple superficial lexical association from structural molecular reasoning.**

## Method

### Overall Architecture
The OP benchmark spans the complete hierarchy of olfactory perception, from single-molecule physical detectability and subjective psychophysical scaling to complex mixture perception and biological receptor activation. Each question is administered under two parallel prompt representations: isomeric SMILES (capturing exact stereochemical architecture) and standardized common compound names. The benchmark enforces constrained response spaces across all 1,010 tasks to enable fully automated, reproducible scoring, and incorporates a multilingual expansion across 21 languages to evaluate cross-linguistic sensory representations.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Curated Sensory Science Ground Truth<br/>IFRA / GS-LF / M2OR / DREAM / Leibniz"] --> B["Dual-Prompt Representation Decoupling<br/>Isomeric SMILES vs. Compound Names"]
    B --> C["Eight Hierarchical Olfactory Tasks<br/>Simple / Intermediate / Hard Tiers"]
    C --> D["Two-Stage Robust Answer Extraction<br/>Universal Tokenization + Task-Specific Logic"]
    D --> E["Cross-Lingual Ensemble Aggregation<br/>21-Language RATA & Model Majority Voting"]
```

### Key Designs

**1. Dual-Prompting Design: Decoupling Lexical Memorization from Structural Reasoning**

To determine whether an LLM succeeds via training data co-occurrences of molecule names or through genuine structural reasoning from stereochemical geometry, the benchmark presents every question in two parallel modalities: common compound names and stereospecific isomeric SMILES strings. Because human olfaction is profoundly stereospecific—for instance, (R)-carvone yields a spearmint aroma while (S)-carvone yields caraway—isomeric SMILES provides a pure structural representation free of nomenclature priors. Discrepancies between the two prompt conditions provide a quantifiable index of how much a model relies on lexical lookup versus perceptual deduction.

**2. Hierarchical Olfactory Tasks: End-to-End Perception Modeling**

The 1,010 questions are structured into eight distinct tasks categorized across three difficulty tiers, grounded in peer-reviewed empirical datasets:
- **Simple Tasks (700 questions)**: Odor Classification (OC, 175 questions, binary detection of whether a molecule with molecular weight $\le 350.0$ is odorous or odorless), Odor Primary Descriptor (OPD, 175 questions, 4-choice identification across 29 balanced IFRA descriptors), Odor Intensity (OIn, 175 paired comparisons with 0–100 scalar ratings), and Odor Pleasantness (OPl, 175 paired comparisons with 0–100 scalar ratings).
- **Intermediate Tasks (200 questions)**: Rate-All-That-Apply (RATA, 100 questions, selecting 2–5 applicable descriptors from a 138-descriptor lexicon for pure odorants) and Odor Similarity of Mixtures (OS, 100 questions, predicting ordinal similarity across 4 bins—Strongly Similar, Slightly Similar, Slightly Dissimilar, Strongly Dissimilar—and continuous perceptual distance for mixtures of 2–10 molecules).
- **Hard Tasks (110 questions)**: Olfactory Receptor Activation (ORA, 80 questions, multilabel identification of activated human OR genes among 4–10 candidate options from the M2OR database) and Smell Identification Test (SIT, 30 questions, 4-choice source identification of real-world food/aroma profiles from volatile chemical mixtures).

**3. Two-Stage Robust Answer Extraction Pipeline**

To prevent formatting discrepancies from skewing evaluations, the benchmark uses a universal tokenization stage followed by task-specific interpretation. Raw model completions are split across semicolons, newlines, tabs, and coordinate conjunctions ("and"), stripped of bullet points, converted to lowercase, and filtered for non-informative tokens. Single-answer tasks (OC, OPD, SIT) are scored via any-overlap accuracy against ground-truth options. Multi-label tasks (RATA, ORA) compare the extracted label set $\hat{Y}_i$ with true set $Y_i$ via per-question multilabel F1:

$$F_1 = \frac{2 |\hat{Y}_i \cap Y_i|}{|\hat{Y}_i| + |Y_i|}$$

For continuous rating predictions in OIn, OPl, and OS, paired numerical ratings are parsed and evaluated via Pearson correlation coefficients $r$ against empirical human psychophysical measurements.

**4. Multilingual Translation and Cross-Lingual Majority-Vote Ensemble**

Because odor descriptors exhibit substantial lexical variation across human linguistic cultures, RATA task prompts and descriptor lexicons were translated into 21 languages across six language families (Germanic, Romance, Slavic, Indo-Iranian/Turkic, East Asian, and Others) using GPT-5.2 under specialized perfumery prompts with a two-step lexical fallback. Beyond individual language evaluations, predictions are pooled across all 21 languages via majority voting, aggregating cross-cultural descriptor nuances to boost perceptual retrieval.

## Key Experimental Results

### Main Results
The evaluation benchmarked 21 model configurations across six major providers, demonstrating overall accuracy and category-specific scores under compound name and isomeric SMILES prompts:

| Model | Reasoning | Name Overall (%) | SMILES Overall (%) | Representation Gap (Δ%) | OC (%) | OPD (%) | OIn (%) | OPl (%) | RATA (F1%) | OS (%) | ORA (F1%) | SIT (%) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Claude Opus 4.6 | max | **64.4** | 59.5 | +4.9 | 92.0 | 77.7 | 74.9 | 74.3 | 38.9 | 26.0 | 51.1 | 80.0 |
| Claude Opus 4.6 | high | 63.1 | 58.7 | +4.4 | 91.4 | 78.3 | 71.4 | 74.9 | 40.0 | 26.0 | 49.6 | 73.3 |
| GPT-5.2 Pro | high | 62.2 | 60.1 | +2.1 | 88.6 | 76.0 | 72.6 | 72.0 | 34.6 | 28.0 | **52.8** | 73.3 |
| Claude Opus 4.5 | high | 62.0 | 59.6 | +2.4 | 92.0 | 76.6 | 71.4 | 73.1 | **42.2** | 25.0 | 45.8 | 70.0 |
| GPT-5 Pro | high | 61.9 | 59.0 | +2.9 | 92.0 | 73.1 | 71.4 | 70.9 | 36.1 | 29.0 | 42.5 | 80.0 |
| GPT-5 | high | 61.1 | 55.4 | +5.7 | 89.7 | 73.7 | 66.3 | 71.4 | 36.4 | 34.0 | 40.8 | 76.7 |
| Gemini 2.5 Pro | 32K | 59.7 | 53.2 | +6.5 | 87.4 | 78.3 | 66.9 | 72.0 | 34.0 | 27.0 | 42.4 | 70.0 |
| Claude Sonnet 4.5 | — | 59.6 | 54.1 | +5.5 | 89.1 | 67.4 | 66.9 | 71.4 | 34.9 | 29.0 | 38.4 | 80.0 |
| o3 | high | 59.3 | 55.8 | +3.5 | 89.1 | 70.9 | 68.0 | 70.3 | 31.5 | 32.0 | 42.4 | 70.0 |
| DeepSeek Reasoner | 32K | 58.5 | 45.8 | +12.7 | 81.1 | 73.7 | 69.7 | 73.1 | 33.1 | 32.0 | 31.6 | 73.3 |
| Grok 4.1 Fast | default | 58.3 | 51.2 | +7.1 | 88.6 | 67.4 | 66.9 | 70.3 | 35.5 | 33.0 | 31.1 | 73.3 |
| DeepSeek Reasoner | 8K | 57.3 | 45.0 | +12.3 | 80.6 | 70.3 | 71.4 | 72.6 | 34.7 | **35.0** | 30.5 | 63.3 |
| GPT-OSS-120B | high | 54.0 | 42.8 | +11.2 | 82.9 | 60.6 | 65.1 | 72.0 | 25.1 | 34.0 | 35.6 | 56.7 |
| Llama 3.3 70B | — | 52.7 | 33.8 | +18.9 | 83.4 | 60.6 | 68.0 | 72.0 | 26.8 | 29.0 | 35.0 | 46.7 |

### Ablation Study
The authors conducted granular diagnostics on failure modes and multilingual ensemble scaling:

**1. Failure Mode Analysis in Mixture Similarity (OS): The Molecular Overlap Heuristic**

| Ground Truth Category | Sample Count ($N$) | Claude Opus 4.6 Accuracy | DeepSeek (8K) Accuracy | Cross-Model "Similar" Prediction Rate | Root Cause & Heuristic Breakdown |
|---|---|---|---|---|---|
| Strongly Similar (SS) | 25 | 8.0% (2/25) | 8.0% (2/25) | < 10% | 36% of SS pairs share 0 molecules (olfactory metamers); models erroneously predict dissimilarity. |
| Slightly Similar (SlS) | 25 | 4.0% (1/25) | 4.0% (1/25) | < 12% | Models count differences component-by-component, failing to synthesize emergent perceptual harmony. |
| Slightly Dissimilar (SlD) | 25 | 76.0% (19/25) | 84.0% (21/25) | > 75% | Extreme prediction bias: Claude models assign 77–84% of all 100 test mixtures to SlD. |
| Strongly Dissimilar (SD) | 25 | 16.0% (4/25) | 44.0% (11/25) | 20–30% | DeepSeek's higher accuracy stems from a wider prediction spread across SD rather than true perceptual modeling. |

**2. Multilingual RATA Ensemble Performance Across Language Families**

| Evaluation Setting | Language Family / Setup | Top Model / Ensemble Method | Performance (AUROC / F1) | Empirical Characteristics |
|---|---|---|---|---|
| English Monolingual Baseline | Indo-European (Germanic) | Claude Opus 4.5 | F1 = 42.2% | Highest single-language score; densest sensory and chemical pretraining corpus. |
| Germanic Family Ensemble | English, German, Swedish | DeepSeek Reasoner (32K) vote fraction | AUROC = 0.778 | Highest family-level performance; compounding forms suit nuanced descriptor phrasing. |
| Romance Family Ensemble | French, Italian, Spanish, Portuguese | DeepSeek Reasoner (32K) vote fraction | AUROC = 0.774 | Strong perfumery vocabulary and balanced descriptor distribution. |
| East Asian Family Ensemble | Chinese, Japanese, Korean | DeepSeek Reasoner (32K) vote fraction | AUROC = 0.749 | Fewer abstract scent words; relies more heavily on object-oriented metaphors. |
| 21-Language Majority Vote | All 6 Language Families | Gemini 2.5 Pro (32K) | **AUROC = 0.864** | Cross-linguistic voting effectively compensates for language-specific lexical blind spots. |
| All-Language + All-Model | 21 Languages × 7 Models | Pooled cross-model vote ensemble | **AUROC = 0.896** | Combining architectural and linguistic diversity yields near-human sensory descriptor retrieval. |

### Key Findings
- **Pervasive Representation Gap**: Across all 21 evaluated configurations, compound name prompts consistently outperformed isomeric SMILES prompts by an average of $\sim 7$ percentage points (ranging up to $+18.9$ percentage points for Llama 3.3 70B). This discrepancy confirms that current models lack genuine structure-odor reasoning capabilities and predominantly query memorized text associations.
- **Breakdown of Mixture Perception**: In mixture similarity judgments (OS), models systematically relied on an ungrounded "molecular overlap" heuristic. Accuracy reached $\sim 85\%$ when mixtures shared 9+ identical molecules, but collapsed to near $0\%$ when perceptually identical mixtures shared few or no common molecules (olfactory metamers).
- **Idiosyncratic Biological Knowledge**: In olfactory receptor activation (ORA), performance varied widely across model families. Claude Opus 4.6 failed on all 24 instances of the `hOR2W1_D296N` mutant receptor due to an uncorrected loss-of-function assumption, whereas GPT-5.2 Pro successfully identified 19 cases through chain-of-thought self-correction.
- **Modest Scaling with Reasoning Depth**: Scaling reasoning token budgets provided consistent but limited returns ($\le +2.0$ percentage points overall), contrasting sharply with chemistry benchmarks where extended inference delivered massive leaps.

## Highlights & Insights
- **Dual-Prompting Stereochemical Probing**: By exploiting the stereospecificity of olfactory perception (e.g., enantiomers smelling completely different), the benchmark provides a robust probe that disentangles structural reasoning from superficial string recall.
- **Cross-Lingual Sensory Synergy**: Aggregating descriptor predictions across 21 diverse languages elevated the classification AUROC from 0.75 to 0.864, demonstrating that multilingual prompt ensembling captures complementary olfactory associations across cultural descriptor inventories.
- **Safety Alignment vs. Scientific Utility Tension**: Safety filtering in Claude Opus 4.6 triggered refusal responses for benign questions concerning whether chemical weapon precursors (e.g., Tabun, ethyl phosphonothioic dichloride) have an odor, highlighting unintended impediments imposed by safety mechanisms on legitimate scientific inquiry.

## Limitations & Future Work
- **Author-Acknowledged Limitations**: The benchmark operates over discrete choices and standardized descriptor sets, which necessarily misses continuous concentration-dependent shifts, temporal diffusion dynamics, and individual human perceptual variation.
- **Methodological Limitations**: Multilingual prompts relied on machine translation (GPT-5.2) with lexical fallback heuristics; while systematically validated, cultural shifts in descriptor frequency may still introduce slight variance across low-resource languages.
- **Future Directions**: Valuable extensions include coupling general-purpose LLMs with specialized molecular graph neural networks (e.g., POM GNNs) into hybrid olfactory reasoning agents, incorporating multimodal sensory inputs (audio and video of smelling expressions), and formulating generative molecular design tasks under aroma constraints.

## Related Work & Insights
- **vs. ChemBench & ChemIQ**: While ChemBench and ChemIQ focus on synthetic organic chemistry, reaction prediction, and spectroscopic analysis, the OP benchmark bridges molecular structure to subjective perceptual sensations and biological receptor activation.
- **vs. SNIFF AI**: SNIFF AI evaluated human-to-AI description alignment in subjective free-text with an identification accuracy of only 27.5%; the OP benchmark introduces 1,010 standardized, ground-truth-anchored questions across 8 comprehensive categories.
- **vs. Principal Odor Map (POM)**: POM and POMMIX are specialized GNNs trained specifically on molecular graphs; OP establishes the baseline capabilities and blind spots of general-purpose frontier language models on olfactory tasks.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering objective, large-scale olfactory perception benchmark for LLMs with a brilliant dual-prompting stereochemical probe.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Thoroughly evaluates 21 configurations across 6 providers, analyzing reasoning depth, failure heuristics, and 21-language ensembles.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorously argued, lucidly structured, with comprehensive empirical failure breakdowns and deep diagnostic case studies.
- Value: ⭐⭐⭐⭐⭐ Sets a crucial foundation for expanding multimodal LLMs into sensory grounding, fragrance discovery, and chemical perception.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] PCEval: A Benchmark for Evaluating Physical Computing Capabilities of Large Language Models](https://en.papernotes.org/NeurIPS2026/llm_evaluation/pceval_a_benchmark_for_evaluating_physical_computing_capabilities_of_large_langu/)
- [\[NeurIPS 2026\] Benchmark Health Index: A Systematic Framework for Benchmarking the Benchmarks of Large Language Models](https://en.papernotes.org/NeurIPS2026/llm_evaluation/benchmark_health_index_a_systematic_framework_for_benchmarking_the_benchmarks_of/)
- [\[NeurIPS 2026\] ListQA: A Benchmark for Evaluating List-Formatted Factual Knowledge Retrieval in Large Language Models](https://en.papernotes.org/NeurIPS2026/llm_evaluation/listqa_a_benchmark_for_evaluating_list_formatted_factual_knowledge_retrieva/)
- [\[ICLR 2026\] AutoCodeBench: Large Language Models are Automatic Code Benchmark Generators](../../ICLR2026/llm_evaluation/autocodebench_large_language_models_are_automatic_code_benchmark_generators.md)
- [\[ICLR 2026\] CMPhysBench: A Benchmark for Evaluating Large Language Models in Condensed Matter Physics](../../ICLR2026/llm_evaluation/cmphysbench_a_benchmark_for_evaluating_large_language_models_in_condensed_matter.md)

</div>

<!-- RELATED:END -->
