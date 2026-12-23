---
title: >-
  [Paper Note] ECG-Reasoning-Benchmark: A Benchmark for Evaluating Clinical Reasoning Capabilities in ECG Interpretation
description: >-
  [NeurIPS 2026][Reasoning][Multimodal Large Language Models] Addressing the hallucination and superficial pattern-matching flaws of Multimodal LLMs in electrocardiogram interpretation, this work introduces ECG-Reasoning-Benchmark—a multi-turn evaluation framework with over 6,400 samples across 17 core diagnoses—demonstrating that leading models achieve near-zero completion rates (<6%) in executing complete clinical deduction chains grounded in raw signals.
tags:
  - "NeurIPS 2026"
  - "Reasoning"
  - "Multimodal Large Language Models"
  - "ECG Interpretation"
  - "Clinical Reasoning Benchmark"
  - "Visual Signal Grounding"
  - "Multi-Turn Verification Loop"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_reasoning/ecg_reasoning_benchmark_a_benchmark_for_evaluating_clinical_reasoning_capabiliti/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_reasoning/ecg_reasoning_benchmark_a_benchmark_for_evaluating_clinical_reasoning_capabiliti/) for clean math rendering, diagrams, and cross-venue search.

# ECG-Reasoning-Benchmark: A Benchmark for Evaluating Clinical Reasoning Capabilities in ECG Interpretation

**Conference**: NeurIPS 2026  
**arXiv**: [2603.14326](https://arxiv.org/abs/2603.14326)  
**Code**: [https://github.com/Jwoo5/ecg-reasoning-benchmark](https://github.com/Jwoo5/ecg-reasoning-benchmark)  
**Area**: Reasoning  
**Keywords**: Multimodal Large Language Models, ECG Interpretation, Clinical Reasoning Benchmark, Visual Signal Grounding, Multi-Turn Verification Loop  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_reasoning/ecg_reasoning_benchmark_a_benchmark_for_evaluating_clinical_reasoning_capabiliti/](https://en.papernotes.org/NeurIPS2026/llm_reasoning/ecg_reasoning_benchmark_a_benchmark_for_evaluating_clinical_reasoning_capabiliti/)  

## TL;DR
Addressing the hallucination and superficial pattern-matching flaws of Multimodal LLMs in electrocardiogram interpretation, this work introduces ECG-Reasoning-Benchmark—a multi-turn evaluation framework with over 6,400 samples across 17 core diagnoses—demonstrating that leading models achieve near-zero completion rates (<6%) in executing complete clinical deduction chains grounded in raw signals.

## Background & Motivation
Over the past decade, deep learning models have achieved diagnostic accuracy in electrocardiogram (ECG) classification on par with human cardiologists. However, clinical adoption remains constrained because high-stakes healthcare environments cannot rely on "black-box" predictions; clinicians require transparent, step-by-step diagnostic reasoning and physiological evidence. To improve interpretability, recent efforts have rapidly embraced Multimodal Large Language Models (MLLMs) such as PULSE, GEM, OpenTSLM, and ECG-R1 to generate clinical reports and answer medical queries.

Despite their apparent linguistic fluency, current models introduce severe hallucination risks. These risks stem fundamentally from training datasets constructed via synthetic rationales (e.g., prompting GPT-4 with high-level diagnostic labels or machine reports without direct signal exposure), causing models to memorize textbook narratives rather than ground their outputs in actual waveform abnormalities. Furthermore, the prevailing LLM-as-a-Judge evaluation paradigm evaluates responses solely against synthetic textual references without inspecting the physical ECG traces, creating a false illusion of competence by rewarding stylistic mimicry while ignoring signal ungroundedness.

To resolve this critical blind spot, the evaluation paradigm must shift from subjective linguistic scoring to a rigorous, objective clinical reasoning examination. **The core idea is to establish transparent ground-truth causal chains derived directly from raw 12-lead signals via an automated analysis pipeline, and evaluate models through a 4-stage recursive loop—criterion selection, finding identification, signal grounding, and diagnostic decision—to verify whether clinical deductions are physically grounded.**

## Method

### Overall Architecture
ECG-Reasoning-Benchmark is constructed upon two core pillars: an **Automated ECG Analysis Pipeline** that extracts explicit, verifiable physiological features directly from continuous 12-lead waveforms, and a **4-stage Recursive Reasoning Verification Loop** that probes multi-step clinical deduction.

The evaluation protocol begins with an Initial Diagnostic Question to establish an intuitive baseline. Regardless of the outcome, the model must then navigate sequential finding loops for every required clinical criterion defining the target diagnosis.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Raw 12-lead ECG Signal / Image Input"] --> B["Automated ECG Analysis Pipeline<br/>Waveform Delineation & Quantitative Extraction"]
    B --> C["Hierarchical Diagnostic Logic Diagrams<br/>17 Core Diagnoses & Deductive Ground Truth"]
    C --> D["Initial Diagnostic Question Baseline (IDA)"]
    D --> E["4-Stage Recursive Verification Loop<br/>(Criterion → Finding → Grounding → Decision)"]
    E -->|Iterative verification for each finding| F["Final Diagnostic Conclusion & Completion Evaluation (Completion / Depth)"]
```

### Key Designs

**1. Automated Wave Delineation Pipeline with Template Matching and Biological Constraints**
To eliminate the absence of granular wave boundary annotations in public datasets, the pipeline employs a U-Net3+ architecture to predict probability maps for P waves, QRS complexes, T waves, and the isoelectric baseline across all 12 leads. To rectify the systematic omission of non-conducted P waves in high-degree AV blocks, the pipeline executes a secondary SciPy-based peak search within unannotated RR intervals guided by an intra-lead morphologic P-wave template, validating candidates by duration ($\ge 60\text{ ms}$), amplitude thresholding ($5\%$ of adjacent QRS amplitude), and deflection polarity. It further enforces physiological constraints (a single T wave per cardiac cycle) and a 4-lead consensus alignment rule to ensure spatial-temporal robustness.

**2. Direct Mapping from Continuous Measurements to Discrete Findings and Hierarchical Logic Diagrams**
From delineated wave segments, the pipeline quantifies low-level physiological parameters: wave durations (P, QRS, T), key intervals (PR, RR, QT), J-point ST-segment shifts, QRS morphological archetypes (qR, rS, RSR', pathological Q waves), and frontal electrical axis. Continuous values are mapped to discrete clinical findings via strict physiological thresholds (e.g., PR duration $>200\text{ ms}$ across the majority of beats designated as "Prolonged PR interval"). Codified from established cardiology curricula and verified by three board-certified internal medicine specialists, hierarchical logic diagrams for 17 core diagnoses formalize the exact evidentiary combinations required to establish each diagnosis.

**3. Granular 4-Stage Multi-Turn Deduction and Grounding Loop**
For each required clinical finding along the reasoning trajectory, the benchmark executes a 4-step probe:
- **Criterion Selection**: The model selects the necessary diagnostic criterion from candidate options featuring category-based distractors (e.g., Normal PR vs. Prolonged PR) and presence-based distractors (abnormalities present in the current ECG but irrelevant to the target diagnosis);
- **Finding Identification**: The model visually verifies whether the abnormality exists in the current ECG;
- **ECG Grounding**: The model must ground the finding across three dimensions: Lead Grounding (identifying target leads), Wave Grounding (temporally localizing the wave segment within the 10-second recording), and Measurement Grounding (selecting the true quantitative value range);
- **Diagnostic Decision**: The model determines whether cumulative findings suffice to confirm the diagnosis or if further findings are required. Any incorrect response terminates the loop for that finding, after which ground-truth history is injected to evaluate the next finding.

**4. Uniform Multi-Path Sampling and Robust Deductive Metrics**
Samples are curated from PTB-XL and MIMIC-IV-ECG by strictly retaining cases where human expert annotations align perfectly with the automated pipeline's diagnosis. Samples are uniformly distributed across diverse reasoning paths per diagnosis to prevent heuristic shortcuts, totaling 6,400+ multi-turn cases and 51,000+ QA pairs. Four complementary metrics are evaluated: Initial Diagnosis Accuracy (IDA), zero-fault multi-turn Completion rate (Completion), average progression stage per finding (Depth, scale 0–4), and Ground-Truth Reasoning-Based Diagnosis Accuracy (GT-RDA) when provided with the perfect deduction history.

### A Worked Example
Consider diagnosing Complete Left Bundle Branch Block (CLBBB) on a sample requiring four sequential findings:
1. **Initial Query**: The model answers "Does this ECG suggest CLBBB?" (scored as IDA);
2. **Loop 1 (Prolonged QRS duration)**: The model selects the criterion (Step 1 correct, +1), confirms presence (Step 2 correct, +1), identifies the temporal wave segment (Step 3 Wave Grounding correct, +0.5), but fails the Measurement Grounding range (Step 3 incorrect). Depth score is $1 + 1 + 0.5 = 2.5$. The true history is injected;
3. **Loop 2 (Dominant S waves in V1/V2)**: The model correctly navigates all steps and confirms "further findings are required" in Step 4 (Depth score = 4.0);
4. **Loop 3 (Positive monophasic QRS without Q waves in lateral leads)**: Step 1 is correct, but the model incorrectly claims the finding is absent in Step 2 (Depth score = 1.0);
5. **Loop 4 (Notched R waves in lateral leads)**: Steps 1 and 2 pass, but Lead Grounding in Step 3 fails (Depth score = 2.0). The micro-averaged Depth for this case is $(2.5 + 4.0 + 1.0 + 2.0) / 4 = 2.375$, while the sample-level Completion is scored as 0% failure.

## Key Experimental Results

### Main Results
The benchmark evaluated 14 leading multimodal models spanning ECG-specific architectures, medical-domain foundation models, open-weight general models, and state-of-the-art proprietary models across PTB-XL and MIMIC-IV-ECG.

| Dataset | Category | Model | IDA (%) | Completion (%) | Depth (0-4) | GT-RDA (%) |
|---|---|---|---|---|---|---|
| **PTB-XL** | ECG-specific | PULSE (7B) | 80.93 | 5.45 | 1.24 | 35.18 |
| PTB-XL | ECG-specific | GEM (7B) | 84.37 | 6.13 | 1.34 | 65.66 |
| PTB-XL | ECG-specific | ECG-R1-SFT (8B) | 85.12 | 5.45 | 1.80 | 21.76 |
| PTB-XL | ECG-specific | ECG-R1-RL (8B) | **85.41** | 5.90 | 1.79 | 22.70 |
| PTB-XL | ECG-specific | OpenTSLM (3B) | 54.77 | 0.65 | 0.17 | 37.58 |
| PTB-XL | Medical | Hulu-Med (32B) | 57.49 | 3.21 | 1.62 | **99.42** |
| PTB-XL | Medical | MedGemma-1.5 (4B) | 42.83 | 0.68 | 0.92 | 85.02 |
| PTB-XL | General | Qwen3-VL (32B) | 59.73 | 5.71 | 1.63 | 89.46 |
| PTB-XL | Proprietary | Gemini-2.5-Pro | 55.12 | 3.44 | 2.01 | 86.87 |
| PTB-XL | Proprietary | Gemini-3-Flash | 65.86 | **6.26** | **2.09** | 91.76 |
| PTB-XL | Proprietary | GPT-5.2 | 67.80 | 5.84 | 1.97 | 85.70 |
| **MIMIC-IV**| ECG-specific | PULSE (7B) | 72.10 | 4.76 | 1.22 | 30.01 |
| MIMIC-IV| ECG-specific | GEM (7B) | 76.27 | 5.30 | 1.30 | 57.01 |
| MIMIC-IV| ECG-specific | ECG-R1-RL (8B) | **80.17** | **5.81** | 1.71 | 22.95 |
| MIMIC-IV| Medical | Hulu-Med (32B) | 51.62 | 3.36 | 1.53 | **97.20** |
| MIMIC-IV| General | Qwen3-VL (32B) | 54.30 | 5.03 | 1.59 | 88.00 |
| MIMIC-IV| Proprietary | Gemini-3-Flash | 60.64 | 5.72 | **2.07** | 91.25 |
| MIMIC-IV| Proprietary | GPT-5.2 | 63.41 | 5.27 | 1.93 | 83.83 |

### Ablation Study
Evaluation of the wave segmentation and post-processing pipeline on the LUDB dataset (150 ms tolerance window):

| Method / Configuration | P Recall | P Precision | QRS Recall | QRS Precision | T Recall | T Precision | Note |
|---|---|---|---|---|---|---|---|
| ecgpuwave | 0.872 | 0.818 | 0.993 | 0.998 | 0.890 | 0.983 | Traditional signal processing baseline |
| NeuroKit2 | 0.969 | 0.762 | 0.861 | 0.854 | 0.781 | 0.908 | Open-source physiological toolbox |
| UNet3+ | 0.972 | **0.942** | 0.999 | 0.999 | 0.983 | **0.993** | Deep segmentation without post-processing |
| **Ours (Full Pipeline)** | **0.978** | 0.934 | **1.000** | **1.000** | **0.997** | 0.993 | Recovers unannotated P waves (nominal precision drop) |

### Key Findings
- **Catastrophic Failure in Complete Reasoning Chains**: Even top models like Gemini-3-Flash and ECG-R1-RL exhibit completion rates below 6.3%, indicating that existing MLLMs cannot sustain an unbroken chain of clinical deduction.
- **The Bottleneck Lies in Signal Grounding, Not Knowledge**: Average Depth scores remain between 1.0 and 2.0. Models reliably succeed in Step 1 (Criterion Selection), proving they possess medical textbook knowledge, but fail in Step 2 (Finding Identification) and Step 3 (ECG Grounding).
- **Severe Performance Degradation in Domain-Specific Models**: Providing ground-truth reasoning trajectories dramatically boosts general/medical models (e.g., Hulu-Med 32B jumps from 57.49% IDA to 99.42% GT-RDA). Conversely, ECG-specific models collapse under GT-RDA (PULSE drops from 80.93% to 35.18%; ECG-R1-RL drops from 85.41% to 22.70%). This confirms that domain models rely on superficial signal-to-label shortcuts rather than authentic step-by-step reasoning.

## Highlights & Insights
- **Paradigm Shift in Evaluation**: Replaces ungrounded LLM-as-a-Judge text evaluation with a rigorous multi-turn clinical exam anchored directly to physical waveform evidence.
- **Exposure of Shortcut Learning in Medical AI**: Empirically proves that high diagnostic classification accuracy in specialized models masks a complete inability to ground and follow valid physiological reasoning steps.
- **Verifiable End-to-End Pipeline**: Combines deep waveform delineation, biological rule enforcement, and cardiologist-validated causal diagrams to generate high-fidelity, objective ground truth without synthetic LLM pollution.

## Limitations & Future Work
- **Exclusion of Diagnostic Uncertainty**: To establish absolute ground truth, borderline and ambiguous cases were deliberately filtered out; future work will incorporate formal uncertainty quantification to evaluate how models handle clinical ambiguity.
- **Rigid Traversal vs. Expert Heuristics**: The benchmark strictly penalizes shortcut confirmations, requiring exhaustive evaluation of all criteria, whereas experienced clinicians often employ heuristic early termination upon observing pathognomonic findings. Dynamic reasoning graphs incorporating severity weights are planned.

## Related Work & Insights
- **vs PULSE / GEM / ECG-R1**: Highlights that while existing instruction-tuned ECG models excel at mimicking report formats, they lack genuine perceptual grounding in waveform details.
- **vs CXReasonBench**: Extends structured multi-turn logical deduction from static 2D chest radiographs to continuous 12-lead time-series signals with temporal, lead, and measurement grounding.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First benchmark enforcing physical waveform grounding and multi-turn deduction for ECGs.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates 14 diverse models across two large clinical datasets and 17 diagnostic categories.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear narrative, rigorous formal definitions, and robust experimental design.
- Value: ⭐⭐⭐⭐⭐ Serves as a vital reality check and foundational benchmark for trustworthy multimodal healthcare AI.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] On The Fragility of Benchmark Contamination Detection in Reasoning Models](../../ICLR2026/llm_reasoning/on_the_fragility_of_benchmark_contamination_detection_in_reasoning_models.md)
- [\[NeurIPS 2026\] Formal Conjectures: An Open and Evolving Benchmark for Verified Discovery in Mathematics](formal_conjectures_an_open_and_evolving_benchmark_for_verified_discovery_in_math.md)
- [\[NeurIPS 2025\] RealMath: A Continuous Benchmark for Evaluating Language Models on Research-Level Mathematics](../../NeurIPS2025/llm_reasoning/realmath_a_continuous_benchmark_for_evaluating_language_models_on_research-level.md)
- [\[ICML 2026\] FloorplanQA: A Benchmark for Spatial Reasoning in LLMs Using Structured Representations](../../ICML2026/llm_reasoning/floorplanqa_a_benchmark_for_spatial_reasoning_in_llms_using_structured_represent.md)
- [\[ICLR 2026\] The Quest for Efficient Reasoning: A Data-Centric Benchmark to CoT Distillation](../../ICLR2026/llm_reasoning/the_quest_for_efficient_reasoning_a_data-centric_benchmark_to_cot_distillation.md)

</div>

<!-- RELATED:END -->
