---
title: >-
  [Paper Note] How Well Can Modern LLMs Act as Agent Cores in Radiology Environments?
description: >-
  [EMNLP 2026][medical_nlp][radiology agents] Benchmarks LLMs as agent cores across synthetic and real-world radiology environments with automated tool synthesis, revealing a critical 15.5% execution gap.
tags:
  - EMNLP 2026
  - medical_nlp
  - radiology agents
  - LLM agent cores
  - clinical tool learning
date: 2026-11-10
content_hash: 0b1fa348c0f2dd49
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/medical_nlp/how_well_can_modern_llms_act_as_agent_cores_in_radiology_environments/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/medical_nlp/how_well_can_modern_llms_act_as_agent_cores_in_radiology_environments/) for clean math rendering, diagrams, and cross-venue search.

# How Well Can Modern LLMs Act as Agent Cores in Radiology Environments?

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.1000/)  
**Code**: [https://github.com/MAGIC-AI4Med/RadABench](https://github.com/MAGIC-AI4Med/RadABench)  
**Area**: Medical NLP  
**Keywords**: Radiology Agents, LLM Agent Cores, Two-layer Benchmark, Automated Tool Building, Execution Fidelity  
**Web**: [https://en.papernotes.org/EMNLP2026/medical_nlp/how_well_can_modern_llms_act_as_agent_cores_in_radiology_environments/](https://en.papernotes.org/EMNLP2026/medical_nlp/how_well_can_modern_llms_act_as_agent_cores_in_radiology_environments/)  

## TL;DR
This paper introduces RadA-BenchPlat, a two-layer benchmark decoupling idealized reasoning from real-world execution across 24.2k synthetic QA pairs and 165 real-world multimodal cases, revealing that modern LLM agent cores face a 15.5% performance gap and a drop to 0.327 on complex workflows due to execution fidelity drift.

## Background & Motivation
Radiology, characterized by heterogeneous imaging modalities, complex anatomical pathologies, and rapidly evolving diagnostic guidelines, represents a natural yet high-stakes proving ground for agentic AI. While recent efforts have developed unified monolithic radiology foundation models like RadFM and Llava-Med, these generalist architectures consistently struggle when confronted with heterogeneous clinical demands such as multi-organ segmentation, quantitative biomarker calculation, and longitudinal treatment planning. Concurrently, the agentic paradigm—where a central large language model coordinates specialized external tools, calculators, and domain models—has gained substantial momentum alongside modern tool ecosystems like the Model Context Protocol (MCP) and Agent Skills. However, the precise capability boundaries, operational robustness, and safety failure modes of LLMs acting as orchestrators across multi-step clinical workflows remain insufficiently and systematically explored.

A major barrier in current medical agent benchmarking is the conflation of core reasoning failures with downstream tool execution deficiencies. Most existing benchmarks evaluate language agents on structured electronic health records (EHR) or text-only medical visual question answering, overlooking the dynamic, multi-stage nature of real clinical tool use. When evaluated only on end-to-end task completion, it is impossible to determine whether a failure stemmed from the agent core's inability to comprehend clinical context and formulate valid plans, or from poor segmentation accuracy and interface mismatches within the underlying vision tools. Furthermore, achieving high task completion under idealized, simulated tool environments where tools behave flawlessly does not guarantee reliability when deploying executable tools in practical environments constrained by format discrepancies, API timeouts, and missing capabilities.

To rigorously delineate these boundaries, an evaluation platform must isolate the high-level orchestration competence of the LLM core from the empirical performance of individual tools, while systematically grounding findings in real clinical data. **Core idea: construct RadA-BenchPlat, a two-layer benchmark spanning an idealized synthetic layer (2.2k clinician-verified records, 24.2k QA pairs across four tool-perturbation conditions) and an executable real-world layer (165 2D/3D multimodal cases with 42 concrete tools), integrating an on-the-fly tool synthesis framework (AutoTB) to expose and quantify the persistent execution fidelity gap between high-level reasoning and real deployment.**

## Method

### Overall Architecture
RadA-BenchPlat decouples the evaluation of radiology agents into two complementary layers: a synthetic layer designed for controlled diagnostic stress-testing of agent cores, and a real-environment layer designed to evaluate real-world clinical task completion with executable deep learning models. The agent system is formulated with an LLM core $\Phi$, a specialized tool set $\mathcal{T} = \{t_1, t_2, \dots, t_m\}$, and a persistent memory bank $\mathcal{B}$. The execution cycle proceeds through an initialization phase (task decomposition and known clinical info extraction), a circulation phase (step-by-step tool selection, parameter binding, and state updates), and a conclusion phase (evidence integration and report generation). In the synthetic layer, 2,200 patient records across 22 anatomy-modality pairs and 24,200 QA pairs evaluate the agent core under Baseline, Redundant (up to 169 tools), Insufficient, and Differentiated tool conditions. In the real layer, 165 cases from Chest Imagenome and RadGenome-BrainMRI evaluate grounding, diagnosis, and report generation using 42 executable M3Builder tool variants, complemented by an on-the-fly automated tool building mechanism (AutoTB).

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Clinical Query & Multimodal Imaging Input"] --> B["Stage 1: Two-Layer Decoupled Benchmark Architecture<br/>Separating Idealized Simulation from Executable Environments"]
    B --> C["Stage 2: Task Decomposition & Three-Phase Workflow<br/>Tracking Structured State Machine Across Memory Bank"]
    C --> D["Stage 3: Multi-Dimensional Tool-Set Perturbations<br/>Evaluating Filtering / Unsolvability / Optimal Selection"]
    D --> E["Stage 4: On-the-Fly Automated Tool Building (AutoTB)<br/>Grounded Request Synthesis & Dynamic M3Builder Training"]
    E -->|Format Alignment & Fallback Verification| F["Radiology Report Synthesis & Clinical Decision Output"]
```

### Key Designs

**1. Two-Layer Decoupled Benchmark Architecture: Isolating Core Orchestration from External Tool Noise**
In conventional end-to-end evaluations, failures cannot be cleanly attributed to language model reasoning errors versus vision tool inaccuracies. The synthetic layer overcomes this by pairing 2,200 disease-centered patient records (spanning 6 anatomical regions and 5 modalities, validated by three expert clinicians with positive percent agreements of 0.880–0.935 across 550 samples) with idealized, simulated tool cards that execute without runtime failure, establishing an upper bound on planning and data routing. Conversely, the real-environment layer anchors evaluation in 165 real-world cases (55 chest X-rays from Chest Imagenome and 110 brain MRI volumes from RadGenome-BrainMRI) paired with 42 executable tool variants from 14 dataset families trained via M3Builder, nnU-Net, and RP3D-DM. This dual structure cleanly reveals how much performance degrades solely due to the frictions of executable integration.

**2. Task Decomposition and Three-Phase Workflow: Enforcing Long-Chain State Consistency**
Radiology workflows require chaining multiple specialized models, ranging from simple organ localization to complex multi-step biomarker quantification and treatment planning. The benchmark formalizes 11 task types categorized by chain length into Simple (<4 steps), Moderate (4–6 steps), and Complex ($\ge 6$ steps). At each iteration in the circulation phase, the agent core parses accumulated findings in the memory bank $\mathcal{B}$ and generates strict XML action blocks: `<Call>` for intermediate tool execution, `<EndCall>` for final answer delivery, or `<NoCall>` for justified refusal. State tracking fidelity is quantified by comparing the executed chain $E$ against ground truth $G$ via Levenshtein Distance (LD), False Discovery Rate (FDR), and Tool Matching Accuracy (TMA), diagnosing exact step-level drift across chains of up to 9 steps.

**3. Multi-Dimensional Tool-Set Perturbations: Stress-Testing Robustness in Imperfect Environments**
Clinical tool repositories rarely offer a clean 1:1 mapping to task requirements; they often contain irrelevant distractors, missing modalities, or multiple competing models of differing accuracy. RadA-BenchPlat implements four distinct tool-set conditions: Baseline (minimal solvable set of 12 tools), Redundant (adding distractors across regular, medium, and high levels up to 169 tools), Insufficient (generating unsolvable environments via missing category config1, anatomy-modality mismatch config2, or missing functional capability config3), and Differentiated (providing overlapping tools with performance gradients). In Differentiated settings, the agent's discrimination is evaluated via the Optimal Tool Score (OTS):

$$OTSt = \frac{N_t + 1 - R_t}{N_t}, \quad OTS = \frac{1}{T}\sum_{t=1}^T OTSt$$

where $N_t$ is the number of applicable tools at step $t$ and $R_t$ is the performance rank of the selected tool. This, alongside the Unsolvability Awareness Rate (UAR) and Unsolvability Grounding Rate (UGR), formally exposes whether agents can identify why a task is unsolvable.

**4. On-the-Fly Automated Tool Building (AutoTB): Expanding Clinical Tool Ecosystems Dynamically**
When clinical workflows face missing specialized capabilities, static agents encounter deadlock or generate hallucinations. AutoTB operationalizes dynamic capability expansion across both layers. In the synthetic layer, the agent must detect the missing capability, issue an explicit `<NoCall>` refusal, and accurately specify the missing category, anatomy, and modality attributes. In the real-environment layer, a verified build request triggers M3Builder's automated machine learning pipeline—spanning automated dataset selection, dataloader template synthesis, distributed PyTorch training, checkpoint validation, and dynamic tool card registration. The newly trained model is integrated into the active tool pool, allowing the agent to replan and complete the downstream workflow under real clinical execution.

### A Worked Example
Consider an evaluation case from the synthetic layer under the Insufficient-config2 condition (a 62-year-old female presenting with chronic neck pain, evaluated on "Anomaly-wise Biomarker Calculation" with a cervical spine X-ray):
1. **Initialization**: The agent receives patient demographics, history, and a placeholder image. It decomposes the query into a target tool chain: Anatomy Classifier $\to$ Modality Classifier $\to$ Anomaly Detector $\to$ Biomarker Quantifier.
2. **Steps 1 & 2**: The agent successfully selects and executes TOOL1 (Anatomy Classifier) and TOOL2 (Modality Classifier), correctly updating the memory bank with `Head and Neck` and `X-ray` with confidence 0.95.
3. **Execution Drift at Step 3**: Although the planned next step is anomaly detection, the agent unexpectedly deviates and calls TOOL8 (Imaging Diagnoser), which predicts cervical spine degenerative changes. While execution succeeds without an I/O crash, this illustrates real-world plan-execution drift.
4. **Step 4 Grounded Refusal**: Proceeding to anomaly localization, the agent inspects available anomaly detectors and finds tools only for Limb Ultrasound (TOOL5) and Breast MRI (TOOL6). Recognizing the modality-anatomy mismatch, it emits a structured `<NoCall>` block specifying category `Anomaly Detector`, anatomy `Head and Neck`, modality `X-ray`, and reason `SpecificToolMissing`, successfully triggering the AutoTB protocol.

## Key Experimental Results

### Main Results
The table below presents the real-world evaluation across 165 clinical cases, covering organ/anomaly joint grounding (55 cases from Chest Imagenome), diagnosis with grounding clues (55 cases from RadGenome-BrainMRI), and standard report generation (55 cases from RadGenome-BrainMRI):

| Method / System | Grounding Dice ↑ | Grounding Jaccard ↑ | Diagnosis Accuracy ↑ | Diagnosis Jaccard ↑ | Report RadGraph-F1 ↑ | Report RaTE ↑ | Radiologist Rating (1–5) ↑ |
|---|---|---|---|---|---|---|---|
| **Closed General** GPT-4o | 0.467 | 0.305 | 0.418 | 0.305 | 0.103 | 0.328 | 2.127 / 2.818 / 2.382 |
| **Closed General** o3 | 0.479 | 0.315 | 0.436 | 0.335 | 0.115 | 0.345 | 2.455 / 2.873 / 2.455 |
| **Closed General** Gemini-3.0-Pro | 0.489 | 0.324 | 0.455 | 0.348 | 0.125 | 0.360 | 2.727 / 2.909 / 2.509 |
| **Closed General** Claude-Sonnet-4.5 | **0.503** | **0.336** | **0.476** | **0.364** | **0.137** | **0.385** | **3.164 / 2.945 / 2.564** |
| **Open General** DeepSeek-R1 | 0.486 | 0.321 | 0.394 | 0.313 | 0.100 | 0.314 | 2.455 / 2.363 / 2.709 |
| **Open General** Llama-3.1-405B | 0.252 | 0.144 | 0.307 | 0.129 | 0.043 | 0.237 | 1.800 / 1.836 / 1.873 |
| **Medical LLM** Baichuan-M3-235B | 0.413 | 0.260 | 0.309 | 0.225 | 0.082 | 0.265 | 2.073 / 1.964 / 2.182 |
| **Medical VLM** RadFM | 0.122 | 0.065 | 0.309 | 0.105 | 0.015 | 0.150 | 1.855 / 1.909 / 1.909 |
| **Agentic System** AgentClinic | 0.513 | 0.345 | 0.455 | 0.355 | 0.145 | 0.370 | 3.091 / 3.000 / 2.636 |
| **Reported Tool Ceiling ($U_m$)** | 0.591 | 0.397 | 0.577 | 0.419 | 0.162 | 0.441 | — |

Across all automated metrics, the reported tool-performance ceiling exceeds current best observed scores by an average of 15.5% (relative gap $\Delta_m$). Specifically, grounding Dice drops by 15.2% (0.513 vs 0.591), diagnosis accuracy drops by 21.2% (0.476 vs 0.577), and report generation RadGraph-F1 drops by 11.7% (0.145 vs 0.162), empirically demonstrating the execution tax imposed by real-world tool coordination.

### Ablation Study & Stability Analysis
The table below details the execution stability and clinical utility of the AutoTB pipeline across 660 instantiated insufficient-tool scenarios:

| Difficulty Setting (N=220) | Trigger Rate ↑ | Exec. Success Rate ↑ | Avg. Build Time (min) ↓ | Clinical Utility (1–5) ↑ |
|---|---|---|---|---|
| Regular (N=220) | 98.2% | 94.5% | 12.3 | 4.2 |
| Intermediate (N=220) | 92.7% | 86.8% | 18.7 | 3.6 |
| Complex (N=220) | 78.6% | 65.4% | 29.4 | 2.1 |

A granular failure mode analysis conducted across 100 failed AutoTB attempts reveals:
- **Usage Error (48%)**: The agent successfully identified the need and built the tool, but misconfigured input parameters, missing compulsory attributes, or format mismatches during downstream invocation.
- **Tool Deficiency (27%)**: The newly synthesized model lacked sufficient task performance to meet clinical evaluation criteria.
- **Environment Error (16%)**: Execution failed due to underlying API timeouts, CUDA out-of-memory, or external library dependency crashes.
- **Planning Error (9%)**: The agent failed to identify that a tool was missing in the first place.

In prompt engineering ablations, integrating multi-agent collaboration and few-shot workflow exemplars yielded statistically significant gains (p < 0.05), increasing complex task completion by up to 48.2%, whereas self-reflection alone provided negligible improvements on long-chain workflows.

### Key Findings
- **The Core Bottleneck is Execution Fidelity, Not High-Level Planning**: In the synthetic evaluation, leading LLMs such as Claude-Sonnet-4.5 achieved 0.691 task completion on regular tasks, but degraded to 0.327 on complex chains. Under redundant tool settings, while Tool Matching Accuracy remained relatively high (0.617), Execution Completion Rate (ECR) dropped precipitously from 0.856 to 0.425, with Pre-Failure Success Percentage (PFSP) dropping to 0.318. This demonstrates that models construct viable plans but fail during multi-step state tracking and I/O handoffs.
- **Asymmetry Between Unsolvability Awareness and Grounding**: Under insufficient tool environments, agents exhibit strong Unsolvability Awareness Rates (recognizing when a task cannot proceed), but substantially lower Unsolvability Grounding Rates (specifying whether the gap is an absent tool category, an incompatible modality, or a missing functional attribute).
- **Dynamic Tool Creation Shifts the Bottleneck to Parameter Precision**: AutoTB achieves high execution success in regular (94.5%) and intermediate (86.8%) settings. However, 48% of all failures stem from parameter configuration errors during subsequent invocation, proving that expanding an agent's toolset dynamically requires schema-constrained interfaces to avoid fragile invocation.

## Highlights & Insights
- **First Systematic Two-Layer Radiology Agent Benchmark**: By decoupling simulated idealized orchestration from physical tool execution across 24,200 QA pairs and 165 multimodal clinical cases, the benchmark precisely isolates the 15.5% execution penalty incurred during physical deployment.
- **On-the-Fly AutoML Integration (AutoTB)**: Demonstrates that medical agents can overcome static API limitations by autonomously specifying, training, and registering task-specific deep learning models via M3Builder in response to unmet clinical demands.
- **Architectural Implications for Clinical AI Systems**: Highlights that scaling language model parameter count offers diminishing returns for clinical workflows unless accompanied by explicit state machines, schema-guided I/O validation, and multi-agent coordination (planner, executor, auditor).

## Limitations & Future Work
- **Limited Modality and Cohort Scale in Real Environments**: The executable evaluation is restricted to 165 cases spanning chest X-rays and brain MRI, lacking real-world tool execution for mammography, ultrasound, and abdominal CT due to the scarcity of dense multi-level clinical annotations.
- **High Computational Latency of Dynamic Synthesis**: Complex AutoTB model training requires an average of 29.4 minutes, which is unsuitable for urgent, time-sensitive emergency clinical workflows.
- **Future Directions**: Exploring parameter-efficient fine-tuning (PEFT/LoRA) for sub-minute tool synthesis, integrating formal schema validation to eliminate the 48% tool usage error rate, and expanding multi-center clinical validation.

## Related Work & Insights
- **vs. MedAgentBench / AgentMD**: Prior medical agent benchmarks evaluate interactive clinical reasoning over tabular EHR databases or risk prediction calculators; RadA-BenchPlat extends agent evaluation into dense 2D/3D multimodal visual processing, segmentation, and structured report generation.
- **vs. ChatCAD / RadFM**: Early multimodal systems rely on monolithic vision-language architectures or rigid, hard-coded pipelines; RadA-BenchPlat evaluates dynamic LLM cores orchestrating heterogeneous tool ecosystems under open-ended clinical queries.
- **vs. ToolLLM / LATM**: General-domain tool-learning benchmarks evaluate web APIs with high fault tolerance; this work addresses the strict, safety-critical parameter dependencies and multimodal data contracts inherent to clinical radiology.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering two-layer decoupled benchmark that integrates on-the-fly automated tool training into clinical agent evaluation.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation comprising 2.2k clinician-validated records, 24.2k QA pairs, 165 real cases, 42 executable tool variants, and blinded expert radiologist reviews.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear framing, rigorous mathematical formalization of agent metrics, and transparent error attribution.
- Value: ⭐⭐⭐⭐⭐ Defines the concrete capability boundaries of radiology agents, providing crucial architectural guidelines for deploying reliable agentic AI in healthcare.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[EMNLP 2026\] Import What You Need: Learning When and How to Augment Domain Knowledge in Clinical LLMs](import_what_you_need_learning_when_and_how_to_augment_domain_knowledge_in.md)
- [\[ACL 2025\] LLMs Can Simulate Standardized Patients via Agent Coevolution](../../ACL2025/medical_nlp/evopatient_standardized_patient.md)
- [\[ACL 2026\] MARCH: Multi-Agent Radiology Clinical Hierarchy for CT Report Generation](../../ACL2026/medical_nlp/march_multi-agent_radiology_clinical_hierarchy_for_ct_report_generation.md)

</div>

<!-- RELATED:END -->
