---
title: >-
  [Paper Note] Patient-Zero: Scaling Synthetic Patient Agents to Real-World Distributions without Real Patient Data
description: >-
  [EMNLP 2026][Medical NLP][Patient Agent Simulation] Patient-Zero introduces an ab initio synthetic patient agent framework grounded in medical knowledge bases without using real clinical records, featuring a four-stage hierarchical synthesis protocol and a Dual-Track Cognitive Memory System with NLI-driven verification.
tags:
  - EMNLP 2026
  - Medical NLP
  - Virtual Patient Agents
  - Synthetic EHR Generation
  - Cognitive Memory
  - Medical Simulation
date: 2026-11-10
content_hash: 1e087caef67307c6
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/medical_nlp/patient_zero_scaling_synthetic_patient_agents_to_real_world_distributions_withou/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/medical_nlp/patient_zero_scaling_synthetic_patient_agents_to_real_world_distributions_withou/) for clean math rendering, diagrams, and cross-venue search.

# Patient-Zero: Scaling Synthetic Patient Agents to Real-World Distributions without Real Patient Data

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.1149/)  
**Code**: [https://github.com/thu-unicorn/Patient-Zero](https://github.com/thu-unicorn/Patient-Zero)  
**Area**: Medical NLP  
**Keywords**: synthetic patient agents, ab initio record synthesis, dual-track cognitive memory, epidemiological alignment, clinical consultation dialogue  
**Web**: [https://en.papernotes.org/EMNLP2026/medical_nlp/patient_zero_scaling_synthetic_patient_agents_to_real_world_distributions_withou/](https://en.papernotes.org/EMNLP2026/medical_nlp/patient_zero_scaling_synthetic_patient_agents_to_real_world_distributions_withou/)  

## TL;DR

Patient-Zero establishes an *ab initio* synthetic patient simulation framework that generates clinically grounded, multi-specialty patient records without using any real clinical data, resolving the Stability-Plasticity Dilemma in extended diagnostic consultations via a Dual-Track Cognitive Memory System with NLI verification, achieving over 98% clinical validity and boosting downstream clinical reasoning models by up to +24.0% on MedQA.

## Background & Motivation

In medical artificial intelligence and healthcare education, the acute scarcity of real Electronic Health Records (EHRs) and clinical consultation transcripts—compounded by strict privacy regulations such as HIPAA and GDPR—poses a severe barrier to training clinical language models and deploying scalable virtual standardized patients. To alleviate this data bottleneck, prevailing approaches construct synthetic medical records via derivative paradigms, including differential-privacy GANs (e.g., LDP-GAN), retrieval-based reasoning, and reinforcement learning. However, these derivative methods remain fundamentally constrained: relying on real-world records as generation seeds carries lingering risks of patient re-identification under adversarial probing, while the intrinsic demographic and institutional sampling biases of source cohorts cause severe mode collapse, failing to mirror the broad, long-tailed epidemiological marginal distributions of organic patient populations.

A further operational bottleneck emerges in interactive clinical simulations, where existing patient agents普遍 suffer from the Stability-Plasticity Dilemma. During open-ended, multi-turn clinical history-taking, an embodied agent must strictly adhere to core pathophysiological facts, timeline constraints, and baseline medical history (stability), while concurrently engaging in natural, unscripted conversational elaboration to answer unexpected physician queries (plasticity). Existing agents either rely on rigid, robotic predefined scripts that lack conversational adaptability, or leverage unconstrained LLMs that frequently suffer from persona drift, self-contradiction, and pronounced compliance bias—hallucinating fabricated symptoms merely to acquiesce to leading suggestions from the interviewing physician.

The fundamental tension stems from the fact that absolute clinical factual fidelity and dynamic conversational plasticity represent conflicting representational demands within a monolithic context buffer. In long-horizon interactions, conventional unstructured memory suffers from "lost-in-the-middle" degradation and lacks bidirectional, proposition-level logical verification. **The core idea is to abandon seed-dependent derivative generation in favor of an ab initio four-stage hierarchical causal synthesis protocol anchored in verified medical knowledge bases and epidemiological priors, coupled with a Dual-Track Cognitive Memory System that decouples static semantic facts from dynamic episodic interactions and strictly governs memory evolution through proposition-level Natural Language Inference (NLI) verification.**

## Method

### Overall Architecture

The Patient-Zero framework comprises two tightly coupled components: the Medically-Aligned Hierarchical Synthesis protocol for constructing static, structured patient records, and the Dual-Track Cognitive Memory System for regulating agent behavior and conversational consistency during multi-turn clinical dialogues.

In the static synthesis pipeline, the generation of an observable patient record $\mathcal{P} = \{B, S, E\}$ from an abstract disease concept $c \in \mathcal{K}$ is factorized into a four-stage causal chain:
$$p(\mathcal{P}|c) = p(E|S, B, O) \cdot p(S|B, O) \cdot p(B|O) \cdot p(O|c)$$
where $O$ denotes a structured disease outline, $B$ is the demographic and lifestyle profile, $S$ captures dynamic symptom progression, and $E$ represents granular quantitative clinical examinations. Each transition is governed by a global Verify-and-Regenerate mechanism combining deterministic constraints with LLM semantic verification. In the simulation phase, $\mathcal{P}$ is decomposed into atomic semantic propositions $\mathcal{M}_{\text{sem}}$, while dialogue histories accumulate in episodic memory $\mathcal{M}_{\text{epi}}$, with an NLI-Verifier arbitrating candidate agent responses against memory facts to drive closed-loop memory evolution.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
  subgraph StageSynth["Stage I: Medically-Aligned Hierarchical Synthesis"]
    direction TB
    C["Abstract Disease Concept c"] --> DisOut["Disease Outline Standardization<br/>Structured Outline O Extraction"]
    DisOut --> AttrPerm["Epidemiological Attribute Permutation<br/>Constrained Stratified Sampling B"]
    AttrPerm --> SympProg["Symptom Progression Modeling<br/>Causal Dynamic Trajectory S"]
    SympProg --> GranClin["Granular Clinical Expansion<br/>Quantitative Examination Results E"]
  end

  StageSynth -->|Atomic Fact Decomposition| DualMem["Dual-Track Cognitive Memory System<br/>Static Semantic + Dynamic Episodic"]

  subgraph StageSim["Stage II: Interactive Simulation & Verification"]
    direction TB
    DualMem --> NLIVerif["NLI-Verifier & Persona Adherence<br/>Contradiction / Entailment / Neutral"]
    NLIVerif --> MemEvol["Deterministic Memory Evolution Policy<br/>Rejection / Invariance / Expansion"]
  end

  MemEvol --> FinalResp["High-Fidelity Clinical Dialogue Output"]
```

### Key Designs

**1. Disease Outline Standardization: Grounding Unstructured Medical Knowledge into Causal Scaffolds**

Direct end-to-end LLM record synthesis from disease labels frequently produces disjointed pathophysiology and terminology mismatches. To eliminate source-level noise, Disease Outline Standardization ($c \to O$) acts as a knowledge standardization filter. An LLM parses unstructured, expert-authored medical references (e.g., authoritative medical clinical guidelines and encyclopedias) into a unified, structured disease outline $O$. This outline establishes mandatory clinical fields, standardized ontology terms, core pathological branches, and strict anatomical/physiological boundaries. By establishing this standardized outline, $O$ functions as a latent structural scaffold that anchors every subsequent stage of the causal generation pipeline, preventing early clinical deviations from propagating downstream.

**2. Epidemiological Attribute Permutation: Decoupling Demographic Sampling from Text Generation**

Conventional synthetic patient data often suffers from distribution skew and mode collapse due to pre-training corpora biases. To ensure that the synthesized patient population faithfully reproduces real-world epidemiological marginals, this design explicitly decouples attribute selection from narrative text generation. The attribute space $\mathcal{A}$ is structured into four core dimensions based on the Social Determinants of Health (SDOH): Biological and Demographic ($\mathcal{A}_{\text{bio}}$: age strata, biological sex, pregnancy/menopausal status, ethnicity), Socioeconomic ($\mathcal{A}_{\text{soc}}$: geographic locale, income tier, education, occupation), Behavioral and Lifestyle ($\mathcal{A}_{\text{beh}}$: smoking status, alcohol consumption, dietary patterns, physical activity), and Behavioral Persona/Preferences. The agent constructs a composite attribute vector $v = v_{\text{bio}} \oplus v_{\text{soc}} \oplus v_{\text{beh}} \oplus v_{\text{fam}}$ via constrained stratified sampling:
$$v \sim \prod_{k} P(v_k | O, \mathcal{D}_{\text{prior}}) \cdot \mathbb{I}(\text{VALID}(v))$$
where $\mathcal{D}_{\text{prior}}$ provides categorical distributions weighted by real-world epidemiological prevalence, and $\mathbb{I}(\text{VALID}(v))$ is a deterministic rejection function that filters out biologically or clinically impossible attribute permutations (e.g., male uterine conditions or pediatric degenerative dementias). Because attribute assignment is executed purely via discrete sampling rather than open-ended text prompting, Patient-Zero guarantees comprehensive coverage of diverse, underrepresented subpopulations.

**3. Symptom Progression Modeling: Causal Longitudinal Disease Trajectory Synthesis**

Standard clinical records often present disconnected symptom bullet points, obscuring the temporal evolution vital for diagnostic reasoning. Conditioned on the patient profile $B$ and disease outline $O$, this stage models symptoms $S$ as longitudinal trajectories characterized by explicit onset times, durations, severity dynamics, and aggravating or relieving factors. Causal rules and disease progression phases enforce logical timelines (e.g., insidious cough $\to$ progressive dyspnea $\to$ hemoptysis). The LLM is restricted to narrating symptom evolution strictly within these pre-defined causal windows, establishing a rigorous causal link between individual background exposures and clinical disease manifestations.

**4. Granular Clinical Expansion: Quantitative Examination Synthesis with Inter-Variable Consistency Checks**

Synthetic clinical notes typically rely on vague, qualitative findings (e.g., "elevated white count"), which fail to train downstream models on rigorous numerical interpretation. Conditioned on symptoms $S$, background $B$, and disease constraints $O$, this module synthesizes comprehensive, granular examination findings $E$ consisting of precise laboratory values and imaging measurements. To prevent numerical hallucinations, deterministic validation rules enforce cross-variable consistency: reported BMI must mathematically reconcile with sampled height and weight within tolerance $\epsilon$, anemia classifications must align strictly with hemoglobin titers, and acute cardiac biomarker spikes must conform to the elapsed time from symptom onset to clinical presentation. Failed sections trigger a localized retry budget ($N=3$), isolating and correcting numerical discrepancies before record finalization.

**5. Dual-Track Cognitive Memory System & NLI-Verifier: Resolving the Stability-Plasticity Dilemma**

To bridge static medical records with dynamic, unscripted doctor-patient dialogues, this design operationalizes agent memory using cognitive declarative memory principles, separating memory into a static Semantic Memory ($\mathcal{M}_{\text{sem}}$) and a dynamic Episodic Memory ($\mathcal{M}_{\text{epi}}$). Prior to consultation, the comprehensive record $\mathcal{P}$ is decomposed into discrete atomic propositions $\mathcal{M}_{\text{sem}} = \{f_1, f_2, \dots, f_n\}$, eliminating context-length "lost-in-the-middle" retrieval failures. At dialogue turn $t$, the cognitive state is defined as $\mathcal{J}_t = (\mathcal{M}_{\text{sem}} \cup \mathcal{M}_{\text{epi}}^t, \Psi)$, where $\Psi$ denotes an assigned behavioral persona (e.g., Reserved, Verbose, Upset).

Upon receiving a physician query $q_t$, the patient agent generates a candidate response $r_t$. A frozen NLI-Verifier evaluates $r_t$ against the consolidated memory base $\mathcal{M}_t$ and persona $\Psi$, labeling the relation as Contradiction ($C$), Entailment ($E$), or Neutral ($N$). Agent memory transition is governed by a deterministic priority policy:
$$\mathcal{M}_{t+1} \leftarrow \text{UPDATE}(\mathcal{M}_t, r_t)$$
- **Rejection ($V \to C$ or persona violation)**: Any response that contradicts established clinical facts, past dialogue history, or assigned persona is rejected. The agent is forced to regenerate $r_t$ with explicit corrective counter-prompts pointing out the contradiction.
- **Invariance ($V \to E$)**: If $r_t$ is fully grounded in existing memory, it is directly emitted, and memory remains unchanged.
- **Expansion ($V \to N$)**: If $r_t$ introduces new, non-conflicting contextual details (e.g., specific benign lifestyle anecdotes), the system extracts newly declared atomic facts $F_{\text{new}}$ and monotonically updates episodic memory: $\mathcal{M}_{\text{epi}}^{t+1} \leftarrow \mathcal{M}_{\text{epi}}^t \cup F_{\text{new}}$. This closed-loop arbitration eliminates compliance bias and prevents hallucinated symptom adoption under adversarial physician leading.

### Benchmark & Evaluation Protocol

The empirical validation addresses three core research questions: RQ1 (Synthetic Data Quality), RQ2 (Interaction Fidelity), and RQ3 (Downstream Practical Utility):
1. **Corpus Scale & Diversity**: A synthetic cohort of 60,000 comprehensive patient records was constructed across six core medical specialties (Cardiology, Gastroenterology, General Surgery, Neurology, Psychiatry, Pulmonology), encompassing 98 distinct disease entities spanning chronic illnesses to acute surgical emergencies.
2. **Baseline Configurations**: Data quality baselines include real clinical datasets (MIMIC-IV, SCRIPT, CMA Base), non-LLM generators (Synthea, LDP-GAN, Avatar), open-source LLM assistants (MERA-Mistral, MERA-Llama, MERA-Qwen), and proprietary models without hierarchical constraints (GPT-5, Gemini-2.5-Pro, Claude-Sonnet-4). Interactive agent baselines include EvoPatient, AI Hospital, MediQ, and Patient-$\Psi$.
3. **Evaluation Dimensions & Adversarial Setup**: Data quality evaluates Linguistic Quality (PPL via Baichuan-M2-32B, Distinct-4), Semantic Diversity (Self-BLEU, Biomedical NER Entity Diversity), and Clinical Validity (Consistency and Completeness via GPT-4.1). Interaction fidelity uses DOCTOR-R1 to conduct multi-turn adversarial stress-testing. Downstream clinical reasoning is evaluated on MedQA and MMLU using Qwen3-8B fine-tuned via Group Relative Policy Optimization (GRPO) on 8 $\times$ NVIDIA A100 GPUs, alongside blinded evaluations by licensed senior physicians.

## Key Experimental Results

### Main Results

In static patient record evaluation, Patient-Zero consistently surpasses traditional synthetic baselines and unconstrained direct synthesis, matching or exceeding real clinical records in structural completeness and clinical consistency.

| Method / Framework | Backbone / Source | Perplexity PPL (↓) | Distinct-4 (↑) | Self-BLEU (↓) | Entity Diversity (↑) | Clinical Consistency (%) (↑) | Clinical Completeness (%) (↑) |
|---|---|---|---|---|---|---|---|
| MIMIC-IV | Real ICU Records | 1.50 | 10.99 | 85.89 | 4.15 | 92.73 | 45.44 |
| SCRIPT X2B8 | Real Extubation Records | 2.38 | 51.06 | 74.75 | 0.78 | 96.12 | 56.56 |
| CMA Base | Real General Practice | 4.82 | 83.63 | 42.20 | 27.02 | 96.78 | 91.35 |
| Synthea | Rule-based Engine | 12.20 | 20.00 | 93.24 | 5.84 | 79.66 | 35.32 |
| LDP-GAN | GAN with Local DP | 10.86 | 30.70 | 91.18 | 1.10 | 85.89 | 46.40 |
| Avatar | FAMD + KNN | 9.03 | 48.43 | 70.42 | 3.74 | 95.22 | 42.84 |
| MERA-Mistral | Mistral-7B-v0.3 | 3.88 | 50.43 | 77.61 | 6.18 | 75.84 | 69.20 |
| MERA-Llama | Llama-3-70B | 3.51 | 50.57 | 77.09 | 8.27 | 82.15 | 97.00 |
| MERA-Qwen | Qwen-2.5-32B | 3.40 | 66.02 | 68.45 | 7.88 | 88.88 | 95.80 |
| Direct (w/o Hierarchy) | GPT-5 | 9.19 | 61.83 | 59.16 | 21.69 | 70.76 | 75.75 |
| **Patient-Zero (Ours)** | **GPT-5** | **4.48** | **76.51** | **52.45** | **23.72** | **99.12** | **99.88** |
| Direct (w/o Hierarchy) | Gemini-2.5-Pro | 7.53 | 62.00 | 70.61 | 19.98 | 79.42 | 76.13 |
| **Patient-Zero (Ours)** | **Gemini-2.5-Pro** | **4.23** | **74.15** | **57.64** | **23.36** | **98.89** | **98.91** |
| Direct (w/o Hierarchy) | Claude-Sonnet-4 | 9.16 | 65.89 | 61.83 | 21.78 | 71.35 | 61.50 |
| **Patient-Zero (Ours)** | **Claude-Sonnet-4** | **4.37** | **71.35** | **55.67** | **22.55** | **98.23** | **98.47** |

Under adversarial multi-turn diagnostic inquiries driven by DOCTOR-R1, Patient-Zero demonstrates superior factual fidelity, behavioral stability, and resistance to leading clinical inquiries.

| Medical Agent Method | Logical Consistency (%) (↑) | Factual Recall F1 (%) (↑) | Persona Alignment (%) (↑) | Stylistic Stability (%) (↑) | Hallucination Rate (%) (↓) | Inducibility Resistance (%) (↑) |
|---|---|---|---|---|---|---|
| EvoPatient | 87.49 | 9.78 | 80.50 | 32.95 | 5.01 | 94.87 |
| AI Hospital | 97.95 | 16.68 | 78.80 | 29.33 | 6.67 | 86.36 |
| MediQ | 81.83 | 27.04 | 77.20 | 28.03 | 8.46 | 92.86 |
| Patient-$\Psi$ | 78.75 | 10.10 | 71.20 | 40.74 | 2.00 | 88.89 |
| **Patient-Zero (Ours)** | **100.00** | **33.27** | **83.70** | **75.50** | **1.82** | **97.22** |

### Ablation Study

Stage-wise ablation of static record synthesis (evaluated using GPT-4.1 across 200 cases in six clinical specialties) confirms the critical role of each component in preserving diversity and enforcing clinical validity.

| Synthesis Configuration | Self-BLEU (↓) | Entity Diversity (↑) | Clinical Consistency (%) (↑) | Clinical Completeness (%) (↑) | Component Impact Analysis |
|---|---|---|---|---|---|
| Hierarchical outline only | 26.64 | 54.06 | 80.46 | 97.72 | Severe consistency degradation without rule validation |
| w/o controlled sampling | 17.86 | 58.44 | 86.26 | 90.49 | Long-tail attribute balance collapses; -9.06% completeness |
| w/o deterministic rules | 17.92 | 57.56 | 88.60 | 95.87 | Physiological parameter incongruities emerge |
| w/o semantic verifier | 21.40 | 57.72 | 84.92 | 96.36 | Largest drop in cross-section consistency (-10.94%) |
| Final-only verification | 23.00 | 56.07 | 92.26 | 97.75 | Fails to prevent stage-to-stage error propagation |
| **Full Patient-Zero** | **15.27** | **63.33** | **95.86** | **99.55** | **Optimal synergy across lexical diversity and clinical validity** |

In the interactive architecture ablation, removing the Dual-Track Cognitive Memory System causes logical consistency to fall from 100.00% to 81.36% (-18.64%), factual recall to plummet to 7.88% (-25.39%), hallucination rate to surge to 10.45% (+8.63%), and inducibility resistance to decline to 69.17% (-28.05%), demonstrating that unconstrained memory leads to severe conversational degeneration.

### Key Findings

1. **Resolution of the Privacy-Utility Trade-off**: Traditional differentially private generators suffer from mode collapse and factual degradation due to gradient perturbation noise (e.g., LDP-GAN achieves only 85.89% consistency and 1.10 entity diversity). By synthesizing records *ab initio* from abstract medical ontologies, Patient-Zero eliminates re-identification risks while delivering >98% clinical consistency and diverse medical terminology.
2. **Identification of Physician "Idealization Bias"**: In double-blind discrimination tests involving four licensed senior physicians across 112 judgments, real clinical records were identified as human-authored in only 75.0% of cases (with 25.0% misclassified as AI-generated due to omissions, typos, and fragmented notes), whereas Patient-Zero records achieved a 60.7% human-authored classification rate. On a 5-point Likert scale, Patient-Zero attained higher overall descriptive scores ($3.81 \pm 0.76$) and completeness ratings ($4.00 \pm 0.65$) than real clinical notes ($3.31 \pm 1.25$ overall, $3.15 \pm 1.27$ completeness, $p = 0.0184$). Senior physicians rely on a structural completeness heuristic, causing them to favor Patient-Zero's structured clinical narratives over organic, noisy hospital records.
3. **Preservation of Multivariate Clinical Co-Risk Dependencies**: Beyond marginal epidemiological alignment across demographic, socioeconomic, and lifestyle priors (Chi-square test global Fisher combined $p = 0.86$), multivariate analysis on 5,000 synthetic patients demonstrates that Patient-Zero reproduces known synergistic clinical risks: co-occurrence of aging and obesity amplifies hypertension prevalence from 3.71% in young/non-obese to 23.64% (Relative Risk $\text{RR} = 6.37$); cumulative smoking exposure in elderly cohorts increases lung disease prevalence from 12.24% to 46.11% ($\text{RR} = 3.77$); and the combination of obesity and alcohol consumption drives fatty liver disease to 61.69% compared to 6.78% in lean non-drinkers ($\text{RR} = 9.10$).
4. **Enhanced Downstream Clinical Reasoning via GRPO**: Training Qwen3-8B on Patient-Zero synthetic data via GRPO on 8 A100 GPUs improves MedQA accuracy from 61.00% to 85.00% (+24.0%) and MMLU medical topics from 69.50% to 83.00% (+14.5%). This matches the performance of models fine-tuned on real clinical records (MedQA 83.50%, MMLU 85.50%) and outperforms specialized medical models such as Med42-v2-8B (62.50%) and UltraMedical-8B (74.00%), verifying that synthetic clinical narratives provide effective supervision for medical reasoning.

## Highlights & Insights

- **Knowledge-Anchored Causal Factorization**: Replaces end-to-end black-box generation with a four-stage causal chain ($c \to O \to B \to S \to E$), isolating attribute sampling into discrete probabilistic distributions to prevent text hallucination while maintaining rigorous clinical hierarchy.
- **Cognitive Dual-Track Memory with Closed-Loop NLI Gating**: Seamlessly bridges declarative memory theory with LLM agent design. Treating agent memory as an evolving graph of atomic propositions governed by a three-valued logic gate (Contradiction/Entailment/Neutral) provides a robust defense against physician leading questions and compliance bias.
- **Strong Pedagogical Value for OSCE Simulation**: Validated through a user study with 16 medical students, Patient-Zero received high marks for providing a low-risk practice environment (6.31/7), serving as an effective teaching tool (6.06/7), and ensuring clear communication (5.94/7) with high internal consistency (Cronbach's $\alpha = 0.847$), offering a scalable platform for clinical communication training.

## Limitations & Future Work

- **Inherent Idealization Bias in Generated Records**: Because the synthesis protocol enforces strict alignment with medical guidelines, the resulting clinical narratives exhibit an ideal completeness rarely observed in messy, real-world emergency or outpatient EHRs. Models trained exclusively on such pristine data may experience performance drops when exposed to noisy, uncurated clinical text.
- **Lack of Multimodal Diagnostic Signals and Prospective Trials**: The current framework is restricted to textual narratives, structured timelines, and tabular laboratory values, lacking real-time ultrasound streams, raw DICOM volumes (CT/MRI), or high-frequency physiological ICU waveforms. Furthermore, the agent has not yet undergone prospective clinical validation in live hospital environments.
- **Future Directions**: The authors aim to expand the framework to multimodal holographic patient agents and theoretically analyze the optimal synthetic-to-real data mixture ratio to maximize downstream diagnostic capabilities while preventing distributional shift.

## Related Work & Insights

- **vs Synthea & Traditional Synthetic Engines**: Synthea relies on hard-coded decision rules, producing rigid, structured tables that lack realistic narrative dialogue or empathetic bedside communication; LDP-GAN introduces differential privacy noise directly into generative networks, precipitating semantic fragmentation. Patient-Zero combines discrete epidemiological priors with LLM expressive power, guaranteeing both natural language fluency and strict factual compliance.
- **vs MERA & Direct Prompting**: MERA conditions on existing patient records via retrieval, suffering from cross-lingual translation artifacts and latent privacy leakage. Direct zero-shot generation with frontier models (GPT-5/Claude-Sonnet-4) yields consistency scores of only 70–79%. Patient-Zero achieves >98% consistency by decomposing synthesis into a staged causal process with localized verification.
- **vs EvoPatient & Patient-$\Psi$**: While EvoPatient optimizes profiles through evolutionary algorithms and Patient-$\Psi$ targets cognitive mental health modeling, both lack an active logical verification gatekeeper during extended dialogue, rendering them vulnerable to hallucination under leading inquiries. Patient-Zero's Dual-Track Cognitive Memory System achieves 100% logical consistency and 97.22% inducibility resistance.

## Rating

- Novelty: ⭐⭐⭐⭐⭐ (Pioneers an ab initio synthesis paradigm that eliminates real-record dependencies while introducing a cognitively grounded dual-track memory architecture)
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ (Extensive validation across 60,000 cases, multi-turn adversarial stress testing, 8-GPU GRPO downstream training, and double-blind physician studies)
- Writing Quality: ⭐⭐⭐⭐⭐ (Exceptionally well-structured paper with rigorous mathematical formulation, clear cognitive science analogies, and comprehensive ablation analyses)
- Value: ⭐⭐⭐⭐⭐ (Delivers an open, scalable, privacy-safe foundation for clinical LLM training and medical student communication training)

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[EMNLP 2026\] Can MLLMs Perceive and Describe Medical Image Quality Beyond Scores?](can_mllms_perceive_and_describe_medical_image_quality_beyond_sc.md)

</div>

<!-- RELATED:END -->
