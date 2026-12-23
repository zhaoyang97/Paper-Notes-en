---
title: >-
  [Paper Note] MedMemoryBench: Benchmarking Agent Memory in Personalized Healthcare
description: >-
  [NeurIPS 2026][Medical NLP][Agent Memory] Benchmarks agent memory in personalized healthcare using longitudinal patient event graphs, safety-critical trap facts, and a streaming evaluate-while-constructing protocol, revealing severe memory saturation under clinical noise.
tags:
  - Medical LLM
  - Medical NLP
  - Agent Memory
  - Personalized Healthcare
  - Benchmark
date: 2026-10-27
content_hash: 7f8eb3ceb0ae9eef
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/medical_nlp/medmemorybench_benchmarking_agent_memory_in_personalized_healthcare/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/medical_nlp/medmemorybench_benchmarking_agent_memory_in_personalized_healthcare/) for clean math rendering, diagrams, and cross-venue search.

# MedMemoryBench: Benchmarking Agent Memory in Personalized Healthcare

**Conference**: NeurIPS 2026  
**arXiv**: [2605.11814](https://arxiv.org/abs/2605.11814)  
**Code**: [https://github.com/AQ-MedAI/MedMemoryBench](https://github.com/AQ-MedAI/MedMemoryBench)  
**Area**: Medical LLM
**Keywords**: Agent Memory, Personalized Healthcare, Chronic Disease Management, Memory Saturation, Evaluation Benchmark  
**Web**: [https://en.papernotes.org/NeurIPS2026/medical_nlp/medmemorybench_benchmarking_agent_memory_in_personalized_healthcare/](https://en.papernotes.org/NeurIPS2026/medical_nlp/medmemorybench_benchmarking_agent_memory_in_personalized_healthcare/)  

## TL;DR
MedMemoryBench benchmarks agent memory in personalized healthcare by constructing year-long longitudinal patient event graphs with safety-critical trap events and introducing an evaluate-while-constructing streaming protocol, revealing that accumulated clinical noise triggers memory saturation and degrades multi-hop reasoning across mainstream memory architectures.

## Background & Motivation
With large language model (LLM) powered healthcare agents shifting from conceptual demonstrations toward large-scale production deployments (such as Ant Group's health management agent "Ant Afu" serving tens of millions of active users), agent memory has ceased to be an optional conversational enhancer. Instead, it has become foundational infrastructure required to preserve evolving patient profiles, longitudinal clinical trajectories, and safety-critical medical constraints. Despite recent strides in knowledge-graph-enhanced memory, specialized agent memory operating systems, and reinforcement-learning-guided memory management, nearly all existing architectures have been benchmarked solely within open-domain conversational scenarios (such as LoCoMo and PersonaMem). These general-domain benchmarks assume uniform fact criticality and static, curated conversational contexts, leaving memory systems largely untested against the rigorous demands of real-world clinical consultation.

Personalized healthcare introduces four distinct challenges that break the assumptions of general-purpose memory systems. First, clinical personalization is highly safety-critical; unlike open-domain persona attributes that carry symmetric risk, life-threatening clinical details—such as severe medication allergies or contraindications—demand zero-tolerance retention and deterministic prioritization. Second, chronic disease management spans months or years of continuous clinical progression, requiring agents to track temporal metric shifts (e.g., fasting blood glucose climbing over consecutive visits) and resolve longitudinal state conflicts rather than simply overwriting short-term slots. Third, real clinical deployments accumulate memories in a streaming fashion, where each visit immediately conditions subsequent dialogue, exposing the limitations of traditional offline, one-shot evaluations. Finally, prolonged interactions inevitably introduce high levels of clinical redundancy and irrelevant noise (e.g., general wellness inquiries and family-member proxy consultations). Under sustained information influx, redundant semantic fragments flood the retrieval space, triggering an instability where expanding memory stores paradoxically degrade downstream diagnostic accuracy—a phenomenon termed memory saturation.

Addressing these foundational gaps requires an evaluation environment tailored to the temporal, causal, and safety-sensitive characteristics of healthcare. **Core idea: construct year-long causal diagnostic event graphs embedded with safety-critical trap facts from de-identified chronic disease profiles, simulate long-horizon physician-patient dialogues augmented with two-track noise, and introduce an evaluate-while-constructing streaming protocol with checkpoints every 10 sessions to rigorously assess memory retrieval, dynamic state updating, multi-hop reasoning, and saturation resilience.**

## Method

### Overall Architecture
The MedMemoryBench pipeline integrates a closed-loop data synthesis workflow with an evaluate-while-constructing streaming evaluation protocol. On the data generation side, 20 representative chronic disease profiles covering core ICD-11 categories are derived from de-identified real-world clinical records. Expert-verified year-long diagnostic trajectories are generated and decomposed into temporally and causally linked event graphs, into which safety-critical trap events (e.g., drug contraindications, allergy histories, economic constraints) are injected at the root level. Patient and physician agents then engage in multi-turn dialogues across approximately 100 sessions per patient (6–10 turns per session), where structured memory summaries are continuously extracted and fed forward to preserve longitudinal coherence. To model real-world redundancy, a noise augmentation module injects general health consultations and proxy family consultations, establishing an Efficient mode (pure patient history) and a Mixed mode (noise-augmented). Finally, a multi-agent generation team produces 1,939 diverse queries, all verified and refined by 13 certified physicians. On the evaluation side, the benchmark discards static post-hoc evaluation in favor of streaming evaluation checkpoints triggered every 10 sessions, testing memory retrieval completeness, state tracking, and multi-hop clinical deduction while strictly preventing future information leakage.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: De-identified Clinical Profiles<br/>20 Chronic Disease Subtypes"] --> B["Longitudinal Disease Progression & Trap Event Generation<br/>Year-long Causal Event Graphs + Safety Contraindications"]
    B --> C["Multi-Agent Dialogue Simulation & Two-Track Noise Injection<br/>Doctor-Patient Long-horizon Sessions + Routine/Proxy Consultations"]
    C --> D["Streaming Evaluation Protocol & Multi-Hop Clinical Verification<br/>Checkpoints Every 10 Sessions + 6 Query Types with Expert Auditing"]
    D --> E["Output: Benchmark Suite & Memory Saturation Diagnostics<br/>1,939 Queries Evaluated Across 13 Memory Architectures"]
```

### Key Designs

**1. Longitudinal Disease Progression & Trap Event Generation: Causal Trajectory Modeling and Safety-Critical Constraint Injection**

Targeting the limitation that general conversational benchmarks treat all facts symmetrically and lack clinical temporal dependencies, this design establishes pathophysiologically grounded disease trajectories spanning an entire calendar year. Starting from de-identified real clinical cases across 10 major chronic condition classes (covering 20 specific subtypes such as Type 2 Diabetes, Heart Failure, and COPD), peripheral lifestyle and demographic attributes are expanded with LLM assistance. The system generates complete longitudinal clinical narratives encompassing misdiagnosis phases, clinical turning points, evolving complications, and therapeutic adjustments, which are structured into directed acyclic event graphs capturing temporal precedence and causal clinical pathways. Crucially, high-priority "trap events" are deliberately embedded at the graph foundation: past medical histories, drug allergies, absolute contraindications, and financial limitations. For example, a diabetic patient on continuous subcutaneous insulin infusion is assigned a sulfonamide allergy history; when sulfonylureas like glimepiride are later considered, the memory agent must accurately recall this allergy and verify specific cross-reactivity rather than hallucinating generic advice. These trap events establish zero-tolerance safety benchmarks within the memory store.

**2. Multi-Agent Dialogue Simulation & Two-Track Noise Injection: Realistic Multi-Turn Consultations and Memory Saturation Stress Testing**

To reproduce the dynamic conversational environment of outpatient chronic care while simulating the noise pollution typical of production systems, this design pairs dedicated patient and physician agents. The patient agent initiates consultations grounded in the current progression node of the event graph, while the physician agent performs clinical assessments and provides recommendations. Post-session memory summaries (recording topic, timestamp, and core clinical events) are extracted and injected into subsequent sessions to ensure longitudinal context continuity. To systematically investigate memory saturation, two interaction environments are established: an Efficient Mode containing solely the patient's focal disease interactions, and a Mixed Mode that injects two distinct noise streams. The first noise stream comprises general wellness queries across 38 preset topics (expanding to 98 fine-grained categories, such as routine cold management and vaccine schedules); the second comprises proxy consultations where the patient inquires on behalf of 2–4 virtual family members possessing independent health profiles. This noise injection expands total interaction volume from ~16,000 turns to ~42,000 turns, mimicking the accumulation of semantically overlapping and irrelevant memory entries in live deployments.

**3. Streaming Evaluation Protocol & Multi-Hop Clinical Verification: Time-Guarded Streaming Checkpoints and Physician-in-the-Loop Calibration**

Conventional benchmarks evaluate memory statically after all dialogues have concluded, failing to reflect how memory accumulates incrementally and influences real-time decision-making. MedMemoryBench replaces this paradigm with an evaluate-while-constructing protocol. For patient $p$ with session sequence $\mathcal{S}^{(p)}=\{s_1, s_2, \ldots, s_N\}$, evaluation occurs at discrete checkpoints $t \in \{k\Delta \mid k\Delta \le N\}$ with fixed cadence $\Delta=10$:

$$\textsc{StreamEval}(p,\Delta)=\bigcup_{k=1}^{\lfloor N/\Delta\rfloor}\textsc{Evaluate}\left(\mathcal{M}_{k\Delta},\,\mathcal{Q}_{k\Delta}\right)$$

where $\mathcal{M}_{k\Delta}$ represents the accumulated memory state at session $k\Delta$ and $\mathcal{Q}_{k\Delta}$ denotes the checkpoint query set. To eliminate temporal leakage, each query is constrained such that all required source knowledge points appear strictly prior to the checkpoint:

$$\forall q\in\mathcal{Q}_{t},\quad\max\{\text{session\_id}(kp)\mid kp\in\text{src}(q)\}\leq t$$

The benchmark defines six query types across three capability tiers: Precise Memory Extraction (Entity Exact Match EEM, Temporal Location Accuracy TLA), Temporal Conflict Resolution (State Update Accuracy SUA), and Medical Knowledge Reasoning (Multiple Choice MQ, Inference Generation IG, Multi-hop Clinical Deduction MCD). For the demanding MCD task, an LLM-as-Judge evaluates generated reasoning chains across Node Coverage Rate (NCR), Causal Relation Correctness (CRC), and Chain Completeness (CC) under a strict binary scoring rule. All clinical trajectories, simulated dialogues, and queries were verified and refined by 13 licensed physicians, with human-agent evaluation agreement reaching 87.5% (Cohen's $\kappa=0.72$).

## Key Experimental Results

### Main Results
The primary evaluation assesses 13 representative memory and retrieval baselines spanning four architectural paradigms (using GPT-5.1 as the backbone, Claude-Sonnet-4 as the judge, and $k=5$ retrieved passages). Response accuracy across the six query types under both Efficient (Eff.) and Mixed (Mix.) settings is summarized below.

| Paradigm | Method | EEM (Eff/Mix) | TLA (Eff/Mix) | SUA (Eff/Mix) | MQ (Eff/Mix) | IG (Eff/Mix) | MCD (Eff/Mix) | Avg. (Eff/Mix) |
|---|---|---|---|---|---|---|---|---|
| Unstructured | Long-Context | 50.64 / 38.15 | 40.26 / 38.22 | 76.62 / 65.75 | 73.86 / 54.55 | 43.60 / 25.60 | 24.50 / 10.25 | 51.58 / 38.75 |
| Unstructured | BM25 RAG | 36.70 / 35.50 | 12.70 / 10.50 | 45.50 / 43.00 | 73.30 / 60.80 | 21.16 / 18.00 | 18.85 / 5.38 | 34.70 / 28.86 |
| Unstructured | Embedding RAG | 51.75 / 55.25 | 20.75 / 18.96 | 55.00 / 65.00 | 71.86 / 65.32 | 28.96 / 24.00 | 24.60 / 16.12 | 42.15 / 40.78 |
| Graph-Structured | GraphRAG | 37.50 / 43.00 | 23.21 / 37.50 | 46.43 / 44.00 | 60.00 / 51.25 | 23.21 / 10.06 | 11.53 / 6.45 | 33.65 / 32.03 |
| Graph-Structured | HippoRAG-v2 | 43.50 / 40.00 | 18.70 / 23.00 | 31.00 / 38.00 | 69.08 / 57.58 | 25.44 / 10.00 | 14.25 / 5.20 | 33.69 / 28.96 |
| Graph-Structured | ReMem | 32.50 / 30.00 | 18.00 / 18.50 | 56.00 / 62.00 | 57.79 / 55.78 | 23.80 / 21.00 | 15.50 / 9.37 | 33.93 / 32.78 |
| Flat-Extracted | Mem0 | 44.00 / 43.50 | 20.50 / 22.50 | 53.50 / 60.00 | 64.82 / 63.31 | 30.98 / 17.50 | 21.40 / 8.14 | 39.20 / 35.83 |
| Flat-Extracted | A-Mem | 46.00 / 20.50 | 27.00 / 26.50 | 52.00 / 28.00 | 71.61 / 64.32 | 40.55 / 25.50 | 31.93 / 10.80 | 44.84 / 29.27 |
| Flat-Extracted | MemOS | 58.50 / 49.00 | 43.00 / 40.50 | 66.00 / 58.00 | 71.10 / 67.83 | 35.11 / 26.25 | 15.23 / 4.30 | 48.16 / 40.98 |
| Flat-Extracted | MemRL | 55.00 / 40.00 | 43.00 / 33.50 | 55.00 / 50.00 | 70.10 / 67.83 | 43.07 / 32.00 | 12.04 / 13.97 | 46.37 / 37.45 |
| Flat-Extracted | LightMem | 49.25 / 24.00 | 35.75 / 23.50 | 58.00 / 37.00 | 67.10 / 59.29 | 18.60 / 14.00 | 13.25 / 6.07 | 40.33 / 27.31 |
| Multi-Compartment | Letta | 58.95 / 40.50 | 40.74 / 23.00 | 68.52 / 52.00 | 66.97 / 70.35 | 52.87 / 49.50 | 19.20 / 13.97 | 51.21 / 41.55 |
| Multi-Compartment | MIRIX | 49.75 / 42.25 | 25.25 / 10.78 | 44.50 / 46.00 | 73.37 / 54.75 | 31.49 / 22.33 | 16.37 / 8.10 | 40.12 / 30.70 |

### Ablation & Response Quality Analysis
To dissect clinical safety and answer reliability, the benchmark evaluates evidence retrieval completeness (Recall R@k), token-level accuracy (F1 score), sequence-level faithfulness (ROUGE-L), and the clinical Hallucination Rate (the fraction of incorrect answers where the model provides a confident unsupported response rather than abstaining).

| Paradigm | Method | Recall (R@k) ↑ | F1 Score ↑ | ROUGE-L ↑ | Hallucination Rate ↓ | Note |
|---|---|---|---|---|---|---|
| Unstructured | BM25 RAG | 0.3563 | 0.2021 | 0.2149 | 0.7181 | Sparse retrieval fails on complex clinical paraphrasing |
| Unstructured | Embedding RAG | 0.5043 | 0.2167 | 0.2246 | 0.7288 | Moderate recall but struggles with nuanced answer alignment |
| Graph-Structured | GraphRAG | 0.2281 | 0.2287 | 0.2332 | 0.7947 | Graph construction struggles with fine-grained temporal state updates |
| Graph-Structured | HippoRAG-v2 | 0.3561 | 0.2800 | 0.2862 | 0.9209 | High lexical overlap but highest hallucination rate (92.09%) |
| Graph-Structured | ReMem | 0.3641 | 0.1890 | 0.1907 | 0.5993 | Most conservative generation; lowest hallucination but lower coverage |
| Flat-Extracted | Mem0 | 0.3401 | 0.1358 | 0.2072 | 0.6869 | Overly fragmented entries disrupt multi-hop causal coherence |
| Flat-Extracted | A-Mem | 0.2847 | 0.2265 | 0.2416 | 0.7719 | Rich structured items but suffers severe drops under mixed noise |
| Flat-Extracted | MemOS | 0.5259 | 0.2616 | 0.2625 | 0.7974 | Balanced medium granularity yields robust evidence recall (>52%) |
| Flat-Extracted | MemRL | 0.5451 | 0.2761 | 0.2717 | 0.8314 | RL-optimized retrieval achieves top evidence recall (0.5451) |
| Flat-Extracted | LightMem | 0.3784 | 0.2771 | 0.2715 | 0.8050 | Lightweight pruning; increasing top-k leads to attention dilution |
| Multi-Compartment | Letta | 0.2812 | 0.2624 | 0.2577 | 0.8001 | Persistent core memory in system prompt yields highest overall stability |
| Multi-Compartment | MIRIX | 0.4727 | 0.2053 | 0.2107 | 0.6775 | Fused multi-pool retrieval; coarse chunking dampens precision |

### Key Findings
- **Moderate memory granularity yields the strongest performance**: Medium-grained memory architectures (such as MemOS, A-Mem, and Letta) perform best overall in the Efficient setting. In contrast, Mem0 fragments clinical dialogues into isolated micro-facts that break narrative coherence, while MIRIX aggregates excessive conversational turns into coarse entries, harming retrieval precision. Standard graph-structured methods struggle because existing entity-relation builders fail to capture dense, evolving numerical biomarkers and temporal medication states.
- **Retrieval is the primary operational bottleneck**: All evaluated baselines struggle severely on reasoning-intensive queries requiring multi-session synthesis (IG and MCD, where MCD accuracy drops to 10%–30%). Letta's competitive edge stems primarily from its Core Memory mechanism, which keeps salient patient constraints persistently visible inside the system prompt, bypassing retrieval vulnerabilities.
- **Memory saturation degrades reasoning robustness**: In the Mixed mode, every evaluated method experiences substantial performance degradation (e.g., A-Mem plummets from 44.84% to 29.27%; LightMem falls from 40.33% to 27.31%). Redundant and noisy sessions corrupt memory construction by distorting conflict resolution and retention decisions, proving that unpruned memory accumulation impairs clinical reasoning.
- **Evidence recall diverges sharply from generation safety**: High retrieval recall does not ensure answer faithfulness or safety. Hallucination rates across models range from 60% to 92%, indicating that when clinical evidence is incomplete or ambiguous, medical agents routinely generate confident yet erroneous recommendations rather than safely abstaining.

## Highlights & Insights
- **Empirical identification of medical memory saturation**: Systematically formalizes and verifies the memory saturation phenomenon in healthcare agents, demonstrating that accumulating semantically redundant dialogues pollutes the retrieval space and misguides memory integration.
- **Causal event graphs with safety-critical trap facts**: Embeds 20 ICD-11 chronic conditions into longitudinal, year-long causal graphs containing high-risk contraindications and allergies, providing a rigorous testbed for zero-fault personalized memory retention.
- **Time-guarded streaming evaluation protocol**: Implements discrete evaluation checkpoints every 10 sessions with strict source-temporal constraints, mirroring live deployment dynamics and preventing future-information leakage.

## Limitations & Future Work
- **Residual synthetic data bias**: While 13 licensed physicians reviewed and corrected trajectories, dialogues, and query pairs, the underlying conversations are synthesized by LLMs and may not capture all behavioral nuances, emotional friction, or unstated clinical contexts of real human patients.
- **Chronic disease spectrum boundaries**: Due to intensive clinical review costs, the benchmark is currently restricted to 20 chronic condition subtypes, excluding acute emergencies, intensive care settings, and complex rare diseases.
- **Text-only evaluation scope**: MedMemoryBench currently evaluates only textual dialogue, omitting vital multimodal health records such as DICOM medical imaging, longitudinal ECG waveforms, lab panel PDFs, and continuous biometric streams from wearable sensors.

## Related Work & Insights
- **Comparison with general conversational memory benchmarks (e.g., LoCoMo, LongMemEval)**: While LoCoMo tests long-term conversational recall across daily life topics where facts carry symmetric risk, MedMemoryBench introduces asymmetric clinical risk via life-threatening trap events and temporal clinical state evolution.
- **Comparison with structured memory architectures (e.g., HippoRAG, GraphRAG, Mem0)**: Standard entity-relation graphs fail to maintain timestamped numerical progression and medication updates, suggesting that future medical agent memory frameworks must integrate dedicated temporal state tracking and clinical priority compartmentalization.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes the first personalized healthcare agent memory benchmark and systematically formalizes memory saturation.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates 13 memory methods across 4 paradigms, analyzing noise stress, retrieval metrics, and physician-LLM agreement.
- Writing Quality: ⭐⭐⭐⭐⭐ Methodologically rigorous, mathematically formal, and provides extensive failure mode taxonomy.
- Value: ⭐⭐⭐⭐⭐ Provides an indispensable empirical compass for building safe, long-horizon medical agents in production environments.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ACL 2026\] Efficient and Effective Internal Memory Retrieval for LLM-Based Healthcare Prediction](../../ACL2026/medical_nlp/efficient_and_effective_internal_memory_retrieval_for_llm-based_healthcare_predi.md)
- [\[ACL 2025\] VITAL: A New Dataset for Benchmarking Pluralistic Alignment in Healthcare](../../ACL2025/medical_nlp/vital_pluralistic_alignment_healthcare.md)
- [\[ICLR 2026\] Knowledgeable Language Models as Black-Box Optimizers for Personalized Medicine](../../ICLR2026/medical_nlp/knowledgeable_language_models_as_black-box_optimizers_for_personalized_medicine.md)
- [\[NeurIPS 2025\] HealthSLM-Bench: Benchmarking Small Language Models for Mobile and Wearable Healthcare Monitoring](../../NeurIPS2025/medical_nlp/healthslm-bench_benchmarking_small_language_models_for_mobile_and_wearable_healt.md)
- [\[ICLR 2026\] Resp-Agent: An Agent-Based System for Multimodal Respiratory Sound Generation and Disease Diagnosis](../../ICLR2026/medical_nlp/resp-agent_an_agent-based_system_for_multimodal_respiratory_sound_generation_and.md)

</div>

<!-- RELATED:END -->
