---
title: >-
  [Paper Note] Import What You Need: Learning When and How to Augment Domain Knowledge in Clinical LLMs
description: >-
  [EMNLP 2026][Medical NLP] This work introduces ReTA, a reinforcement learning-based dynamic topology augmentation framework for longitudinal EHR prediction that formulates knowledge injection as a per-visit, budget-aware policy across Soft Import, Hard Import, and Skip actions over a distilled template pool with decoupled semantic-structural encoding.
tags:
  - "EMNLP 2026"
  - "Medical NLP"
  - "Electronic Health Records"
  - "Knowledge Graph Augmentation"
  - "Reinforcement Learning"
  - "Topology Augmentation"
date: 2026-11-10
content_hash: 631f15625c09f052
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/medical_nlp/import_what_you_need_learning_when_and_how_to_augment_domain_knowledge_in/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/medical_nlp/import_what_you_need_learning_when_and_how_to_augment_domain_knowledge_in/) for clean math rendering, diagrams, and cross-venue search.

# Import What You Need: Learning When and How to Augment Domain Knowledge in Clinical LLMs

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.1022/)  
**Code**: [https://github.com/ChenC2002/ReTA/](https://github.com/ChenC2002/ReTA/)  
**Area**: Medical NLP  
**Keywords**: electronic health records, knowledge graph augmentation, reinforcement learning routing, topology augmentation, dynamic knowledge injection  
**Web**: [https://en.papernotes.org/EMNLP2026/medical_nlp/import_what_you_need_learning_when_and_how_to_augment_domain_knowledge_in/](https://en.papernotes.org/EMNLP2026/medical_nlp/import_what_you_need_learning_when_and_how_to_augment_domain_knowledge_in/)  

## TL;DR
Addressing the noise dilution and computational bloat caused by indiscriminate external knowledge graph expansion in longitudinal EHR prediction, this paper introduces ReTA—a reinforcement learning-based routing framework that dynamically selects between semantic Soft Import, topological Hard Import, or adaptive Skip over an offline-distilled template pool, harmonizing high predictive accuracy with low inference latency via decoupled dual-channel encoding.

## Background & Motivation
Longitudinal clinical outcome prediction from electronic health records (EHRs)—encompassing future-visit diagnosis prediction, in-hospital mortality estimation, and 30-day readmission risk assessment—serves as a fundamental pillar of clinical artificial intelligence. However, real-world patient trajectories are inherently sparse and sampled at irregular temporal intervals, presenting formidable barriers for purely data-driven sequence architectures to capture intricate pathophysiology, cascading multi-organ complications, and complex disease interactions. While augmenting clinical codes with authoritative biomedical knowledge graphs (KGs), such as PrimeKG or UMLS, provides clinically validated relational structures, existing topology augmentation and retrieval-augmented systems routinely enforce rigid, context-agnostic expansion rules that blindly inject uniform external subgraphs across all encounters and patients.

This indiscriminate augmentation paradigm suffers from three critical pathologies. First, static over-retrieval unconditionally expands predefined KG neighborhoods regardless of patient context, pulling in weakly correlated medical entities that dilute patient-specific signals and trigger combinatorial explosions during graph message passing. Second, unbudgeted injection lacks any resource awareness or abstention mechanism; computationally expensive topological grafts dominate visits where the base encoder already maintains high predictive certainty, accumulating structural noise and inducing negative transfer. Third, single-pass trajectory expansion applies a monolithic augmentation blueprint across the entire historical record, ignoring the non-stationary clinical progression of patients—such as an individual transitioning from routine chronic diabetes management to acute septic shock, where the requisite pathophysiological context shifts dramatically across consecutive hospital visits.

To overcome the fundamental limitations of blind, whole-trajectory graph injection, this work reframes external knowledge augmentation from an unconstrained external dependency into a budgeted, context-sensitive decision process: the model must autonomously decide not merely what medical knowledge to incorporate, but precisely when an augmentation is warranted and how deeply to alter graph topology versus semantic features. **Core idea: recast knowledge graph injection for longitudinal EHR prediction as a per-visit, budget-aware reinforcement learning routing policy that dynamically selects between semantic feature offset, structural subgraph grafting, and adaptive skipping over an offline-distilled template pool, resolved via decoupled semantic-structural dual-channel encoding.**

## Method

### Overall Architecture
The ReTA (Reinforcement learning-based dynamic Topology Augmentation) framework orchestrates an end-to-end pipeline structured into three tightly coupled phases: offline knowledge pool construction and history-aware retrieval, per-visit reinforcement learning action routing, and decoupled dual-channel feature encoding with adaptive gated fusion.

The input comprises a chronological sequence of hospital admissions $V = \{V_1, \dots, V_T\}$, where each visit $V_t$ contains observed ICD diagnosis codes structured into a local visit graph $G_t = (V_t, E_t)$ alongside ancestral categories from the Clinical Classifications Software (CCS) hierarchy. For each visit, the model first queries an offline refined candidate pool to retrieve a compact set of Top-$K$ relevant clinical templates using both immediate code-level similarities and accumulated longitudinal patient trajectories. A lightweight policy network then evaluates the joint patient state—combining historical trajectory embeddings, current visit representations, and base-model prediction uncertainty—to select a discrete action from $2K+1$ options (Soft Import, Hard Import, or Skip). Finally, the augmented graph is routed through decoupled semantic (self-attention) and structural (graph attention and cross-visit temporal attention) channels, dynamically fused via learned sigmoid gates to yield unified visit representations for downstream multi-label and binary clinical classification.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    IN["Patient Visit Trajectory<br/>V = {V1, ..., Vt}"] --> RETR["Candidate Template Retrieval<br/>Code Match + Trajectory Context"]
    RETR --> SUBPOOL["Candidate Subpool P_sub<br/>Top-K Curated Templates"]
    
    subgraph ST["Patient State Construction"]
        direction TB
        S1["GRU Compressed History<br/>GRU(v_1:t-1)"] --> S3["State Vector s_t<br/>Concatenated Encounter + Uncertainty u_t"]
        S2["Base Encoder Current Visit<br/>v_t and Raw Confidence"] --> S3
    end
    
    S3 --> POL["RL Routing Policy<br/>REINFORCE short-horizon routing"]
    SUBPOOL --> POL
    
    POL --> ACT{"Action Selection<br/>2K+1 Discrete Space"}
    ACT -->|Mode 0| D1["1. Soft Import<br/>Semantic Feature Offset Broadcast"]
    ACT -->|Mode 1| D2["2. Hard Import<br/>Compact Subgraph Topology Grafting"]
    ACT -->|Mode 2| D3["3. Adaptive Skip<br/>Confident Visit Zero-Cost Bypass"]
    
    D1 --> DEC["4. Decoupled Dual-Channel Encoding<br/>Semantic Self-Attn + Structural GAT / Cross-Attn"]
    D2 --> DEC
    D3 --> DEC
    
    DEC --> OUT["Clinical Outcome Prediction<br/>CCS Multi-Label / Mortality / Readmission"]
```

### Key Designs

**1. Offline Distilled and Ontology-Grounded Knowledge Pool: Bounding the Online Action Space**

Unconstrained online retrieval over large-scale biomedical knowledge graphs spanning millions of edges introduces prohibitive latency and severe false-positive entity drift. ReTA circumvents this via offline template distillation: an LLM (GPT-4o) processes every canonical medical diagnosis concept to produce a one-sentence pathology Definition and a downstream complication Clinical Cascade. Crucially, cascade lengths adapt inversely to local graph density in PrimeKG—sparse concepts receive up to 5 cascade steps to compensate for missing relational links, whereas densely connected hubs receive as few as 1 step. All generated concepts and edges undergo rigorous multi-stage ontology grounding against ICD, CCS, and PrimeKG vocabularies, pruning unattested hallucinations lacking external support within 2 hops of the CCS tree. The filtered artifacts are clustered via ClinicalBERT embeddings under cosine distance threshold $\tau$ to yield a de-duplicated global pool $\mathcal{P}_{\text{global}}$. At inference time for visit $V_t$, candidate templates are retrieved via a balanced scoring function that weights code-level lexical alignment against trajectory-level clinical context:

$$\text{Score}(V_t, s_t, p_k) = (1-\alpha)\max_{c_i \in V_t} \cos(e_{c_i}, p_k) + \alpha \cos(s_t, p_k)$$

This bounds the subsequent policy search space to a high-quality, clinically verified candidate subset $\mathcal{P}^{(t)}_{\text{sub}}$ of size $K$.

**2. Budget-Aware Per-Visit Tri-Action Policy: Balancing Predictive Gains Against Structural Costs**

Rather than enforcing static, irreversible graph augmentation across an entire timeline, ReTA institutes an adaptive per-visit decision policy over an action space of size $2K+1$. The policy network $\pi_\theta(a_t \mid s_t)$ takes as input the patient state $s_t = [\text{GRU}(v_{1:t-1}) \oplus v_t]$, appended with running template utility scores $\bar{r}_k$ and base-model uncertainty $u_t = 1 - \max(\hat{y}_{t+1}^{\text{base}})$, and selects one action per visit:
- **Soft Import**: Preserves the original graph topology intact, mapping the chosen template vector $p_k$ through a two-layer MLP $\phi$ and broadcasting a uniform semantic offset scaled by $\xi$ across all observed codes: $X'_t = X_t + \xi \cdot \mathbf{1}_{|V_t|} \otimes \phi(p_k)$;
- **Hard Import**: Leaves raw node features untouched and physically grafts the template's compact subgraph $g_{p_k} = (V_{p_k}, E_{p_k})$ onto the visit graph $G'_t = (V_t \cup V_{p_k}, E_t \cup E_{p_k})$, establishing direct message-passing shortcuts between otherwise distant clinical concepts;
- **Skip**: Leaves the visit completely unaugmented whenever the base encoder demonstrates high certainty, eliminating computational overhead and safeguarding confident predictions against extraneous noise.

The policy is optimized via REINFORCE with a running-mean baseline, guided by a paired differential reward comparing the augmented graph $G_t^{\text{edit}}$ directly against its unaugmented counterpart $G_t^{\text{raw}}$ under identical mini-batch conditions with dropout disabled:

$$r_t = \lambda_1 \left( \mathcal{L}_{\text{CE}}(G_t^{\text{raw}}) - \mathcal{L}_{\text{CE}}(G_t^{\text{edit}}) \right) - \lambda_2 \mathbb{I}[\delta=1] \frac{|V_{p_k}|}{|V_t|}$$

This penalizes unnecessary topological expansion unless the prediction gain comfortably offsets the structural complexity cost.

**3. Decoupled Dual-Channel Encoding and Adaptive Gated Fusion: Eliminating Cross-Modal Gradient Interference**

Soft Import alters continuous feature geometry while preserving connectivity; Hard Import restructures graph adjacency while preserving base features. Forcing both heterogeneous modifications through a shared graph neural network entangles structural and semantic gradients, obscuring parameter attribution. ReTA resolves this via an architectural decoupling:
- **Semantic Channel**: Applies multi-head self-attention exclusively over post-augmented features $X'_t$ of observed visit codes, isolating intra-visit semantic correlations into representations $h^{\text{sem}}_i$ while barring grafted nodes;
- **Structural Channel**: Executes graph attention networks (GAT) over the fully grafted topology $G'_t$ to generate within-visit structural embeddings $h^{\text{intra}}_i$, concurrently attending over historical visit graph summaries $\{h_{G}^{(t')}\}_{t'<t}$ to synthesize longitudinal structural context $h^{\text{inter}}_i$, fused via internal gate $\mu_i$ into $h^{\text{struct}}_i$.

An adaptive instance-level sigmoid gate $\beta_i = \sigma(W_{\text{gate}}[h^{\text{sem}}_i \parallel h^{\text{struct}}_i] + b_{\text{gate}})$ then fuses the complementary representations:

$$z_i = \beta_i h^{\text{sem}}_i + (1 - \beta_i) h^{\text{struct}}_i$$

Crucially, downstream visit pooling aggregates only original patient codes $h_G^{(t)} = \sum_{i \in V_t} z_i$, ensuring that grafted KG nodes act strictly as message-passing conduits rather than contaminating final prediction logits.

### Loss & Training
Training executes across a calibrated two-stage curriculum:
1. **Stage 1: Encoder Warm-up**: The encoder is trained on the primary clinical loss $\mathcal{L}_{\text{task}}$ under a fixed stochastic exposure rate (probability 0.3) of uniformly sampled Soft Import, Hard Import, and Skip actions. This produces a balanced backbone capable of stably processing all three input modalities and supplies frozen checkpoint predictions to compute base uncertainty $u_t$.
2. **Stage 2: Policy Learning**: The policy $\pi_\theta$ and encoder $f_\psi$ are jointly refined using the paired reward under REINFORCE with baseline decay 0.99, optimizing the total objective $\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{task}} - \eta J_{\text{RL}}$. Hyperparameters include Adam optimizer with learning rate $10^{-4}$ (encoder) and $10^{-5}$ (policy), batch size 32, dropout 0.3, GAT layers $L=2$, embedding dimension $d=256$, retrieval size $K=20$, reward weights $\lambda_1=1.0$, and structural penalty $\lambda_2=0.10$.

## Key Experimental Results

### Main Results
Evaluations span MIMIC-III (ICD-9) and MIMIC-IV (ICD-10) across multi-label next-visit diagnosis prediction (283 CCS categories), in-hospital mortality, and 30-day readmission (5 random seeds; all baselines share identical splits, input codes, and PrimeKG linkers).

| Setting / Dataset | Category / Method | Diagnosis AUPRC (%) | Diagnosis Micro-F1 (%) | Diagnosis Acc@20 (%) | Mortality AUROC (%) | Readmission AUROC (%) |
|---|---|---|---|---|---|---|
| **MIMIC-III** (In-Domain) | GPT-4o + PrimeKG (Prompted) | 25.63 ± 0.61 | 20.74 ± 0.68 | 36.28 ± 0.53 | — | — |
| | Transformer (Sequential) | 30.38 ± 0.31 | 25.88 ± 0.45 | 40.38 ± 0.22 | — | — |
| | G-BERT (Ontology Pretrained) | 29.57 ± 0.44 | 23.41 ± 0.51 | 39.82 ± 0.27 | — | — |
| | GraphCare (KG Augmented) | 31.42 ± 0.58 | 27.10 ± 0.62 | 42.18 ± 0.48 | 86.52 ± 0.39 | 67.83 ± 0.52 |
| | RAM-EHR (Retrieval Augmented) | 31.87 ± 0.34 | 28.52 ± 0.41 | 41.73 ± 0.29 | 87.18 ± 0.34 | 68.47 ± 0.47 |
| | KARE (Prior SOTA) | 32.53 ± 0.35 | 29.38 ± 0.40 | 42.06 ± 0.36 | 86.94 ± 0.31 | 67.91 ± 0.44 |
| | **ReTA (PrimeKG, Ours)** | **34.52 ± 0.43** | **31.06 ± 0.46** | **44.15 ± 0.37** | **89.67 ± 0.26** | **72.14 ± 0.38** |
| | *ReTA (UMLS Source)* | 33.87 ± 0.45 | 30.48 ± 0.49 | 43.62 ± 0.39 | — | — |
| **MIMIC-IV** (In-Domain) | KARE (Prior SOTA) | 33.42 ± 0.33 | 30.81 ± 0.37 | 44.18 ± 0.29 | 88.27 ± 0.27 | 70.21 ± 0.39 |
| | **ReTA (PrimeKG, Ours)** | **35.18 ± 0.36** | **32.43 ± 0.39** | **45.87 ± 0.34** | **90.43 ± 0.23** | **73.56 ± 0.34** |
| **Cross-Dataset Transfer** | MIMIC-IV → MIMIC-III (KARE) | 29.71 ± 0.54 | 26.48 ± 0.61 | 38.42 ± 0.47 | — | — |
| | **MIMIC-IV → MIMIC-III (ReTA)** | **33.08 ± 0.55** | **29.42 ± 0.59** | **42.37 ± 0.48** | — | — |
| | MIMIC-III → MIMIC-IV (KARE) | 27.84 ± 0.49 | 25.17 ± 0.56 | 37.28 ± 0.43 | — | — |
| | **MIMIC-III → MIMIC-IV (ReTA)** | **32.41 ± 0.51** | **29.18 ± 0.56** | **42.63 ± 0.44** | — | — |

Across all tasks and datasets, ReTA outperforms existing baselines by statistically significant margins (Holm–Bonferroni $p < 0.05$), improving diagnosis AUPRC by +1.99 (MIMIC-III) and +1.76 (MIMIC-IV) over KARE. In 30-day readmission, where chronic comorbidity interactions at discharge govern readmission risk, ReTA achieves +4.23 and +3.35 AUROC gains over prior SOTA. In zero-shot cross-dataset transfer between ICD-9 and ICD-10 regimes, ReTA displays remarkable resilience—its transferred performance on MIMIC-III (33.08 AUPRC) surpasses even KARE's in-domain trained benchmark (32.53 AUPRC).

### Ablation and Routing Policy Comparison
Detailed ablations dissect the individual module contributions alongside alternative policy selector mechanisms evaluated on MIMIC-IV (baseline AUPRC is 35.18%):

| Experimental Category | Variant / Routing Selector | AUPRC (%) | $\Delta$ AUPRC (%) | Latency (ms/visit) | Core Mechanism & Takeaway |
|---|---|---|---|---|---|
| **Full Framework** | **Full ReTA (RL Policy)** | **35.18** | **0.00** | **11.8** | Complete two-stage pipeline with decoupled channels |
| **Component Ablation** | w/o Refined Pool | 32.06 | -3.12 | — | Unfiltered raw triples flood model with non-grounded noise |
| | No-LLM Cascade (Rule-based) | 33.33 | -1.85 | — | Replaces LLM cascades with 2-level CCS tree expansions |
| | w/o Per-Visit Policy | 33.40 | -1.78 | 10.4 | Fixed stochastic augmentation removes visit-level adaptation |
| | Rate-Matched Shuffle | 33.76 | -1.42 | 10.4 | Shuffles actions across visits at identical global rates |
| | w/o Dual-Mode Import | 33.77 | -1.41 | — | Constraining to only Soft or only Hard restricts expressiveness |
| | w/o Decoupled Fusion | 34.25 | -0.93 | — | Conflates topological grafts and semantic offsets in one channel |
| | Always Augment (w/o Skip) | 34.56 | -0.62 | 12.8 | Forcing augmentation across all visits inflates noise on easy cases |
| | w/o History Retrieval ($\alpha=0$) | 34.64 | -0.54 | — | Code-only similarity omits longitudinal patient progression |
| | w/o Uncertainty Signal $u_t$ | 34.72 | -0.46 | — | Policy lacks base confidence; skip rate collapses from 31% to 12% |
| **Selector Comparison** | Uncertainty Threshold Heuristic | 33.66 | -1.52 | 10.6 | Hard rules on $u_t$ cannot pick templates or override rankings |
| | Contextual Bandit | 34.68 | -0.50 | 11.5 | Greedy single-step bandit lacks short-horizon trajectory credit |
| | Supervised Selector | 34.47 | -0.71 | 11.7 | Trained on exhaustive per-action oracle labels but still trails |
| | Greedy Myopic Oracle | 34.80 | -0.38 | — | Evaluates all 41 actions per visit against true test labels (diagnostic bound) |

### Key Findings
- **Knowledge quality and policy routing dominate system performance**: The refined knowledge pool constitutes the single largest performance contributor ($\Delta -3.12\%$), where rigorous ontology filtering prevents hallucinated clinical relations from corrupting graphs. The per-visit RL policy provides the next largest gain ($\Delta -1.78\%$). Strikingly, shuffling actions across visits while holding global action rates and encoder parameters constant (Rate-Matched Shuffle) incurs a steep $-1.42\%$ drop, confirming that the policy performs meaningful context-dependent clinical routing rather than acting as a regularizer.
- **Adaptive skipping simultaneously optimizes accuracy and latency**: ReTA skips 27% of visits on MIMIC-III and 31% on MIMIC-IV. The skip frequency correlates monotonically with base-encoder confidence: skipping accounts for 68.4% of encounters in the most confident quartile (Q1) but drops to 8.7% in the least confident quartile (Q4). Because skipped visits bypass graph construction entirely (0.0 ms), ReTA achieves an average latency of 11.8 ms/visit—faster than KARE (15.1 ms) and GraphCare (16.8 ms)—while eliminating negative transfer on easy diagnoses.
- **Outsized advantages on rare diagnoses and severe sparsity**: Stratified evaluations demonstrate that ReTA's performance margin over KARE widens monotonically as label frequency diminishes, expanding from $+1.54\%$ on frequent diagnoses ($>500$ instances) to $+4.72\%$ on rare tail conditions ($<5$ occurrences, reaching 24.63% vs. 19.91%). Under severe subsampling (10% training data), the lead over KARE swells to $+4.53\%$. Furthermore, under 60% random diagnosis masking, ReTA retains 87% of its full-input AUPRC (compared to 78% for KARE), proving that Hard Import topology grafting effectively recovers missing message-passing paths.

## Highlights & Insights
- **Dual-mode augmentation tightly matched to dual-channel encoding**: Soft Import acts as a continuous feature bias, whereas Hard Import introduces discrete topological shortcuts. Processing them through separate self-attention and graph-attention channels prevents catastrophic gradient entanglement and ensures clean credit assignment.
- **Paired differential reward design**: By computing rewards as $\mathcal{L}_{\text{CE}}(G^{\text{raw}}) - \mathcal{L}_{\text{CE}}(G^{\text{edit}})$ on identical mini-batches with dropout disabled, the reinforcement learning signal isolates the exact marginal predictive utility of an augmentation from the intrinsic baseline difficulty of each clinical encounter.
- **Budget-aware agent design for healthcare NLP**: ReTA proves that scaling external knowledge integration does not require ever-larger graph expansions. Framing knowledge import as a budgeted, short-horizon decision problem ("import what you need, when you need it") offers a reproducible blueprint for tool use, retrieval gating, and multi-modal integration in clinical decision systems.

## Limitations & Future Work
- **Ontology coverage and distillation hallucinations**: The framework relies on PrimeKG and UMLS, which exhibit coverage gaps in rare genetic disorders and novel pharmaceuticals; clinical audits revealed that LLM-generated complication cascades carry a 2.5% major error rate on rare conditions ($<5$ occurrences).
- **Vulnerability to confident base-encoder failures**: The Skip mechanism hinges on the assumption that low base-model uncertainty implies accurate representation. When the base encoder is confidently wrong, the policy falsely triggers Skip, foregoing necessary knowledge corrections.
- **Restriction to structured codes**: The current formulation models discrete ICD/CCS diagnosis graphs and does not natively integrate unstructured clinical notes, vital sign waveforms, or medical imaging modalities.

## Related Work & Insights
- **vs. Static Ontology Hierarchies (GRAM / G-BERT)**: Prior architectures expand EHR codes using fixed DAG hierarchies (ICD to CCS), which lack cross-disease pathophysiological relationships and remain static regardless of patient state; ReTA incorporates cross-category clinical complication cascades and dynamic per-visit routing.
- **vs. Full-Graph Retrieval Models (GraphCare / KARE)**: Existing KG-augmented clinical predictors retrieve large, uniform patient-level subgraphs, incurring high latency and noise; ReTA introduces a tri-action budget mechanism that selectively skips or injects knowledge, cutting inference latency to 11.8 ms while boosting accuracy.
- **vs. Direct LLM Prediction (GPT-4o)**: Prompting zero-shot LLMs directly on EHR sequences fails to navigate the multi-label 283-class CCS output space, suffering from severe class-frequency hallucinations and lacking graph message passing; ReTA scopes the LLM strictly to offline, privacy-preserving knowledge distillation, leaving online inference to efficient, calibrated graph encoders.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Pioneering formulation of EHR knowledge graph augmentation as a budgeted, per-visit reinforcement learning policy with decoupled dual-channel fusion]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Extensive multi-task evaluations across MIMIC-III/IV, robust statistical significance tests, stratified label frequencies, extensive ablations, and zero-shot cross-system transfers]
- Writing Quality: ⭐⭐⭐⭐⭐ [Flawless logical exposition, disciplined mathematical rigor, and compelling clinical case studies linking policy actions to pathophysiological transitions]
- Value: ⭐⭐⭐⭐⭐ [Provides a practical, highly efficient, and noise-resilient paradigm for integrating large-scale knowledge graphs into clinical foundation models]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[EMNLP 2026\] How Well Can Modern LLMs Act as Agent Cores in Radiology Environments?](how_well_can_modern_llms_act_as_agent_cores_in_radiology_environments.md)
- [\[EMNLP 2026\] Learning Personalized Prompts for Healthcare Guidance](learning_personalized_prompts_for_healthcare.md)

</div>

<!-- RELATED:END -->
