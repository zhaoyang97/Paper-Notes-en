---
title: >-
  [Paper Note] Import What You Need: Learning When and How to Augment EHR Graphs with External Knowledge
description: >-
  [EMNLP 2026][Graph Learning][Electronic Health Records (EHR)] Addressing the noise, latency, and context-blindness of conventional static medical knowledge graph augmentation, ReTA introduces a reinforcement learning framework that dynamically decides whether, what, and how to import knowledge on a per-visit basis across Soft Import (feature shifting), Hard Import (subgraph grafting), and Skip (abstention).
tags:
  - "EMNLP 2026"
  - "Graph Learning"
  - "Electronic Health Records (EHR)"
  - "External Knowledge Graphs"
  - "Topology Augmentation"
  - "Reinforcement Learning"
  - "Decoupled Graph Encoding"
date: 2026-12-02
content_hash: a96cd41080223d15
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/graph_learning/import_what_you_need_learning_when_and_how_to_augment_ehr_graphs_with_external_k/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/graph_learning/import_what_you_need_learning_when_and_how_to_augment_ehr_graphs_with_external_k/) for clean math rendering, diagrams, and cross-venue search.

# Import What You Need: Learning When and How to Augment EHR Graphs with External Knowledge

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.1022/)  
**Code**: [https://github.com/ChenC2002/ReTA](https://github.com/ChenC2002/ReTA)  
**Area**: Graph Learning  
**Keywords**: Electronic Health Records (EHR), External Knowledge Graphs, Topology Augmentation, Reinforcement Learning, Decoupled Graph Encoding  
**Web**: [https://en.papernotes.org/EMNLP2026/graph_learning/import_what_you_need_learning_when_and_how_to_augment_ehr_graphs_with_external_k/](https://en.papernotes.org/EMNLP2026/graph_learning/import_what_you_need_learning_when_and_how_to_augment_ehr_graphs_with_external_k/)  

## TL;DR
Addressing the noise, latency, and context-blindness of conventional static medical knowledge graph augmentation, ReTA introduces a reinforcement learning framework that dynamically decides whether, what, and how to import knowledge on a per-visit basis across Soft Import (feature shifting), Hard Import (subgraph grafting), and Skip (abstention).

## Background & Motivation
Longitudinal predictive modeling on electronic health records (EHRs)—ranging from next-visit diagnosis forecasting to in-hospital mortality and 30-day readmission estimation—plays a pivotal role in proactive healthcare. However, real-world patient trajectories are inherently characterized by high sparsity, temporal irregularity, and extreme label long-tails, making it difficult for purely data-driven models to capture complex pathophysiological mechanisms such as multi-organ complication cascades and cross-system disease interactions. Injecting structured external biomedical knowledge graphs (such as PrimeKG and UMLS) into patient visit graphs offers a principled way to ground clinical concepts and compensate for the absence of raw co-occurrence statistics.

Nonetheless, existing knowledge-augmented EHR methods face three fundamental bottlenecks. First, they are **static and context-agnostic**: current approaches rely on fixed, rule-based heuristics that expand every clinical code with its $k$-hop knowledge graph neighborhood uniformly across all patients and visits. This unselective expansion over-retrieves weakly related concepts, dilutes patient-specific clinical signals, and inflates downstream message-passing complexity. Second, they are **unbudgeted**: prior pipelines lack explicit mechanisms to constrain graph augmentation size and computational latency, leading expensive structural modifications to dominate while lighter feature updates or outright abstention are systematically ignored. Third, they operate via **single-pass injection**: knowledge is introduced in a single global shot over the entire trajectory rather than adapting to the patient's evolving clinical course—for instance, a patient transitioning from chronic diabetic maintenance to acute septic shock requires radically different relational evidence at each stage, yet static models impose identical graph expansions throughout.

Resolving these issues requires an adaptive system that can dynamically evaluate the necessity, modality, and resource budget of knowledge injection at each distinct clinical visit. **Core idea: formulate visit-level knowledge graph augmentation as a sequential decision process, pre-building an offline refined pool of grounded "definition-cascade" templates and learning a reinforcement learning policy that dynamically routes each visit between feature-level Soft Import, subgraph-level Hard Import, or cost-free Skip based on trajectory history and base-encoder uncertainty, processed through a decoupled dual-channel graph encoder.**

## Method

### Overall Architecture
The ReTA (Reinforcement learning-based dynamic Topology Augmentation) pipeline is structured into three coordinated stages: offline construction of a quality-filtered knowledge pool (Knowledge Pool), a visit-level budget-aware augmentation policy (Augmentation Policy), and a dual-channel decoupled graph encoder (Decoupled Encoding).

During offline preparation, each ICD diagnosis code and its mapped CCS category are summarized by an LLM into a concise pathology definition paired with a clinical cascade whose length is dynamically adapted to PrimeKG neighborhood density; these distilled artifacts undergo strict entity and relational grounding before agglomerative clustering compresses them into a compact template pool. During online inference, given a patient's historical trajectory up to visit $t$, a history-aware retrieval module scores and selects the Top-$K$ candidate templates. A lightweight policy network inspects the compressed trajectory state and base-encoder prediction uncertainty, choosing a single action from the discrete action space (Soft Import, Hard Import, or Skip). Finally, the augmented graph is routed through a decoupled encoder that processes semantic and structural signals in separate streams before fusing them via learned gates for multi-label diagnosis or clinical outcome prediction.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Patient EHR Trajectory<br/>Sequential diagnosis codes per visit"] --> B["History-Aware Retrieval<br/>Combines code matching with trajectory context"]
    B --> C["Budget-Aware Augmentation Policy<br/>Reinforcement learning policy over 2K+1 actions"]
    C -->|Feature modification| D["Soft Import: Semantic Feature Shifting<br/>Broadcasts concept offset, topology unchanged"]
    C -->|Topology grafting| E["Hard Import: Structural Subgraph Grafting<br/>Grafts compact cascade subgraph for shortcuts"]
    C -->|High base confidence| F["Skip: Cost-Free Abstention<br/>Leaves graph untouched, zero overhead"]
    D --> G["Decoupled Channels & Adaptive Gated Fusion<br/>Self-attention (semantic) + GAT (structural)"]
    E --> G
    F --> G
    G --> H["Next-Visit Clinical Outcome Prediction<br/>CCS multi-label diagnosis / mortality / readmission"]
```

### Key Designs

**1. Offline Refined Knowledge Pool with Density-Adaptive Cascades**

To eliminate open-ended online subgraph expansion and prevent hallucinated biomedical relations from infiltrating patient graphs, ReTA prepares a quality-filtered candidate template pool offline. For every unique ICD diagnosis code, an LLM is prompted to produce a one-sentence pathology definition and an ordered downstream complication cascade. Crucially, the cascade length is inversely adapted to the concept's neighborhood connectivity in PrimeKG: concepts with sparse relational support receive longer cascades (up to 5 hops) to bridge missing relational links, whereas dense, well-connected concepts receive shorter cascades (as few as 1 hop) to prevent structural over-saturation.

Every generated entity and relational triple is rigorously grounded against external ontologies. Entities are mapped to standardized identifiers in ICD, CCS, and PrimeKG via exact string matching or ClinicalBERT cosine similarity ($\tau_{map} = 0.90$). Triples must possess explicit external structural verification—either a direct PrimeKG edge or an ancestor/descendant relationship within two levels of the CCS hierarchy—causing unverified hallucinations (approximately 11%–13% of candidates) to be discarded. Agglomerative clustering under cosine distance merges semantically duplicate templates into roughly 1,000 compact clusters (averaging only 7–8 nodes and 17–18 edges per template), with the cluster centroid serving as the template vector $p_k$ and the medoid providing the representative subgraph $g_{p_k}$.

**2. Reinforcement Learning Policy with Paired Incremental Rewards**

At each visit $t$, the policy evaluates a discrete action space $\mathcal{O}^{(t)} = \mathcal{P}_{sub}^{(t)} \times \{0, 1\} \cup \{\text{Skip}\}$ of size $2K+1$ (with $K=20$). When Soft Import ($\delta=0$) is selected, the template vector is projected via a shared MLP $\phi$ and uniformly broadcast as a feature offset scaled by $\xi$ across all original visit nodes, leaving the graph topology intact:
$$X'_t = X_t + \xi \cdot (\mathbf{1}_{|V_t|} \otimes \phi(p_k))$$
When Hard Import ($\delta=1$) is selected, the template's compact subgraph $g_{p_k} = (V_{p_k}, E_{p_k})$ is grafted directly onto the visit graph $G'_t = (V_t \cup V_{p_k}, E_t \cup Ep_k)$, leaving node features at their base values and establishing new message-passing shortcuts. When Skip is selected, the visit remains untouched.

To isolate the genuine incremental contribution of an augmentation action from the underlying sample difficulty, ReTA optimizes the policy using a paired incremental reward evaluated on the same mini-batch with dropout disabled:
$$r_t = \lambda_1 \left( \mathcal{L}_{CE}(G_{raw}^{(t)}) - \mathcal{L}_{CE}(G_{edit}^{(t)}) \right) - \lambda_2 \cdot \mathbb{I}[\delta=1] \frac{|V_{p_k}|}{|V_t|}$$
Under Skip, $G_{edit}^{(t)} = G_{raw}^{(t)}$, making $r_t = 0$ by definition. The state $s_t$ fed to the policy concatenates past visit embeddings compressed by a GRU ($h_{1:t-1}$), the current visit representation $v_t$, the base encoder's prediction uncertainty $u_t = 1 - \max(\hat{y}_{t+1}^{base})$, and running template utility averages $\bar{r}_k$. This design explicitly biases the policy toward cost-free Skip actions when the base encoder is already confident and penalizes excessively large subgraphs unless they yield decisive predictive gains.

**3. Decoupled Semantic-Structural Channels and Adaptive Gated Fusion**

Because Soft Import alters node features while preserving topology and Hard Import introduces auxiliary graph structure while preserving features, processing both within a single graph neural network channel conflates conflicting inductive biases and leads to severe gradient attribution interference. ReTA decouples representation learning into two independent streams.

The Semantic Channel operates strictly on the original visit codes $V_t$ with their post-augment features $X'_t$, employing multi-head self-attention to capture intra-visit feature interactions without interference from external topology. In parallel, the Structure Channel executes graph attention networks (GAT) across the complete augmented graph $G'_t$ (including all grafted cascade nodes and edges) to compute intra-visit structural states $h_i^{intra}$, followed by cross-visit dot-product attention over historical visit embeddings to derive longitudinal structural states $h_i^{inter}$, merged via an intra-channel sigmoid gate. Finally, a node-level adaptive fusion gate balances the two views:
$$\beta_i = \sigma(W_{gate}[h_i^{sem} \parallel h_i^{struct}] + b_{gate}), \quad z_i = \beta_i h_i^{sem} + (1 - \beta_i) h_i^{struct}$$
Crucially, the global visit embedding $h_G^{(t)} = \sum_{i \in V_t} z_i$ sums strictly over the original visit codes $V_t$; grafted external nodes serve exclusively as message-passing bridges and never directly contaminate downstream prediction logits.

### A Worked Example
Consider a longitudinal patient trajectory progressing through five hospital visits:
1. **$V_1 \sim V_2$ (Routine Chronic Management)**: The patient presents with primary diagnoses of Type 2 Diabetes and Essential Hypertension. The base encoder exhibits moderate confidence but lacks relational awareness of emerging complication risks. The policy selects **Soft Import** with the Diabetes Complications template, broadcasting retinopathy and nephropathy concept vectors into the feature space. The semantic channel dominates the prediction ($\beta_1 = 0.76$).
2. **$V_3$ (Stable Follow-Up)**: The patient returns for routine medication refills with stable clinical parameters. The base encoder predicts subsequent outcomes with high certainty ($u_3 = 0.14$). Recognizing that further external knowledge would introduce redundant noise, the policy chooses **Skip**, incurring 0.0 ms of graph assembly overhead.
3. **$V_4 \sim V_5$ (Acute Deterioration Phase)**: The patient is hospitalized with Lymphoma and rapidly develops systemic inflammatory signs leading to acute sepsis. At $V_5$, code-level string similarity would naively match chronic renal or neuropathic templates. However, guided by the trajectory-aware state $s_5$, the policy overrides local similarity and triggers **Hard Import**, grafting the Sepsis and Septic Shock cascade subgraph. This graft establishes a direct structural message-passing bridge connecting the historical chronic context from $V_1$ to the acute crisis at $V_5$. The fusion gate immediately shifts towards structural dominance ($\beta_5 = 0.33$), enabling the model to correctly forecast septic shock and multi-organ failure.

### Loss & Training
Training proceeds via a structured two-stage curriculum:
- **Stage 1 (Encoder Warm-Up)**: The decoupled encoder is trained on the primary clinical loss $\mathcal{L}_{task}$ (binary cross-entropy across CCS categories or mortality/readmission targets) while stochastically sampling Soft Import, Hard Import, or Skip with a fixed exposure probability (0.3). A frozen snapshot at the end of Stage 1 supplies the stable base predictions $\hat{y}_{t+1}^{base}$ for computing uncertainty $u_t$.
- **Stage 2 (Joint Policy & Encoder Optimization)**: The policy is optimized using REINFORCE with a running-mean baseline (decay factor 0.99) under the paired incremental reward, while the encoder is continuously refined on policy-augmented visits:
  $$\mathcal{L}_{total} = \mathcal{L}_{task} - \eta \mathcal{J}_{RL}$$
  This co-adaptation aligns the policy's routing decisions with the encoder's evolving empirical weaknesses.

## Key Experimental Results

### Main Results
Evaluation was conducted across 5 random seeds on MIMIC-III (ICD-9 codes) and MIMIC-IV (ICD-10 codes) across 283 CCS multi-label diagnosis categories, alongside zero-shot cross-dataset transfer:

| Dataset / Category | Model | AUPRC (%) | Micro-F1 (%) | Acc@20 (%) |
|---|---|---|---|---|
| **MIMIC-III** (Sequence) | Transformer | 30.38 ± 0.31 | 25.88 ± 0.45 | 40.38 ± 0.22 |
| MIMIC-III (KG-Augmented) | GraphCare | 31.42 ± 0.58 | 27.10 ± 0.62 | 42.18 ± 0.48 |
| MIMIC-III (KG-Augmented) | RAM-EHR | 31.87 ± 0.34 | 28.52 ± 0.41 | 41.73 ± 0.29 |
| MIMIC-III (Strong Baseline) | KARE | 32.53 ± 0.35 | 29.38 ± 0.40 | 42.06 ± 0.36 |
| **MIMIC-III (Ours)** | **ReTA (PrimeKG)** | **34.52 ± 0.43** | **31.06 ± 0.46** | **44.15 ± 0.37** |
| **MIMIC-IV** (Sequence) | Transformer | 29.28 ± 0.25 | 22.90 ± 0.18 | 39.77 ± 0.21 |
| MIMIC-IV (KG-Augmented) | GraphCare | 31.85 ± 0.45 | 28.45 ± 0.42 | 42.15 ± 0.39 |
| MIMIC-IV (KG-Augmented) | RAM-EHR | 32.63 ± 0.28 | 31.03 ± 0.33 | 43.48 ± 0.24 |
| MIMIC-IV (Strong Baseline) | KARE | 33.42 ± 0.33 | 30.81 ± 0.37 | 44.18 ± 0.29 |
| **MIMIC-IV (Ours)** | **ReTA (PrimeKG)** | **35.18 ± 0.36** | **32.43 ± 0.39** | **45.87 ± 0.34** |
| *Transfer: IV $\to$ III* | KARE | 29.71 ± 0.54 | 26.48 ± 0.61 | 38.42 ± 0.47 |
| *Transfer: IV $\to$ III* | **ReTA (Ours)** | **33.08 ± 0.55** | **29.42 ± 0.59** | **42.37 ± 0.48** |
| *Transfer: III $\to$ IV* | KARE | 27.84 ± 0.49 | 25.17 ± 0.56 | 37.28 ± 0.43 |
| *Transfer: III $\to$ IV* | **ReTA (Ours)** | **32.41 ± 0.51** | **29.18 ± 0.56** | **42.63 ± 0.44** |

On binary downstream outcomes on MIMIC-IV, ReTA achieved substantial margins over the strongest baseline (KARE):
- **In-Hospital Mortality**: ReTA reached **90.43%** AUROC, **55.61%** AUPRC, and **49.28%** F1 (vs. KARE's 88.27% / 51.09% / 45.83%).
- **30-Day Readmission**: ReTA achieved **73.56%** AUROC, **45.26%** AUPRC, and **41.08%** F1 (vs. KARE's 70.21% / 40.93% / 36.94%).

### Ablation Study
A comprehensive component and selector ablation on MIMIC-IV isolates the architectural gains:

| Config / Variant | AUPRC (%) | $\Delta$ AUPRC | Latency (ms/visit) | Note |
|---|---|---|---|---|
| **Full ReTA** | **35.18** | **0.00** | **11.8** | Complete framework (Skip rate: 31%) |
| w/o Refined Knowledge Pool | 32.06 | -3.12 | — | Knowledge grounding is the most critical foundation |
| No-LLM Cascade (CCS Tree Rule) | 33.33 | -1.85 | — | Replaces LLM cascades with CCS hierarchy ancestors |
| w/o Per-Visit Policy | 33.40 | -1.78 | — | Removing policy degrades adaptation |
| Dual-Mode $\to$ Single-Mode Import | 33.77 | -1.41 | — | Restricting to one augmentation mode loses flexibility |
| Rate-Matched Shuffle | 33.76 | -1.42 | 10.4 | Randomly shuffles actions across visits at matching rates |
| Uncertainty Threshold Heuristic | 33.66 | -1.52 | 10.6 | Fixed thresholds cannot select context-specific templates |
| w/o Decoupled Fusion | 34.25 | -0.93 | — | Conflating semantics and structure harms gradient flow |
| Always Augment (w/o Skip) | 34.56 | -0.62 | 12.8 | Forcing augmentation harms both accuracy and speed |
| Contextual Bandit Selector | 34.68 | -0.50 | 11.5 | Lacks sequential credit assignment over trajectories |
| Greedy Oracle (41 actions evaluated) | 34.80 | -0.38 | — | Diagnostic upper bound using true test labels |

### Key Findings
- **Distribution of Skip Decisions**: The policy actively abstains from augmentation on 27% (MIMIC-III) and 31% (MIMIC-IV) of visits. Stratified analysis demonstrates that the skip rate drops monotonically from **68.4%** in the most confident quartile (Q1) to only **8.7%** in the least confident quartile (Q4), validating that Skip accurately targets visits where the base encoder already excels.
- **Pronounced Long-Tail Superiority**: On extremely rare diagnoses appearing fewer than 5 times in the training corpus, ReTA's advantage over KARE widens to **+4.72 AUPRC** (24.63% vs. 19.91%), compared to a +1.54 gain on high-frequency codes (>500 visits). Under 10% data subsampling, the margin expands to +4.53, showing that the refined knowledge pool effectively substitutes for missing co-occurrence statistics.
- **Systematic Retrieval Overrides**: The policy overrides code-only Top-1 retrieval on **53.4%** of MIMIC-III and **59.2%** of MIMIC-IV visits. Forcing the model to select Top-1 retrieved templates causes an AUPRC drop of 0.49–0.56, confirming that trajectory-aware sequential state modeling captures clinical shifts invisible to point-in-time code matching.
- **Superior Pareto Efficiency**: ReTA achieves an inference latency of **11.8 ms/visit**, outperforming GraphCare (16.8 ms) and KARE (15.1 ms) in both accuracy and computational efficiency due to its ability to skip graph generation entirely on 31% of visits.

## Highlights & Insights
- **Formulating Knowledge Injection as Sequential Dynamic Routing**: Rather than treating external knowledge as a static, universal graph expansion, ReTA pioneer's dynamic visit-level routing that decides when to augment, which template to use, and how to inject it under an explicit computational budget.
- **Decoupled Dual-Channel Graph Architecture**: Explicitly delineating the roles of Soft Import (semantic feature offset) and Hard Import (structural shortcut grafting) prevents gradient conflation and ensures clean representation fusion via adaptive gating.
- **Remarkable Cross-Dataset Generalization**: Standardized against CCS ontology spaces and external knowledge graphs, ReTA's cross-dataset zero-shot transfer performance (MIMIC-IV $\to$ MIMIC-III: 33.08 AUPRC) exceeds the in-domain supervised performance of competitive baselines (KARE: 32.53 AUPRC).

## Limitations & Future Work
- **Relational Incompleteness and Rare Disease Hallucination**: A blinded clinical audit revealed that while 94.2% of retained templates are medically accurate, the major clinical error rate rises from 0.8% in common conditions to 2.5% in rare diagnoses ($<5$ occurrences), reflecting the limitations of external biomedical KGs in long-tail pathologies.
- **Over-Pruning under Ambiguous Symptomatology**: When a patient exhibits highly ambiguous symptoms (e.g., fatigue and nausea), the penalty term $\lambda_2$ discourages structural grafting, prompting the policy to default to high-frequency common conditions via Soft Import and miss severe, rare etiologies like adrenal insufficiency.
- **Restriction to Structured Diagnostic Codes**: The current framework is restricted to structured ICD/CCS codes; incorporating unstructured physician progress notes, laboratory numerical time series, and imaging modalities into the dynamic graph routing process remains an open challenge.

## Related Work & Insights
- **vs. Ontology Encoders (GRAM, G-BERT, HAP)**: Early methods depend solely on fixed hierarchical tree structures (ICD/CCS taxonomies) that lack rich cross-disease complication and drug mechanism links; ReTA leverages dense, multi-relational graphs (PrimeKG/UMLS) with dynamic per-visit grafting.
- **vs. Generative & Retrieval EHR Systems (GraphCare, RAM-EHR, KARE)**: Existing retrieval-augmented methods apply static, full-trajectory expansions without budget awareness and predominantly focus on feature-level modifications; ReTA introduces budgeted structural shortcuts and dynamic abstention.
- **Transferable Insight**: The principle of "budget-aware, decoupled dynamic routing over an offline-distilled template pool" is directly applicable to long-horizon dialog systems, code intelligence, and complex cyber-physical system fault diagnosis.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulating EHR graph augmentation as a per-visit reinforcement learning decision with decoupled dual-channel encoding is highly original.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous evaluation across multiple datasets, clinical tasks, long-tail frequency splits, corruption attacks, and blinded physician audits.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear framing, elegant illustrations, and comprehensive ablation discussions.
- Value: ⭐⭐⭐⭐⭐ Sets a new benchmark for combining predictive accuracy and inference efficiency in clinical predictive modeling.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICML 2025\] Unifews: You Need Fewer Operations for Efficient Graph Neural Networks](../../ICML2025/graph_learning/unifews_you_need_fewer_operations_for_efficient_graph_neural_networks.md)
- [\[ACL 2026\] What Makes AI Research Replicable? Executable Knowledge Graphs as Scientific Knowledge Representations](../../ACL2026/graph_learning/what_makes_ai_research_replicable_executable_knowledge_graphs_as_scientific_know.md)

</div>

<!-- RELATED:END -->
