---
title: >-
  [Paper Note] Unlocking LLM Creativity in Science through Analogical Reasoning
description: >-
  [NeurIPS 2026][LLM (Other)][analogical reasoning] This paper systematically quantifies severe mode collapse in open-ended scientific solution generation by large language models and introduces an analogical reasoning (AR) framework grounded in cognitive structure-mapping theory, improving solution diversity by 90-173%, surpassing 50% novelty rates, and delivering quantitative gains across four biomedical case studies.
tags:
  - "NeurIPS 2026"
  - "LLM (Other)"
  - "analogical reasoning"
  - "mode collapse"
  - "autonomous science"
  - "cross-domain transfer"
  - "AI for Science"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_nlp/unlocking_llm_creativity_in_science_through_analogical/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_nlp/unlocking_llm_creativity_in_science_through_analogical/) for clean math rendering, diagrams, and cross-venue search.

# Unlocking LLM Creativity in Science through Analogical Reasoning

**Conference**: NeurIPS 2026  
**arXiv**: [2605.11258](https://arxiv.org/abs/2605.11258)  
**Code**: [https://github.com/andrew7shen/ar_science](https://github.com/andrew7shen/ar_science)  
**Area**: LLM & NLP  
**Keywords**: analogical reasoning, mode collapse, open-ended solution generation, autonomous scientific discovery, cross-domain knowledge transfer  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_nlp/unlocking_llm_creativity_in_science_through_analogical/](https://en.papernotes.org/NeurIPS2026/llm_nlp/unlocking_llm_creativity_in_science_through_analogical/)  

## TL;DR
Addressing the pervasive mode collapse of large language models in open-ended scientific problem-solving, this paper introduces an analogical reasoning (AR) framework based on cognitive structure-mapping theory that maps cross-domain object-relation topologies to unlock diverse, novel solutions, demonstrating substantial quantitative gains across four real-world biomedical benchmarks.

## Background & Motivation
Autonomous scientific discovery has emerged as a transformative paradigm across machine learning and empirical disciplines. From end-to-end autonomous research frameworks like The AI Scientist and Kosmos to collaborative multi-agent environments tailored for biomedical breakthroughs such as The Virtual Lab and the AI Co-scientist, artificial intelligence systems have demonstrated remarkable proficiency in executing scientific workflows ranging from hypothesis formulation to automated wet-lab candidate design. However, the foundational prerequisite for genuine scientific discovery lies in the capability of AI systems to consistently generate high-quality, novel, and diverse candidate solutions to open-ended research problems. If the candidate solution space remains confined to predictable, local optima, the broader scientific pipeline stagnates regardless of downstream computational verification power.

Despite these aspirations, current large language models (LLMs) suffer from severe diversity mode collapse when tasked with open-ended generation. When prompted with challenging research questions, state-of-the-art models invariably collapse into a narrow band of high-probability responses, repeatedly recalling canonical, textbook approaches—such as invoking AlphaFold variations for any protein structure challenge. Even when explicitly instructed to conduct cross-disciplinary brainstorming, models continue to converge onto a surprisingly small cluster of semantically adjacent domains (yielding as few as 7–8 unique domains across 150 independent generations). This intrinsic semantic homogenization severely restricts the effective exploration horizon of LLM-driven scientific exploration.

To circumvent this fundamental bottleneck, this work draws inspiration from structure-mapping theory in cognitive science. Historical breakthroughs across human science have frequently originated from structural analogies—such as Rutherford mapping solar planetary orbits onto atomic structure, or transferring wave mechanics from acoustics to electromagnetism. The essence of structure mapping is the abstraction of relational topologies while disregarding surface-level object attributes. **The core idea is to formalize scientific solution generation as a two-stage analogical reasoning (AR) paradigm comprising structural extraction and cross-domain solution search, where shared relational topologies are extracted from research problems to navigate distant disciplinary domains and retrieve novel, structurally grounded solutions.**

## Method

### Overall Architecture
The task is formalized as open-ended scientific solution generation: given an open-ended research problem $p \in \mathcal{P}$, the goal is to discover an actionable and effective candidate solution $s \in \mathcal{S}$. The proposed Analogical Reasoning (AR) pipeline decouples this exploration process into two modular agent phases: an "extraction" step and a "search" step.

During the extraction phase, an Extraction Agent analyzes the research problem $p$, isolating its constituent domain objects $O_p$ and the governing relational predicates $R_p$. The agent then traverses across disciplinary boundaries to identify a distant domain exhibiting an isomorphic relational structure, producing an analogy tuple $a = (M, R_a)$ consisting of an object mapping $M: O_p \leftrightarrow O_a$ and a shared relational subset $R_a \subseteq R_p$. In the subsequent search phase, a Search Agent is conditioned on both the research problem $p$ and the structured analogy $a$. Grounded in the analogous domain (e.g., econometrics, seismology, telecommunications, or game theory), the agent identifies validated algorithmic frameworks and projects their mechanics back onto the target scientific domain, outputting a concrete, novel solution $s$.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Scientific Research Problem p Input"] --> B["Structure-Mapping Analogy Formulation & Partial Relational Mapping<br/>Extract Op and Rp topology, construct dual cross-domain analogy a=(M, Ra)"]
    B --> C["Two-Stage Analogical Reasoning Pipeline: Extraction and Search<br/>Condition search agent on shared relation Ra to retrieve source domain tools"]
    C --> D["Cross-Disciplinary Candidate Solution Projection<br/>Re-parameterize problem variables into an executable candidate solution s"]
    D --> E["Retrieval & Re-ranking Grounded Novelty and Analogy Quality Evaluation<br/>Semantic Scholar query + SPECTER re-ranking + LLM-judge arbitration"]
    E --> F["Downstream Empirical Biomedical Benchmarking<br/>Perturbation prediction / Cell communication / Brain coupling / Oligo property"]
```

### Key Designs

**1. Structure-Mapping Analogy Formulation and Partial Relational Mapping**

To prevent models from being misled by surface-level lexical similarities, the framework strictly adopts Gentner's structure-mapping theory. An analogy is formally parameterized as two components: cross-domain object mappings $M: O_p \leftrightarrow O_a$ and a shared relational structure $R_a$. Objects represent entities functioning as distinct units, relations represent multi-argument predicates describing system interactions, and attributes denote single-argument surface properties. The framework enforces that only relational structures are mapped across domains, while superficial object attributes are systematically excluded.

Recognizing that real-world scientific problems rarely possess exact, bijective isomorphisms with external fields, the method introduces a partial relational mapping criterion: $R_a \subseteq R_p$. By permitting an analogy to capture a critical subset of the problem's underlying dynamics (such as substance dispersion or periodic oscillation) rather than requiring complete topological equivalence, the framework substantially broadens the feasible cross-domain search space without compromising structural validity.

**2. Two-Stage Analogical Reasoning Pipeline: Extraction and Search**

To avoid the collapse associated with single-turn unconstrained prompting, the AR generation process is partitioned into two sequential stages, each executed with an independent LLM call (temperature = 1.0):
- **Extraction Phase**: Conditioned on the problem statement $p$, the extraction agent identifies the core relational mechanics and abstracts an analogy $a \in \mathcal{A}_{\text{cross}}$ from a distant non-biomedical domain. For example, the diffusion and clearance of therapeutic nanocarriers in a tumor microenvironment is mapped to underground storage tank contaminant plumes migrating through heterogeneous soil strata.
- **Search Phase**: Conditioned jointly on the target problem $p$ and the formal analogy $a = (M, R_a)$, the search agent retrieves established mathematical models or algorithms from the analogous domain (e.g., the MODFLOW / MT3DMS reactive transport finite-difference solver from hydrological engineering) and translates its computational pipeline into an executable hypothesis targeting the original biological system.

**3. Retrieval & Re-ranking Grounded Novelty and Analogy Quality Evaluation**

To replace subjective open-ended LLM ratings with literature-grounded verification, the authors establish a rigorous evaluation protocol spanning three complementary axes:
- **Generation Diversity**: Measured using the Vendi Score over cosine similarity kernels derived from OpenAI `text-embedding-3-small` vectors, quantifying the effective number of orthogonal solutions and domains.
- **Solution Novelty via Retrieval and Re-ranking**: For every proposed "solution transfer", Claude Haiku generates three targeted academic search queries executed via the Semantic Scholar API to retrieve the top 45 relevant papers. These papers are re-ranked based on cosine similarity between their SPECTER embeddings and the SPECTER-embedded solution transfer abstract. The top 10 most relevant published papers are supplied to an LLM judge (Claude Sonnet 4.5) to assess whether the solution has been previously applied, reporting stratified (1–10) and binary novelty scores.
- **Analogy Quality Metrics**: Evaluated across Structural Depth (insightfulness of mappings), Domain Distance (semantic separation between domains), and Analogy Novelty, ensuring that generated analogies are profound rather than superficial.

### A Worked Example: From Double-Difference Seismology to Neural Source Localization

To illustrate the concrete mechanics of the AR pipeline, consider the challenge of neural source localization:
1. **Target Problem $p$**: Scalp electroencephalography (EEG) and neural field recordings suffer from severe volume conduction distortion caused by the heterogeneous electrical conductivity of skull and brain tissue, making it difficult to pinpoint the true 3D coordinates of firing neural sources.
2. **Extracted Analogy $a$ (Biomedical Signal Processing $\Leftrightarrow$ Seismology)**:
    - Object Mappings $M$: Neural sources $\leftrightarrow$ Earthquake hypocenters; Scalp electrodes $\leftrightarrow$ Seismometers; Brain tissue / skull $\leftrightarrow$ Earth crust and mantle; Bioelectrical potentials $\leftrightarrow$ Seismic waves.
    - Shared Relations $R_a$: (i) Internal localized sources emit propagating wavefronts through a conductive volume medium; (ii) Wave propagation undergoes spatial attenuation and scattering through heterogeneous layers; (iii) Surface sensors record linearly superimposed signals.
3. **Candidate Solution $s$**: In seismology, the search agent discovers the Double-Difference Earthquake Location Algorithm (HypoDD). Instead of fitting absolute arrival times from hypocenter to station, HypoDD minimizes the residual between observed and theoretical travel-time differences for pairs of earthquakes recorded at common stations. Because travel paths from adjacent hypocenters to a shared station traverse nearly identical crustal velocity anomalies, unknown structural errors cancel out. Transplanted into neuroscience, this yields a differential arrival-time solver that eliminates unknown individual skull conductivity parameters by solving sparse linear systems across paired neural dipole events.

## Key Experimental Results

### Main Results: Generation Diversity, Solution Novelty, and Analogy Quality

The framework is evaluated on a sampled benchmark of 50 challenging biomedical research problems from the curated AR Dataset (comprising 266 cross-disciplinary literature discoveries across 48 non-biomedical and 47 biomedical fields). Evaluations compare No-domain, Cross-domain, and AR settings across Claude Sonnet 4.5, GPT-5.2, and Gemini 3 Flash.

| Evaluation Axis & Metric | Model / Setting | No-domain Baseline | Cross-domain Baseline | Analogical Reasoning (AR) | Gain (vs. Best Baseline) |
|---|---|---|---|---|---|
| **Aggregated Domain Diversity** | Unique Domains (↑) | 7.40 | 7.90 | **27.56** | **+248.9% (3.5×)** |
| (150 generations / problem) | Domain Vendi Score (↑) | 2.64 | 2.84 | **5.68** | **+100.0% (2.0×)** |
| **Aggregated Solution Diversity** | Unique Solutions (↑) | 86.42 | 98.96 | **133.32** | **+34.7% (1.3×)** |
| (150 generations / problem) | Solution Vendi Score (↑) | 5.81 | 8.34 | **15.90** | **+90.6% (1.9×)** |
| **Solution Novelty (Claude)** | Stratified Score (1-10) (↑) | 1.28 | 3.12 | **5.54** | **+77.6%** |
| (5 generations / problem) | Binary Novelty Rate (%) (↑) | 1.6% | 21.6% | **50.4%** | **+133.3%** |
| **Solution Novelty (GPT)** | Stratified Score (1-10) (↑) | 1.98 | 3.69 | **6.14** | **+66.4%** |
| | Binary Novelty Rate (%) (↑) | 8.8% | 27.2% | **58.8%** | **+116.2%** |
| **Solution Novelty (Gemini)** | Stratified Score (1-10) (↑) | 2.11 | 4.68 | **6.43** | **+37.4%** |
| | Binary Novelty Rate (%) (↑) | 8.6% | 37.9% | **68.8%** | **+81.5%** |
| **Domain Distance (DD)** | Aggregate Distance (1-10) (↑) | 2.91 | 5.67 | **7.12** | **+25.6% (vs. Human 6.38)** |

### Ablation Study and Real-World Scientific Case Studies

To verify that AR-generated solutions are practically viable rather than speculative hallucinations, four AR-proposed solutions were implemented using an autonomous coding agent (Claude Code with Opus 4.6) with minimal human guidance, benchmarked against established baselines across real biomedical datasets.

| Real-World Scientific Task | Evaluation Metric | Published Benchmark SOTA / Baseline | AR Cross-Disciplinary Solution | Source Domain / Core Mechanism | Practical Outcome & Gain |
|---|---|---|---|---|---|
| **Single-Cell Perturbation Prediction** | MMD PCA (↓) | 1.65 (Latent Additive) | **0.13 (LA + FMM)** | **Econometrics**<br/>Finite Mixture Models (FMM) for heterogeneous response | **12.7× reduction in MMD distance**, establishing top distribution modeling |
| (PerturBench Srivatsan20) | RMSE mean (↓) | 0.017 | **0.018** | Maintains population mean accuracy while modeling cell heterogeneity | Preserves point accuracy while capturing variance |
| **Cell-Cell Communication Inference** | AUPRC (↑) | 0.221 (Top Baseline) | **0.248 (SNR-TF)** | **Telecommunications**<br/>Signal-to-Noise Ratio (SNR) filtering background noise | **Establishes new benchmark SOTA**, outperforming all 14 baselines |
| (OpenProblems Ligand-Target) | Odds Ratio | 1.85 | **1.82** | Geometric mean of co-expression and TF transcriptional response | Competitive odds ratio with suppressed false positives |
| **Brain Region Interaction Inference** | Agreement with Ridge | 1.000 (Self baseline) | **ρ = 0.729** | **Network Traffic Flow**<br/>PCMCI partial correlation conditional independence | Robustly extracts interhemispheric coupling amid heavy autocorrelation |
| (18 Bilateral Recording Sessions) | Behavioral Prediction | ρ = 0.317 (Ridge) | **ρ = 0.335 (PCMCI)** | Causal graph discovery removing spurious self-predictive lags | Matches and exceeds downstream behavioral predictive correlation |
| **Oligonucleotide Property Prediction** | Avg PCC Gain (↑) | Baseline Linear | **PST+KMer** | **Chess Tactics**<br/>Piece-Square Tables (PST) with tapered evaluation | Consistent gains on 6/6 datasets, **achieving new SOTA on 2 datasets** |
| (OligoGym Small Datasets) | TLR7 Test PCC (↑) | 0.77 (Linear) / 0.78 (SOTA) | **0.79 (PST+KMer)** | Parameterizes spatial distance priors from terminus vs. center | Prevents deep learning overfitting on short polymer chains |

### Key Findings
- **LLM Mode Collapse is Universal Across Architectures**: Across Claude, GPT, and Gemini, standard prompting without explicit analogical structure yields severe collapse: models explore fewer than 4 unique domains on average, and over 90% of outputs recycle canonical literature solutions. AR expands the unique domain space by 3.5× and improves solution Vendi Scores by 90–173%.
- **Novelty vs. Feasibility Trade-off**: In a double-blind human pairwise preference study with four biomedical AI researchers, AR solutions were judged more novel than cross-domain baseline solutions in 78% of pairs (Cohen's $\kappa=0.445$). Evaluators judged AR solutions as practically reasonable 67% of the time (compared to 86% for the conservative baseline), confirming that AR unlocks genuine creative utility with an acceptable trade-off in initial conservatism.
- **Farther Domain Distance Correlates with Novelty Surges**: AR achieves an average Domain Distance of 7.12, outperforming not only baseline prompts (2.91–5.67) but also surpassing the ground-truth human historical discoveries in the AR Dataset (6.38), confirming that relational analogies can systematically guide LLMs across distant conceptual boundaries.

## Highlights & Insights
- **Formalizing Analogy as Structural Mapping Rather Than Vague Brainstorming**: Rather than relying on open-ended prompts, the framework operationalizes cognitive structure mapping by isolating multi-argument relational topologies from single-argument entity attributes, preventing LLMs from falling back on superficial keyword associations.
- **Cost-Effective Diversity Injection Engine**: Executing an AR generation costs approximately $0.02 per research problem, making it an ideal pre-processing plugin for existing autonomous discovery pipelines (such as The AI Scientist) to populate initial search spaces and prevent premature convergence.
- **End-to-End Code Grounding**: By coupling AR outputs directly with an autonomous coding agent (Claude Code + Opus 4.6), the study demonstrates that cross-domain hypotheses can be rapidly translated into working code, delivering measurable empirical gains on competitive benchmarks.

## Limitations & Future Work
- **Absence of an Automated Verification Funnel**: While AR vastly expands candidate novelty, human feasibility scores dropped from 86% to 67%. Future architectures require automated execution-grounded filtering (e.g., automated unit test generation and proxy metric simulation) to prune non-viable analogies before resource-intensive wet-lab validation.
- **Dependence on Parametric Cross-Domain Knowledge**: If the underlying search LLM lacks detailed training coverage of specific niche mathematical tools in foreign domains (e.g., advanced symplectic geometry or non-equilibrium thermodynamics), retrieved solutions may remain at the level of high-level pseudo-code.
- **Scope Scoped Primarily to Biomedicine**: While the mathematical structure-mapping formulation is domain-agnostic, empirical validation was concentrated on biomedical problems; extending formal evaluations to materials discovery, quantum computing, and climate modeling remains an open avenue.

## Related Work & Insights
- **vs. The AI Scientist / Kosmos**: Existing autonomous discovery systems prioritize full lifecycle execution (from code execution to manuscript writing) but rely on greedy or local evolutionary mutation during ideation; AR can be integrated as an upstream diversity engine to seed novel starting trajectories.
- **vs. Analogical Reasoning in Symbolic Domains**: Previous applications of LLM analogical reasoning focused primarily on code synthesis (SWE-bench) or Euclidean geometry proofs within uniform formal grammars; this work establishes the first systematic deployment of analogical reasoning across disparate, open-ended natural science domains.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Pioneering integration of cognitive structure-mapping theory into LLM scientific solution generation, effectively countering mode collapse]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Three-model benchmark, automated literature retrieval and re-ranking, expert human blind evaluation, and four functional biomedical implementations]
- Writing Quality: ⭐⭐⭐⭐⭐ [Rigorous formal definitions, cohesive structure, and vivid cross-disciplinary case studies]
- Value: ⭐⭐⭐⭐⭐ [Provides a crucial conceptual and algorithmic blueprint for augmenting exploration frontiers in autonomous scientific discovery]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ACL 2026\] Unlocking the Potential of Diffusion Language Models through Template Infilling](../../ACL2026/llm_nlp/unlocking_the_potential_of_diffusion_language_models_through_template_infilling.md)
- [\[NeurIPS 2026\] Plausibility Is Not Prediction: Contrastive Evidence for LLM-Based Cellular Perturbation Reasoning](plausibility_is_not_prediction_contrastive_evidence_for_llm-based_cellular_pertu.md)
- [\[NeurIPS 2026\] Rethinking Structured Generation: Can Graph-Based Reasoning Resolve Ambiguity?](https://en.papernotes.org/NeurIPS2026/llm_nlp/rethinking_structured_generation_can_graph-based_reasoning_resolve_ambiguity/)
- [\[ACL 2026\] AlphaContext: An Evolutionary Tree-based Psychometric Context Generator for Creativity Assessment](../../ACL2026/llm_nlp/alphacontext_an_evolutionary_tree-based_psychometric_context_generator_for_creat.md)
- [\[AAAI 2026\] Collaborative LLM Numerical Reasoning with Local Data Protection](../../AAAI2026/llm_nlp/collaborative_llm_numerical_reasoning_with_local_data_protection.md)

</div>

<!-- RELATED:END -->
