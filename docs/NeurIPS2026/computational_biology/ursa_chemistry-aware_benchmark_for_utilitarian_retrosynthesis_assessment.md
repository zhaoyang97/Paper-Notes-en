---
title: >-
  [Paper Note] URSA: Chemistry-Aware Benchmark for Utilitarian Retrosynthesis Assessment
description: >-
  [NeurIPS 2026][computational_biology][Retrosynthesis] Introduces URSA, a chemical-plausibility benchmarking framework using RetroCast and ChemCensor to evaluate CASP tools and LLMs at the Solv-2 validity boundary.
tags:
  - Computational Biology
  - computational_biology
  - retrosynthesis
  - chemical_plausibility
  - benchmark
date: 2026-10-27
content_hash: 55b8684fab3fef33
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/computational_biology/ursa_chemistry-aware_benchmark_for_utilitarian_retrosynthesis_assessment/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/computational_biology/ursa_chemistry-aware_benchmark_for_utilitarian_retrosynthesis_assessment/) for clean math rendering, diagrams, and cross-venue search.

# URSA: Chemistry-Aware Benchmark for Utilitarian Retrosynthesis Assessment

**Conference**: NeurIPS 2026  
**arXiv**: [2607.04688](https://arxiv.org/abs/2607.04688)  
**OpenReview**: [https://openreview.net/forum?id=3WEHvL562O](https://openreview.net/forum?id=3WEHvL562O)  
**Code**: [https://github.com/insilicomedicine/URSA](https://github.com/insilicomedicine/URSA)  
**Area**: Computational Biology  
**Keywords**: Retrosynthesis Planning, Chemical Plausibility Benchmark, Solv-N Formalism, Computer-Aided Synthesis Planning, Drug Candidates Dataset  
**Web**: [https://en.papernotes.org/NeurIPS2026/computational_biology/ursa_chemistry-aware_benchmark_for_utilitarian_retrosynthesis_assessment/](https://en.papernotes.org/NeurIPS2026/computational_biology/ursa_chemistry-aware_benchmark_for_utilitarian_retrosynthesis_assessment/)  

## TL;DR
Addressing the long-standing evaluation bottleneck between trivial stock termination and overly restrictive exact route reproduction, this paper proposes URSA, a standardized benchmarking suite powered by ChemCensor precedent checking that systematically assesses CASP algorithms and LLMs at the Solv-2 chemical plausibility boundary.

## Background & Motivation
Computer-Aided Synthesis Planning (CASP) aims to design viable multi-step synthetic pathways targeting desired small molecules, representing a grand challenge in organic synthesis and pharmaceutical drug discovery. For decades, retrosynthesis planners have framed route generation as recursive backward search over precursor trees rooted at commercially available building blocks (CABBs). Under this framing, the dominant community metric has remained formal stock termination—commonly reported as "solvability". However, stock termination has serious chemical limitations: it is hypersensitive to the size and composition of starting material inventories, and more crucially, reaching catalog items does not guarantee that intermediate transformations are chemically sound. Many stock-terminated routes satisfy formal tree connectivity while harboring absurd reaction transformations, severe functional group incompatibilities, or impossible chemo- and regioselectivities.

Conversely, route-reproduction benchmarks like PaRoutes demand exact recovery of historically reported literature syntheses. While experimentally grounded, exact reproduction is excessively conservative: it fails to credit novel, highly plausible synthetic alternatives simply because they diverge from the single reference route. This discrepancy leaves a critical measurement gap between accepting implausible novelty through stock termination and rejecting plausible novelty through route reproduction. The recently introduced Solv-N[task] hierarchy formalizes this spectrum across syntactic validity (Solv-0), topological/template validity (Solv-1), reaction plausibility and selectivity (Solv-2), and full laboratory executability (Solv-3). However, evaluating long-horizon routes at the critical Solv-1/Solv-2 interface without incurring the prohibitive cost and latency of manual chemist review has remained an unresolved challenge.

This paper tackles the challenge by combining a standardized route representation layer with ChemCensor, an automated, synthetic-precedent-driven reaction plausibility engine. **The core idea is to establish URSA, a utilitarian retrosynthesis benchmark operating at the Solv-1/Solv-2 chemical plausibility boundary, which couples standardized route DAG validation and subtree granularity folding with ChemCensor precedent scoring across novel expert-designed targets and realistic clinical drug sets.**

## Method

### Overall Architecture
The URSA framework evaluates diverse, heterogeneous retrosynthesis planners—encompassing traditional search algorithms, deep neural policy models, and general-purpose large language models—under identical chemical validity criteria. Given a target molecule and predicted retrosynthesis pathways, URSA outputs a standardized directed acyclic graph (DAG), categorized Solv-N completion statuses, and aggregated ChemCensor chemical plausibility scores.

The evaluation pipeline comprises four sequential phases. First, diverse output formats are ingested and converted into standardized RetroCast route DAGs, followed by RDKit valence and syntax checking. Second, terminal leaves are strictly verified against a standardized catalog of 255k commercially available building blocks. Third, a subtree generation module handles discrepancies in reaction granularity between predicted single-step actions and merged multi-step patent records. Finally, ChemCensor evaluates reaction centers and functional group tolerance profiles against synthetic precedent corpora, yielding per-reaction and route-level plausibility metrics.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Target Molecule + Candidate Routes<br/>(Conventional CASP / LLM Generations)"] --> B["Stage 1: Route Standardization & Topology Validation<br/>RetroCast Common Format & RDKit Syntax Validation"]
    B --> C["Stage 2: Stock-Termination Verification<br/>Cross-check against 255k CABBs Inventory"]
    C --> D["Stage 3: Subtree Generation & Granularity Alignment<br/>Collapse 1-Component Steps & Multi-step Alignments"]
    D --> E["Stage 4: ChemCensor Precedent Plausibility Validation<br/>Reaction Centers (RC1-RC4) & 516-bit FG Signatures"]
    E --> F["Output: Layered Evaluation Metrics<br/>Solv-0 / Solv-1 / Solv-2 / CC* Route Reports"]
```

### Key Designs

**1. Route Standardization and Graph Topology Validation: Ingesting Heterogeneous Planners**
Retrosynthesis tools produce divergent output structures ranging from tree objects to natural language strings. URSA leverages RetroCast as an interoperability layer, parsing all candidate plans into directed acyclic graphs (DAGs). RDKit validates the chemical validity of all constituent nodes, ensuring proper valency and aromaticity, while pruning disconnected nodes, dead ends, or cyclical loops before initiating chemical plausibility checks.

**2. Subtree Generation and Reaction Granularity Alignment: Mitigating Precedent Database Artifacts**
Public chemical databases like USPTO frequently record consecutive laboratory operations as a single collapsed reaction entry (e.g., Boc deprotection directly followed by amide coupling), omitting explicit intermediates. Conversely, discrete retrosynthesis planners often expand deprotections as separate single-component transformations. Without adjustment, fine-grained routes would be unfairly penalized due to the absence of isolated intermediates in precedent databases. URSA systematically enumerates equivalent alternative subroutes by collapsing single-component reaction nodes and merging adjacent steps, eliminating scoring artifacts caused by conflicting reaction granularities.

**3. ChemCensor Reaction Center and Functional Group Validation: Enforcing Solv-2 Selectivity**
Rather than relying on uncalibrated black-box LLM judgements, URSA deploys ChemCensor as an objective Solv-2 validator. For each reaction in a candidate route, RxnMapper maps atom transitions to extract dynamic reacting centers, constructing nested representations from RC1 to RC4 with expanding topological radii and ring/substituent contexts (levels of confidence LC 1 to 4, with 5 denoting exact precedent matches). In parallel, 516 expert-curated SMARTS patterns capture non-reacting spectator functional groups, complemented by class-specific modules such as SeAr regioselectivity evaluators. Transformations are deemed chemically plausible only when the extracted reaction center exists in the reference dataset (e.g., USPTO U2 or Pistachio U2P2) and all spectator functional groups match the tolerated precedent signature.

The best route per target molecule is selected by prioritizing Solv-2 = 1 compliance, followed by the mean per-reaction ChemCensor score $CC^*$:
$$CC^* = \frac{1}{M}\sum_{t=1}^{M}\left(\frac{1}{|r^*(t)|}\sum_{i\in r^*(t)} CC_i\right)$$
where $M$ is the number of target molecules, $r^*(t)$ is the optimal route for target $t$, $|r^*(t)|$ is the route length, and $CC_i \in [0, 5]$ denotes the ChemCensor score for transformation $i$.

**4. Real-World Medicinal Chemistry Target Benchmarks: Balancing Complexity and Applicability**
Addressing the structural redundancy, near-identical analogs, and precursor overlaps endemic to the legacy USPTO-190 benchmark, URSA introduces two prospective test suites:
- **URSA-Expert-2026**: A curated set of challenging, not-yet-synthesized drug-like targets designed and evaluated by medicinal chemists (diversity score 0.859), testing model behavior on novel chemical topologies without ground-truth reference leakage;
- **URSA-drugs&clinicals-2026**: A benchmark of 100 approved pharmaceuticals and clinical candidates, reflecting authentic therapeutic chemistry and bridging the gap between artificial patent fragments and extreme synthetic edge cases.

### Loss & Training
URSA is a benchmarking and assessment framework that does not introduce model training losses. In the evaluation setup, LLMs operated under default reasoning parameters across 10 proposed routes per target. Conventional CASP algorithms (including Retro*, AiZynthFinder, RetroChimera, and DMS variants) operated under standardized maximum search depths and a shared starting material stock of 255,365 commercial compounds.

## Key Experimental Results

### Main Results
Before benchmarking multi-step planning, the authors evaluated ChemCensor against frontier LLMs as standalone single-step reaction plausibility judges on a balanced set of 1,000 expert-annotated reactions (500 plausible, 500 implausible). Frontier LLMs exhibited severe false-positive bias (high recall on plausible reactions, but poor specificity on implausible ones), whereas ChemCensor demonstrated balanced, reliable performance:

| Evaluator | Accuracy | Matthews Correlation Coefficient (MCC) | Characterization |
|---|---|---|---|
| **ChemCensor v1.2.0** | **0.96** | **0.92** | Precedent matching, balanced across both classes |
| Gemini 3.1 Pro | 0.83 | 0.67 | High plausible recall, frequent false positives |
| GPT 5.5 | 0.76 | 0.57 | Tolerates invalid substitution patterns |
| Grok-4.3 | 0.75 | 0.53 | Struggles with functional group compatibility |
| Claude Opus 4.8 | 0.73 | 0.52 | Significant false-positive rate on regioselectivity |

On the full multi-step synthesis planning benchmarks (under the URSA-minor-1.1.0-U2 open configuration), conventional CASP tools and frontier LLMs yielded the following performance profiles across targets:

| Model Category | Model Name | Expert Solv-0 | Expert Solv-2 | Expert CC* | Drugs&Clin Solv-0 | Drugs&Clin Solv-2 | Drugs&Clin CC* |
|---|---|---|---|---|---|---|---|
| Conventional CASP | **RetroChimera-MCTS** | 99 | **32** | 1.53 | 100 | **60** | 2.25 |
| Conventional CASP | **AZF-MCTS (AiZynthFinder)** | 65 | **29** | 1.61 | 80 | **54** | 2.29 |
| Conventional CASP | **Retro*-0-LR** | 53 | **22** | 1.40 | 58 | **29** | 1.86 |
| Conventional CASP | ASKCOS | 23 | 12 | 1.39 | 60 | 44 | 2.40 |
| Conventional CASP | DMS-Wide | 85 | 15 | 1.96 | 87 | 43 | 2.59 |
| Conventional CASP | DreamRetroer | 95 | 9 | 0.96 | 97 | 39 | 1.44 |
| Proprietary LLM | **GPT 5.5** | 63 | **21** | 1.62 | 75 | **35** | 2.43 |
| Proprietary LLM | Gemini 3.1 Pro | 54 | 13 | 1.46 | 70 | 38 | 2.42 |
| Proprietary LLM | Claude Opus 4.8 | 55 | 10 | 1.30 | 75 | 27 | 1.99 |
| Proprietary LLM | Grok-4.1 | 67 | 7 | 1.22 | 75 | 24 | 2.01 |
| Open-Weight LLM | Kimi K2.5 | 97 | 5 | 1.44 | 98 | 10 | 1.78 |
| Open-Weight LLM | Qwen3.5-397B | 53 | 2 | 1.00 | 67 | 15 | 1.70 |
| Open-Weight LLM | GLM-5 | 64 | 2 | 1.00 | 70 | 10 | 1.48 |
| Open-Weight LLM | DeepSeek-V3.2 | 11 | 0 | 0.85 | 13 | 1 | 1.06 |

### Ablation Study
To investigate the sensitivity of Solv-2 scoring to the size of the underlying reaction corpus, the authors ablated the reference database by transitioning from the open U2 configuration (USPTO ~1.4M reactions) to the closed U2P2 configuration (incorporating Pistachio ~3.5M records, totaling 4.9M precedents):

| Planning System | Target Dataset | U2 Solv-2 (%) | U2P2 Solv-2 (%) | Absolute Delta (% pts) | Ranking Stability |
|---|---|---|---|---|---|
| RetroChimera-MCTS | URSA-expert | 32 | 41 | +9 | Remains #1 |
| AZF-MCTS | URSA-expert | 29 | 37 | +8 | Remains #2 |
| GPT 5.5 | URSA-expert | 21 | 29 | +8 | Remains top LLM |
| Gemini 3.1 Pro | URSA-expert | 13 | 24 | +11 | Strong gain from broader corpus |
| RetroChimera-MCTS | Drugs&Clinicals | 60 | 71 | +11 | Remains #1 |
| AZF-MCTS | Drugs&Clinicals | 54 | 66 | +12 | Remains #2 |
| GPT 5.5 | Drugs&Clinicals | 35 | 45 | +10 | Stable relative ranking |

### Key Findings
- **The Solvability-Validity Chasm**: Formal stock termination (Solv-0) vastly overestimates practical synthesis capabilities. For example, DreamRetroer and Kimi K2.5 achieve 95% and 97% Solv-0 on URSA-expert, but drop to just 9% and 5% under Solv-2. Reaching catalog items frequently masks unfeasible transformations.
- **Conventional CASP Planners Outperform LLMs on Long Horizons**: Dedicated synthesis search frameworks like RetroChimera-MCTS (32% Solv-2) and AiZynthFinder (29% Solv-2) decisively outperform all evaluated frontier LLMs on the challenging expert dataset.
- **Decoupling of Local Reaction Judgment and Global Planning**: While frontier LLMs achieve reasonable single-step plausibility classification (AUC/Accuracy ~0.75-0.83), their multi-step route plausibility collapses. Multi-step retrosynthesis requires maintaining coherent global trajectories under compound chemical constraints, an ability not guaranteed by isolated reaction assessment.
- **Cost-to-Validity Efficiency**: Lightweight CPU-based planners (e.g., AiZynthFinder at <$0.20 per run) deliver superior route validity compared to proprietary LLMs requiring tens of dollars in API tokens while hallucinating unfeasible transformations.

## Highlights & Insights
- **Paradigm Shift in CASP Benchmarking**: URSA transitions synthetic assessment from pure navigability ("did the search reach a catalog item?") to chemical validity ("are all transformations chemically sound?"), avoiding the penalty on valid synthetic innovations imposed by exact route reproduction.
- **Deterministic and Robust Solv-2 Engine**: By pairing ChemCensor reaction center extraction with 516-bit functional group signatures and subtree folding, URSA provides a reproducible, automated proxy for expert synthetic review.
- **Uncovering Systematic LLM Hallucinations in Organic Chemistry**: Concrete analysis illustrates that LLMs systematically misinterpret substitution orientations (e.g., meta vs. ortho/para directing effects in nucleophilic aromatic substitutions) and exhibit high false-positive bias when judging chemical plausibility.

## Limitations & Future Work
- **Lack of Solv-3 Executability Checks**: URSA evaluates reaction centers and functional group compatibility, but does not score specific reaction conditions, catalysts, solvents, workup procedures, or numerical reaction yields.
- **Precedent Database Bias**: Because the open ChemCensor database relies primarily on patent literature, novel synthetic methodologies published exclusively in recent academic journals may be underrepresented.
- **Focus on Best-Route Metrics**: Aggregating performance based on the single best route per target leaves candidate route diversity and tree ranking quality largely unmeasured.

## Related Work & Insights
- **vs PaRoutes**: PaRoutes requires exact matching against known experimental routes, penalizing valid synthetic alternatives and unable to evaluate novel molecules; URSA evaluates route validity through precedent matching, supporting prospective evaluation of un-synthesized targets.
- **vs RetroCast / Syntheseus**: RetroCast provides route representation standards and Syntheseus provides unified search scaffolding; URSA integrates these tools as foundational infrastructure and introduces the missing Solv-2 automated chemical judge.
- **vs Synthegy / RetroTrim**: Synthegy relies directly on LLM judgments which suffer from severe false-positive chemical hallucinations; RetroTrim introduces reaction ensembles but remains closed-source with small test sets, whereas URSA is open, extensible, and extensively validated.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes the first automated, precedent-grounded benchmarking pipeline for multi-step retrosynthesis at the Solv-2 validity boundary.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates 1,000 expert-annotated reactions, 100 clinical molecules, and dozens of novel targets across 10+ CASP tools and 15+ LLMs.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous conceptual structure, comprehensive figures, and exceptional depth in chemical mechanism analysis.
- Value: ⭐⭐⭐⭐⭐ Essential milestone for the CASP and AI-driven drug discovery communities, providing a practical foundation for prospective route evaluation.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] PepSpecBench: A Unified Evaluation Benchmark for Peptide Tandem Mass Spectrometry Prediction](https://en.papernotes.org/NeurIPS2026/computational_biology/pepspecbench_a_unified_evaluation_benchmark_for_peptide_tandem_mass_spectrometry/)
- [\[NeurIPS 2026\] Trustworthy Retrosynthesis: Eliminating Hallucinations with a Diverse Ensemble of Reaction Scorers](https://en.papernotes.org/NeurIPS2026/computational_biology/trustworthy_retrosynthesis_eliminating_hallucinations_with_a_diverse_ensemble_of/)
- [\[NeurIPS 2026\] CORAL: A Benchmark for Structure-aware and Brain-wide Neuron Reconstruction in Light Microscopy](https://en.papernotes.org/NeurIPS2026/computational_biology/coral_a_benchmark_for_structure_aware_and_brain_wide_neuron_reconstruction_in_li/)
- [\[ACL 2026\] ChemAmp: Amplified Chemistry Tools via Composable Agents](../../ACL2026/computational_biology/chemamp_amplified_chemistry_tools_via_composable_agents.md)
- [\[NeurIPS 2026\] PACE: Geometry-Aware Bridge Transport for Single-Cell Trajectory Inference](https://en.papernotes.org/NeurIPS2026/computational_biology/pace_geometry-aware_bridge_transport_for_single-cell_trajectory_inference/)

</div>

<!-- RELATED:END -->
