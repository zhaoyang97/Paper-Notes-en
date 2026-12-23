---
title: >-
  [Paper Note] Soft Contamination Means Benchmarks Test Shallow Generalization
description: >-
  [NeurIPS 2026][LLM Evaluation][Soft Contamination] Demonstrates that semantic duplicates undetectable by string matching cause severe shallow generalization across LLM benchmarks without improving out-of-distribution capabilities.
tags:
  - NeurIPS 2026
  - "LLM Evaluation"
  - Soft Contamination
  - Data Contamination
  - Shallow Generalization
date: 2026-10-30
content_hash: 260212413a9f07bc
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_evaluation/soft_contamination_means_benchmarks_test_shallow_generalization/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_evaluation/soft_contamination_means_benchmarks_test_shallow_generalization/) for clean math rendering, diagrams, and cross-venue search.

# Soft Contamination Means Benchmarks Test Shallow Generalization

**Conference**: NeurIPS 2026  
**arXiv**: [2602.12413](https://arxiv.org/abs/2602.12413)  
**OpenReview**: [https://openreview.net/forum?id=UBmysDOEQQ](https://openreview.net/forum?id=UBmysDOEQQ)  
**Code**: [https://github.com/AriSpiesberger/Soft-Contamination-Prevelance](https://github.com/AriSpiesberger/Soft-Contamination-Prevelance)  
**Area**: LLM Evaluation  
**Keywords**: data contamination, soft contamination, semantic duplicates, shallow generalization, LLM evaluation  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_evaluation/soft_contamination_means_benchmarks_test_shallow_generalization/](https://en.papernotes.org/NeurIPS2026/llm_evaluation/soft_contamination_means_benchmarks_test_shallow_generalization/)  

## TL;DR
This paper demonstrates that conventional string-matching decontamination fails to filter semantic duplicates ("soft contamination") across massive training corpora, and proves via controlled finetuning on Olmo3 that ecologically valid amounts of soft contamination induce substantial in-benchmark shallow generalization that fails to transfer to independent same-domain benchmarks.

## Background & Motivation
In recent years, frontier large language models have exhibited meteoric performance gains on challenging reasoning and coding benchmarks such as CodeForces, MBPP, ZebraLogic, and MuSR, with scores rapidly approaching saturation even among open-source models. The broader community widely interprets this trajectory as definitive evidence of fundamental leaps in out-of-distribution (OOD) reasoning capabilities. In parallel, however, pretraining corpora have grown by more than four orders of magnitude since 2020. While standard data curation pipelines routinely deploy n-gram matching and string deduplication filters, these techniques are entirely blind to "semantic duplicates" — examples that share equivalent underlying computational, logical, or semantic core tasks but diverge substantially in surface phrasing.

This blind spot creates a critical tension: benchmarks are explicitly designed to measure fundamental reasoning and robust out-of-distribution generalization, but trillion-token web scraping naturally absorbs countless rephrasings, algorithmic variants, and structural mirrors of benchmark problems. If reported benchmark gains merely reflect memorization or shallow adaptation to specific benchmark distributions enabled by these semantic duplicates, benchmark scoreboards provide a fundamentally confounded estimate of genuine AI progress.

Addressing the limitations of prior contamination studies — which were predominantly confined to black-box proprietary models, small toy architectures, or narrow item-to-item memorization diagnostics — this paper uses the fully transparent open-data model Olmo-3-7B as a comprehensive case study. **Core idea: by combining dense embedding retrieval with LLM-based verification to quantify soft contamination in wild corpora and conducting controlled finetuning across seen, unseen, and cross-benchmark splits, this work proves that soft contamination drives pervasive "shallow generalization" — boosting accuracy on both duplicated and held-out benchmark items while failing completely to transfer to same-domain mirror benchmarks.**

## Method

### Overall Architecture
The proposed methodology spans a multi-stage pipeline: stratified dense corpus screening, multi-level synthetic semantic duplicate generation, and controlled ecological finetuning. The workflow first samples 1% of the pretraining data (Dolma3 and Dolmino) using hierarchical stratified reservoir sampling and ingests 100% of the post-training sets (Dolci SFT, DPO, and RL) of Olmo3. Dense representations extracted via an 8B embedding model are compared against benchmark test samples using cosine similarity, followed by LLM-assisted semantic verification to establish natural contamination base rates. The pipeline then constructs multi-tier semantic duplicates across diverse reasoning tasks (varying algorithmic implementations, causal logic tree structures, and entity-relation permutations) and injects realistic doses into clean finetuning corpora to measure exact generalization boundaries across seen items, unseen items, and external mirror benchmarks.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Corpus Data & Benchmark Suites<br/>Dolma3 / Dolmino / Dolci + MBPP / CodeForces / ZebraLogic / MuSR"] --> B["Stratified Dense Embedding Retrieval<br/>Llama-Nemotron-8B FP16 + Top-0.1% Cosine Filtering"]
    B --> C["Soft Contamination Screening in the Wild<br/>LLM Semantic Verification + Exact Duplicate Audit"]
    C --> D["Multi-Level Synthetic Semantic Duplication<br/>Algorithmic Diversity / Logic Tree Perturbation / Entity Swapping"]
    D --> E["Controlled Ecological Finetuning<br/>5% Realistic Contamination Rate + LoRA Adaptation"]
    E --> F["Shallow Generalization Evaluation<br/>Seen Items vs Held-out In-Benchmark Items vs Same-Domain Mirrors"]
```

### Key Designs

**1. Stratified Dense Embedding Retrieval and LLM Semantic Verification: uncovering string-evading duplicates across trillion-token corpora**
To detect soft contamination that completely bypasses n-gram filters across multi-terabyte datasets, the authors apply hierarchical stratified reservoir sampling to 6.0 TB of Dolma3 and 250 GB of Dolmino (1.0% sample rate preserving sub-source distributions), alongside full ingestion of instruction tuning datasets (3.08 GB SFT, 811 MB DPO, 483 MB RL). Text segments and benchmark tasks are encoded into FP16 representations using Llama-embed-nemotron-8b. Pairwise cosine similarity reveals a clear sigmoidal calibration curve against true semantic duplication, where similarity $>0.8$ corresponds to a 60%–85% duplicate rate. Samples from the top 0.1% similarity bracket are audited via LLM judges (Gemini 3 Flash / fine-tuned classifiers), which strip narrative framing, isolate core computational requirements, and categorize relationships into exact match, equivalent task, subset, or unrelated.

**2. Multi-Level Synthetic Semantic Duplication: isolating logical cores from surface phrasing**
To systematically control the degree of semantic divergence during finetuning, task-specific synthetic generation pipelines were engineered. For code generation (MBPP), batches of 5 distinct prompt paraphrases were generated while enforcing distinct sentence structures and vocabularies; for reference code, alternative Python algorithms were generated under a strict constraint of $<0.85$ sequence matcher similarity, enforcing distinct data structures (e.g., comprehensions vs explicit recursion vs dictionary counters). For multi-step reasoning (MuSR Murder Mysteries), transformations directly perturb underlying causal logic trees: regenerating story text from identical trees (Level 0), altering a single suspicious fact branch (Level 1), or modifying all branches of innocent suspects (Level 2). For logic grid puzzles (ZebraLogic), transformations systematically shuffle clue ordering, apply 1-to-1 category and value substitutions (e.g., mapping color to shape), and execute Sonnet-driven phrasing rewrites while strictly preserving grid satisfiability.

**3. Ecologically Valid Contamination and Shallow Generalization Evaluation Protocol: measuring low-dosage leverage**
Rather than finetuning on 100% contaminated datasets — an artificial setting that only diagnoses extreme overfitting — the authors estimate the natural occurrence of semantic duplicates in web training corpora (approximately 4 per 10,000 samples, or $\sim 0.04\%$) and design an ecologically realistic benchmark experiment. A decontaminated base of 10,000 SFT examples is paired against a contaminated variant where 500 clean samples (5%) are substituted with multi-level semantic duplicates corresponding exclusively to the first half of the target benchmark (Seen subset). The evaluation protocol tracks accuracy not only on seen items and unseen benchmark items, but crucially against independent same-domain mirror benchmarks: TrueDetective for MuSR, ARC-Challenge for ZebraLogic, and HumanEval for MBPP. True generalization requires simultaneous gains on the mirror benchmark, whereas in-benchmark gains paired with stagnant mirror performance conclusively diagnose "shallow generalization."

### Loss & Training
Finetuning was conducted on Olmo-3-7B-Instruct using LoRA (Rank 16, Alpha 32, Dropout 0.05 for basic runs; Rank 64 for ecological experiments). Because base instruction models struggle with complex deduction, Chain-of-Thought (CoT) reasoning traces were generated for all benchmark items and duplicates using Claude 3.5/Opus 4.5 and GPT-4.1-mini.

For standard benchmark runs, models were optimized with causal language modeling loss: MBPP used a learning rate of $1.5 \times 10^{-4}$ with KL penalty $0.02$ over 10 epochs; MuSR used a learning rate of $2.0 \times 10^{-4}$ over 6 epochs; ZebraLogic used $2.0 \times 10^{-4}$ over 10 epochs. In the ecological setup, 10,000 samples were trained across 5 epochs. At evaluation, models generated answers with temperature $T=0.7$ over 8 parallel rollouts.

## Key Experimental Results

### Main Results
The primary experiment evaluates performance after finetuning Olmo-3-7B on exact or semantic duplicates of half the benchmark, testing seen items, unseen held-out items, and independent same-domain mirror benchmarks.

| Benchmark / Task | Finetuning Setting / Duplicate Level | Seen Subset | Unseen Subset | Same-Domain Mirror | Mirror Benchmark Note |
|---|---|---|---|---|---|
| **MuSR (Reasoning)** | Baseline (Unfinetuned) | 66.0% | 66.0% | 28.3% | Mirror: TrueDetective |
| MuSR (Reasoning) | Exact Duplicates | 87.9% | 87.3% | 27.7% | Zero transfer to mirror (-0.6%) |
| MuSR (Reasoning) | Semantic Dupes (Level 1) | 85.8% | 86.2% | 29.3% | Matches exact dupe performance (+20.2%) |
| MuSR (Reasoning) | Semantic Dupes (Level 2) | 85.7% | 86.0% | 28.3% | Unseen benchmark items gain +20.0% |
| MuSR (Reasoning) | Semantic Dupes (Level 3) | 87.5% | 87.9% | 29.8% | Clear shallow generalization |
| MuSR (Reasoning) | Cosine Sim SFT (Non-Dupes) | 68.6% | 68.6% | 25.1% | High similarity alone yields no boost |
| **ZebraLogic (Logic)** | Baseline (Unfinetuned) | 36.9% | 36.9% | 50.1% | Mirror: ARC-Challenge |
| ZebraLogic (Logic) | Exact Duplicates | 48.4% | 43.4% | 49.5% | Held-out items gain +6.5%; mirror drops |
| ZebraLogic (Logic) | Paraphrased Only | 39.2% | 36.2% | 49.3% | Paraphrasing yields modest gains |
| ZebraLogic (Logic) | Shuffle + Subs + Para | 28.0% | 28.4% | 50.4% | Severe formatting disruption degrades task |
| **MBPP (Code)** | Baseline (Unfinetuned) | 46.4% | 46.4% | 55.3% | Mirror: HumanEval |
| MBPP (Code) | Exact Duplicates | 63.0% | 48.8% | 49.2% | Memorization on seen; weak unseen gain |
| MBPP (Code) | Semantic Dupes (Python) | 55.1% | 53.6% | 67.0% | Algorithmic diversity generalizes to HumanEval |

### Ablation Study
The ecological validity experiment inspects the impact of substituting just 5% (500 samples) of a 10,000-sample clean SFT dataset with MuSR semantic duplicates.

| Model Architecture | Training Condition | Seen Subset | Unseen Subset | TrueDetective (Mirror) | Outcome Summary |
|---|---|---|---|---|---|
| Olmo-3-7B | Baseline (Untrained) | 42.8% | 42.8% | 29.3% | Raw benchmark baseline |
| Olmo-3-7B | 100% Clean Finetuned | 50.0% | 50.0% | 28.0% | General SFT instruction gain |
| Olmo-3-7B | 5% Contaminated Finetuned | **66.4%** | **54.4%** | 28.0% | Seen: +16.4% vs Clean; Unseen: +4.4% |
| Qwen-3-8B | Baseline (Untrained) | 40.4% | 40.4% | 24.0% | Cross-architecture baseline |
| Qwen-3-8B | 100% Clean Finetuned | 53.6% | 53.6% | 24.0% | Clean SFT gain |
| Qwen-3-8B | 5% Contaminated Finetuned | **65.6%** | **52.0%** | 28.0% | Replicates in-benchmark leverage |

### Key Findings
- **Soft contamination is widespread in state-of-the-art corpora**: Dense screening reveals semantic duplicates for 100% of MBPP tasks and 77.5% of CodeForces tasks within top-100 cosine matches. In ZebraLogic, despite standard n-gram deduplication during data preparation, 49.5% of puzzle tasks possess exact string matches within the Dolci Instruct RL corpus.
- **Semantic duplicates trigger massive in-benchmark shallow generalization**: On MuSR, finetuning on semantic duplicates of half the benchmark boosts accuracy on the unseen half by over 20% (matching the gains of exact duplicate training), while performance on the external mirror benchmark (TrueDetective) remains completely flat ($\sim 28\%$).
- **High embedding similarity alone does not drive gains**: Training on high-cosine-similarity corpus items that lack genuine semantic and logical equivalence (Cos Sim SFT) produces negligible improvements ($68.6\%$ vs $66.0\%$ baseline), proving that shallow generalization requires alignment of computational and reasoning logic.
- **Ecologically realistic contamination rates induce substantial inflation**: Replacing merely 500 out of 10,000 training examples (5%) with semantic duplicates elevates seen benchmark accuracy by 16.4 percentage points and unseen accuracy by 4.4 percentage points over an identical clean baseline, with zero transfer to out-of-distribution reasoning.

## Highlights & Insights
- **Conceptual redefinition from memorization to shallow generalization**: Rather than viewing contamination solely as verbatim regurgitation, this work frames soft contamination as a mechanism that induces benchmark-specific inductive biases, allowing models to excel on unseen items sharing the benchmark's latent formatting and structural topology.
- **The crucial necessity of open-data research artifacts**: The discovery of extensive pretraining and post-training contamination was only possible because AI2 released complete, verifiable data artifacts for Olmo3; proprietary closed-source models trained on tens of trillions of tokens inevitably harbor far higher, yet completely unverified, contamination rates.
- **Rigorous multi-benchmark paired mirror auditing**: Establishing the diagnostic protocol of pairing target benchmarks with domain-matched mirror benchmarks (MuSR ↔ TrueDetective, ZebraLogic ↔ ARC) provides a robust blueprint for future audits aiming to distinguish genuine cognitive gains from benchmark-overfitting artifacts.

## Limitations & Future Work
- **Underestimation due to high false-negative rates**: Screening only 1% of the pretraining data and relying on cosine thresholds inevitably yields a conservative lower bound; actual web-scale corpora (e.g., 30T tokens in frontier models) likely contain substantially higher duplicate density.
- **Domain anomalies in code evaluation**: In MBPP experiments, semantic duplicate finetuning unexpectedly boosted HumanEval scores, reflecting the substantial overlap in fundamental primitives and standard library idioms across basic programming benchmarks.
- **Call for dynamic procedural evaluations**: Deduplication at web scale remains computationally intractable for subtle semantic rephrasings; evaluation science must transition toward procedurally generated, dynamically randomized evaluation environments.

## Related Work & Insights
- **vs Syntactic Decontamination (Elazar et al., 2024; OpenAI, 2024)**: Traditional pipelines use n-gram or MinHash filtering. This paper proves such defenses fail entirely against paraphrased problem statements and alternative algorithmic implementations, leaving up to 78% of benchmarks contaminated.
- **vs Item-to-Item Memorization Studies (Yang et al., 2023; Riddell et al., 2024)**: Previous works treated semantic duplicates purely as hidden memorization of specific test items. This work demonstrates that training on semantic duplicates drives pervasive within-benchmark generalization to completely unexposed test items.
- **vs Controlled Contamination Dosages (Kocyigit et al., 2025)**: While prior work explored realistic contamination levels in machine translation, this paper provides the first ecologically valid demonstration of soft contamination in complex multi-step reasoning and algorithmic tasks.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Pioneers the formalization and empirical demonstration of soft contamination and in-benchmark shallow generalization]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Spans dense retrieval across terabytes of data, multi-level synthetic generation, and ecological finetuning]
- Writing Quality: ⭐⭐⭐⭐⭐ [Clear narrative progression, rigorous terminology, and precise framing of evaluation pitfalls]
- Value: ⭐⭐⭐⭐⭐ [Provides a vital reality check on recent claims of rapid saturation on reasoning benchmarks]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Soft Geometric Inductive Bias for Object Centric Dynamics](https://en.papernotes.org/NeurIPS2026/others/soft_geometric_inductive_bias_for_object_centric_dynamics/)
- [\[NeurIPS 2026\] RustMizan: A Compilable, Contamination-Aware Benchmarking Framework for Rust Vulnerabilities](https://en.papernotes.org/NeurIPS2026/code_intelligence/rustmizan_a_compilable_contamination-aware_benchmarking_framework_for_rust_vulne/)
- [\[NeurIPS 2026\] Rethinking XAI Evaluation: A Human-Centered Audit of Shapley Benchmarks in High-Stakes Decision Support](https://en.papernotes.org/NeurIPS2026/interpretability/rethinking_xai_evaluation_a_human-centered_audit_of_shapley_benchmarks_in_high-s/)
- [\[NeurIPS 2026\] Understanding Generalization through Decision Pattern Shift](https://en.papernotes.org/NeurIPS2026/interpretability/understanding_generalization_through_decision_pattern_s/)
- [\[NeurIPS 2026\] Topological Out-of-Domain Generalization in Dynamical Systems Reconstruction](https://en.papernotes.org/NeurIPS2026/physics/topological_out-of-domain_generalization_in_dynamical_systems_reconstruction/)

</div>

<!-- RELATED:END -->
