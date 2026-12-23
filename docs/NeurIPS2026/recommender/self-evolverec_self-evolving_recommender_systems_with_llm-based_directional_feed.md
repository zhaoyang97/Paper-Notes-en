---
title: >-
  [Paper Note] Self-EvolveRec: Self-Evolving Recommender Systems with LLM-based Directional Feedback
description: >-
  [NeurIPS 2026][Recommender Systems][Code Evolution] Self-EvolveRec addresses the aimless search of scalar metric-guided code evolution by establishing a directional feedback loop combining user simulation critiques and model diagnosis probes, along with a co-evolving diagnostic tool.
tags:
  - "NeurIPS 2026"
  - "Recommender Systems"
  - "Code Evolution"
  - "LLM Agent"
  - "User Simulation"
  - "Model Diagnosis"
date: 2026-10-30
content_hash: c7b4d189ef32a184
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/recommender/self-evolverec_self-evolving_recommender_systems_with_llm-based_directional_feed/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/recommender/self-evolverec_self-evolving_recommender_systems_with_llm-based_directional_feed/) for clean math rendering, diagrams, and cross-venue search.

# Self-EvolveRec: Self-Evolving Recommender Systems with LLM-based Directional Feedback

**Conference**: NeurIPS 2026  
**arXiv**: [2602.12612](https://arxiv.org/abs/2602.12612)  
**OpenReview**: [https://openreview.net/forum?id=OBBrMRbMXq](https://openreview.net/forum?id=OBBrMRbMXq)  
**Code**: [https://github.com/Sein-Kim/self_evolverec](https://github.com/Sein-Kim/self_evolverec)  
**Area**: Recommender Systems  
**Keywords**: Recommender Systems, Code Evolution, LLM Agents, User Simulator, Model Diagnosis  
**Web**: [https://en.papernotes.org/NeurIPS2026/recommender/self-evolverec_self-evolving_recommender_systems_with_llm-based_directional_feed/](https://en.papernotes.org/NeurIPS2026/recommender/self-evolverec_self-evolving_recommender_systems_with_llm-based_directional_feed/)  

## TL;DR

Self-EvolveRec establishes an LLM-driven code evolution framework for recommender systems that replaces undirected scalar-metric trial and error with directional feedback from a user simulator and a model diagnosis tool, coupled with a co-evolving diagnostic mechanism to adapt evaluation criteria dynamically.

## Background & Motivation

Modern recommender systems have transitioned from matrix factorization to graph neural networks and deep sequential self-attention architectures. In practical environments, optimal performance rarely hinges on the backbone model alone; it relies heavily on the holistic coordination of the entire pipeline, including loss formulation, negative sampling schemes, and multi-modal feature ingestion. Manually designing and tuning these interdependent components demands substantial engineering effort. Neural Architecture Search (NAS) emerged to automate pipeline configuration, but remains constrained within a fixed, human-defined search space of discrete operators, preventing the invention of novel algorithmic logic or customized mathematical objectives.

Recent breakthroughs in LLM-driven program evolution—such as FunSearch, Eureka, AlphaEvolve, and DeepEvolve—shift the optimization paradigm toward open-ended codebases, granting automated systems the expressive capability of human researchers. Nonetheless, existing code evolution frameworks rely predominantly on scalar evaluation metrics (e.g., NDCG, Hit Ratio, or validation loss) to steer the evolutionary process. In recommender systems, this scalar-driven paradigm induces severe blind search: unlike mathematical domains with deterministic solutions, recommendation failures are inherently multifaceted. A numeric drop in NDCG fails to distinguish between excessive popularity bias, category diversity collapse, or inability to capture dynamic short-term interests, leaving the coding agent trapped in unstructured trial-and-error.

To bridge this diagnostic gap, effective code evolution requires actionable, semantic-rich directional feedback that pinpoints root causes of failure. **Core idea: integrate qualitative critiques from a multi-persona User Simulator (SIM) with quantitative structural verifications from a Model Diagnosis Tool (DIAG), reinforced by a Diagnosis Tool - Model Co-Evolution strategy that dynamically adapts diagnostic metrics as the underlying pipeline evolves.**

## Method

### Overall Architecture

Self-EvolveRec models code evolution as a bi-level optimization task: an outer loop searches the open program space $\mathbb{S}$ to discover an optimal codebase $\mathcal{B}^*$ that maximizes recommendation performance, while an inner loop optimizes model parameters $\theta$ on training interactions. To guide this search effectively, the framework executes a directional feedback loop consisting of four sequential phases: multi-faceted evaluation, feedback-aware planning and retrieval, code evolution, and diagnosis tool co-evolution.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Parent Codebase<br/>Seed / Parent Pipeline"] --> B["Multi-Faceted Evaluation<br/>SIM Qualitative Critiques + DIAG Quantitative Probes"]
    B --> C["Feedback-Aware Planning & Retrieval<br/>Targeted Literature Queries via arXiv"]
    C --> D["Code Evolution<br/>Algorithmic and Structural Refinement"]
    D --> E["Evolved Recommender Pipeline<br/>Updated Codebase"]
    E --> F["Diagnosis Tool Co-Evolution<br/>Structural Analysis & Diagnostic Metric Synthesis"]
    F -->|Archive & Synchronize| A
```

### Key Designs

**1. Multi-Faceted Directional Feedback Generation: Combining Qualitative User Critiques with Quantitative Structural Probing**

Scalar metrics indicate how poorly a recommendation list performs without revealing why it fails. Self-EvolveRec introduces a two-pronged feedback mechanism. First, a **User Simulator (SIM)** models heterogeneous user cohorts parameterized by psychological traits: Activity (interaction history length), Conformity (deviation from mainstream rating trends), and Diversity (spread across item categories). Virtual users evaluate top-$K$ recommendations against their interaction histories and personas, providing descriptive natural language critiques (e.g., "The list repeatedly recommends mainstream electronic gadgets, overlooking my interest in niche audio accessories"). An aggregator agent synthesizes individual feedback into a structured report $\mathcal{R}_{\text{SIM}}$. However, because qualitative critiques may over-generalize or overlook non-perceptual algorithmic failures, Self-EvolveRec incorporates a **Model Diagnosis Tool (DIAG)**. DIAG executes white-box probes directly on model weights and batch representations. Its initial configuration probes: (i) representation collapse, via the average pairwise cosine similarity of sampled item embeddings; and (ii) ranking margin, evaluating the score separation $\Delta_{u,v} = s(u,v) - s(u,v')$ between ground-truth and negative items. An LLM interprets raw probe numbers into an algorithmic diagnosis report $\mathcal{R}_{\text{DIAG}}$, providing grounded quantitative context that balances user perception with representation health.

**2. Feedback-Aware Planning and Retrieval: Transforming Unfocused Exploration into Directed Hypothesis Resolution**

Standard RAG-based code evolution methods query external literature indiscriminately, leading to generic module insertion. Self-EvolveRec couples literature retrieval directly to identified failure modes. A planning agent takes $\mathcal{R}_{\text{SIM}}$, $\mathcal{R}_{\text{DIAG}}$, and the evolutionary archive $\mathcal{P}^{(t)}$ as input to generate focused research queries (e.g., "Retrieve methods to resolve category mismatch and embedding collapse in sequential recommendation"). The system retrieves targeted papers ($|\mathcal{K}|=3$) from arXiv and compiles an actionable development report $\mathcal{R}_{\text{Dev}}$. Guided by this blueprint, a coding agent modifies the parent codebase $\mathcal{B}_{\text{parent}}$ to produce $\mathcal{B}^{(t+1)}$, implementing targeted algorithmic enhancements such as adaptive hard negative sampling, contrastive regularization, or position-aware encodings.

**3. Diagnosis Tool - Model Co-Evolution: Synchronizing Evaluation Metrics with Pipeline Transformation**

As the recommendation pipeline evolves, introducing novel loss formulations, multimodal encoders, or temporal modules, a static diagnosis tool inevitably becomes obsolete because it lacks hooks into new architectural components and cannot verify newly emergent qualitative critiques. To resolve this, Self-EvolveRec introduces diagnosis co-evolution. After generating $\mathcal{B}^{(t+1)}$, an analyzer agent inspects code diffs and architectural modifications, producing a structural blueprint $\mathcal{R}_{\text{Analyze}}$. A co-evolution agent then synthesizes $\mathcal{R}_{\text{Analyze}}$ with $\mathcal{R}_{\text{SIM}}$ to formulate and implement updated diagnostic probes within $\text{DIAG}^{(t+1)}$. For example, when SIM reports user boredom due to repetitive category suggestions, DIAG autonomously constructs a category entropy probe over top-$K$ items; similarly, when temporal modules are injected, DIAG introduces order-sensitivity metrics (such as Swap Sensitivity and Logit $\Delta$ Swap). This co-evolution ensures that internal verification dynamically adapts alongside the recommender.

### Loss & Training and Efficient Zero-Cost Variant

During standard evolutionary iterations, each candidate pipeline undergoes full retraining up to 300 epochs with batch size 128, embedding dimension 50, and Adam optimizer with an initial learning rate of 0.001. Evolutionary trajectories are bounded at 21 iterations.

For resource-constrained deployment, the authors formulate a **Zero-Cost Proxy Variant** that bypasses full training iterations. The potential of candidate pipelines is evaluated via a single forward-backward pass on a representative mini-batch using a composite health proxy:

$$\mathcal{M}_{\text{zero}} = i_e + u_e - s_v - |\log g + 3|$$

where $i_e$ and $u_e$ represent the effective rank of interaction and user representation matrices respectively (computed as the exponentiated Shannon entropy of normalized singular values), $s_v$ denotes the top-1 singular value spectral share to detect rank collapse, and $g$ is the mean parameter gradient norm measuring initial trainability. Under this configuration, DIAG inspects the individual components of $\mathcal{M}_{\text{zero}}$, while SIM evaluates architectural intent via code summarization, achieving an acceleration of up to $12\times$ with minimal degradation in final recommendation quality.

## Key Experimental Results

### Main Results

Evaluations follow the leave-last-out protocol across three Amazon benchmarks (CDs, Electronics, Office) and MovieLens-1M. Each test interaction is paired with 99 randomly sampled negative items. All evolutionary algorithms are initialized with four seed models: NCF, NGCF, SASRec, and MoRec.

| Dataset | Metric | Seed (SASRec) | AlphaEvolve | DeepEvolve | Self-EvolveRec (Ours) | Relative Gain over Best Baseline |
|---|---|---|---|---|---|---|
| **CDs** | NDCG@5 | 0.3559 | 0.3528 | 0.3610 | **0.3865** | +7.06% |
| | HR@5 | 0.4676 | 0.4623 | 0.4870 | **0.5274** | +8.29% |
| **Electronics** | NDCG@5 | 0.2325 | 0.2063 | 0.2508 | **0.2600** | +3.67% |
| | HR@5 | 0.3208 | 0.2891 | 0.3427 | **0.3591** | +4.79% |
| **Office** | NDCG@5 | 0.1799 | 0.1939 | 0.1816 | **0.2329** | +20.11% |
| | HR@5 | 0.2526 | 0.2750 | 0.2631 | **0.3218** | +17.02% |
| **MovieLens** | NDCG@5 | 0.5667 | 0.5583 | 0.5722 | **0.5765** | +0.75% |
| | HR@5 | 0.7283 | 0.7199 | 0.7344 | **0.7366** | +0.30% |

Self-EvolveRec significantly outperforms NAS baselines (AutoFIS, NASRec, AutoLossGen, DNS-Rec), confirming that open-ended code evolution transcends the expressive limitations of closed operator sets. Furthermore, evaluation in external agentic sandboxes (Agent4Rec and PUB) shows that evolved pipelines achieve superior session exploration depth and overall user satisfaction ratings, proving that improvements are grounded in user experience rather than simulator-specific artifacts.

### Ablation Study

Component contributions evaluated with SASRec as seed under full training on CDs and Electronics:

| Config | CDs (NDCG@5) | CDs (HR@5) | Electronics (NDCG@5) | Electronics (HR@5) | Note |
|---|---|---|---|---|---|
| **(1) Metric only** | 0.3610 | 0.4870 | 0.2508 | 0.3427 | Undirected scalar metric evolution |
| **(2) w/ SIM** | 0.3751 | 0.5102 | 0.2573 | 0.3551 | Qualitative user critique added |
| **(3) w/ DIAG** | 0.3676 | 0.4791 | 0.2515 | 0.3449 | Static quantitative diagnostic probes added |
| **(4) w/ SIM, DIAG** | 0.3789 | 0.5164 | 0.2584 | 0.3566 | Dual feedback without diagnosis tool evolution |
| **(5) w/ DIAG, Co-Evolve** | 0.3727 | 0.5014 | 0.2532 | 0.3520 | Co-evolving DIAG without user feedback |
| **(6) Self-EvolveRec (Full)** | **0.3865** | **0.5274** | **0.2600** | **0.3591** | SIM + Co-evolving DIAG |

### Key Findings

- **User simulation critiques provide greater guidance than standalone static probes**: Adding SIM alone (Row 2) yields a significantly larger performance boost than DIAG alone (Row 3), highlighting that qualitative user perception provides crucial high-level direction that scalar scores and raw geometric probes cannot supply.
- **Diagnostic co-evolution is critical to prevent tool obsolescence**: Comparing static DIAG (Row 4) with co-evolving DIAG (Row 6) confirms that dynamically updating probes alongside model code changes is essential to sustain informative feedback over multi-generation evolution.
- **Robustness under extreme initialization regimes**: When initialized from a completely random recommender, Self-EvolveRec reaches peak performance within 8 to 11 iterations (HR@5 jumping from 0.0525 to 0.5165 on CDs), whereas baselines require 13 to 19 iterations. When initialized with a sophisticated industrial ensemble (NCF+NGCF+SASRec), baseline evolution degrades performance, whereas Self-EvolveRec successfully identifies residual bottlenecks to achieve further gains (CDs HR@5 reaching 0.5409).

## Highlights & Insights

- **Complementary Qualitative and Quantitative Grounding**: SIM captures macro-level user friction (such as over-concentration on dominant genres), while DIAG verifies low-level representation health (such as singular value distributions and ranking margins). This dual perspective prevents virtual user hallucinations from steering code evolution astray.
- **Co-Evolutionary Paradigm for Tooling and Model**: Departing from conventional AutoML setups where evaluation metrics remain immutable, Self-EvolveRec treats evaluation tools as evolutionary artifacts that must adapt in tandem with the target codebase.
- **Practical Zero-Cost Proxy Acceleration**: By formulating $\mathcal{M}_{\text{zero}}$ from effective rank and gradient statistics, the framework achieves an acceleration factor of up to $12\times$, rendering LLM-driven code evolution computationally viable for practical recommendation exploration.

## Limitations & Future Work

- **Disparity between Simulated Personas and Real-world Noise**: Although verified against external simulation benchmarks and validated via Interest Groundedness metrics, synthetic user personas cannot fully substitute for production A/B testing on live traffic.
- **Context Window and Token Consumption in Long Horizons**: Maintaining comprehensive codebase snapshots, execution logs, and historical diagnostic reports across deep evolution trajectories consumes substantial token budgets, requiring careful context summarization strategies.

## Related Work & Insights

- **vs. AlphaEvolve (Novikov et al., 2025)**: AlphaEvolve pioneered codebase-level evolution but relies solely on scalar fitness signals, resulting in exploratory wander and frequent performance drops; Self-EvolveRec incorporates dual directional feedback to maintain a stable, monotonic evolutionary trajectory.
- **vs. DeepEvolve (Liu et al., 2025b)**: DeepEvolve integrates generic literature retrieval; Self-EvolveRec ties retrieval queries directly to specific structural deficiencies uncovered by SIM and DIAG.
- **vs. NASRec / AutoLossGen**: Traditional NAS searches within rigid operator spaces or parameterized loss templates; Self-EvolveRec operates over unrestricted Python code, inventing custom architectures, loss formulations, and sampling routines from scratch.

## Rating

- Novelty: ⭐⭐⭐⭐⭐ Introduces directional semantic feedback to recommender code evolution and pioneers diagnosis-model co-evolution.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across four benchmarks, four seed backbones, extreme initialization settings, external agentic evaluations, and zero-cost variants.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous motivation, coherent technical narrative, and thorough ablation analyses.
- Value: ⭐⭐⭐⭐⭐ Demonstrates an impactful paradigm for autonomous software engineering and automated recommender systems design.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICML 2026\] Can Recommender Systems Teach Themselves? A Recursive Self-Improving Framework with Fidelity Control](../../ICML2026/recommender/can_recommender_systems_teach_themselves_a_recursive_self-improving_framework_wi.md)
- [\[NeurIPS 2026\] Mult-DPO: Multinomial Direct Preference Optimization for Recommender Systems](https://en.papernotes.org/NeurIPS2026/recommender/mult_dpo_multinomial_direct_preference_optimization_for_recommender_systems/)
- [\[NeurIPS 2026\] Is Your LLM-as-a-Recommender Agent Trustable? LLMs’ Recommendation is Easily Hacked by Biases (Preferences)](is_your_llm_as_a_recommender_agent_trustable_llms_recommendation_is_easily_hacke.md)
- [\[ICLR 2026\] Token-Efficient Item Representation via Images for LLM Recommender Systems](../../ICLR2026/recommender/token-efficient_item_representation_via_images_for_llm_recommender_systems.md)
- [\[ICLR 2026\] Continual Low-Rank Adapters for LLM-based Generative Recommender Systems](../../ICLR2026/recommender/continual_low-rank_adapters_for_llm-based_generative_recommender_systems.md)

</div>

<!-- RELATED:END -->
