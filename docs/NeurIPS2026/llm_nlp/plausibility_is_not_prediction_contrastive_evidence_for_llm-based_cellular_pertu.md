---
title: >-
  [Paper Note] Plausibility Is Not Prediction: Contrastive Evidence for LLM-Based Cellular Perturbation Reasoning
description: >-
  [NeurIPS 2026][LLM (Other)][Cellular Perturbation] Reveals that plausibility fails prediction in LLM virtual-cell modeling and introduces CORE to contrast same-gene positive and negative evidence for calibrated perturbation reasoning.
tags:
  - NeurIPS 2026
  - LLM (Other)
  - Cellular Perturbation
  - Large Language Models
  - Contrastive Evidence
date: 2026-10-30
content_hash: 7d6c6e12e75e96a2
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_nlp/plausibility_is_not_prediction_contrastive_evidence_for_llm-based_cellular_pertu/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_nlp/plausibility_is_not_prediction_contrastive_evidence_for_llm-based_cellular_pertu/) for clean math rendering, diagrams, and cross-venue search.

# Plausibility Is Not Prediction: Contrastive Evidence for LLM-Based Cellular Perturbation Reasoning

**Conference**: NeurIPS 2026  
**arXiv**: [2606.01042](https://arxiv.org/abs/2606.01042)  
**OpenReview**: [https://openreview.net/forum?id=TK0wNbf8IH](https://openreview.net/forum?id=TK0wNbf8IH)  
**Area**: LLM (Other)  
**Keywords**: cellular perturbation prediction, large language models, differential expression, contrastive evidence, biomedical knowledge graph  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_nlp/plausibility_is_not_prediction_contrastive_evidence_for_llm-based_cellular_pertu/](https://en.papernotes.org/NeurIPS2026/llm_nlp/plausibility_is_not_prediction_contrastive_evidence_for_llm-based_cellular_pertu/)  

## TL;DR
Reveals that LLM-based virtual-cell models suffer from severe miscalibration and false-positive bias by confusing mechanistic plausibility with empirical prediction, and introduces CORE to organize contrastive same-gene support evidence from a harmonized knowledge graph to restore perturbation-specific discrimination.

## Background & Motivation
Perturbation experiments such as drug treatments and CRISPR genetic screens are foundational for deciphering cellular regulatory mechanisms, yet their high experimental cost and sparse coverage severely constrain comprehensive profiling across all potential interventions. This data scarcity has spurred the development of computational models capable of predicting transcriptional differential expression under unobserved conditions. Recently, an exciting paradigm explores using large language models (LLMs) as "virtual cell" simulators (e.g., VCWorld, SUMMER, CellVerse). By reformulating differential expression prediction as natural-language reasoning grounded in biomedical knowledge, an LLM is prompted to synthesize biological pathways, gene functions, and drug mechanisms to deduce whether a target gene responds to an applied perturbation. Because biological relationships are inherently semantic and relational, LLMs hold the promise of surpassing conventional data-driven black-box models by delivering interpretable, knowledge-driven predictions.

However, biological plausibility is not predictive evidence. Current virtual-cell prompting frameworks evaluate each perturbation–gene pair in strict isolation, instructing the model to judge whether a mechanistic rationale can connect the perturbation to the gene. Because biomedical literature and knowledge graphs abound in indirect stress responses, shared cascades, and disease associations, LLMs can almost always synthesize a plausible causal narrative, misconstruing background biological relatedness as an actual experimental transcriptional change. This fundamental discrepancy leads to three critical failure modes: first, models exhibit systematic overestimation of differential expression, with baseline prompts predicting "yes" on 80% to 92% of queries despite an empirical positive rate of only 29.0%; second, aggregate benchmark metrics are heavily confounded by marginal gene response frequencies, where a naive baseline predicting historical gene response frequencies matches or exceeds complex LLM reasoning; third, when evaluated under per-gene metrics requiring models to rank different perturbations for the exact same target gene, standard LLM reasoning completely collapses to chance level (AUROC ≈ 0.500).

The core tension stems directly from how evidence is curated and presented to the model: evaluating queries in isolation deprives the LLM of contrastive feedback regarding how biologically related perturbations yield diametrically opposed transcriptional outcomes on the very same target gene. **Core idea: reframe perturbation differential expression prediction as an empirical contrastive comparison task by retrieving biologically related support perturbations via a unified biomedical knowledge graph and explicitly organizing their observed outcomes on the target gene into positive and negative evidence sets to anchor calibrated reasoning.**

## Method

### Overall Architecture
CORE (Contrastive Organization of Relational Evidence) replaces isolated plausibility speculation with contrastive same-gene empirical evidence. Given a query triplet $(c, p, g)$—denoting context $c$, perturbation $p$, and target gene $g$ with binary label $y_{p,g} \in \{0, 1\}$—CORE first leverages a newly constructed, harmonized biomedical knowledge graph, ReasonKG, to compute a sparse topological signature and retrieve top-$K$ support perturbations related to $p$. It then extracts the historical empirical labels of these retrieved perturbations specifically on gene $g$, partitioning them into a positive support set $\mathcal{H}^+_{p,g}$ and a negative support set $\mathcal{H}^-_{p,g}$. To resolve support sparsity under limited budgets, CORE integrates gene-anchor smoothing across response-correlated genes. Finally, CORE bifurcates into two complementary pipelines: a deterministic, non-LLM aggregator (CORE-Voting) and a structured prompt reasoning framework (CORE-Reasoning).

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    In["Query Input (c, p, g)<br/>Context·Perturbation·Target Gene"] --> D1["ReasonKG & Perturbation Signatures<br/>Harmonized 5 KGs·Top-K Retrieval"]
    D1 --> D2["Contrastive Same-Gene Evidence Sets<br/>Partition Positive & Negative Outcomes"]
    D2 --> D3["Gene-Anchor Smoothing<br/>Borrow Signal from Response-Similar Genes"]
    D3 --> Branch{"Inference Paradigm"}
    Branch -->|Non-LLM Direct Aggregation| V["CORE-Voting<br/>Convex Combination Contrast Score"]
    Branch -->|Structured Evidence Prompt| D4["Structured Evidence Adjudication<br/>Audit Path Specificity & Arbitrate Conflicts"]
    V --> Out["Calibrated Differential Expression Call"]
    D4 --> Out
```

### Key Designs

**1. ReasonKG and Perturbation Signature Retrieval: Establishing Biological Topology via Harmonized Knowledge Graphs**

Existing biomedical knowledge graphs used in virtual-cell setups suffer from fragmentation and isolated components that lack traversable paths between compounds and genes. To establish reliable biological connectivity, ReasonKG harmonizes five major biomedical databases: VCWorld, PrimeKG, HetioNet, PertKGE, and BioKG. The resulting graph contains 667,920 canonical nodes and 20,292,372 directed edges across 83 relation families. For any perturbation $p$ covered in ReasonKG, CORE extracts a sparse topological feature signature $\phi(p)$ based on shortest-path distance buckets to graph genes and proximity statistics. Given query perturbation $p$ and support candidate $p' \in \mathcal{P}_{\mathrm{sup}}$, biological similarity is calculated via clipped cosine similarity:
$$\mathrm{sim}(p, p') = \max\left(0, \cos(\phi(p), \phi(p'))\right)$$
The top-$K$ most similar support perturbations $\mathcal{R}_k(p)$ are retrieved, and similarity values are mapped to non-negative voting weights using a monotonic power transformation $w(p, p') = \mathrm{sim}(p, p')^\eta$.

**2. Contrastive Same-Gene Evidence Sets: Decoupling Ground-Truth Outcomes on the Target Gene**

Models predict false positives because they fail to contrast differential responses across perturbations for the same target gene. CORE explicitly partitions the retrieved support perturbations according to their observed labels on the target gene $g$:
$$\mathcal{H}^+_{p,g} = \{p' \in \mathcal{R}_k(p) : y_{p',g} = 1\}, \quad \mathcal{H}^-_{p,g} = \{p' \in \mathcal{R}_k(p) : y_{p',g} = 0\}$$
Voting masses are aggregated separately as $V^+_{p,g} = \sum_{p' \in \mathcal{H}^+_{p,g}} w(p, p')$ and $V^-_{p,g} = \sum_{p' \in \mathcal{H}^-_{p,g}} w(p, p')$. The same-gene contrast score is defined as $s_{\mathrm{contrast}}(p, g) = \frac{V^+_{p,g}}{V^+_{p,g} + V^-_{p,g}}$ (falling back to the marginal support gene prior $\hat{\pi}(g)$ when total vote mass is zero). Because gene $g$ remains constant throughout this calculation, the model evaluates comparative perturbation efficacy rather than general gene responsiveness.

**3. Gene-Anchor Smoothing: Mitigating Sparse Support Coverage via Response-Correlated Genes**

In real-world settings with strict support budgets, a specific target gene $g$ may have few observed labels among top-retrieved perturbations. CORE addresses this via gene-anchor smoothing by borrowing evidence from functionally correlated anchor genes. For each gene, a signed response vector across support perturbations is constructed: $r_g(p') = 2y_{p',g} - 1$ if observed, and 0 otherwise. Pairwise gene similarity is computed as clipped cosine similarity $\mathrm{sim}(g, h) = \max(0, \cos(r_g, r_h))$, identifying the top-$H$ response-similar anchor genes $\mathcal{A}_H(g)$. The smoothed anchor score is computed as:
$$s_{\mathrm{anchor}}(p, g) = \frac{\sum_{h \in \mathcal{A}_H(g)} \mathrm{sim}(g, h) s_{\mathrm{contrast}}(p, h)}{\sum_{h \in \mathcal{A}_H(g)} \mathrm{sim}(g, h)}$$
The deterministic CORE-Voting score combines both terms through convex blending: $s_{\text{CORE-Voting}}(p, g) = (1 - \alpha) s_{\mathrm{contrast}}(p, g) + \alpha s_{\mathrm{anchor}}(p, g)$, with $\alpha = 0.5$ in standard configurations.

**4. Structured Evidence Adjudication: Repositioning LLMs as Critical Evidence Arbitrators**

Rather than allowing unconstrained generation of biological narratives, CORE-Reasoning serializes the contrastive evidence into an organized prompt. The structured packet supplies: the marginal gene prior (explicitly flagged as a potential bias to prevent over-reliance), the same-gene contrast score with positive and negative support sets and their respective vote masses, top anchor genes, and compact shortest KG paths between perturbation and gene endpoints (ranked by compactness $1/|\gamma|$, accompanied by explicit instructions that graph proximity alone does not guarantee a positive outcome). The LLM is tasked with critical adjudication: judging whether positive or negative supports share closer biological relevance to the query, verifying whether KG paths represent specific mechanistic actions or broad generic connectivity, resolving conflicting evidence, and delivering a calibrated final verdict.

### Loss & Training
CORE-Voting requires zero gradient updates or parameter training, functioning as a deterministic, non-parametric evidence aggregator. For the minor subset of perturbations lacking direct grounding in ReasonKG, a character $n$-gram TF-IDF fallback mapping smoothly interpolates scores from grounded entities, preventing pipeline failure.
All LLM reasoning experiments are evaluated using SGLang structured execution across GPT-5.4 mini, Qwen3.5 (4B and 9B), Mistral-7B, Llama-3.2-3B, and DeepSeek-R1-7B. On Tahoe100M C32 drug perturbation benchmarks, experiments fix a practical support budget of $k=50, m=200$ (50 support perturbations, 200 observed genes per perturbation) evaluated against 265 held-out test perturbations and 74,642 test pairs. Sampling temperature is minimized to ensure reproducible and deterministic decision paths.

## Key Experimental Results

### Main Results
On Tahoe100M C32 drug perturbations (under budget $k=50, m=200$) and PerturbQA K562 CRISPRi genetic perturbations, CORE variants are compared against specialized single-cell models (STATE, PerturbDiff) and standard virtual-cell LLM baselines (VCWorld, SUMMER).

| Dataset | Model / Method | Overall AUROC | Overall AUPRC | Overall F1 | Per-Gene AUROC | Per-Gene AUPRC | Per-Gene F1 |
|---|---|---|---|---|---|---|---|
| C32 (Drug) | STATE | 0.992 | 0.968 | 0.342 | 0.492 | 0.652 | 0.126 |
| C32 (Drug) | PerturbDiff | 0.987 | 0.953 | 0.416 | 0.511 | 0.678 | 0.159 |
| C32 (Drug) | VCWorld (GPT-5.4 mini) | 0.666 | 0.864 | 0.586 | 0.492 | 0.631 | 0.455 |
| C32 (Drug) | **CORE-Reasoning (GPT-5.4 mini)** | **0.980** | **0.964** | **0.951** | **0.556** | **0.731** | **0.610** |
| C32 (Drug) | **CORE-Voting (Non-LLM)** | **0.989** | **0.970** | **0.963** | **0.574** | **0.713** | **0.614** |
| K562 (CRISPRi) | STATE | 0.629 | 0.394 | 0.254 | 0.504 | 0.572 | 0.437 |
| K562 (CRISPRi) | PerturbDiff | 0.888 | 0.663 | 0.349 | 0.495 | 0.575 | 0.497 |
| K562 (CRISPRi) | SUMMER (Qwen3.5 9B) | 0.511 | 0.147 | 0.168 | 0.485 | 0.426 | 0.017 |
| K562 (CRISPRi) | **CORE-Reasoning (Qwen3.5 9B)** | **0.816** | **0.615** | **0.717** | **0.607** | **0.623** | **0.064** |
| K562 (CRISPRi) | **CORE-Voting (Non-LLM)** | **0.956** | **0.832** | **0.750** | **0.711** | **0.712** | **0.197** |

Across LLM backbones under fixed support budgets on C32:
- **Mistral-7B**: Standard VCWorld prompts predict "yes" on 92.1% of answered queries (true positive rate: 29.0%), yielding an effective AUROC of 0.365 and F1 of 0.331; CORE-Reasoning rectifies the predicted "yes" rate to 26.1%, rocketing effective AUROC to **0.862** and F1 to **0.739**.
- **Qwen3.5-9B**: CORE-Reasoning improves overall AUROC by 26.0% (0.742 $\to$ 0.935), accuracy by 19.8% (0.773 $\to$ 0.926), F1 by 28.6% (0.703 $\to$ 0.904), and per-gene AUROC from 0.465 to 0.545 over standard prompting.

### Ablation Study
By sweeping support perturbations $k$ and measured genes per perturbation $m$ on Tahoe100M C32, the ablation isolates the impact of marginal gene response frequency (Gene-prior Voting) versus contrastive support evidence (CORE-Voting):

| Support Budget $(k, m)$ | Method | Overall AUROC | Overall AUPRC | Per-Gene AUROC | Per-Gene AUPRC | Empirical Analysis |
|---|---|---|---|---|---|---|
| $k=2, m=40$ | Gene-prior Voting | 0.583 | 0.396 | 0.500 | 0.652 | Low overall metrics under extreme data scarcity |
| $k=2, m=40$ | CORE-Voting | 0.581 | 0.413 | 0.483 | 0.653 | Insufficient same-gene support evidence |
| $k=20, m=200$ | Gene-prior Voting | 0.980 | 0.948 | 0.500 | 0.652 | Marginal frequency rapidly inflates aggregate metrics |
| $k=20, m=200$ | CORE-Voting | 0.977 | 0.949 | 0.536 | 0.678 | Contrastive signal breaks through per-gene chance level |
| $k=50, m=200$ | Gene-prior Voting | 0.989 | 0.969 | 0.500 | 0.652 | Aggregate metrics saturate; per-gene remains pure chance |
| $k=50, m=200$ | CORE-Voting | 0.989 | 0.970 | 0.574 | 0.713 | Substantial gain in per-gene ranking accuracy |
| Full-Support | Gene-prior Voting | 0.994 | 0.978 | 0.500 | 0.652 | Proves aggregate saturation is a gene-frequency shortcut |
| Full-Support | CORE-Voting | 0.993 | 0.978 | 0.627 | 0.724 | Per-gene AUROC climbs decisively to 0.627 |

### Key Findings
- **Gene response prior severely inflates aggregate benchmarks**: Evaluating purely on historical gene response frequency (Gene-prior Voting) achieves an aggregate AUROC of 0.994 under full support while remaining strictly chance-level (0.500) per-gene, exposing a major evaluation confound in virtual-cell research.
- **Isolated prompting triggers severe positive bias**: Free-form reasoning in VCWorld and SUMMER prompts biases models toward hallucinating positive differential expression whenever loose biological pathways exist, pushing positive predictions up to 92.1%; CORE contrastive grounding pulls this back to the true 26%–30% distribution.
- **Deterministic evidence aggregation is a formidable baseline**: CORE-Voting matches or exceeds multiple LLM configurations on both per-gene and aggregate metrics without any prompting overhead, proving that proper contrastive evidence structuring provides the primary predictive leverage.

## Highlights & Insights
- **Diagnosing the "Plausibility Trap" in LLM Science**: Decisively demonstrates that an LLM's ability to weave an articulate, biologically sound narrative does not translate to genuine predictive power on downstream empirical measurements.
- **Establishing the Macro-Per-Gene Evaluation Standard**: Formalizes the within-gene ranking metric for cellular perturbations, stripping away the global gene-frequency shortcut and forcing models to discriminate between different interventions on the same target.
- **A General Blueprint for Counterfactual In-Context Evidence**: Structuring prompt context to include both positive confirmations and negative counter-examples on the same entity offers a powerful template for curtailing hallucinations in knowledge-grounded AI for science.

## Limitations & Future Work
- **Binary Classification Formulation**: Focuses on qualitative binary differential expression, leaving quantitative fold-change magnitudes, time-course dynamics, dose dependencies, and single-cell expression heterogeneity unmodeled.
- **Dependence on Knowledge Graph Coverage**: Performance diminishes when novel synthetic compounds or unannotated non-coding RNAs lack informative node grounding in ReasonKG, necessitating lexical fallbacks.
- **Future Directions**: Extending the contrastive evidence paradigm to continuous multi-gene expression profile prediction and unifying relational contrastive evidence with generative diffusion models.

## Related Work & Insights
- **vs Single-Cell Perturbation Baselines (STATE, PerturbDiff)**: While STATE and PerturbDiff target high-dimensional distribution fitting and expression reconstruction, their per-gene perturbation ranking performance remains near chance level (~0.50 AUROC on K562); CORE specifically excels at distinguishing perturbation-specific effects.
- **vs Virtual-Cell LLM Prompting (VCWorld, SUMMER, CellVerse)**: Prior virtual-cell methods query models on isolated pairs, generating high rates of false positives; CORE grounds generation within explicit positive and negative empirical evidence sets for the same target gene.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates a rigorous empirical critique of LLM virtual cells and introduces an elegant contrastive evidence organization scheme.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 5 cellular contexts, both drug and CRISPRi perturbations, support budget sweeps, and diverse LLM architectures.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally articulate and structured, offering crisp diagnostic experiments and compelling narrative clarity.
- Value: ⭐⭐⭐⭐⭐ Delivers an essential reality check and actionable methodology for the intersection of LLM reasoning and computational biology.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] More is Not More: What Matters for Diversity in LLM Opinions](https://en.papernotes.org/NeurIPS2026/llm_nlp/more_is_not_more_what_matters_for_diversity_in_llm_opinions/)
- [\[NeurIPS 2026\] MemReward: Graph-Based Experience Memory for LLM Reward Prediction with Limited Labels](https://en.papernotes.org/NeurIPS2026/llm_nlp/memreward_graph_based_experience_memory_for_llm_reward_prediction_with_limi/)
- [\[ACL 2025\] Leveraging Human Production-Interpretation Asymmetries to Test LLM Cognitive Plausibility](../../ACL2025/llm_nlp/leveraging_human_production-interpretation_asymmetries_to_test_llm_cognitive_pla.md)
- [\[NeurIPS 2026\] Unlocking LLM Creativity in Science through Analogical Reasoning](unlocking_llm_creativity_in_science_through_analogical.md)
- [\[NeurIPS 2026\] TUBE: Tangent Upper Bound on Evidence for Discrete Diffusion Language Models](https://en.papernotes.org/NeurIPS2026/llm_nlp/tube_tangent_upper_bound_on_evidence_for_discrete_diffu/)

</div>

<!-- RELATED:END -->
