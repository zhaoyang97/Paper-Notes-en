---
title: >-
  [Paper Note] How to make the most of your masked language model for protein engineering
description: >-
  [NeurIPS 2026][Computational Biology][Protein Engineering] A sequence-centric stochastic beam search exploiting masked-marginal pseudo-perplexity approximations for multi-objective guided antibody design with extensive in vitro validation.
tags:
  - Computational Biology
  - Computational Biology
  - Protein Engineering
  - Masked Language Model
  - Stochastic Beam Search
date: 2026-10-27
content_hash: c3fe103b138f2c81
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/computational_biology/how_to_make_the_most_of_your_masked_language_model_for_protein_engineering/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/computational_biology/how_to_make_the_most_of_your_masked_language_model_for_protein_engineering/) for clean math rendering, diagrams, and cross-venue search.

# How to make the most of your masked language model for protein engineering

**Conference**: NeurIPS 2026  
**arXiv**: [2603.10302](https://arxiv.org/abs/2603.10302)  
**OpenReview**: [https://openreview.net/forum?id=b0V2pP79ls](https://openreview.net/forum?id=b0V2pP79ls)  
**Area**: Computational Biology  
**Keywords**: Protein Engineering, Masked Language Model, Stochastic Beam Search, Antibody Optimization, Multi-Objective Optimization  
**Web**: [https://en.papernotes.org/NeurIPS2026/computational_biology/how_to_make_the_most_of_your_masked_language_model_for_protein_engineering/](https://en.papernotes.org/NeurIPS2026/computational_biology/how_to_make_the_most_of_your_masked_language_model_for_protein_engineering/)  

## TL;DR
This paper introduces a sequence-centric stochastic beam search for masked protein language models that leverages fast masked-marginal approximations to evaluate 1-edit sequence neighborhoods, enabling derivative-free multi-objective guidance and achieving a 100% in vitro therapeutic antibody campaign success rate.

## Background & Motivation
Antibodies represent the most clinically successful class of biologic therapeutics, yet developing viable therapeutic leads remains a formidable challenge. Initial candidate sequences derived from animal immunization, in vitro display libraries, or de novo computational design typically require substantial iterative optimization to refine target binding affinity, expression yield, thermostability, and developability profiles. Because the combinatorial space of amino acid mutations is overwhelmingly vast while wet-lab experimental screening capacity is strictly constrained to hundreds of sequences per round, utilizing machine learning and generative protein language models to prioritize mutations has become essential. Due to the lack of causal directionality in biosequences and the necessity of preserving arbitrary structural frameworks, masked language models (MLMs) have become the default foundation models for protein sequence modeling.

However, existing generation algorithms for protein MLMs have adhered almost exclusively to a mutation-centric paradigm, such as iterative denoising or Gibbs-like sampling. These methods iteratively select positions and sample residues based on local conditional distributions, committing irreversibly to individual substitutions without assessing whole-sequence coherence. Consequently, they frequently generate locally appealing but globally dysfunctional sequences with compromised biophysical properties. Furthermore, real-world therapeutic campaigns necessitate multi-objective guidance incorporating external oracles (e.g., binding affinity regressors) or non-differentiable developability filters (e.g., OASis immunogenicity percentiles, isoelectric points) that require complete, unmasked sequences as input. Mutation-centric sampling cannot naturally handle such full-sequence evaluations without crude product-of-experts assumptions or intractable Monte Carlo approximations.

This work breaks away from the dominant mutation-centric formulation by recasting MLM-guided generation as a sequence-centric search problem. **The core idea is to leverage the masked-marginal approximation to evaluate the pseudo-log-likelihood (PLL) of an entire 1-edit sequence neighborhood at virtually zero marginal cost, enabling stochastic beam search with gradient-free multi-objective scalarization and establishing the first rigorous in vitro benchmark across antibody therapeutics campaigns.**

## Method

### Overall Architecture
The input to the pipeline consists of an initial seed antibody sequence $\bm{x}$, user-defined mutation constraints (such as a maximum edit budget $E$ and mutable region masks covering specific complementarity-determining regions), and optional external scoring oracles; the output is a diverse batch of optimized mutant sequences situated on the multi-objective Pareto frontier. The framework proceeds through template pseudo-log-likelihood computation, instantaneous 1-edit neighborhood marginal approximation, Gumbel-perturbed beam pruning, and multi-objective scalarization guidance.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Antibody seed sequence & constraints<br/>Specified edit budget E and region mask"] --> B["Stage 1: Template single-mask forward pass<br/>Compute exact conditional matrix A & template PLL"]
    B --> C["Stage 2: 1-edit neighborhood marginal approximation<br/>Estimate PLL of 20L candidate variants at O(L^3) cost"]
    C --> D["Stage 3: Gradient-free multi-objective scalarization<br/>Incorporate non-differentiable scores via Z-score scaling"]
    D --> E["Stage 4: Stochastic beam search sampling<br/>Perturb scores with Gumbel noise & advance beam frontier"]
    E --> F["Output: Prioritized therapeutic antibody candidates<br/>Exported for in vitro synthesis and binding assays"]
```

### Key Designs

**1. Masked-Marginal Approximation: Instantaneous 1-Edit Neighborhood PLL Evaluation**

Mutation-centric sampling methods require $\mathcal{O}(EL^3)$ operations per generated sequence, compounding to $\mathcal{O}(NEL^3)$ for $N$ distinct candidates. The authors recognize that while computing the exact pseudo-log-likelihood (PLL) for an arbitrary sequence requires $L$ masked forward passes, evaluating the template sequence $\bm{x}$ yields a conditional probability matrix $\bm{A}$ where $\bm{A}_{i,:} = \text{softmax}_\tau(\tilde{\bm{Y}}^{(i)}_{i,:})$. Remarkably, the PLL of every single-substitution neighbor $\bm{x}'$ differing from $\bm{x}$ at position $k$ can be accurately approximated using this matrix without additional forward passes.

Specifically, the masked-marginal approximation scores neighbor $\bm{x}'$ by combining the exact conditional probability at the mutated position $k$ with the template's conditional probabilities at all other positions $i \neq k$:
$$PLL_{\text{wt}}(\bm{x}'; \tau) = \sum_{i=1}^{L} \log \bm{A}_{i, \text{index}(x'_i)}$$
Because positions $i \neq k$ match the template, all $20L$ single-substitution neighbors in the 1-edit neighborhood are scored simultaneously from the $L$ forward passes of the template. When advancing the search frontier, newly selected candidates serve as templates for the subsequent depth and their exact conditional matrices are recomputed, completely preventing approximation errors from compounding across search steps.

**2. Gumbel-Perturbed Stochastic Beam Search: Balancing Likelihood and Sequence Diversity**

Standard deterministic beam search risks severe sequence mode collapse, yielding highly redundant candidate batches unsuitable for experimental screening libraries. To introduce controlled diversity while retaining sequence quality, the authors adapt Stochastic Beam Search (SBS). Independent Gumbel noise $g \sim \text{Gumbel}(0, 1)$ is added to the log-likelihood scores of candidate variants prior to beam ranking.

Under this formulation, sorting perturbed scores is equivalent to sampling without replacement proportional to model likelihoods. The softmax temperature $\tau$ scales the model likelihood term relative to the Gumbel perturbations: lower values enforce strict fidelity to MLM evolutionary priors, whereas higher values promote exploratory diversity. By maintaining a beam of width $B$ at each edit depth, the algorithm enables promising mutations to be preserved globally while allowing locally attractive yet globally dysfunctional branches to die out.

**3. Smooth Tchebycheff Scalarization: Black-Box Gradient-Free Multi-Objective Guidance**

Therapeutic antibody optimization demands simultaneous satisfaction of multiple competing criteria, including target binding affinity, humanness (OASis percentile), isoelectric point (pI), and expression yield. Because candidate sequences evaluated in this framework are fully realized rather than partially masked, arbitrary black-box and non-differentiable predictors can be incorporated directly.

To overcome the inability of Pareto non-dominated sorting (NDS) to express preference weights across objectives, the authors employ smooth Tchebycheff scalarization (STS). Candidate objectives, including perturbed pseudo-perplexity and external oracle predictions, are first standardized into Z-scores $\tilde{f}_i$ computed across all beam candidates at the current edit depth. The scalarized score is then formulated using objective-specific weights $c_i$:
$$\text{Score}(\bm{x}') = \log \sum_{i} \exp(c_i \tilde{f}_i)$$
This formulation rewards candidates that make balanced progress across all evaluation axes and penalizes catastrophic degradation along any single metric, guiding search trajectories reliably toward the desired Pareto frontier.

### Loss & Training
The proposed sampling and guidance framework operates entirely at inference time and requires no parameter fine-tuning or retraining of the underlying protein language models. The empirical evaluations incorporate general protein foundation models (ESM2-650M, AMPLIFY), antibody-specific language models (AbLang2, Sapiens, pIgGen, CloneLM), and structure-conditioned inverse folding models (ProteinMPNN, AbMPNN). For supervised guidance, the authors trained: (1) a 1D-CNN binding classifier based on the Mason architecture trained on experimental CDR-H3 panning data; and (2) an ensemble of five CARP/Bytenet convolutional networks trained on 729 internal experimental antibody measurements, achieving a mean test AUROC of 0.9342 for predicting simultaneous expression and binding success.

## Key Experimental Results

### Main Results
The methodology was validated across two major experimental setups: (1) an in silico benchmark on Trastuzumab VH CDR-H3 diversification evaluated against a high-accuracy CNN binding oracle (test AUROC 0.995); and (2) an in vitro head-to-head campaign on a novel FAb therapeutic lead, where 289 physical antibody variants designed across 14 computational configurations were synthesized via cell-free protein synthesis (CFPS) and screened for binding kinetics via bio-layer interferometry (BLI).

| Experimental Benchmark | Model & Sampler Configuration | Binding Probability / Success Rate | Diversity / Developability Metric | Comparative Performance |
|---|---|---|---|---|
| Trastuzumab CDR-H3 ($E=6$, In Silico ESM2) | Denoising Sampling | 0.43 (mean $p(\text{binder})$) | Broad sequence spread | Mutation-centric baseline |
| Trastuzumab CDR-H3 ($E=6$, In Silico ESM2) | Gibbs Sampling | 0.44 (mean $p(\text{binder})$) | Broad sequence spread | Mutation-centric baseline |
| Trastuzumab CDR-H3 ($E=6$, In Silico ESM2) | **Ours: Beam (Unguided)** | **0.95** (mean $p(\text{binder})$) | Enriched in binding region | **+0.51 over Gibbs** |
| Trastuzumab CDR-H3 ($E=6$, In Silico ESM2) | **Ours: Beam + STS (Multi-Obj)** | **0.98** (mean $p(\text{binder})$) | Pareto-optimal frontier | Optimized humanness & affinity |
| FAb Campaign (In Vitro 14-Method Panel) | Sapiens (Gibbs) | 0.24 (in vitro QC success) | - | Weak baseline |
| FAb Campaign (In Vitro 14-Method Panel) | ESM2-650M (Gibbs) | 0.43 (in vitro QC success) | - | Moderate performance |
| FAb Campaign (In Vitro 14-Method Panel) | **ESM2-650M (Ours: Beam)** | **0.71** (in vitro QC success) | Preserves inter-seed diversity | **Substantial gain over Gibbs** |
| FAb Campaign (In Vitro 14-Method Panel) | AbLang2 (Gibbs) | 0.52 (in vitro QC success) | - | Standard baseline |
| FAb Campaign (In Vitro 14-Method Panel) | **AbLang2 (Ours: Beam)** | **0.67** (in vitro QC success) | - | Solid unguided uplift |
| FAb Campaign (In Vitro 14-Method Panel) | **AbLang2 + STS Guided Beam** | **1.00 (100% QC success)** | Reduced yield variance | **Perfect experimental validation** |

### Ablation Study
The authors conducted comprehensive ablations assessing the fidelity of the masked-marginal PLL approximation, the impact of multi-objective guidance paradigms, and search hyperparameters.

| Configuration / Ablation Setting | Approx vs. True PLL Spearman Corr. | In Vitro / Predicted Success Rate | Note |
|---|---|---|---|
| ESM2-650M (Trastuzumab 1-edit neighborhood) | 0.940 (pure) / 0.727 (+Gumbel) | - | Confirms near-exact correlation of approximation |
| AbLang2 (Trastuzumab 1-edit neighborhood) | 0.869 (pure) / 0.729 (+Gumbel) | - | Marginal approximation remains highly faithful |
| AbLang2 (Unguided Beam Search) | - | 0.67 | Unsupervised foundation model baseline |
| AbLang2 + Supervised Post-Ranking | - | 0.86 | Significant uplift from supervised scoring |
| AbLang2 + NDS Multi-Objective Guidance | - | 0.95 | Non-dominated sorting guides generation effectively |
| **AbLang2 + STS Multi-Objective Guidance** | - | **1.00** | Smooth Tchebycheff guidance achieves 100% success |

### Key Findings
- **Sampling algorithms exert a critical impact on wet-lab success**: Holding the underlying language model constant (e.g., ESM2-650M or AbLang2), simply replacing mutation-centric Gibbs sampling with the proposed stochastic beam search produced absolute improvements of 15% to 28% in in vitro synthesis and binding success rates.
- **Sequence-centric search averts pathological sequence divergence**: Under mutation-centric sampling (denoising and Gibbs), accumulation of mutations rapidly degrades predicted binding probability to ~43% at six edits; in contrast, unguided beam search maintains binding probabilities above 95% by retaining globally coherent trajectories.
- **Smooth Tchebycheff scalarization outperforms Pareto sorting**: In multi-objective guidance, weighted STS outperformed non-dominated sorting (NDS) by driving simultaneous improvements across binding affinity and expression yield, achieving a 100% experimental success rate and eliminating non-binding outliers.
- **General protein foundation models demonstrate superior antibody design utility**: ESM2-650M, trained solely on diverse evolutionary protein sequences without antibody specialization, matched or exceeded specialized antibody models (such as AbLang2) in unguided success rates and produced variants with high humanness and favorable developability metrics.

## Highlights & Insights
- **Reframing sequence generation into full-sequence evaluation**: By exploiting the mathematical convenience of the masked-marginal approximation, the authors evaluate an entire 1-edit neighborhood's pseudo-perplexity during standard template forward passes, turning a prohibitive $\mathcal{O}(L^4)$ exact search into an efficient $\mathcal{O}(L^3)$ routine.
- **Direct empirical validation in therapeutic drug campaigns**: Rather than stopping at computational oracles or synthetic benchmarks, the study synthesized 289 physical antibody variants and validated their biophysical properties using cell-free expression and BLI kinetics assays.
- **Uncovering germline memorization artifacts in antibody LMs**: The investigation revealed that AbLang2 exhibits severe pseudo-perplexity degradation on unmutated common ancestor (UCA) germline frameworks due to memorized sequence patterns creating artificial landscape cliffs, whereas the masked-marginal approximation effectively mitigates these non-biological anomalies.

## Limitations & Future Work
- **Scope of wet-lab validation**: Although an in vitro evaluation of 289 therapeutic variants is extensive for computational biology literature, the wet-lab experiments were executed within a single therapeutic campaign using one parental lead candidate; broader generalizability across diverse epitopes and non-antibody scaffolds remains to be explored.
- **Intra-seed sequence diversity trade-off**: Stochastic beam search exhibits lower intra-seed diversity compared to unconstrained Gibbs random walks, as candidates from a single seed converge toward high-likelihood mutational motifs; multi-seed parallelization is recommended in practical deployment.
- **Future directions**: Potential extensions include incorporating full-atom structural energy functions into the multi-objective guidance framework and coupling the search loop with active learning for multi-round Bayesian sequence optimization.

## Related Work & Insights
- **vs Denoising Sampling (Hoogeboom et al., 2021; Hayes et al., 2025)**: Autoregressive discrete unmasking incurs heavy $\mathcal{O}(EL^3)$ computational costs per sequence and locks in early mutation choices irreversibly; the proposed beam search amortizes evaluations across entire neighborhoods and avoids globally incoherent local optima.
- **vs Gibbs Sampling (Johnson et al., 2021)**: Gibbs sampling performs unguided random walks that frequently drift into biophysically unviable sequence space and cannot integrate clean full-sequence scoring functions; stochastic beam search provides structured exploration with plug-and-play multi-objective scalarization.
- **vs PoE and MCTS Guidance (Raghu et al., 2025; Tang et al., 2025)**: Prior guidance methods either require restrictive product-of-experts factorizations over masked sequences or computationally expensive Monte Carlo tree search; the proposed framework handles arbitrary black-box, non-differentiable oracles directly.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Elegantly adapts masked-marginal pseudo-perplexity approximations to formulate gradient-free stochastic beam search for protein engineering.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive combination of rigorous in silico oracle benchmarking and 289 physical wet-lab in vitro therapeutic antibody assays.
- Writing Quality: ⭐⭐⭐⭐⭐ Highly articulate presentation of computational complexity, mathematical formulations, and biochemical mechanisms.
- Value: ⭐⭐⭐⭐⭐ Provides an immediately actionable, highly effective sampling and guidance paradigm for computational antibody and protein design.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Interpreting Latent Protein Language Model Features with Geometric Annotations](https://en.papernotes.org/NeurIPS2026/computational_biology/interpreting_latent_protein_language_model_features_with_geometric_annotations/)
- [\[ICML 2026\] TadA-Bench: A Million-Variant Benchmark for Future-Round Discovery Toward Agentic Protein Engineering](../../ICML2026/computational_biology/tada-bench_a_million-variant_benchmark_for_future-round_discovery_toward_agentic.md)
- [\[ICLR 2026\] ProTDyn: A Foundation Protein Language Model for Thermodynamics and Dynamics Generation](../../ICLR2026/computational_biology/protdyn_a_foundation_protein_language_model_for_thermodynamics_and_dynamics_gene.md)
- [\[ICLR 2026\] Reverse Distillation: Consistently Scaling Protein Language Model Representations](../../ICLR2026/computational_biology/reverse_distillation_consistently_scaling_protein_language_model_representations.md)
- [\[ICML 2026\] Protein Language Model Embeddings Improve Generalization of Implicit Transfer Operators](../../ICML2026/computational_biology/protein_language_model_embeddings_improve_generalization_of_implicit_transfer_op.md)

</div>

<!-- RELATED:END -->
