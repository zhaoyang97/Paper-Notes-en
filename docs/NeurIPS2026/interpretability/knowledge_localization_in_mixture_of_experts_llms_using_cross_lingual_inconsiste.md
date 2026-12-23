---
title: >-
  [Paper Note] Knowledge Localization in Mixture-of-Experts LLMs Using Cross-Lingual Inconsistency
description: >-
  [NeurIPS 2026][Interpretability][Mixture-of-Experts (MoE)] By turning the natural cross-lingual inconsistency of LLMs into a contrastive diagnostic tool, the proposed XICI framework isolates factual knowledge experts via statistical routing analysis, disabling over 40% of factual recall capabilities while ablating only ~0.3% of experts.
tags:
  - "NeurIPS 2026"
  - "Interpretability"
  - "Mixture-of-Experts (MoE)"
  - "Knowledge Localization"
  - "Cross-Lingual Inconsistency"
  - "Causal Ablation"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/interpretability/knowledge_localization_in_mixture_of_experts_llms_using_cross_lingual_inconsiste/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/interpretability/knowledge_localization_in_mixture_of_experts_llms_using_cross_lingual_inconsiste/) for clean math rendering, diagrams, and cross-venue search.

# Knowledge Localization in Mixture-of-Experts LLMs Using Cross-Lingual Inconsistency

**Conference**: NeurIPS 2026  
**arXiv**: [2603.17102](https://arxiv.org/abs/2603.17102)  
**Area**: Interpretability  
**Keywords**: Mixture-of-Experts (MoE), Knowledge Localization, Cross-Lingual Inconsistency, Interpretability, Causal Ablation  
**Web**: [https://en.papernotes.org/NeurIPS2026/interpretability/knowledge_localization_in_mixture_of_experts_llms_using_cross_lingual_inconsiste/](https://en.papernotes.org/NeurIPS2026/interpretability/knowledge_localization_in_mixture_of_experts_llms_using_cross_lingual_inconsiste/)  

## TL;DR
By turning the natural cross-lingual inconsistency of LLMs into a contrastive diagnostic tool, the proposed XICI framework isolates factual knowledge experts via statistical routing analysis, disabling over 40% of factual recall capabilities while ablating only ~0.3% of experts.

## Background & Motivation
As frontier large language models rapidly transition from dense architectures to sparse Mixture-of-Experts (MoE) models, mechanistic interpretability approaches face unprecedented hurdles. Classical localization paradigms developed for dense models, such as neuron-level reverse-engineering, integrated gradients, and causal tracing, rely on continuous, differentiable hidden activations. In MoEs, each decoder layer selectively activates only a few discrete experts per token, dispersing factual knowledge across vast, redundant parameters and rendering conventional circuit analysis largely ineffective.

Simultaneously, multilingual language models exhibit persistent cross-lingual inconsistency: when queried about the exact same fact in different languages, a model often succeeds in one language while failing in another. Prior research in multilingual NLP typically viewed this discrepancy as an undesirable capability gap to be patched. However, from an interpretability perspective, this behavioral variance offers an ideal, unperturbed contrastive signal. Unlike artificial perturbations or synthetic corruptions that can introduce unnatural distributional shift, semantically equivalent prompts across languages naturally evoke paired "successful" and "failed" forward computation graphs.

Instead of sidestepping cross-lingual performance variation, this work harnesses it as a non-invasive instrument to probe internal routing behavior. **Core idea: exploit naturally occurring cross-lingual inconsistency across semantically equivalent queries to form positive and negative activation buckets, isolating knowledge-critical experts in MoE models through nonparametric rank tests and debiased routing differentials.**

## Method

### Overall Architecture
The proposed XICI (Cross-lingual Inconsistency for Contrastive Identification) framework operates in two principal phases. First, the model is queried with semantically parallel factual questions across diverse languages to collect per-token routing probabilities across all layers into success and failure buckets. Second, the collected routing signals undergo layer exclusion, generalist blacklisting, and language debiasing, followed by a nonparametric Mann-Whitney U test and magnitude thresholding to identify the most salient knowledge experts, which are subsequently validated via causal ablation.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multilingual Factual Query Input<br/>Semantically equivalent short-answer QA"] --> B["Routing Data Collection<br/>Forward hooks capture per-token gating probabilities"]
    B --> C["Generalist Filtering & Language Debiasing<br/>Layer exclusion / high-frequency blacklist / subtract language mean"]
    C --> D["Mann-Whitney U Statistical Testing<br/>Rank-sum contrast between correct and incorrect groups"]
    D --> E["Magnitude Thresholding & Ranking<br/>Median gap filter + combined ranking cap at Top-25"]
    E --> F["Causal Ablation Validation<br/>Replace router logits with layer minimum to mute target experts"]
```

### Key Designs

**1. Routing Data Collection and Sequence-Level Aggregation: Eliminating Token-Level Noise**

MoE routing layers compute logits $\bm{z}$ over $E$ available experts and route tokens to the top-$k$ experts via a model-specific gating function. Rather than inspecting unnormalized logits $\bm{z}$, XICI uses actual normalized routing weights:
$$G(\bm{z})_{\varepsilon} = \begin{cases} \frac{f(\bm{z})_{\varepsilon}}{\sum_{j \in \text{top-}k} f(\bm{z})_j}, & \text{if } \varepsilon \in \text{top-}k \\ 0, & \text{otherwise} \end{cases}$$
where GLM-4.5-Air uses an element-wise Sigmoid operator $f(\bm{z}) = \sigma(\bm{z})$ and Qwen3-30B-A3B uses a Softmax operator. To smooth high-frequency token-level jitter across the prompt and generated response, XICI computes the sequence-level average of $G(\bm{z})$ over all $L_i$ tokens, yielding a clean attribution vector $\bm{p}_i^{(\text{lang}, l)} \in [0, 1]^E$ representing expert engagement for question $i$.

**2. Generalist Expert Filtering and Language Debiasing: Isolating Task-Irrelevant Confounders**

To prevent selecting experts that govern generic task formatting, low-level tokenization, or language-specific syntax, XICI implements three complementary filtering stages. First, it excludes shallow and deep layers (the first and last 6 layers in Qwen3-30B-A3B; the first 5 and last 5 in GLM-4.5-Air), as earlier layers handle surface-level syntactic processing while top layers manage output styling, whereas factual semantic knowledge concentrates in intermediate layers. Second, it compiles an empirical blacklist of generalist experts: any expert ranking in the top 1% of highest weights across more than 5% of the dataset is removed (amounting to ~5% of all experts). Third, it subtracts the dataset-wide mean expert weight for that specific language to eliminate language-specific routing bias:
$$\Delta_i^{(\text{lang}, l)} := \bm{p}_i^{(\text{lang}, l)} - \frac{1}{N}\sum_{j=1}^{N} \bm{p}_j^{(\text{lang}, l)}$$

**3. Nonparametric MWU Testing and Multiple Comparison Control: Robust Identification**

For a factual question $i$, languages are partitioned into a correct subset $C_i$ and an incorrect subset $W_i$. For each expert $\varepsilon$ in candidate layer $l$, XICI tests whether the debiased activations $\{\Delta_i^{(\text{lang}, l)}(\varepsilon) \mid \text{lang} \in C_i\}$ are stochastically larger than $\{\Delta_i^{(\text{lang}, l)}(\varepsilon) \mid \text{lang} \in W_i\}$ using a one-tailed Mann-Whitney U rank-sum test at significance $p \le 0.05$. To guard against false discoveries across thousands of candidate experts, two further controls are enforced: the median difference between $C_i$ and $W_i$ must exceed a magnitude threshold $\tau$ (0.01 for GLM, 0.005 for Qwen3), and passing experts are ranked by a joint score of U-statistic and median gap, capping the final selection at 25 experts per question.

**4. Distribution-Preserving Causal Ablation: Verifying Functional Necessity**

To assess whether identified experts are functionally indispensable for retrieving the targeted fact, XICI conducts causal ablation during inference. In the forward pass of the MoE block, the router logit for an identified expert $z(\varepsilon)$ is clamped to the minimum logit of that layer $\min_{\varepsilon'} z(\varepsilon')$. Because top-$k$ probabilities are renormalized, this clamping effectively suppresses the target expert to zero weight while allowing remaining experts to re-balance naturally without corrupting hidden state scale. All identified experts for a given question (~0.3% of total model experts) are simultaneously disabled, and the model is re-queried across all languages.

## Key Experimental Results

### Main Results
Experiments were conducted on GLM-4.5-Air (45 MoE layers, 5,760 routed experts) and Qwen3-30B-A3B-Instruct-2507 (48 MoE layers, 6,144 experts) across three multilingual benchmarks: ECLeKTic (12 languages), MultiLoKo (31 languages), and Global MMLU Prehistory (42 languages). Metrics include Ablation Success Rate (% of previously correct question-language pairs that turn incorrect), Spurious Gain Rate (% turning from incorrect to correct), and Rate Difference (Ablation Success minus Spurious Gain).

| Model | Method / Configuration | Questions Evaluated | Avg. Identified Experts | Ablation Success Rate | Spurious Gain Rate | Rate Difference (RD) | Questions Completely Disabled |
|-------|------------------------|----------------------|-------------------------|-----------------------|--------------------|----------------------|--------------------------------|
| GLM-4.5-Air | **XICI (Ours)** | 381 | 20.4 | **48.0%** | 3.9% | **44.1%** | 69 (18.1%) |
| GLM-4.5-Air | Random Question-Shuffling | 381 | 20.4 | 7.3% | 3.8% | 3.5% | - |
| GLM-4.5-Air | Random Expert Set (Same Size) | 381 | 20.4 | 5.0% | 3.9% | 1.1% | - |
| Qwen3-30B-A3B | **XICI (Ours)** | 325 | 16.7 | **35.5%** | 3.4% | **32.0%** | 38 (11.7%) |
| Qwen3-30B-A3B | Random Question-Shuffling | 325 | 16.7 | 7.4% | 3.7% | 3.6% | - |
| Qwen3-30B-A3B | Random Expert Set (Same Size) | 325 | 16.7 | 4.4% | 3.2% | 1.2% | - |

### Ablation Study: Multilingual vs. Monolingual English Paraphrases
To verify whether cross-lingual diversity is essential compared to surface-level prompt variation in a single language, the authors compared multilingual queries (X-ling, 31 languages) against 10 Gemini-3-Pro-generated English paraphrases (Eng, 11 variants total) on MultiLoKo.

| Model | Variant Source | Variants per Q | Inconsistent Questions | Questions w/ Identified Experts | Avg. Experts per Q | Ablation Success Rate | Rate Difference (RD) | Fully Disabled Questions |
|-------|----------------|----------------|------------------------|---------------------------------|--------------------|-----------------------|----------------------|--------------------------|
| GLM-4.5-Air | English Paraphrases (Eng) | 11 | 76 | 47 | 9.7 | 34.5% | 32.2% | 23 |
| GLM-4.5-Air | Multilingual (X-ling) | 31 | 158 | 125 | 15.2 | **50.1%** | **45.9%** | 28 |
| Qwen3-30B-A3B | English Paraphrases (Eng) | 11 | 125 | 56 | 9.4 | 18.2% | 15.9% | 9 |
| Qwen3-30B-A3B | Multilingual (X-ling) | 31 | 139 | 102 | 9.1 | **34.5%** | **31.6%** | 10 |

### Key Findings
- **High Disruption via Minimal Parameter Intervention**: Deactivating approximately 16 to 21 experts (~0.3% of total parameters) induces an Ablation Success Rate of 35.5% to 48.0%, rendering models completely unable to answer the question in any language for 11.7% to 18.1% of queries.
- **Strict Specificity to Factual Knowledge**: Ablating experts identified for question $A$ during inference on question $B$ (question-shuffling baseline) drops disruption to 7.3%–7.4%, which is within statistical margin of random expert deactivation, demonstrating that localized experts are question-specific rather than general reasoning modules.
- **Superiority of Cross-Lingual Over Paraphrase Variance**: Single-language paraphrases show lower behavioral variance due to high syntactic overlap, yielding fewer inconsistent queries and lower statistical power during rank tests, which results in substantially lower ablation impact.
- **Layer Distribution Patterns**: Knowledge experts in GLM-4.5-Air tend to cluster in late-intermediate layers (Layers 26–40), whereas Qwen3-30B-A3B distributes knowledge across three distinct layer clusters throughout the network.

## Highlights & Insights
- **Turning Multilingual Weakness into Diagnostic Utility**: Instead of treating cross-lingual inconsistency as an alignment defect, the paper ingeniously utilizes it as a non-invasive, perturbation-free contrastive signal to pinpoint functional knowledge components.
- **Scalable Forward-Only MoE Interpretability**: By analyzing routing probabilities from standard forward passes without computing gradients or performing exhaustive combinatorial ablations, XICI provides a practical interpretability pipeline for massive 30B+ MoE models.
- **Empirical Evidence of MoE Redundancy and Bottlenecks**: The non-zero spurious gain rate (3%–5%) confirms that MoEs maintain redundant alternative retrieval routes, yet the high ablation drop shows that specific bottleneck experts remain crucial for factual execution.

## Limitations & Future Work
- **Strict Dependency on Inconsistency**: For universally known facts where the model succeeds across all languages, or obscure facts where it uniformly fails, XICI cannot assemble positive and negative contrastive partitions.
- **Functional Necessity vs. Storage Sufficiency**: Causal ablation verifies that selected experts are necessary for factual recall, but does not prove whether knowledge is explicitly stored in those weights or if they act as intermediate feature transformations; forcing their activation does not restore recall in failing languages.
- **Noise in Reasoning / Thinking Models**: Models that generate extended chain-of-thought traces produce high routing variability across long token sequences, diluting the static routing signal and requiring future token-selection refinements.

## Related Work & Insights
- **vs. ROME / PMET**: Classical causal tracing methods inject Gaussian noise into token embeddings and trace activations via gradients in dense MLP layers, which scales poorly and breaks down in discrete, sparse MoE routing; XICI operates at the modular expert abstraction level using natural cross-lingual variation.
- **vs. Ablation-Based MoE Attribution (e.g., Li et al., 2025)**: Earlier MoE localization approaches relied on combinatorial deactivation to find sensitive experts, incurring massive search costs; XICI isolates candidates using forward-only statistical testing and reserves ablation solely for causal validation.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering perspective that leverages cross-lingual inconsistency as a natural contrastive instrument for MoE knowledge localization.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous validation across two distinct 30B MoE architectures, three multilingual datasets, and carefully structured random baselines.
- Writing Quality: ⭐⭐⭐⭐⭐ Well-structured, mathematically explicit regarding router formulations, and transparent about architectural nuances.
- Value: ⭐⭐⭐⭐⭐ Offers an essential, scalable methodology for interpreting modular sub-components in frontier open-weight MoE architectures.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Understanding Cross-Layer Contributions to Mixture-of-Experts Routing in LLMs](../../ICLR2026/interpretability/understanding_cross-layer_contributions_to_mixture-of-experts_routing_in_llms.md)
- [\[NeurIPS 2026\] Eliciting Secret Knowledge from Language Models](eliciting_secret_knowledge_from_language_models.md)
- [\[ECCV 2026\] Weight-Space Mixture-of-Experts for Implicit Neural Representation Classification](https://en.papernotes.org/ECCV2026/interpretability/weight-space_mixture-of-experts_for_implicit_neural_representation_classificatio/)
- [\[CVPR 2026\] ERMoE: Eigen-Reparameterized Mixture-of-Experts for Stable Routing and Interpretable Specialization](../../CVPR2026/interpretability/ermoe_eigen-reparameterized_mixture-of-experts_for_stable_routing.md)
- [\[ICML 2026\] The Expert Strikes Back: Interpreting Mixture-of-Experts Language Models at Expert Level](../../ICML2026/interpretability/the_expert_strikes_back_interpreting_mixture-of-experts_language_models_at_exper.md)

</div>

<!-- RELATED:END -->
