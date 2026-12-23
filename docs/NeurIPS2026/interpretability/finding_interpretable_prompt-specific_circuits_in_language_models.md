---
date: 2026-10-28
content_hash: c53f036beba3ad2c
description: '[NeurIPS 2026][Interpretability][Mechanistic Interpretability] This
  paper introduces ACC++, a circuit-tracing method that extracts compact, interpretable
  per-prompt circuits in a single forward pass without activation patching or surrogate
  models, by formulating attention-causal communication over post-Softmax integrated
  gradients and unified bilinear QK representations.'
tags:
- NeurIPS 2026
- Interpretability
- Mechanistic Interpretability
- Attention-Causal Communication
- Prompt-Specific Circuits
- Indirect Object Identification
- Singular Value Decomposition
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/interpretability/finding_interpretable_prompt-specific_circuits_in_language_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/interpretability/finding_interpretable_prompt-specific_circuits_in_language_models/) for clean math rendering, diagrams, and cross-venue search.

# Finding Interpretable Prompt-Specific Circuits in Language Models

**Conference**: NeurIPS 2026  
**arXiv**: [2602.13483](https://arxiv.org/abs/2602.13483)  
**Area**: Interpretability  
**Keywords**: Mechanistic Interpretability, Attention-Causal Communication, Prompt-Specific Circuits, Indirect Object Identification, Singular Value Decomposition  
**Web**: [https://en.papernotes.org/NeurIPS2026/interpretability/finding_interpretable_prompt-specific_circuits_in_language_models/](https://en.papernotes.org/NeurIPS2026/interpretability/finding_interpretable_prompt-specific_circuits_in_language_models/)  

## TL;DR
This paper introduces ACC++, a circuit-tracing method that extracts compact, interpretable per-prompt circuits in a single forward pass without activation patching or surrogate models, by formulating attention-causal communication over post-Softmax integrated gradients and unified bilinear QK representations.

## Background & Motivation
Understanding the internal circuits that language models use to solve tasks remains a central challenge in mechanistic interpretability. Traditional circuit discovery approaches, including activation patching, ACDC, Edge Pruning (EP), and Edge Attribution Patching (EAP), have laid critical foundations for identifying computational subgraphs. However, these techniques rely heavily on counterfactual intervention datasets, hundreds of model forward passes, or learned surrogate models such as cross-layer transcoders and sparse autoencoders (SAEs). Consequently, these methods are computationally expensive, struggle to scale to prompt-level fine-grained analyses, and fundamentally explain which components are connected without revealing why an attention head attends to a specific source token or what precise semantic signals are transmitted across low-dimensional attention subspaces.

The initial formulation of Attention-Causal Communication (ACC) demonstrated that attention heads communicate via low-dimensional subspaces aligned with the singular vectors of their query-key (QK) interaction matrices. Nevertheless, prior ACC suffered from critical theoretical and practical shortcomings: first, it identified upstream components and communication subspaces independently, yielding high-dimensional signal representations that resisted natural language interpretation; second, it relied on a linear surrogate for attention scores, failing to account for the competitive normalization across candidate source positions under non-linear Softmax and thus introducing numerous spurious edges and components into the resulting circuits. Furthermore, disparate architectural implementations across modern LLMs—such as attention biases in GPT-2 and Rotary Position Embeddings (RoPE) in Gemma-2 and Pythia—fragmented SVD-based QK analysis across multiple position-dependent matrices.

This paper addresses these limitations by pairing upstream components directly with individual singular directions and grounding causal attribution strictly within the true post-Softmax attention distribution. **Core idea: ACC++ refines attention-causal communication into a counterfactual greedy removal search guided by post-Softmax Integrated Gradients and unifies heterogeneous architectures via folded bilinear QK forms, extracting 50% to 90% smaller per-prompt circuits whose communication signals achieve near-SAE natural language interpretability.**

## Method

### Overall Architecture
ACC++ identifies the causal upstream signals driving a single attention firing $(d, s)$ in a target attention head $(\ell, a)$ across four coordinated stages: (1) formulating a unified bilinear QK matrix by algebraically absorbing model-specific bias and RoPE operators into input token representations; (2) decomposing the residual stream into rank-1 candidate signals formed by the Cartesian product of upstream component outputs and QK singular directions; (3) attributing the causal impact of each candidate directly to post-Softmax attention probabilities via Integrated Gradients to penalize non-competitive score increases; and (4) greedily pruning top-attribution candidates until the target attention weight drops below an adaptive threshold $\tau(d)$. By recursively applying this procedure from output logit directions upstream, ACC++ constructs a directed graph whose nodes are components and whose edges represent interpretable communication signals.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Tokens and Layer Residual Decomposition"] --> B["Unified Bilinear QK Formulation<br/>Fold Bias and RoPE into Token Operators"]
    B --> C["Precise Signal Candidate Generation<br/>Component Outputs × Singular Vectors"]
    C --> D["Non-linear Softmax Attribution via Integrated Gradients<br/>Explicit Modeling of Source Position Competition"]
    D --> E["Greedy Counterfactual Circuit Extraction<br/>Iterative Pruning until Attention Drops Below Threshold"]
    E --> F["Compact and Interpretable Per-Prompt Circuit Graph"]
```

### Key Designs

**1. Unified Bilinear QK Formulation: folding bias and RoPE rotations into token space**
Architectural heterogeneity across transformers poses severe obstacles to singular value decomposition of attention: models like GPT-2 incorporate query and key biases, while modern architectures like Gemma-2 and Pythia rely on Rotary Position Embeddings (RoPE), leading prior work to utilize complex homogeneous coordinate representations or position-specific attention matrices $\Omega^{(d-s)}$. ACC++ proves that under the mild empirical assumption that projection weights $W_Q, W_K \in \mathbb{R}^{D \times R}$ possess full column rank (supported by condition numbers well below 1000 across all examined models), the pseudoinverse identities $W_Q^\dagger W_Q = I_R$ and $W_K^\top (W_K^\top)^\dagger = I_R$ allow both bias terms and rotary operators $\mathcal{R}^d, \mathcal{R}^s$ to be folded directly into modified input tokens:
$$A'_{ds} = \left[(\mathbf{x}^{d\top} + \mathbf{c}^{d\top}) M_d\right] \Omega \left[M_s (\mathbf{x}^s + \mathbf{c}^s)\right]$$
where $\Omega = W_Q W_K^\top$ remains a single, fixed, position-independent matrix per attention head, $\mathbf{c}^d = (W_Q^\dagger)^\top \mathbf{b}_Q$ and $\mathbf{c}^s = (W_K^\dagger)^\top \mathbf{b}_K$ represent constant bias-derived shifts, and $M_d = W_Q \mathcal{R}^d W_Q^\dagger$ and $M_s = (W_K^\top)^\dagger \mathcal{R}^{s\top} W_K^\top$ act as rotation operators in residual space. Consequently, only a single SVD computation $\Omega = \sum_{k=1}^R \mathbf{u}_k \sigma_k \mathbf{v}_k^\top$ is required per head, completely unifying QK analysis across disparate architectures.

**2. Precise Signal Candidate Generation: strict decomposition into rank-1 subspace-component pairs**
Prior ACC implementations identified causal subspaces and upstream components separately, resulting in composite, higher-dimensional signals that obscured semantic clarity. ACC++ defines candidate signals strictly as the Cartesian product of upstream component outputs and individual singular directions of $\Omega$. On the destination side, projecting upstream component output $\mathbf{o}_c^d$ onto left singular vector $\mathbf{u}_k$ yields the rank-1 candidate $\mathbf{s}_c^{dk} = \mathbf{u}_k \mathbf{u}_k^\top \mathbf{o}_c^d$; on the source side, projection onto right singular vector $\mathbf{v}_k$ yields $\mathbf{s}_c^{jk} = \mathbf{v}_k \mathbf{v}_k^\top \mathbf{o}_c^j$ for each competing source position $j \le d$. For an attention head with upstream component set $\mathcal{C}(\ell)$ and head rank $R$, this produces exactly $Q = |\mathcal{C}(\ell)| \times R$ discrete candidates. Each candidate induces a vector of pre-Softmax score contributions $\mathbf{c}_i \in \mathbb{R}^d$ whose entries $[\mathbf{c}_i]_j = \mathbf{s}_i^\top \Omega \mathbf{x}^j$ yield an exact linear summation to the unnormalized attention logits: $A'_d = \sum_{i=1}^Q \mathbf{c}_i$.

**3. Non-linear Softmax Attribution via Integrated Gradients: accounting for competitive source normalization**
Attention weights are governed by the non-linear Softmax function $A_{ds} = \exp(A'_{ds}/\sqrt{R}) / \sum_{j \le d} \exp(A'_{dj}/\sqrt{R})$, which couples all attendable source tokens together. An upstream contribution is causal for attention onto source $s$ not merely if it increases $A'_{ds}$ in isolation, but if it increases $A'_{ds}$ relative to competing tokens. Operating on pre-Softmax scores with linear surrogates introduces spurious nodes whose absolute score additions are rendered inconsequential by Softmax saturation or competing shifts. ACC++ defines its attribution objective directly on the post-Softmax scalar output $g(\mathbf{z}) = [\operatorname{Softmax}(\mathbf{z})]_s$ along the straight path $\mathbf{z}(t) = t A'_d$ ($t \in [0, 1]$), deriving an explicit closed-form Integrated Gradients attribution:
$$\operatorname{IG}_i = \int_0^1 p_s(t) \Big( C_{is} - \langle \mathbf{c}_i, \mathbf{p}(t) \rangle \Big) \, dt$$
where $\mathbf{p}(t) = \operatorname{Softmax}(\mathbf{z}(t))$ and the subtraction term $\langle \mathbf{c}_i, \mathbf{p}(t) \rangle = \sum_{j \le d} C_{ij} p_j(t)$ penalizes any candidate that elevates competing source tokens along with the target token, ensuring that only signals providing a competitive edge toward target selection receive high attribution.

**4. Greedy Counterfactual Circuit Extraction: minimal explanation sets under adaptive thresholds**
Equipped with the pre-computed attribution scores $\operatorname{IG}_i$, ACC++ performs a greedy counterfactual search to discover the minimal signal subset required to sustain attention on the chosen token pair. Starting with the full candidate set $S$, the algorithm iteratively identifies and removes the highest-scoring candidate $i^\star = \arg\max_{i \in S} \operatorname{IG}_i$, recomputing the full post-Softmax attention weight $A_{ds}(S)$ until it falls below an adaptive threshold $\tau(d)$. Because row context size $d$ determines default attention density, ACC++ sets $\tau(d) = k/d$ with $k \in [1.5, 2.5]$, motivated by empirical cumulative distribution function (ECDF) knees separating concentrated attention from uniform background distributions. Tracing recurses upstream from the logits, producing a compact circuit of causal components connected by low-rank signals.

**5. Automated Natural Language Interpretation: grounding attention signals in human-understandable concepts**
Because a one-sided signal direction $\mathbf{p} \in \operatorname{Span}\{\mathbf{u}_k\}$ does not specify what key features it matches against in the bilinear form, ACC++ derives the optimal paired source direction $\mathbf{q}^\star = \arg\max_{\|\mathbf{q}\|=1} \mathbf{p}^\top \Omega \mathbf{q} = \frac{\Omega^\top \mathbf{p}}{\|\Omega^\top \mathbf{p}\|}$. Using the scoring function $\operatorname{score}(d,s;\mathbf{p},\mathbf{q}) = \mathbf{x}^{d\top} \mathbf{p} \mathbf{q}^\top \mathbf{x}^s$, the top-40 activating text spans are retrieved from the Pile (NeelNanda/pile-10k) with destination tokens formatted as `<< >>` and source tokens as `[[ ]]`. An instruction-tuned LLM (DeepSeek-R1-Distill-Llama-70B) generates a short natural-language summary of the shared linguistic or structural pattern, which is subsequently evaluated by an independent judge model (Gemma-3-27B-IT) in a fuzzing protocol mixing 20 top-activating and 20 random control spans. Signals exhibiting statistically significant discrimination via Fisher's exact test (FDR $\le 5\%$) are validated as interpretable.

## Key Experimental Results

### Main Results: Circuit Graph Size and Compression
ACC++ was evaluated on Indirect Object Identification (IOI), Gender Pronoun (GP), and Greater-Than (GT) tasks using Gemma-2 2B, GPT-2 Small, and Pythia-160M, comparing circuit node and edge counts against original ACC (Relative Attention solver). Values are reported as mean $\pm$ standard error.

| Task | Model | ACC Nodes | ACC++ Nodes (Ours) | Node Reduction | ACC Edges | ACC++ Edges (Ours) | Edge Compression |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **IOI** | Gemma-2 2B | 688 $\pm$ 12 | **87 $\pm$ 3** | **-87.4%** | 7086 $\pm$ 200 | **215 $\pm$ 11** | **33.0×** |
| **IOI** | GPT-2 Small | 205 $\pm$ 2 | **85 $\pm$ 1** | **-58.5%** | 639 $\pm$ 9 | **154 $\pm$ 3** | **4.1×** |
| **IOI** | Pythia-160M | 123 $\pm$ 2 | **76 $\pm$ 1** | **-38.2%** | 354 $\pm$ 8 | **147 $\pm$ 4** | **2.4×** |
| **GP** | Gemma-2 2B | 121 $\pm$ 20 | **8 $\pm$ 0** | **-93.4%** | 806 $\pm$ 159 | **7 $\pm$ 1** | **115.1×** |
| **GP** | GPT-2 Small | 114 $\pm$ 3 | **27 $\pm$ 1** | **-76.3%** | 263 $\pm$ 10 | **28 $\pm$ 1** | **9.4×** |
| **GP** | Pythia-160M | 63 $\pm$ 3 | **33 $\pm$ 2** | **-47.6%** | 132 $\pm$ 8 | **52 $\pm$ 4** | **2.5×** |
| **GT** | GPT-2 Small | 176 $\pm$ 3 | **45 $\pm$ 1** | **-74.4%** | 594 $\pm$ 12 | **81 $\pm$ 2** | **7.3×** |
| **GT** | Pythia-160M | 78 $\pm$ 4 | **43 $\pm$ 5** | **-44.9%** | 177 $\pm$ 13 | **88 $\pm$ 12** | **2.0×** |

### Automated Signal Interpretability Evaluation
Autointerpretation metrics across signals collected from 100 randomly sampled IOI prompts, benchmarked against Sparse Autoencoder (SAE) features evaluated under the identical fuzzing protocol. Values indicate medians with interquartile ranges (IQR, 25%–75%).

| Metric | SAE Feature Baseline | GPT-2 Small Signals | Pythia-160M Signals | Gemma-2 2B Signals |
| :--- | :---: | :---: | :---: | :---: |
| **Accuracy** | 0.76 (0.67–0.86) | **0.70** (0.60–0.80) | **0.65** (0.53–0.76) | **0.60** (0.53–0.70) |
| **Precision** | — | **0.68** (0.57–0.79) | **0.62** (0.52–0.75) | **0.58** (0.51–0.68) |
| **Recall** | — | **0.85** (0.70–0.95) | **0.85** (0.65–0.95) | **0.80** (0.65–0.90) |
| **Interpretable Ratio (FDR $\le$ 5%)** | — | **63%** (CI: 62–64%) | **50%** (CI: 49–51%) | **31%** (CI: 30–32%) |

### Key Findings
- **Predominance of Rank-1 Signals**: Across all three models and tasks, the vast majority of extracted ACC++ communication channels reside in a single singular direction of $\Omega$, proving that causal attention communication is inherently low-dimensional and monosemantic rather than diffuse.
- **High Behavioral Faithfulness with Negligible Representation Shift**: Ablating ACC++ identified signals induces severe task performance drops in IOI comparable to targeted model interventions, while random signal ablation controls have negligible effects. Crucially, post-ablation residual vectors maintain cosine similarity near 0.99 and norm ratios near 1.0, proving that behavioral failure stems from precise causal interruption rather than broad out-of-distribution vector disruption.
- **Model-Specific Prompt Sensitivity in IOI Circuits**: Hierarchical clustering reveals that GPT-2 circuits split cleanly by high-level role order (ABBA vs. BABA templates), whereas Pythia-160M circuits cluster by surface-level lexical phrasing (connective clauses such as "While..." vs. "Then..."). Signal analysis shows that GPT-2's canonical name-mover head (9, 9) exhibits negative cosine similarity between its incoming signals on ABBA and BABA prompts: in BABA, it attends to the IO token driven by a "second item in a parallel pair" feature, whereas in ABBA it relies on generic structural repetition cues.
- **Multilingual Component Reuse vs. Language-Specific Signals**: In multilingual IOI across English, Spanish, French, and Portuguese, mGPT and Gemma-2 2B reuse identical attention heads and MLPs across languages, but the communication signals routed through them are language-specific. Mean cross-language circuit Jaccard distances correlate strongly with linguistic typological distances from URIEL+, matching syntactic distance ($r = 0.83$) and genetic lineage distance ($r = 0.88$).

## Highlights & Insights
- **Competitive Attribution via Softmax Gradient Coupling**: Defining the Integrated Gradients integral over the full Softmax probability distribution explicitly penalizes components that blindly elevate all tokens, mathematically eliminating false-positive circuit edges.
- **Algebraic Resolution of Architectural Heterogeneity**: Folding position-dependent RoPE rotations and biases into modified input states restores a pure bilinear form $\mathbf{x}^\top \Omega \mathbf{x}$, allowing a single SVD operation per head to serve arbitrary transformer architectures.
- **Disentangling Topological Reuse from Functional Mechanism**: Demonstrating that the identical attention head (9, 9) executes completely opposing signal transformations across prompt variations uncovers a critical blind spot in node-only circuit analysis.

## Limitations & Future Work
- **Heuristic Context-Adaptive Thresholding**: The threshold parameter $\tau(d) = k/d$ relies on empirical distribution knees; establishing an automated, dataset-agnostic calibration rule remains open.
- **Omission of Sub-MLP Causal Pathways**: ACC++ treats MLPs as atomic black-box contributors to the residual stream without tracing how internal MLP neurons transform attention signals.
- **Dependence on LLM Evaluators for Semantic Labeling**: Natural language interpretation quality relies on instruction-tuned LLMs as generators and judges, which may introduce subtle evaluation biases.

## Related Work & Insights
- **vs. ACC [18]**: Prior ACC relied on linear surrogate scores and decoupled component-subspace discovery, yielding noisy, multi-dimensional signals; ACC++ integrates post-Softmax attribution and rank-1 candidate pairs, cutting node count by up to 93% and edge count by up to 115×.
- **vs. Activation Patching & ACDC [12, 61, 57]**: Patching methods require extensive forward-backward intervention loops and manually crafted counterfactual templates; ACC++ recovers faithful causal subgraphs from a single forward pass without replacement models.
- **vs. Sparse Autoencoders (SAEs) [9, 51]**: SAEs require training massive external autoencoders that suffer from feature splitting and activation shrinkage; ACC++ uncovers interpretable features natively embedded within the model's existing weight matrices and attention dynamics.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant mathematical integration of non-linear Softmax Integrated Gradients and unified bilinear QK transformations for circuit discovery.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Broad evaluation spanning three distinct architectures, multiple benchmarks, thousands of automated interpretation evaluations, and typological linguistics.
- Writing Quality: ⭐⭐⭐⭐⭐ Mathematically rigorous, logically coherent, and richly illustrated with compelling qualitative and quantitative case studies.
- Value: ⭐⭐⭐⭐⭐ Establishes a highly efficient, single-forward-pass foundation for scaling mechanistic interpretability to prompt-level and cross-lingual model analysis.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ACL 2026\] Model Internal Sleuthing: Finding Lexical Identity and Inflectional Features in Modern Language Models](../../ACL2026/interpretability/model_internal_sleuthing_finding_lexical_identity_and_inflectional_features_in_m.md)
- [\[ICML 2026\] Query Circuits: Explaining How Language Models Answer User Prompts](../../ICML2026/interpretability/query_circuits_explaining_how_language_models_answer_user_prompts.md)
- [\[ICML 2026\] Certified Circuits: Stability Guarantees for Mechanistic Circuits](../../ICML2026/interpretability/certified_circuits_stability_guarantees_for_mechanistic_circuits.md)
- [\[ACL 2025\] Reasoning Circuits in Language Models: A Mechanistic Interpretation of Syllogistic Inference](../../ACL2025/interpretability/reasoning_circuits_in_language_models_a_mechanistic_interpretation_of_syllogisti.md)
- [\[NeurIPS 2026\] ADAPT: Hybrid Prompt Optimization for LLM Feature Visualization](https://en.papernotes.org/NeurIPS2026/interpretability/adapt_hybrid_prompt_optimization_for_llm_feature_visualization/)

</div>

<!-- RELATED:END -->
