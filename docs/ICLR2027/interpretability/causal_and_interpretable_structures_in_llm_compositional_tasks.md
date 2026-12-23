---
title: >-
  [Paper Note] Causal and Interpretable Structures in LLM Compositional Tasks
description: >-
  [ICLR 2027][Interpretability][Functional ANOVA] Decomposes LLM residual-stream activations into orthogonal interaction ensembles, uncovering a layerwise causal handoff from inferred pairwise offsets to three-way answers that transfers across cyclic domains.
tags:
  - ICLR 2027
  - Interpretability
  - Functional ANOVA
  - Mechanistic Interpretability
  - Activation Steering
date: 2026-12-19
content_hash: 7ef81cf0429dba6e
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/interpretability/causal_and_interpretable_structures_in_llm_compositional_tasks/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/interpretability/causal_and_interpretable_structures_in_llm_compositional_tasks/) for clean math rendering, diagrams, and cross-venue search.

# Causal and Interpretable Structures in LLM Compositional Tasks

**Conference**: ICLR 2027  
**arXiv**: [2609.35970](https://arxiv.org/abs/2609.35970)  
**Area**: Interpretability  
**Keywords**: Mechanistic Interpretability, Functional ANOVA, Compositional Relational Representations, Causal Intervention, Activation Steering  
**Web**: [https://en.papernotes.org/ICLR2027/interpretability/causal_and_interpretable_structures_in_llm_compositional_tasks/](https://en.papernotes.org/ICLR2027/interpretability/causal_and_interpretable_structures_in_llm_compositional_tasks/)  

## TL;DR
Using exact functional ANOVA decomposition on residual-stream activations across four LLM families and four cyclic domains, this paper uncovers a consistent layerwise progression—from a causally active pairwise relation representation ($\gamma = B - A$) in middle layers to a three-way answer representation ($D = C + \gamma$) in later layers—and shows that retaining only the three-way interaction improves accuracy while relational representations transfer across domains.

## Background & Motivation
Large language models routinely solve tasks whose answers depend not only on individual input tokens, but on implicit relationships among them. In a prompt such as *"Hi John, the conference is scheduled between January 13 and March 13. This is the same time as between May 13 and"*, predicting the next token requires inferring an unstated offset $\gamma = B - A \pmod{12}$ from $A$ (January) and $B$ (March), and then composing it with $C$ (May) to obtain $D = C + \gamma \pmod{12}$. While prior interpretability work has mapped low-dimensional manifolds of individual cyclic concepts and analyzed arithmetic circuits given explicit offsets, it remains unclear how transformers represent and transform joint relational dependencies when the relation itself must be inferred from multiple independently varying tokens.

Two methodological obstacles stand in the way: superposition of variance sources and the gap between geometric structure and causal function. At the final token position, variations due to the prompt template mean, individual entities $A, B, C$, and their pairwise or three-way combinations are all superposed inside a single residual-stream vector, obscuring pure relational signals. Moreover, finding geometrically organized or linearly decodable structure in hidden states does not establish that the model actually relies on that structure to produce its next-token prediction.

To resolve both issues cleanly, the authors design controlled compositional prompts over cyclic concepts (months, hours, weekdays, musical notes) and apply an exact orthogonal decomposition to isolate each order of token dependence before probing its causal role. **Core idea: apply functional ANOVA to split last-token residual-stream activations into additive and interaction ensembles ($H_{AB}, H_{BC}, H_{CA}, H_{ABC}$), quantify their geometry via Fourier mode and energy fractions, and verify through ablation, replacement, steering, and Procrustes cross-domain transfer that LLMs execute compositional tasks via a middle-layer $H_{AB}$ to late-layer $H_{ABC}$ causal handoff.**

## Method

### Overall Architecture
The analysis follows a four-stage representation-level pipeline: isolate joint token dependencies, quantify their geometric organization and strength across depth, test causal necessity and sufficiency, and evaluate directional steering plus cross-domain transfer. For each cyclic vocabulary $\mathcal{X}$ ($N=12$ for months and hours; $N=7$ for weekdays and musical notes), $(A,B,C)$ varies independently across $\mathcal{X}^3$ under 10 randomly sampled prompt replicates $r$ (varying `name`, `noun`, `dates`/`datesDouble`, or `day` with matched token widths). Residual-stream activations $\Phi_\ell^r$ at the final token after every transformer block are then decomposed and analyzed layer by layer.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    IN["Cyclic Compositional Prompt Ensemble<br/>(A, B, C) ∈ X³ across 10 replicates"] --> S1["Functional ANOVA Ensemble Decomposition<br/>Separate mean, additive terms, H_AB / H_BC / H_CA / H_ABC"]
    S1 --> S2["Fourier Mode & Energy Fraction Analysis<br/>Quantify γ / D organization and relative magnitude"]
    S2 --> S3["Layerwise Causal Intervention & Handoff<br/>Ablation, replacement, and downstream recomputation"]
    S3 --> S4["Relational Steering & Procrustes Transfer<br/>Shift predictions along γ / D and align cross-domain subspaces"]
    S4 --> OUT["Middle-layer H_AB → Late-layer H_ABC mechanism"]
```

### Key Designs

**1. Functional ANOVA Ensemble Decomposition: Exact Orthogonal Separation of Joint Dependencies**

Because single-token manifolds dominate raw residual-stream variance, inspecting $\bm{\phi}^r(A,B,C)$ directly conflates individual concept geometry with relational computation. The paper uses the exact functional ANOVA identity to decompose every activation into the ensemble mean, three first-order additive terms, three pairwise interaction terms, and one three-way interaction term:

$$\bm{\phi}^r(A,B,C) = \bm{\mu}^r + \bm{h}_A^r + \bm{h}_B^r + \bm{h}_C^r + \bm{h}_{AB}^r + \bm{h}_{BC}^r + \bm{h}_{CA}^r + \bm{h}_{ABC}^r$$

Each term is computed by marginalizing over complementary variables—for instance, $\bm{h}_{AB}^r = \mathbb{E}_C(\bm{\phi}^r) - \bm{\mu}^r - \bm{h}_A^r - \bm{h}_B^r$—and $\bm{h}_{ABC}^r$ captures the residual three-way dependence after removing all lower-order effects. Every non-constant component has zero mean with respect to each variable it depends on, making all distinct ensembles strictly pairwise orthogonal under the ensemble-averaged inner product. Crucially, dependence on $\gamma = B - A$ cannot appear below $H_{AB}^r$, and dependence on $D = C + B - A$ cannot appear below $H_{ABC}^r$. Because coincident prompts ($A=B$, $B=C$, or $C=A$) yield much larger interaction norms, the decomposition is computed over all $\mathcal{X}^3$ prompts while main-text metrics exclude coincident cases (with full-ensemble replications verified in the appendices).

**2. Fourier Mode & Energy Fraction Analysis: Jointly Measuring Organization and Strength**

Rather than relying on qualitative PCA projections, the authors exploit the cyclic group structure of $\mathcal{X}$ via a discrete Fourier transform (DFT) of each interaction ensemble. If $\bm{h}_{AB}^r$ depends solely on $\gamma = B - A \pmod{N}$, its DFT vanishes everywhere except on modes satisfying $k_A + k_B \equiv 0 \pmod{N}$; analogously, dependence of $\bm{h}_{ABC}^r$ on $D = C + B - A$ concentrates on $(k_A, k_B, k_C) = (-k, k, k)$. This motivates the mode fraction $m(H_S^r) \in [0, 1]$—proven via Parseval's identity to equal the cluster variance fraction over $\gamma$ or $D$ centroids—paired with the normalized energy fraction $e(H_S^r)$:

$$m(H_{AB}^r) := \frac{\sum_{k_A = -k_B} \|\widehat{\bm{h}}_{k_A k_B}^r\|_2^2}{\sum_{k_A, k_B} \|\widehat{\bm{h}}_{k_A k_B}^r\|_2^2}, \qquad e(H_S^r) := \frac{\mathbb{E}_S(\|\bm{h}_S^r\|_2^2)}{\mathbb{E}_{ABC}(\|\bm{\phi}^r(A,B,C) - \bm{\mu}^r\|_2^2)}$$

Mode fraction alone can be high even when an ensemble has near-zero norm, whereas raw vector norms grow with depth due to the expanding mean $\bm{\mu}^r$. Because orthogonal ANOVA terms sum to the total mean-subtracted variance ($\sum_S e(H_S^r) = 1$), combining mode fraction with energy fraction pinpoints layers where relational structure is both sharply organized and energetically substantial.

**3. Layerwise Causal Intervention & Handoff: Distinguishing Active Circuits from Inert Geometry**

To test whether geometrically organized interaction ensembles actually drive next-token prediction, the authors perform two complementary interventions at the final token of each layer: ensemble ablation ($\widetilde{\bm{\phi}}^r = \bm{\phi}^r - \bm{h}_S^r$) to test necessity, and ensemble replacement ($\widetilde{\bm{\phi}}^r = \bm{\mu}^r + \bm{h}_S^r$) benchmarked against a $\bm{\mu}^r$-only baseline to test sufficiency while accounting for downstream recomputation.

To verify that the late-layer $H_{ABC}^r$ genuinely derives from the middle-layer $H_{AB}^r$, a causal handoff experiment ablates $H_{AB}^r$ at layer 15 of Llama-3.1-8B, lets the model continue normally, and recomputes the ANOVA decomposition at all later layers. Removing $H_{AB}^r$ prevents both the mode-fraction and energy-fraction surge of $H_{ABC}^r$ at layer 18. In stark contrast, although $H_{BC}^r$ and $H_{CA}^r$ are also strongly organized by their pairwise differences, ablating them barely affects accuracy and retaining them fails to sustain performance, establishing them as geometrically structured yet causally inert.

**4. Relational Steering & Procrustes Transfer: Testing Directional Control and Cross-Domain Reuse**

Causal relevance of an entire ensemble does not yet prove that the model uses its $\gamma$- or $D$-indexed geometry. The authors construct cluster-centroid steering vectors $\bar{\bm{h}}_\gamma^r = \mathbb{E}_{AB}[\bm{h}_{AB}^r \mid B-A=\gamma]$ and $\bar{\bm{h}}_D^r = \mathbb{E}_{ABC}[\bm{h}_{ABC}^r \mid C+B-A=D]$ (proven equivalent to difference-of-means steering), inject $\alpha(\bar{\bm{h}}_{S+\delta}^r - \bar{\bm{h}}_S^r)$ into the residual stream, and measure the top-3 logit margin shift $\Delta m_3 = m_3^{\text{steered}} - m_3^{\text{baseline}}$ for the shifted target $D^* = D + \delta$ (corroborated in the appendix by symmetrized pointwise counterfactual steering).

Finally, to test whether inferred relational representations generalize across tasks, the authors transplant $H_{AB}^{(2)}$ from a second cyclic domain (e.g., 12-hour clocks) into domain-1 (months) under ablation, replacement, and cross-domain steering. Because direct transplantation of $H_{ABC}^{(2)}$ is inconsistent across model–domain pairs, they project both ensembles onto their leading $q = N - 1$ right singular vectors on 70% training replicates, solve the orthogonal Procrustes problem $R^*$ to form $Q = V_q^{(2)} R^* (V_q^{(1)})^T$, and evaluate aligned transplantation on the held-out 30% replicates.

### A Worked Example
Consider Llama-3.1-8B on the months prompt *"Hi John, the conference is scheduled between January 13 and March 13. This is the same time as between May 13 and"* ($A=\text{January}$, $B=\text{March}$, $C=\text{May}$, implicit $\gamma=2$, answer $D=\text{July}$). Through layers 14–17 (peaking at layer 15), $H_{AB}^r$ reaches maximum energy fraction and clusters tightly by $\gamma=2$; steering with $\bar{\bm{h}}_{\gamma+4}^r - \bar{\bm{h}}_\gamma^r$ shifts the predicted answer to November, whereas ablating $H_{AB}^r$ at layer 15 suppresses the subsequent emergence of $H_{ABC}^r$ and sharply degrades accuracy. Across layers 17–18, a handoff occurs: $H_{AB}^r$ loses energy and causal influence while $H_{ABC}^r$ surges in both energy and $D$-organization. Beyond layer 17, replacing the entire last-token residual stream with just $\bm{\mu}^r + \bm{h}_{ABC}^r$ removes interfering components and lifts top-3 accuracy above the unmodified model.

## Key Experimental Results

### Main Results
The paper evaluates seven base models (3B–24B) across four model families and four cyclic domains using 10 replicates per setting. Table 1 summarizes baseline top-1 / top-3 accuracies over all prompts including coincident variables (hours are excluded for Qwen, Gemma, and Mistral due to single-digit tokenization; on distinct-variable months prompts in the main text, Llama-3.1-8B achieves $62.2\% \pm 5.1\%$ top-1 and $85.4\% \pm 3.3\%$ top-3 accuracy).

| Model | Metric | Months ($N=12$) | Hours ($N=12$) | Weekdays ($N=7$) | Music ($N=7$) |
|-------|--------|-----------------|----------------|------------------|---------------|
| Llama-3.2-3B | Top-1 / Top-3 | 53.4±2.2% / 72.2±2.8% | 78.5±3.2% / 95.2±1.1% | 78.3±2.5% / 96.8±0.8% | 70.9±0.3% / 91.9±0.5% |
| Llama-3.1-8B | Top-1 / Top-3 | 66.0±3.9% / 84.8±2.6% | 79.9±1.8% / 94.7±1.5% | 78.8±1.1% / 98.6±0.3% | 79.3±0.7% / 90.2±0.4% |
| Qwen-2.5-7B | Top-1 / Top-3 | 62.7±7.0% / 82.5±6.8% | N/A | 75.4±2.4% / 98.7±0.8% | 89.5±0.6% / 99.7±0.2% |
| Qwen-3-8B | Top-1 / Top-3 | 68.5±4.5% / 86.5±2.6% | N/A | 67.5±3.4% / 94.0±1.0% | 84.9±1.7% / 99.5±0.3% |
| Gemma-2-9B | Top-1 / Top-3 | 58.3±5.9% / 78.8±6.2% | N/A | 85.4±2.6% / 98.8±1.7% | 70.7±0.6% / 87.0±0.3% |
| Gemma-3-12B | Top-1 / Top-3 | 66.5±1.8% / 84.1±1.7% | N/A | 85.5±1.4% / 98.3±1.1% | 75.1±1.3% / 94.0±0.8% |
| Mistral-small-24B | Top-1 / Top-3 | 76.7±2.7% / 94.3±1.6% | N/A | 79.5±0.7% / 95.7±0.7% | 76.7±0.7% / 99.1±0.3% |

### Ablation Study
Table 2 consolidates the geometric diagnostics, causal interventions, control templates, and coincident-variable norm checks on Llama-3.1-8B (months domain; random-null mode fractions are $0.09$ for 2nd-order and $0.008$ for 3rd-order; uniform top-3 chance is $25\%$).

| Config / Ensemble | Active Layers & Behavior | Quantitative / Causal Finding |
|-------------------|--------------------------|-------------------------------|
| Ablate $H_{AB}^r$ | Layers 15–17 (largest drop at layer 15) | Sharp top-3 accuracy drop; also suppresses layer-18 emergence of $H_{ABC}^r$ |
| Ablate $H_{ABC}^r$ | Sharp decline after layer 17 | Drops to near chance (25%) when ablated near final layers |
| Ablate $H_{BC}^r$ / $H_{CA}^r$ | All layers (0–31) | Minimal effect on top-3 accuracy despite high mode fraction (causally inert) |
| Retain $\bm{\mu}^r + H_{AB}^r$ | Preserves baseline through layer 17, then drops | Sufficient in middle layers, insufficient once $H_{ABC}^r$ takes over |
| Retain $\bm{\mu}^r + H_{ABC}^r$ | Matches $\bm{\mu}^r$-only before layer 17, surges after | Substantially beats $\bm{\mu}^r$-only and **exceeds unmodified baseline** (>85.4% top-3) |
| Control prompts (Non-cyclic / Off-by-1 / List) | All layers (Appendix E) | Pairwise mode fraction persists in Off-by-1 & List with low energy; $H_{ABC}^r \approx 0$ across all controls |
| Coincident-variable norms (Layer 15, Table 5) | $\gamma=0$ vs. $\gamma \in \{1,\dots,11\}$ | $H_{AB}$ 7.445 vs. 2.307–5.875; $H_{BC}$ 4.343 vs. 0.853–1.921; $H_{CA}$ 6.448 vs. 1.220–3.189 |

### Key Findings
- **Universal two-stage progression**: Every tested model and cyclic domain exhibits the same middle-layer $H_{AB}$ to late-layer $H_{ABC}$ transition in both geometry and causality. Most models switch sharply within 1–2 layers (layers 17–18 in Llama-3.1-8B), whereas Gemma-2-9B and Gemma-3-12B spread the transition across several layers.
- **Interference removal improves accuracy**: Restricting late-layer residual activations to $\bm{\mu}^r + \bm{h}_{ABC}^r$ outperforms the unmodified model, indicating that unused lower-order or auxiliary interaction terms interfere destructively near the output.
- **Geometry does not imply causality**: High pairwise-difference mode fractions appear in $H_{BC}$ and $H_{CA}$—and even in Off-by-1 and List control templates—purely from cyclic token co-occurrence, whereas $D$-organized $H_{ABC}$ requires the relational task structure.
- **Cross-domain transfer and subspace rotation**: Direct transfer of $H_{AB}$ restores performance after ablation (asymmetrically in Llama: hours $\to$ months improves over baseline while months $\to$ hours degrades it). Direct $H_{ABC}$ transfer is inconsistent, but $q=N-1$ orthogonal Procrustes alignment on held-out replicates substantially recovers cross-domain transfer for both ensembles.

## Highlights & Insights
- **Exact, training-free interaction isolation**: Functional ANOVA separates single-entity manifolds from pairwise and three-way relational representations with zero approximation or probe training, and connects cleanly in closed form to DFT mode fractions and difference-of-means steering.
- **Sharp empirical warning against geometry-only interpretability**: Simultaneously observing causally active $H_{AB}$ and causally inert $H_{BC}, H_{CA}$—all geometrically organized by pairwise differences—demonstrates why geometric probes must be paired with causal interventions.
- **Bridge to neuron-level circuits**: Feucht et al. (2026) localized base-10 cyclic-addition MLP neurons at layer 18 of Llama-3.1-8B; this paper pinpoints the exact same layer purely from representation-level ANOVA energy and mode transitions, offering a model-agnostic first stage for circuit discovery.
- **Denoising via causal interaction isolation**: The surprising accuracy gain from discarding all components except $\bm{\mu}^r + \bm{h}_{ABC}^r$ suggests that representation-level filtering can mitigate destructive interference in late transformer layers.

## Limitations & Future Work
- **Exponential prompt scaling**: Computing exact functional ANOVA over $p$ variables requires $\sim |\mathcal{X}|^p$ prompts, limiting direct application to higher-arity compositions or large vocabularies.
- **Controlled cyclic arithmetic scope**: Experiments focus on three variables drawn from a single cyclic domain with a deterministic modular answer; extending to non-cyclic, heterogeneous concepts or open-ended multi-step reasoning remains open.
- **Tokenization constraints and curve-only reporting**: Enforcing uniform token widths excludes the hours domain for Qwen, Gemma, and Mistral, and most intervention results are presented as layerwise curves rather than tabular peak numbers.
- **Future directions**: Approximating ANOVA terms via Monte Carlo / sparse sampling could relax the $|\mathcal{X}|^p$ bottleneck, and pairing ANOVA layer localization with attention-head and MLP circuit tracing could explain how $H_{AB}$ and $C$ are physically combined into $H_{ABC}$ across layers 15–18.

## Related Work & Insights
- **vs Feucht et al. (2026)**: They study cyclic tasks with an explicit offset $\gamma$ and identify MLP neurons implementing base-10 Fourier addition at layer 18 of Llama-3.1-8B; this paper studies implicitly inferred offsets at the representation level across seven models, revealing the middle-to-late causal handoff that converges on the same critical depth.
- **vs Engels et al. (2025) / Kantamneni & Tegmark (2025)**: Prior work established circular/helical manifolds for individual cyclic concepts and trigonometric geometry for direct two-number addition; this paper extends geometric analysis to three-way compositional relations and separates causal relational manifolds from inert co-occurrence structure.
- **vs Rimsky et al. (2024) / Todd et al. (2024)**: Contrastive activation addition and function vectors demonstrated linear steering and cross-context task reuse; this paper proves ANOVA cluster-centroid steering is mathematically equivalent to difference-of-means steering and shows Procrustes subspace alignment unlocks cross-domain transfer of three-way interaction representations.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Introduces exact functional ANOVA to LLM compositional interpretability, uncovering both causally inert geometric structures and accuracy gains from retaining only the three-way interaction.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Spans seven models across four families, four cyclic domains, three control templates, and a complete suite of geometric, ablation, replacement, handoff, steering, and cross-domain alignment tests.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear, disciplined exposition with rigorous mathematical appendices that unify DFT mode fractions, cluster centroids, and difference-of-means steering.
- Value: ⭐⭐⭐⭐☆ Offers a clean, model-agnostic framework for dissecting relational computation in transformers, tempered by the exponential $|\mathcal{X}|^p$ sampling cost and controlled cyclic task setup.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Bilinear autoencoders find interpretable manifolds](bilinear_autoencoders_find_interpretable_manifolds.md)
- [\[ICLR 2027\] Multitask Interactions in Recurrent Dynamics across 100 Cognitive Tasks](multitask_interactions_in_recurrent_dynamics_across_100_cognitive_tasks.md)
- [\[ACL 2026\] Constructing Interpretable Features from Compositional Neuron Groups](../../ACL2026/interpretability/constructing_interpretable_features_from_compositional_neuron_groups.md)
- [\[ICLR 2027\] dattri-LLM: A Unified and Efficient Library for Training Data Attribution at LLM Scale](dattri-llm_a_unified_and_efficient_library_for_training_data_attribution_at_llm_.md)
- [\[ICLR 2027\] LLM Priors and the Direction of Ignorance](llm_priors_and_the_direction_of_ignorance.md)

</div>

<!-- RELATED:END -->
