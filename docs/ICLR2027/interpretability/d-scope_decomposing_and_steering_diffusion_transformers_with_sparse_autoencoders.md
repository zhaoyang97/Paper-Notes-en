---
title: >-
  [Paper Note] D-Scope: Decomposing and Steering Diffusion Transformers with Sparse Autoencoders
description: >-
  [ICLR 2027][Interpretability][Sparse Autoencoder] D-Scope indexes DiT SAE features by activation-weighted SigLIP 2 visual centroids for text-driven single-feature steering, recovering up to 86% of Oracle Dense regional target alignment without feature descriptions or target-generation activations.
tags:
  - ICLR 2027
  - Interpretability
  - Sparse Autoencoder
  - Diffusion Transformer
  - Activation Steering
date: 2026-12-19
content_hash: 4795c5897726be3c
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/interpretability/d-scope_decomposing_and_steering_diffusion_transformers_with_sparse_autoencoders/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/interpretability/d-scope_decomposing_and_steering_diffusion_transformers_with_sparse_autoencoders/) for clean math rendering, diagrams, and cross-venue search.

# D-Scope: Decomposing and Steering Diffusion Transformers with Sparse Autoencoders

**Conference**: ICLR 2027  
**arXiv**: [2609.39625](https://arxiv.org/abs/2609.39625)  
**OpenReview**: [https://openreview.net/forum?id=GXJlfZBXPl](https://openreview.net/forum?id=GXJlfZBXPl)  
**Area**: Interpretability  
**Keywords**: sparse autoencoder, diffusion transformer, visual-evidence index, contrastive retrieval, single-feature steering  
**Web**: [https://en.papernotes.org/ICLR2027/interpretability/d-scope_decomposing_and_steering_diffusion_transformers_with_sparse_autoencoders/](https://en.papernotes.org/ICLR2027/interpretability/d-scope_decomposing_and_steering_diffusion_transformers_with_sparse_autoencoders/)  

## TL;DR
D-Scope aggregates the highly activating image patches of each diffusion transformer (DiT) sparse autoencoder (SAE) feature into an activation-weighted SigLIP 2 visual centroid, enabling text queries to retrieve single decoder directions for spatially masked steering without per-feature text annotations or target-generation activations and recovering up to 86% of Oracle Dense regional target-alignment gain across 1,000 fine-grained cases.

## Background & Motivation
Sparse autoencoders (SAEs) decompose dense residual-stream activations in diffusion transformers (DiTs) into sparse dictionaries of interpretable visual features: each feature can be inspected through its activating image patches and intervened on via its decoder direction. Turning these representations into fine-grained local edits—such as changing a dress to red—requires selecting an effective direction from a large dictionary of tens of thousands of features. Prior work relies on two extra-information routes: either annotating every feature with manual or vision-language model (VLM) text descriptions before matching, or comparing paired SAE activations across source and target generation trajectories (as in RIEBench), which requires generating a target image and accessing its internal activations first.

Two tensions make this gap non-trivial. First, DiT residual-stream SAE decoder directions do not live in a shared image-text embedding space, so unlike CLIP-space dictionaries they cannot be matched directly against text embeddings. Second, high reconstruction fidelity (explained variance) during SAE training can still coincide with extensive feature inactivity and sparse visual evidence, while activation-level relevance alone does not guarantee that writing a decoder direction back into the residual stream will steer the target region cleanly without perturbing the background.

D-Scope approaches this through shared visual evidence: the highly activating image patches that explain a feature offline already carry fine-grained visual semantics and can be embedded into a frozen SigLIP 2 image-text space without text annotation or target-image generation. **Core idea: pool each SAE feature's top cross-image activating patches into an activation-weighted SigLIP 2 visual centroid, retrieve a single feature index via direct or contrastive text matching, and map that identity directly to its SAE decoder direction for spatially masked residual-stream steering under fixed generation conditions.**

## Method

### Overall Architecture
D-Scope separates offline dictionary indexing from online query-driven steering into three stages. Offline, an SAE is trained on post-block residual activations of a frozen DiT, and each feature's highest-activating image patches across an offline catalog are pooled with SigLIP 2 into a visual centroid. Online, given a source prompt, initial noise, and a target text query (with an optional reference query), D-Scope matches the text embedding against the visual centroids to select one feature identity and its corresponding decoder direction, then injects the adapted, scale-calibrated direction inside a SAM 3 target mask across every denoising step. An interactive demo is hosted at `https://jiahaozhang-public.github.io/d-scope/`.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Offline Catalog Images + Pretrained DiT SAE"] --> B["Visual-Evidence Collection & Centroid Index<br/>Top-J cross-image patches -> SigLIP 2 centroid"]
    Q["Target Text Query q<br/>(and Reference Query q_base)"] --> C["Direct & Contrastive Cross-Modal Retrieval<br/>Match centroids -> feature ID & decoder direction"]
    B --> C
    S["Source Image I(0) + SAM 3 Target Mask M"] --> D["Spatially Masked Single-Feature Steering<br/>Direction adaptation & calibration -> residual update"]
    C --> D
    D --> E["Steered Output Image<br/>Evaluate regional alignment & locality"]
```

### Key Designs

**1. Visual-Evidence Collection & Centroid Index: Eliminating per-feature text annotations**

Because DiT SAE decoder vectors are not aligned with text embeddings, writing VLM captions for every dictionary atom is expensive and prone to losing fine visual details. Instead, D-Scope runs a frozen DiT offline on 10,000 held-out evaluation prompts, encodes all visual-token post-block residuals at the chosen layer (default layer 14) with the SAE, and retains at most one candidate per feature per image—the spatial token with the largest positive activation. Around that token, a local patch spanning $4\times 4$ visual-token cells (clipped at image borders) is cropped. A feature enters the searchable index $\mathcal{I}$ only if it activates positively in at least $J=64$ distinct catalog images, filtering out rare or dead atoms.

The retained $J$ patches are embedded with the frozen SigLIP 2 So400M/16 image encoder $E_V$ ($384\times 384$ input) and aggregated via activation-weighted pooling into a unit-normalized visual centroid:

$$\mathbf{v}_i = \nu\!\left(\sum_{j=1}^{J} a_{ij}\,\nu\!\left(E_V(P_{ij})\right)\right), \qquad \mathbf{v}_i \leftrightarrow i \leftrightarrow \mathbf{d}_i$$

where $\nu(\mathbf{a})=\mathbf{a}/\|\mathbf{a}\|_2$ and $a_{ij}>0$ is the peak activation of feature $i$ on image $j$. Feature identity $i$ serves as an exact, training-free bridge between the semantic retrieval space ($\mathbf{v}_i$) and the DiT intervention space ($\mathbf{d}_i$), while the $J$ retained patches remain inspectable as a visual feature card.

**2. Direct & Contrastive Cross-Modal Retrieval: Isolating attribute changes from object identity**

A fine-grained edit query such as `"red dress"` names both the object (`"dress"`) and the desired attribute (`"red"`). Matching the full query embedding directly against visual centroids often retrieves object-dominated features (e.g., generic dress geometry) rather than attribute-specific directions.

D-Scope therefore supports both direct retrieval and contrastive retrieval relative to a reference query $q_{\mathrm{base}}$ describing the generic object or competing source attribute. With unit-normalized SigLIP 2 text embeddings $\mathbf{t}(q)=\nu(E_T(q))$, retrieval selects the top cosine match over $\mathcal{I}$:

$$\mathbf{r}_{\mathrm{dir}} = \mathbf{t}(q), \qquad \mathbf{r}_{\mathrm{con}} = \nu\!\left(\mathbf{t}(q) - \mathbf{t}(q_{\mathrm{base}})\right), \qquad i^\star = \arg\max_{i \in \mathcal{I}} \mathbf{r}^\top \mathbf{v}_i$$

In under-specified contexts (where the source prompt leaves the target attribute unmentioned), $q_{\mathrm{base}}$ names the generic object (e.g., `"dress"`); in explicit-conflict contexts (where the source prompt specifies a competing state such as `"closed rose bud"`), $q_{\mathrm{base}}$ names the source state (`"rose bud"`). Subtracting the shared object or source semantics concentrates retrieval on the requested attribute shift without requiring any target image.

**3. Spatially Masked Single-Feature Steering: Controlled residual intervention under fixed generation**

Applying the retrieved decoder atom $\mathbf{d}_{i^\star}$ directly to the DiT residual stream must account for SAE input preprocessing and cross-model norm differences. D-Scope applies a fixed adaptation operator $\mathcal{A}_{\mathcal{T}}$—leaving $\mathbf{d}_{i^\star}$ unchanged for None, Mean center, Geometric median, and RMS settings, while subtracting the channel mean $\bar{d}_i\mathbf{1}$ under LayerNorm—and unit-normalizes it to $\hat{\mathbf{u}}_{i^\star}=\nu(\mathcal{A}_{\mathcal{T}}(\mathbf{d}_{i^\star}))$.

To localize the edit, SAM 3 segments the target object in the unmodified source image $I^{(0)}$ into a binary mask $M$ projected onto the visual-token grid ($M_p=1$ inside the target region, $M_p=0$ outside). Holding the source prompt, initial noise, mask, and sampling settings fixed, D-Scope updates the post-block residual stream at every denoising step $t$:

$$\mathbf{h}'_{t,p} = \mathbf{h}_{t,p} + M_p\,\rho\,R(t)\,\hat{\mathbf{u}}_{i^\star}$$

Here $R(t)$ is the precomputed root-mean-square $\ell_2$ norm of raw residual tokens across 200 unmodified source generations at that layer and step, giving the relative strength hyperparameter $\rho \in \{0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.75, 1.00, 1.50\}$ a consistent scale across dictionaries and generators.

### A Worked Example
Consider steering a source image $I^{(0)}$ toward the query $q=\text{"red dress"}$ (Fig. 2d,f). Under direct retrieval, feature `#14976` ranks first because its activating patches strongly capture the generic `"dress"` object rather than red color. Contrasting `"red dress"` against $q_{\mathrm{base}}=\text{"dress"}$ suppresses object-dominated matches and selects feature `#5824`, whose visual card consistently depicts red garments. SAM 3 then masks the dress region $M$ in $I^{(0)}$, and `#5824`'s adapted unit direction is added to masked visual tokens across denoising steps while sweeping $\rho$. Raising $\rho$ from $0.15$ to $0.30$ yields no further gain in regional target alignment $\Delta_{\mathrm{target}}$ yet nearly doubles outside-region perceptual drift (LPIPS-out), illustrating why target control and locality must be measured separately.

### Loss & Training
The authors train 150 SAEs on post-block residual activations of two frozen one-step DiTs (SANA-Sprint 0.6B and Nitro-1-PixArt 0.6B) across 5 layers (0-indexed layers 2, 8, 14, 20, 26), 3 SAE families (L1, TopK, JumpReLU), and 5 input/initialization settings (None, Mean center, Geometric median, LayerNorm, RMS scaling). All dictionaries use $16\times$ expansion (input width $1{,}152$, dictionary width $18{,}432$) with unit-norm decoder columns enforced after every update.

All families share the mean-squared reconstruction loss $\mathcal{L}_{\mathrm{rec}}=D^{-1}\|\mathbf{x}-\hat{\mathbf{x}}\|_2^2$: L1 applies ReLU activations with a linearly warmed-up $\lambda_u\|\mathbf{z}\|_1$ penalty; TopK keeps the largest $k=64$ positive activations per token plus an AuxK residual loss ($\alpha=1/32$, $k_{\mathrm{aux}}=64$ over features inactive during the preceding 256,000 training tokens); JumpReLU learns per-feature thresholds $\theta_i=\exp(\tau_i)$ optimized with rectangle-kernel straight-through pseudo-derivatives for an $\ell_0$ penalty. Models are trained on 500k ReLAION-COCO prompts (475k / 12.5k / 12.5k train/val/eval) using AdamW (lr $10^{-4}$, weight decay $0.01$, batch size 4,096 tokens, 100k updates), with L1 and JumpReLU sparsity coefficients tuned via 20k-update pilot runs to target validation $\ell_0 \in [64, 100]$.

## Key Experimental Results

### Main Results
On the 1,000-case fine-grained steering benchmark (100 concepts across 5 attribute categories × 10 source contexts split evenly between under-specified and explicit-conflict; 3 generation seeds), all 15 layer-14 SAE configurations are evaluated in three environments: SANA-Sprint (student), Nitro-1-PixArt (student), and the multi-step SANA teacher (reusing SANA-Sprint dictionaries and indices). Metrics are regional SigLIP 2 gain $\Delta\uparrow$ and outside-region AlexNet LPIPS-out$\downarrow$ (both $\times 10^3$), reported at the per-case best-of-sweep strength $\rho^\star$ maximizing $\Delta$ (Table 1 excerpts):

| Method / SAE | Input | SANA Student Direct ($\Delta\uparrow$ / LPIPS$\downarrow$) | SANA Student Contrastive ($\Delta\uparrow$ / LPIPS$\downarrow$) | Nitro Student Direct ($\Delta\uparrow$ / LPIPS$\downarrow$) | Nitro Student Contrastive ($\Delta\uparrow$ / LPIPS$\downarrow$) | SANA Teacher Direct ($\Delta\uparrow$ / LPIPS$\downarrow$) | SANA Teacher Contrastive ($\Delta\uparrow$ / LPIPS$\downarrow$) |
|---|---|---|---|---|---|---|---|
| Oracle Prompt | – | 37.9±1.6 / 392.8±8.6 | 37.9±1.6 / 392.8±8.6 | 36.4±0.8 / 289.6±6.0 | 36.4±0.8 / 289.6±6.0 | 39.3±0.5 / 421.1±10.7 | 39.3±0.5 / 421.1±10.7 |
| Oracle Dense | – | 38.8±0.4 / 147.4±2.5 | 38.8±0.4 / 147.4±2.5 | 29.0±0.4 / 59.5±1.1 | 29.0±0.4 / 59.5±1.1 | 34.8±0.2 / 219.2±7.6 | 34.8±0.2 / 219.2±7.6 |
| L1 | None | 20.9±0.5 / **169.3±2.2** | **31.1±0.5** / 169.9±4.8 | 20.0±0.1 / 58.4±4.4 | **22.6±0.2** / **54.3±2.7** | 18.8±0.5 / **230.8±12.0** | **29.2±0.4** / 248.1±9.1 |
| L1 | Mean center | 26.2±0.7 / **164.3±3.2** | **33.4±0.6** / 165.6±6.1 | 21.5±0.5 / 55.8±3.4 | **21.7±0.1** / **52.0±2.0** | 23.1±0.5 / **224.4±12.7** | **30.0±0.2** / 242.0±6.1 |
| TopK | None | 25.6±0.6 / 167.1±4.0 | **32.1±0.8** / **157.1±3.3** | 16.7±0.1 / 53.6±3.2 | **18.5±0.2** / **47.5±2.6** | 22.4±0.5 / **226.2±8.8** | **28.6±0.4** / 233.9±8.7 |
| TopK | Mean center | 23.0±0.2 / 164.7±4.1 | **31.7±0.1** / **157.3±5.0** | 17.9±0.4 / 55.1±2.5 | **18.5±0.5** / **53.3±1.9** | 20.5±0.4 / **219.9±9.8** | **28.8±0.6** / 234.5±9.3 |
| JumpReLU | None | 17.2±0.6 / 159.8±2.0 | **25.6±0.6** / **157.0±5.8** | 15.4±0.3 / 59.3±2.3 | **17.6±0.2** / **52.3±4.2** | 16.2±0.4 / **221.4±10.6** | **25.0±0.4** / 229.8±9.0 |
| JumpReLU | Mean center | 22.2±0.5 / 155.9±1.8 | **31.1±0.4** / **153.0±4.2** | 16.5±0.2 / 62.4±3.9 | **21.3±0.2** / **56.2±3.5** | 20.9±0.5 / **217.6±10.1** | **29.4±0.4** / 232.2±9.7 |

With contrastive retrieval, the best single-feature dictionaries recover **86%** (33.4 vs. 38.8), **78%** (22.6 vs. 29.0), and **86%** (30.0 vs. 34.8) of Oracle Dense regional target-alignment gain on SANA-Sprint, Nitro-1-PixArt, and the SANA teacher, respectively; averaged across all 15 dictionaries, the ratios remain **79%**, **69%**, and **82%**.

### Ablation Study
Comparing layer-14 SAE families with and without mean-centering bias initialization (Tables 4, 5, and 7) shows how training choices decouple reconstruction explained variance (EV) from dictionary utilization, visual-evidence coverage, and searchable visual index size (out of 18,432 features):

| Model | SAE Family | Input | Input EV | Util. (%) | Cov. (%) | Visual Index Size (%) |
|---|---|---|---|---|---|---|
| SANA-Sprint (L14) | L1 | None | 0.9393 | 19.9 | 16.8 | 3,661 (19.9%) |
| SANA-Sprint (L14) | L1 | Mean center | 0.9456 | 85.7 | 66.3 | 15,754 (85.5%) |
| SANA-Sprint (L14) | TopK | None | 0.9635 | 78.2 | 45.7 | 14,206 (77.1%) |
| SANA-Sprint (L14) | TopK | Mean center | 0.9649 | 99.8 | 75.0 | 18,298 (99.3%) |
| SANA-Sprint (L14) | JumpReLU | None | 0.9668 | 12.3 | 14.7 | 2,255 (12.2%) |
| SANA-Sprint (L14) | JumpReLU | Mean center | 0.9676 | 24.0 | 22.8 | 4,397 (23.9%) |
| Nitro-1-PixArt (L14) | L1 | None | 0.9346 | 8.7 | 8.7 | 1,583 (8.6%) |
| Nitro-1-PixArt (L14) | L1 | Mean center | 0.9271 | 37.8 | 32.6 | 6,983 (37.9%) |
| Nitro-1-PixArt (L14) | TopK | None | 0.9721 | 65.5 | 39.7 | 12,411 (67.3%) |
| Nitro-1-PixArt (L14) | TopK | Mean center | 0.9731 | 95.5 | 52.2 | 18,189 (98.7%) |
| Nitro-1-PixArt (L14) | JumpReLU | None | 0.9606 | 3.6 | 2.2 | 645 (3.5%) |
| Nitro-1-PixArt (L14) | JumpReLU | Mean center | 0.9677 | 9.4 | 7.1 | 1,726 (9.4%) |

Appendices E–G further test the same frozen dictionaries on two additional interfaces. In **single-feature style suppression** across 10 reliably classified UnlearnCanvas styles, subject to non-target style retention (IRA $\ge 90\%$) and object preservation (CRA $\ge 90\%$), SANA-Sprint (TopK None) reaches **53.8%** target suppression (UA) versus 3.5% for mismatched-feature controls, and Nitro-1-PixArt (Mean-centered JumpReLU) reaches **44.0%** UA versus 1.2% for controls. In **single-feature semantic readout** for nudity detection, feature `#4867` selected from the layer-14 mean-centered L1 SANA-Sprint SAE achieves **0.980** AUROC on 118 held-out images (including 40 hard negatives such as swimwear and bare limbs) without training an extra probe, and is consistently selected across pooling sizes $K \in \{4, 16, 64, 256, 1024\}$ (AUROC 0.979–0.980).

### Key Findings
- **High reconstruction fidelity does not imply retrieval readiness**: Across 150 SAEs, explained variance frequently diverges from utilization and evidence coverage. For example, uncentered TopK at Nitro layer 2 reaches 0.9997 raw-space EV while utilizing only 1.5% of features and achieving 0.5% evidence coverage; conversely, layer 26 has lower input-space EV than layer 2 in all 30 matched pairs yet higher utilization in all 30 and equal or higher coverage in 29 of 30.
- **Contrastive retrieval uniformly boosts target control but not locality**: Across all 45 matched dictionary–generator pairs (3 environments × 15 dictionaries), contrastive retrieval outperforms direct retrieval in mean Region SigLIP $\Delta$, lifting averages by **+40%** on SANA-Sprint (21.8→30.6), **+11%** on Nitro-1-PixArt (17.9→19.9), and **+44%** on the SANA teacher (19.8→28.4), with especially large gains on explicit-conflict prompts. Outside-region preservation (LPIPS-out) improves in 14/15 Nitro and 8/15 SANA-Sprint dictionaries, but worsens in all 15 SANA-teacher dictionaries.
- **Centering matters most when the candidate pool is starved, yet bigger indices do not guarantee stronger steering**: Mean or geometric-median centering expands L1 and JumpReLU visual indices by 1.8–4.4× and raises mean target alignment in 22 of 24 matched comparisons. Uncentered TopK already indexes over 12,000 features, so further expansion does not consistently improve steering. While the three weakest steering configs in every setting are the three smallest indices (JumpReLU None/LayerNorm/RMS), among the remaining 12 dictionaries index size correlates negatively with $\Delta_{\mathrm{target}}$ on Nitro (Spearman $-0.76$ to $-0.48$).
- **Attribute-difficulty hierarchy and student-to-teacher transfer**: Color and texture/pattern are substantially easier to steer with a single SAE direction than local state or geometry (e.g., closed umbrella to open umbrella). Student-trained SANA-Sprint dictionaries transfer directly to the multi-step SANA teacher with up to 86% relative alignment gain, though at a higher outside-region LPIPS cost.

## Highlights & Insights
- **Zero-overhead identity bridge between visual evidence and residual steering**: Rather than training joint vision-language SAEs or generating per-feature text captions, D-Scope indexes features via activation-weighted SigLIP 2 patch centroids and maps directly through $\mathbf{v}_i \leftrightarrow i \leftrightarrow \mathbf{d}_i$, keeping every retrieved direction auditable via its top-activating evidence card.
- **Clean separation of dictionary proxies from causal intervention behavior**: By systematically decoupling EV, utilization, DINOv3 visual coherence, evidence coverage, regional target gain, and LPIPS-out across 150 SAEs, the paper exposes why activation-side relevance differs from write-side locality and distills actionable training defaults (Table 2: centered TopK for inspection, mean-centered L1 for steering).
- **Transferable contrastive query formulation**: Subtracting a generic-object or source-state text embedding ($\nu(\mathbf{t}(q)-\mathbf{t}(q_{\mathrm{base}}))$) is backbone-agnostic and can be readily adapted to video diffusion models, multimodal vision encoders, or audio generators for attribute-disentangled sparse feature retrieval.

## Limitations & Future Work
- **Shared SigLIP 2 backbone for retrieval, scoring, and best-of-sweep selection**: As noted in Appendix D.1, main benchmark metrics use per-case best-of-sweep strength selection where retrieval, Region SigLIP $\Delta$, and $\rho^\star$ selection all rely on SigLIP 2; reported numbers therefore represent single-feature sweep upper bounds rather than automatic inference-time strength prediction, motivating independent perceptual/human evaluation and automatic strength estimators.
- **Single-feature capacity ceiling on geometry and complete suppression**: Complex local state/geometry edits and certain artistic styles (e.g., Neon Lines, Red Blue Ink) remain difficult to edit or suppress completely with a single decoder atom without leaking outside the mask. Composing small sets of retrieved features, incorporating write-side locality scoring, or intervening across multiple layers and timesteps are natural extensions.
- **Dependence on offline catalog frequency and SAM 3 segmentation**: Rare or long-tail concepts that fail to activate in at least $J=64$ of the 10,000 catalog images are excluded from $\mathcal{I}$, and spatial localization relies on SAM 3 accurately segmenting the target region, leaving global or boundary-less attributes (lighting, atmosphere) less suited to hard binary masks.

## Related Work & Insights
- **vs RIEBench / One-Step SAE (Surkov et al., 2024)**: RIEBench selects transport features by contrasting SAE activations across paired source and target generation trajectories, requiring target-image generation and internal activation access; D-Scope retrieves a single direction solely from a text query and an offline visual index while recovering up to 86% of Oracle Dense target-alignment gain.
- **vs Discover-then-Name (Rao et al., 2024) and VL-SAE / LUCID-SAE**: DN-CBM matches dictionary vectors directly to text because its SAE is trained in CLIP space, while VL-SAE and LUCID-SAE require joint vision-language sparse coding; D-Scope handles unaligned internal DiT residual-stream SAEs post hoc by building a SigLIP 2 visual-centroid index.
- **vs SemanticLens (Dreyer et al., 2025)**: SemanticLens similarly pools foundation-model embeddings of highly activating image regions for natural-language retrieval of model components, but focuses on inspection; D-Scope closes the loop to generative control by evaluating whether retrieved decoder directions induce the queried regional edit under a fixed single-feature protocol.
- **vs SAeUron (Cywiński & Deja, 2025)**: SAeUron uses activation-gated scaling of individual SAE features for concept unlearning; D-Scope reproduces and benchmarks this protocol across 30 general-purpose DiT SAEs and demonstrates that a single frozen dictionary supports text-driven steering, style suppression, and safety-relevant readout.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Cleanly bridges DiT SAE visual inspection and text-driven single-feature steering via activation-weighted SigLIP 2 centroids and contrastive queries, eliminating per-feature captioning and target-image activations.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive 150-SAE sweep across two DiTs, five layers, three SAE families, and five input settings, paired with a 1,000-case steering benchmark plus style-suppression and readout studies.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp problem framing, transparent experimental protocols (explicitly noting best-of-sweep and shared SigLIP 2 evaluation), and an immediately useful takeaways table (Table 2).
- Value: ⭐⭐⭐⭐⭐ Establishes both an inspectable DiT steering framework and rigorous empirical guidance on why reconstruction fidelity alone fails to predict retrieval readiness and steering performance.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Steering Language Model Goals with Value Transplant](steering_language_model_goals_with_value_transplant.md)
- [\[ICLR 2027\] STR: Supervised Transcoder Replacement for Reducing Steering Side Effects](str_supervised_transcoder_replacement_for_reducing_steering_side_effects.md)
- [\[ICLR 2027\] CANS: Capability-Preserving Neuron Steering for Large Language Models](cans_capability-preserving_neuron_steering_for_large_language_models.md)
- [\[ICLR 2027\] Bilinear autoencoders find interpretable manifolds](bilinear_autoencoders_find_interpretable_manifolds.md)
- [\[ICML 2026\] Ensembling Sparse Autoencoders](../../ICML2026/interpretability/ensembling_sparse_autoencoders.md)

</div>

<!-- RELATED:END -->
