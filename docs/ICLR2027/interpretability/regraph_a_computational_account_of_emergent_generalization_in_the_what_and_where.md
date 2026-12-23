---
title: >-
  [Paper Note] ReGraph: A Computational Account of Emergent Generalization in the "What" and "Where" Dual Visual Streams
description: >-
  [ICLR 2027][Interpretability][Dual Visual Streams] ReGraph models M/P-asymmetric dual visual streams with dynamic-graph recurrent layers and D->V modulation, showing via RPA that grid-like spatial bases and OOD context-invariance co-emerge along the extended dorsal stream.
tags:
  - ICLR 2027
  - Interpretability
  - Dual Visual Streams
  - Grid-Like Representations
  - Relational Generalization
date: 2026-12-19
content_hash: f2147bd0b554f79c
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/interpretability/regraph_a_computational_account_of_emergent_generalization_in_the_what_and_where/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/interpretability/regraph_a_computational_account_of_emergent_generalization_in_the_what_and_where/) for clean math rendering, diagrams, and cross-venue search.

# ReGraph: A Computational Account of Emergent Generalization in the "What" and "Where" Dual Visual Streams

**Conference**: ICLR 2027  
**arXiv**: [2610.07962](https://arxiv.org/abs/2610.07962)  
**OpenReview**: [https://openreview.net/forum?id=wYnpdJ6D4c](https://openreview.net/forum?id=wYnpdJ6D4c)  
**Code**: [https://anonymous.4open.science/r/regraph-351D/README.md](https://anonymous.4open.science/r/regraph-351D/README.md)  
**Area**: Interpretability  
**Keywords**: dual visual streams, grid-like representations, emergent generalization, recurrent graph network, relational primitive analysis  
**Web**: [https://en.papernotes.org/ICLR2027/interpretability/regraph_a_computational_account_of_emergent_generalization_in_the_what_and_where/](https://en.papernotes.org/ICLR2027/interpretability/regraph_a_computational_account_of_emergent_generalization_in_the_what_and_where/)  

## TL;DR
This paper introduces ReGraph, a biologically inspired dual visual-stream recurrent graph architecture, together with Relational Primitive Analysis (RPA), demonstrating on Something-Something V2 that grid-like spatial bases and context-invariant representations co-emerge progressively along the extended dorsal stream and serve as reusable lateral routing templates for out-of-distribution generalization.

## Background & Motivation
Extracting and reusing abstract relational structures across novel environments is a defining hallmark of human generalization. In neuroscience, this capability is classically attributed to the hippocampal formation and its entorhinal gateway, where the lateral entorhinal cortex (LEC) encodes sensory-specific content while the medial entorhinal cortex (MEC) captures context-invariant relational structure through hexagonally firing grid cells. Yet, as Eichenbaum argued, this structure-content factorization does not originate abruptly in the entorhinal cortex; it inherits a deeper cortical segregation between the dorsal ("where") and ventral ("what") visual streams projecting to MEC and LEC, respectively, rooted as early as the Magnocellular (M) and Parvocellular (P) ganglion-cell dichotomy in the retina.

Despite this anatomical continuity, most computational accounts of grid cells—such as non-negative PCA, successor representation (SR) eigen-decomposition, and path-integration models—treat grid codes as de-novo products of local hippocampal-entorhinal circuits. Meanwhile, empirical evidence has revealed grid-like activity upstream of MEC along the dorsal parieto-medial pathway, including in retrosplenial and posterior cingulate cortices. In dual-stream modeling, however, hierarchical object recognition in the ventral stream has been heavily studied, whereas the integrative computation performed by the extended dorsal pathway en route to MEC remains poorly understood, with prior dual-stream networks largely restricted to static spatial relations or fMRI representational alignment.

This paper tests in silico whether relational substrates of generalization take shape progressively as sensory information is factorized across hierarchical visual streams rather than arising de novo in the medial temporal lobe. **Core idea: build ReGraph, a dual-stream model combining M/P-asymmetric primary encoding, dynamic-graph lateral connectivity, per-head recurrent dynamics, and top-down dorsal-to-ventral modulation, and pair it with Relational Primitive Analysis (RPA) to quantify layer-wise gridness, OOD context-invariance, and the causal routing role of grid-like bases.**

## Method

### Overall Architecture
ReGraph organizes visual processing into two sequential stages. The primary visual stage realizes retinal M/P spatiotemporal asymmetry and uses task-specialized pretrained networks to extract spatiotemporal dynamics in the dorsal stream and object-oriented appearance in the ventral stream. The extended visual stage models higher-order cortical hierarchies toward MEC and LEC with four architecturally homogeneous ReGraph layers—combining multi-head self-attention (MHSA) as an input-driven dynamic graph operator with per-head GRU recurrence—plus gated top-down cross-attention from higher dorsal layers to lower ventral layers. Terminal stream features are adaptively fused for action classification, while RPA probes each layer's attention matrices and hidden states to diagnose emergent relational primitives.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Video Frames"] --> B["M/P-Asymmetric Dual-Stream Primary Encoding<br/>Dorsal: 12 frames x 14x14 Gray (Depth/Flow/Saliency)<br/>Ventral: 3 frames x 28x28 RGB (DINO ViT)"]
    B --> C["Dynamic-Graph Lateral Connectivity & Multi-Channel Recurrence<br/>4 ReGraph Layers: 8-Head MHSA + Per-Head GRU"]
    C -->|"Dorsal l+1 -> Ventral l"| D["Gated Top-Down Dorsal-to-Ventral Modulation<br/>Spatiotemporal Alignment Cross-Attention + Learned Gate"]
    D --> C
    C --> E["Adaptive Gated Fusion & Action Classification"]
    C -.->|"Attention Matrices & Hidden States"| F["Relational Primitive Analysis (RPA)<br/>HOSVD Grid Bases + OOD Probing + Ablation/Reconstruction"]
```

### Key Designs

**1. M/P-Asymmetric Dual-Stream Primary Encoding: Establishing Spatiotemporal and Functional Divergence Early**

Feeding identical inputs and priors into both pathways fails to reflect the biological division between rapid motion processing and fine-grained form perception. ReGraph therefore partitions each video clip into complementary M and P views parameterized by a scaling factor $\alpha=4$ under a balanced token budget ($T_{\text{Dorsal}}=\alpha T_{\text{Ventral}}$, $N_{\text{Dorsal}}=N_{\text{Ventral}}/\alpha$): the dorsal stream samples 12 grayscale frames tokenized into a $14\times 14$ spatial grid ($N_D=196$) for high temporal resolution, while the ventral stream samples 3 RGB frames tokenized into a $28\times 28$ grid ($N_V=784$) for dense chromatic detail.

Each stream then uses pretrained backbones that preserve 2D topographic layout. For the dorsal stream, intermediate decoder maps are extracted from Depth Anything V2 (`refinenet2`), GMFlow (first upsampler convolution), and UniSal (`upsample_2`), spatially resampled to $14\times 14$ and linearly projected to $d=512$. These three cues are fused via 8-head cross-attention where saliency supplies queries and keys ("where to look") and concatenated depth-plus-flow features supply values ("how to contextualize"), followed by a saliency residual connection. For the ventral stream, each RGB frame passes through a DINO-pretrained ViT-S/8; Block 9 patch tokens (excluding `[CLS]`) already match $28\times 28=784$ and are projected directly to $d=512$.

**2. Dynamic-Graph Lateral Connectivity & Multi-Channel Recurrence: Modeling Extended Cortical Hierarchies with a Homogeneous Operator**

Higher-order associative cortices projecting to MEC and LEC share dense intra-areal lateral circuits and temporal recurrence, yet standard Graph Convolutional Networks (GCNs) rely on predefined, sparse, and static adjacency matrices that cannot capture stimulus-driven effective connectivity. ReGraph reframes Multi-Head Self-Attention (MHSA) as a generalized dynamic graph operator: spatial tokens act as local neuronal ensembles, and each forward pass recomputes a dense, global normalized adjacency matrix $\mathrm{softmax}(\mathbf{Q}\mathbf{K}^\top/\sqrt{d_k})$ from the current state to aggregate lateral value signals $\mathbf{V}$, cleanly decoupling connectivity routing ($\mathbf{Q},\mathbf{K}$) from transmitted content ($\mathbf{V}$).

To capture multi-channel cortical parallelism and temporal retention, each ReGraph layer runs $H=8$ parallel attention heads and feeds every head's laterally aggregated output into an independent Gated Recurrent Unit (GRU). The per-head GRU update and reset gates selectively preserve or overwrite temporal context within each functional channel without mixing channels prematurely. Head outputs are then concatenated, normalized with residual connections, and propagated upward across $L=4$ stacked layers via learned inter-areal projections.

**3. Gated Top-Down Dorsal-to-Ventral Modulation: Operationalizing the Magnocellular Advantage**

Under the Magnocellular Advantage hypothesis, fast dorsal signals reach higher-order areas earlier and project top-down to guide slower ventral processing. Directly attending across streams is non-trivial because dorsal ($12\times 196$) and ventral ($3\times 784$) grids have mismatched shapes. ReGraph exploits the exact $\alpha=4$ complementarity by grouping every four consecutive frames from dorsal layer $\ell+1$ into one ventral timestep, adding a shared zero-initialized learnable intra-window positional embedding to preserve temporal order, and concatenating their tokens along the spatial axis to form a $3\times 784$ representation aligned with ventral layer $\ell$.

Ventral MHSA outputs at layer $\ell$ query these aligned higher-layer dorsal keys and values via cross-attention to retrieve dorsal context $\tilde{\mathbf{C}}_h^\ell$, which is injected through a learned per-head sigmoid gate:

$$\tilde{\mathbf{E}}^{\prime\,\ell}_{h}=\tilde{\mathbf{E}}^{\ell}_{h}+\sigma(\gamma_{\ell,h})\tilde{\mathbf{C}}^{\ell}_{h}$$

Initializing $\sigma(\gamma_{\ell,h})$ small ($\approx 0.25$) protects fine-grained ventral object representations early in training while allowing gradient descent to open cross-stream modulation once higher dorsal layers form stable spatiotemporal abstractions.

**4. Relational Primitive Analysis (RPA): Layer-Wise Quantification of Gridness, OOD Invariance, and Causal Routing**

To test whether relational primitives crystallize progressively along the extended pathways, RPA operationalizes a relational primitive through two joint criteria—grid-like lateral connectivity topology and context-invariant hidden representations—followed by causal verification. First, extending the successor representation (SR) eigen-decomposition view to attention matrices, RPA extracts diagonal-zeroed pre-softmax attention matrices per layer and head across 30 correctly classified training videos for each of 13 above-median action classes, stacks them into a $(30\times N_S\times N_S)$ tensor, and applies Higher-Order Singular Value Decomposition (HOSVD) exclusively along the Target and Source spatial modes. Retaining the top $3\%/5\%/7\%$ bases by singular value, each basis is reshaped into a 2D spatial weighting map ($14\times 14$ dorsal, $28\times 28$ ventral), scored for six-fold rotational symmetry (gridness score), and tested against its own 95th-percentile threshold from 100 spatially shuffled copies.

Second, RPA measures context-invariance via out-of-distribution (OOD) linear probing: spatiotemporally pooled hidden representations from each layer and head train a logistic-regression classifier on an object-disjoint train/test split, using the train-to-OOD accuracy drop as an inverse proxy for context-invariance. Third, RPA tests functional necessity and mechanism on the top-5% dorsal bases sorted into high-gridness ($G_{\mathrm{high}}$) and low-gridness ($G_{\mathrm{low}}$) subsets: (i) Bases Ablation removes the chosen subspace at inference via bilateral orthogonal projection $(\mathbf{I}-\mathbf{P}_{\mathrm{target}})\,\mathrm{off}(\mathbf{S})\,(\mathbf{I}-\mathbf{P}_{\mathrm{source}})$ and evaluates $\Delta_{\mathrm{Acc.}}=\mathrm{Acc.}_{G_{\mathrm{low}}}-\mathrm{Acc.}_{G_{\mathrm{high}}}$ under Gaussian noise perturbations $\sigma$; (ii) Connectivity Reconstruction projects unseen OOD attention matrices onto training-derived $G_{\mathrm{high}}$ or $G_{\mathrm{low}}$ subspaces and compares reconstruction quality via $\Delta_{R^2}=R^2_{G_{\mathrm{high}}}-R^2_{G_{\mathrm{low}}}$.

### Loss & Training
Terminal representations from both streams undergo global spatiotemporal average pooling and feed an adaptive gated fusion head inspired by Mixture of Experts: each stream produces independent class logits, while a two-layer ReLU MLP predicts per-sample, per-class blending weights $\bm{\alpha}$ (softly clamped to $[0.05, 0.95]$ during training to avoid mode collapse) to form $\hat{\mathbf{y}}_{\mathrm{Fused}}$. Because SSV2 is motion-dominated and naive fusion starves the ventral stream of gradients, the total objective adds per-stream auxiliary cross-entropy losses:

$$\mathcal{L}=\mathcal{L}_{\mathrm{CE}}(\hat{\mathbf{y}}_{\mathrm{Fused}},\,y)+\lambda_{\text{Dorsal}}\cdot\mathcal{L}_{\mathrm{CE}}(\hat{\mathbf{y}}_{\mathrm{Dorsal}},\,y)+\lambda_{\text{Ventral}}\cdot\mathcal{L}_{\mathrm{CE}}(\hat{\mathbf{y}}_{\mathrm{Ventral}},\,y)$$

Grid search selects $(\lambda_{\text{Dorsal}}, \lambda_{\text{Ventral}})=(0.5, 0.1)$; auxiliary heads are discarded at inference. Models are trained on a balanced 33-class SSV2 subset (1,000 train / 200 test clips per class) with AdamW, cosine LR decay with warmup, and early stopping (patience 8). Extended ReGraph layers (33.6M parameters) train from scratch at LR $3\times 10^{-4}$ while primary pretrained backbones fine-tune gently at $3\times 10^{-5}$. Dual-stream runs use weight decay 0.05, label smoothing 0.15, Mixup/CutMix ($\alpha=0.3$, $p=0.5$), effective batch size 30, and take $\sim$50 wall-clock hours on $2\times$ RTX 5090 GPUs.

## Key Experimental Results

### Main Results
Under a shared 6-view ensemble evaluation on the 33-class SSV2 subset, ReGraph compares against standard action-recognition baselines in Top-1 accuracy and layer-wise ratio of significant grid-like spatial bases (Top-5% singular-value retention):

| Model | Pretraining Initialization | SSV2-33 Top-1 (%) | L1 Grid Bases (%) | L2 Grid Bases (%) | L3 Grid Bases (%) | L4 Grid Bases (%) |
|-------|----------------------------|-------------------|-------------------|-------------------|-------------------|-------------------|
| VideoMAE | K400 (self-supervised) | 80.4 | 2.4 | 1.6 | 1.0 | 0.9 |
| SlowFast (Fast / Slow) | K400 (supervised) | 66.1 | 1.6 / 1.6 | 1.6 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| TimeSformer | ImageNet-21K -> K400 | 62.3 | 1.1 | 0.9 | 1.0 | 1.4 |
| **ReGraph (Dorsal / Ventral)** | Depth/Flow/Saliency/Object | **74.6 (74.57)** | **0.0** / 0.1 | **5.1** / 6.5 | **8.8** / 6.0 | **15.3** / 7.2 |

### Ablation Study
Controlling for total token budget ($\approx 4,800$), architectural ablations evaluate single-stream references, biological trait asymmetry, and removal of D->V modulation (layer-wise RPA is run on the top three variants):

| Config | $T_D/T_V$ & $N_D/N_V$ | D->V | Top-1 (%; ID) | Dorsal Grid L1->L4 (%) | OOD Probe Avg Acc [Drop] (D / V) | Note |
|--------|----------------------|------|---------------|------------------------|----------------------------------|------|
| ReGraph (full model) | 12/3, 196/784 | Yes | **74.57** | **0.0->5.1->8.8->15.3** | 84.9 [-14.8] / 76.4 [-23.1] | Only model with monotonic dorsal grid emergence; L4 dorsal OOD 97.4% |
| Unmodulated | 12/3, 196/784 | No | 72.25 | 0.1->8.6->4.0->6.3 | 87.0 [-12.9] / 58.4 [-40.0] | -2.32 pp ID; ventral loses L3-L4 OOD surge without D->V |
| Dorsal-Only | 12/–, 196/– | No | 71.69 | 0.0->5.6->4.0->2.6 | 78.0 [-21.5] / – | Dorsal grid ratio peaks at L2 then declines without ventral stream |
| Ventral-Only | –/3, –/784 | No | 60.38 | – | – | Sparse temporal sampling fails on motion-heavy interactions |
| Dorsal-trait Only | 8/2, 484/484 | Yes | 72.42 | – | – | Fast dorsal sampling + D->V only, no ventral RGB/high spatial grid |
| Ventral-trait Only | 5/5, 196/784 | No | 70.43 | – | – | High ventral spatial/RGB only, no dorsal temporal advantage |
| Trait-Symmetric | 5/5, 484/484 | No | 69.78 | – | – | Removing both asymmetries drops ID Top-1 by 4.79 pp |

Functional relevance of high- vs. low-gridness dorsal bases ($k=9$) via subspace ablation under Gaussian noise $\sigma$ and unseen attention-matrix reconstruction (40% candidate pool, $k=9$):

| Task / Noise Level | L1 ($G_{\mathrm{high}}/G_{\mathrm{low}}$ [$\Delta\uparrow$]) | L2 ($G_{\mathrm{high}}/G_{\mathrm{low}}$ [$\Delta\uparrow$]) | L3 ($G_{\mathrm{high}}/G_{\mathrm{low}}$ [$\Delta\uparrow$]) | L4 ($G_{\mathrm{high}}/G_{\mathrm{low}}$ [$\Delta\uparrow$]) |
|--------------------|---------------------------------------------------------------|---------------------------------------------------------------|---------------------------------------------------------------|---------------------------------------------------------------|
| Bases Ablation $\sigma=0$ | 82.0 / 81.7 [-0.3] | 82.6 / 82.9 [+0.3] | **70.3 / 77.3 [+7.0]** | **89.1 / 95.1 [+6.0]** |
| Bases Ablation $\sigma=0.5$ | 70.3 / 70.1 [-0.2] | 75.3 / 75.4 [+0.2] | **61.7 / 70.2 [+8.5]** | **85.8 / 93.6 [+7.7]** |
| Bases Ablation $\sigma=1.0$ | 54.3 / 54.4 [+0.1] | 60.9 / 60.2 [-0.7] | **47.1 / 55.8 [+8.7]** | **75.4 / 86.9 [+11.5]** |
| Bases Ablation $\sigma=1.5$ | 42.0 / 42.0 [0.0] | 47.5 / 46.1 [-1.4] | **35.9 / 43.4 [+7.5]** | **61.2 / 75.2 [+14.0]** |
| Reconstruction ($R^2$) | .000 / .014 [-.014] | .008 / .001 [+.007] | **.082 / .000 [+.082]** | **.131 / .037 [+.094]** |

### Key Findings
- **Monotonic emergence of grid-like bases is unique to full ReGraph's extended dorsal stream**: Across 3%, 5%, and 7% singular-value retention rates, ReGraph's dorsal stream strictly increases in grid-like basis ratio (0.0% -> 5.1% -> 8.8% -> 15.3% at 5%; reaching 20.2% at 3%), whereas Dorsal-Only, Unmodulated, VideoMAE, SlowFast, and TimeSformer show no such upward trend. Both M/P asymmetry and D->V coupling are therefore necessary prerequisites.
- **Context-invariance is computed natively in the dorsal stream and imported into the ventral stream at late layers**: In Unmodulated, ventral OOD drops remain severe across all layers (-33.4 to -44.2 pp). In ReGraph, ventral layers V1-V2 exhibit similar ~-40 pp drops, but V3-V4 abruptly collapse to -4.0 and -4.9 pp (95.9% and 95.0% OOD accuracy), coinciding with the D->V gate $\sigma(\gamma)$ opening across all 8 heads from $\approx 0.28$ at V1-V2 to $0.471\pm 0.017$ at V3.
- **High-gridness bases act as noise-robust, reusable lateral routing templates in deep dorsal layers**: Ablating $G_{\mathrm{high}}$ vs. $G_{\mathrm{low}}$ makes almost no difference at L1-L2, but causes sharp OOD degradation at L3-L4 that widens to $\Delta_{\mathrm{Acc.}}=+14.0$ pp at L4 under $\sigma=1.5$ noise. Simultaneously, unseen-sample connectivity reconstruction $\Delta_{R^2}$ surges at L3 (+.082) and L4 (+.094), confirming that grid-like bases capture transferable lateral routing structure.

## Highlights & Insights
- **Bridging self-attention, dynamic graphs, and successor representations**: Interpreting pre-softmax attention matrices as stimulus-driven spatial adjacency matrices lets the authors port hippocampal SR spectral analysis via HOSVD directly onto modern attention-based vision models, offering a principled mechanistic lens on spatial routing geometry.
- **Subspace-level causal evidence beyond correlational visualizations**: Rather than stopping at autocorrelogram plots, bilateral orthogonal-complement ablation under noise plus unseen attention-matrix reconstruction closes the loop from presence to causal necessity and reusable template mechanics.
- **Zero-interpolation cross-stream alignment via complementary $\alpha$-factorization**: Setting $T_D=\alpha T_V$ and $N_D=N_V/\alpha$ allows folding $\alpha$ consecutive dorsal frames into the spatial axis to match ventral token counts exactly—a clean, lossless trick transferable to multi-rate video understanding and embodied dual-stream architectures.

## Limitations & Future Work
- **Unidirectional cross-stream modulation (D->V only)**: Real cortical hierarchies exhibit reciprocal dorsal-ventral connections; incorporating bidirectional $D\leftrightarrow V$ communication is needed to understand how ventral object semantics refine dorsal relational codes.
- **Dataset scope, single-seed evaluation, and quadratic attention cost**: Experiments are restricted to a 33-class SSV2 subset with a single random seed per variant due to compute limits, leaving Top-1 variance unquantified. Furthermore, $O(N^2)$ MHSA and $O(T)$ GRU steps constrain scaling to high-resolution or long-horizon videos without sparse/linear attention.
- **Restricted to visual spatiotemporal domains**: Because human grid-like codes also organize abstract non-visual conceptual spaces, testing whether dual-stream structure-content factorization and RPA generalize to symbolic or language reasoning tasks remains an important open direction.

## Related Work & Insights
- **vs Local Hippocampal-Entorhinal Grid Models (Dordek et al., 2016; Stachenfeld et al., 2017; Sorscher et al., 2023)**: Prior accounts derive grid cells locally from place-cell inputs or successor representations inside MEC; ReGraph extends this spectral framework upstream, showing that grid-like routing bases can pre-form layer by layer along an M/P-biased dorsal visual hierarchy.
- **vs Prior Dual-Stream Cortical Models (Bakhtiari et al., 2021; Choi et al., 2023; Han & Sereno, 2022)**: Earlier models focused on emergent segregation in homogeneous CNNs, human fMRI alignment, or static spatial relations; ReGraph adds dynamic-graph lateral connectivity, per-head recurrence, and gated D->V modulation to dissect dynamic relational generalization causally.
- **vs Standard Video Action Baselines (SlowFast, TimeSformer, VideoMAE)**: Large-scale Kinetics-400 pretraining gives baselines like VideoMAE strong classification accuracy (80.4%), yet without biological dual-stream inductive biases they exhibit no progressive grid-like basis emergence, showing that high task accuracy alone does not induce brain-like relational primitives.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Synthesizes retinal M/P asymmetry, dynamic-graph self-attention, and SR-inspired HOSVD grid analysis to substantiate an upstream cortical origin for relational generalization.
- Experimental Thoroughness: ⭐⭐⭐⭐ Token-matched 7-way ablations, baseline RPA comparisons, and causal ablation/reconstruction checks form a tight evidence chain, tempered by single-seed runs and a 33-class subset.
- Writing Quality: ⭐⭐⭐⭐⭐ Connects neuroscience motivation to architectural choices clearly, with thorough appendices covering derivations, protocols, and hyperparameters.
- Value: ⭐⭐⭐⭐⭐ Provides both a compelling computational hypothesis for neuroscience and a reusable geometric interpretability pipeline (RPA) for attention-based models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Emergent World Models in Grid Walkers: An Exactly Solvable Case Study](emergent_world_models_in_grid_walkers_an_exactly_solvable_case_study.md)
- [\[NeurIPS 2025\] Additive Models Explained: A Computational Complexity Approach](../../NeurIPS2025/interpretability/additive_models_explained_a_computational_complexity_approach.md)
- [\[ICLR 2026\] Persona Features Control Emergent Misalignment](../../ICLR2026/interpretability/persona_features_control_emergent_misalignment.md)
- [\[ICML 2025\] What Makes an Ensemble (Un)interpretable?](../../ICML2025/interpretability/what_makes_an_ensemble_un_interpretable.md)
- [\[ACL 2025\] A Dual-Perspective NLG Meta-Evaluation Framework with Automatic Benchmark and Better Interpretability](../../ACL2025/interpretability/a_dual-perspective_nlg_meta-evaluation_framework_with_automatic_benchmark_and_be.md)

</div>

<!-- RELATED:END -->
