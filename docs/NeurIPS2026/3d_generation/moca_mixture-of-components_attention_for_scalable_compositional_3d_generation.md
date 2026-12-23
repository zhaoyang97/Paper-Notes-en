---
title: '[Paper Note] MoCA: Mixture-of-Components Attention for Scalable Compositional
  3D Generation'
description: '[NeurIPS 2026][3D Generation & Editing][Compositional 3D Generation]
  MoCA scales multi-component 3D generation to 32 fine-grained parts and scene instances
  via importance routing and token compression.'
tags:
- NeurIPS 2026
- 3D Generation & Editing
- Compositional 3D Generation
- Sparse Attention
- Diffusion Transformer
date: 2026-10-26
content_hash: 04f7d80537e0408c
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/3d_generation/moca_mixture-of-components_attention_for_scalable_compositional_3d_generation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/3d_generation/moca_mixture-of-components_attention_for_scalable_compositional_3d_generation/) for clean math rendering, diagrams, and cross-venue search.

# MoCA: Mixture-of-Components Attention for Scalable Compositional 3D Generation

**Conference**: NeurIPS 2026  
**arXiv**: [2512.07628](https://arxiv.org/abs/2512.07628)  
**Paper**: [https://lizhiqi49.github.io/MoCA](https://lizhiqi49.github.io/MoCA)  
**Area**: 3D Generation & Editing  
**Keywords**: compositional 3D generation, sparse attention, diffusion transformer, mixture-of-components attention, part decomposition  
**Web**: [https://en.papernotes.org/NeurIPS2026/3d_generation/moca_mixture-of-components_attention_for_scalable_compositional_3d_generation/](https://en.papernotes.org/NeurIPS2026/3d_generation/moca_mixture-of-components_attention_for_scalable_compositional_3d_generation/)  

## TL;DR

Addressing the quadratic computational bottleneck of global attention in multi-component 3D generation, MoCA introduces importance-based routing to preserve full tokens for Top-k critical components alongside context-preserving compression for distant components, scaling end-to-end generation to 32 fine-grained parts and complex scene instances.

## Background & Motivation

Compositionality serves as the foundational cornerstone for 3D digital asset creation and simulation. Whether modeling a complex articulated object composed of semantically distinct parts or synthesizing large-scale scenes arranged with multiple independent objects, disentangled part-level and instance-level representations are imperative for asset reusability, fine-grained geometric editing, motion animation, and physical interaction. However, contemporary 3D diffusion transformer (DiT) models predominantly treat the generated shape or scene as an monolithic entity. This unsegmented representation inherently restricts localized controllability and impedes downstream workflows such as material customization or component-wise deformation.

To transcend these limitations, emerging approaches have explored extending pretrained 3D priors to jointly synthesize multiple components. Yet, these methods encounter severe computational scalability bottlenecks when scaling the number of components. Prior architectures universally concatenate the latent tokens of all components to conduct all-to-all global attention. For an asset containing $N$ components each represented by $L$ latent vectors, the sequence length expands to $N \times L$, precipitating a quadratic computational explosion of $O(N^2 L^2)$. Furthermore, spatial dependencies are inherently sparse: modeling a character's hand predominantly demands structural details from the wrist and forearm, while a chair's coordinates correlate primarily with the adjoining table. Indiscriminately allocating quadratic computation to all token pairs wastes memory and limits the number of modeled components (typically parts $\le 8$, scene instances $< 20$).

MoCA attacks this scalability barrier by incorporating sparse routing and hierarchical information compression reminiscent of Mixture-of-Experts (MoE) architectures into cross-component attention layers. **Core Idea: dynamically route Top-k critical interacting components to retain full-resolution tokens via lightweight anchor-based importance estimation, while compressing distant non-critical components into compact summary tokens to retain coarse geometric and layout priors, achieving scalable compositional 3D generation with dramatically reduced context lengths.**

## Method

### Overall Architecture

MoCA constitutes a native compositional 3D diffusion transformer (DiT) framework designed for both part-composed objects and instance-composed scenes. Conditioned on an input RGB image (augmented with instance masks for scene generation), the model jointly denoises clean vecset latents for $N$ distinct components $\mathcal{Z} = \{\mathbf{z}_i\}_{i=1}^N \in \mathbb{R}^{N \times L \times D}$ via a rectified flow matching objective. Following diffusion sampling, the latents are individually decoded into continuous spatial fields by a frozen pretrained vecset decoder, from which watertight triangular meshes are extracted via Marching Cubes and assembled into the final asset.

The DiT backbone alternates between Local Attention Blocks and Mixture-of-Components Attention (MoC) Blocks. To facilitate sparse cross-component communication in global layers, MoCA appends learnable query tokens and a global anchor token to each component's input, reducing the global attention context length from $N \times L$ down to $L + kL + (N - k - 1)\frac{L}{\sigma}$, where $\sigma$ denotes the compression factor (default $\sigma = 8$).

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Image Condition + Noisy Component Latents"] --> B["Stage 1: Token Packing & Component Compression<br/>Cross-attention extracts compressed and anchor tokens"]
    B --> C["Stage 2: Local Feature Updating<br/>Causal masking isolates vecset while updating context"]
    C --> D["Stage 3: Importance-Based Component Routing<br/>Anchor dot-product routing with loss-free stochastic balancing"]
    D --> E["Stage 4: Mixture-of-Components Attention<br/>Gated Top-k full tokens plus distant compressed tokens"]
    E --> F["Frozen Vecset Decoder Reconstruction<br/>Marching Cubes extracts decoupled 3D meshes"]
```

### Key Designs

**1. Learnable Token Packing and Component Compression: constructing compact context for unordered latent sets**

Because unstructured and unordered 3D vecset latents cannot be downsampled via standard convolutional or pooling operations, MoCA introduces $N_p = \frac{L}{\sigma}$ learnable tokens $\mathbf{p} \in \mathbb{R}^{N_p \times D}$ and a single global anchor token $\bar{\mathbf{p}} \in \mathbb{R}^{1 \times D}$ for each component. Prior to entering the DiT blocks, a cross-attention layer condenses the noisy component vecset $\mathbf{z}_i$:
$$\mathbf{p}_i = \text{CrossAttn}(\mathbf{p}, \mathbf{z}_i, \mathbf{z}_i), \quad \bar{\mathbf{p}}_i = \text{CrossAttn}(\bar{\mathbf{p}}, \mathbf{z}_i, \mathbf{z}_i)$$
The unified token sequence for the $i$-th component is formed as $\mathbf{x}_i = \text{Concat}(\mathbf{z}_i; \mathbf{p}_i; \bar{\mathbf{p}}_i)$ with randomized ID embeddings added to break permutation symmetry. Within each local block, vecset tokens $\mathbf{z}_i$ are strictly masked to perform self-attention only—shielding the pretrained geometric prior from unfamiliar query tokens. In contrast, compressed tokens $\mathbf{p}_i$ attend to both $\mathbf{z}_i$ and themselves to absorb evolving geometric details, while the high-level anchor token $\bar{\mathbf{p}}_i$ attends to all tokens in $\mathbf{x}_i$.

**2. Importance-Based Component Routing: selecting Top-k communication subsets via anchor attention**

Recognizing that spatial dependencies are spatially clustered, MoCA incorporates a lightweight router within the global blocks to evaluate pairwise component relevance. For component $\mathbf{c}_i$ evaluating component $\mathbf{c}_j$ ($j \neq i$), the respective anchor tokens are linearly projected to query $\bar{Q}_i = \text{Query}(\bar{\mathbf{p}}_i)$ and key $\bar{K}_j = \text{Key}(\bar{\mathbf{p}}_j)$ vectors. The pairwise importance score is computed as:
$$o_{i,j} = \text{Sigmoid}\left(\frac{\bar{Q}_i \bar{K}_j^T}{\sqrt{d_{\bar{K}}}}\right)$$
MoCA replaces standard Softmax with a Sigmoid activation, eliminating probability dilution and vanishing gradients as component count $N$ scales. The router then designates the Top-$k$ scoring components to provide full vecset tokens $\mathbf{z}_j$, while routing the remaining distant components via their compressed tokens $\mathbf{p}_j$, guaranteeing fine boundary alignment with immediate neighbors alongside coarse global context.

**3. Mixture-of-Components Attention and Key Gating: end-to-end differentiable modulated communication**

Once routing targets are partitioned, component $\mathbf{c}_i$ aggregates context across all components. To enable end-to-end gradient propagation through the routing layers, MoCA modulates the key vectors of each routed component by its predicted importance score $o_{i,j}$:
$$\mathcal{Q}_i = \text{Query}(\mathbf{x}_i)$$
$$\mathcal{K}_i = \text{Concat}\Big(\text{Key}(\mathbf{z}_i); \, o_{i,1} \cdot \text{Key}(\mathbf{r}_{i,1}); \, \dots; \, o_{i,N} \cdot \text{Key}(\mathbf{r}_{i,N})\Big)$$
$$\mathcal{V}_i = \text{Concat}\Big(\text{Value}(\mathbf{z}_i); \, \text{Value}(\mathbf{r}_{i,1}); \, \dots; \, \text{Value}(\mathbf{r}_{i,N})\Big)$$
Multiplying importance scores into the keys reweights component contributions prior to Softmax normalization, avoiding the numerical instabilities that arise when scaling post-Softmax values. Moreover, routing is computed independently per attention head, allowing individual heads to specialize in distinct geometric or semantic relationships.

### A Worked Example

Consider generating an industrial robotic manipulator decomposed into $N=16$ fine-grained parts, where each component contains $L=1024$ vecset tokens, the compression factor is $\sigma=8$ (128 compressed tokens), and the router selects $k=4$ important components (25%).
1. **Token Packing**: The gripper end-effector component ($\mathbf{c}_1$) packs 1024 noisy vecset tokens, 128 compressed tokens, and 1 anchor token.
2. **Local Updating**: During local attention, the 1024 vecset tokens update finger geometry via isolated self-attention; the 128 compressed tokens aggregate finger shape summaries; the anchor token condenses global pose.
3. **Importance Routing**: The anchor token of $\mathbf{c}_1$ evaluates dot products against the remaining 15 component anchors, successfully identifying the wrist bracket, distal forearm, finger joints, and fingertip sensor as the Top-4 critical components ($k=4$).
4. **MoC Attention**: During global attention, the gripper receives all $4 \times 1024 = 4096$ full tokens from these 4 adjacent components for exact mechanical joint alignment. For the remaining 11 distant components (base pedestal, mounting chassis, tracks, etc.), it ingests only $11 \times 128 = 1408$ compressed tokens, anchoring overall scale and orientation.
5. **Computational Savings**: The attention context length is $1024 + 4096 + 1408 = 6528$ tokens—reducing memory overhead by over 60% compared to dense concatenation ($16 \times 1024 = 16384$) while preventing joint interpenetration.

### Loss & Training

MoCA is supervised using the rectified flow matching formulation. Let $\mathcal{Z}_0 = \{\mathbf{z}_i^0\}_{i=1}^N \in \mathbb{R}^{N \times L \times D}$ denote the clean ground-truth component vecset latents. Gaussian noise $\epsilon \sim \mathcal{N}(0, \mathbf{I})$ is interpolated along linear paths across timestep $t \sim \mathcal{U}(0, 1)$:
$$\mathcal{Z}_t = (1 - t)\mathcal{Z}_0 + t\epsilon$$
The network predicts the velocity vector $\mathbf{v}_\theta(\mathcal{Z}_t, t, \mathcal{I})$ by minimizing the mean squared error loss:
$$\mathcal{L} = \mathbb{E}_{\mathcal{Z}, \epsilon, t} \left[ \| (\epsilon - \mathcal{Z}_0) - \mathbf{v}_\theta(\mathcal{Z}_t, t, \mathcal{I}) \|^2 \right]$$
**Auxiliary-Loss-Free Stochastic Load Balancing**: Deterministic Top-k selection risks routing collapse during early training, where a subset of components monopolizes all routing capacity. Rather than introducing hyperparameter-sensitive auxiliary balance losses, MoCA converts normalized importance logits into a sampling distribution during training, drawing Top-k indices stochastically to encourage diverse exploration. Inference reverts to deterministic Top-k selection for stable generation.

Training utilizes 32 H20 GPUs with batch size 1024, pretraining objects at $L=512$ for 40K steps before fine-tuning at $L=1024$ for 10K steps. The scene generator is fine-tuned on 3D-FRONT using 4 isometric views and instance masks via LoRA for 10K steps on 8 H20 GPUs.

## Key Experimental Results

### Main Results

Evaluated on PartObjaverse-Tiny (200 objects) and ABO (100 objects), MoCA is benchmarked using Chamfer Distance (CD), dual-threshold F-scores (0.1 and 0.05), and Self-IoU (measuring volume intersection among parts):

| Dataset | Metric | MoCA (Ours) | PartPacker | PartCrafter* | HoloPart |
|---|---|---|---|---|---|
| PartObjaverse | Self-IoU ↓ | **0.0125** | **0.0120** | 0.0224 | 0.0142 |
| PartObjaverse | CD ↓ | **0.1010** | 0.1105 | 0.1195 | 0.1145 |
| PartObjaverse | Fscore-0.1 ↑ | **0.8708** | 0.8484 | 0.8169 | 0.8340 |
| PartObjaverse | Fscore-0.05 ↑ | **0.6882** | 0.6510 | 0.6236 | 0.6671 |
| ABO | Self-IoU ↓ | **0.0116** | 0.0119 | 0.0136 | 0.0139 |
| ABO | CD ↓ | **0.1027** | 0.1094 | 0.1124 | 0.1168 |
| ABO | Fscore-0.1 ↑ | **0.8755** | 0.8646 | 0.8515 | 0.8523 |
| ABO | Fscore-0.05 ↑ | **0.6871** | 0.6801 | 0.6759 | 0.6772 |

On 3D-FRONT instance-composed scene generation:

| Method | Self-IoU ↓ | CD-Scene ↓ | Fscore-Scene ↑ | CD-Obj ↓ | Fscore-Obj ↑ |
|---|---|---|---|---|---|
| MIDI | 0.0011 | 0.1548 | 0.8238 | 0.1442 | 0.7996 |
| PartCrafter | 0.0036 | 0.1366 | 0.8379 | - | - |
| **MoCA (Ours)** | **0.0006** | **0.1201** | **0.8637** | **0.1163** | **0.8380** |

### Ablation Study

Ablations conducted on Trellis-500K with up to 16 parts, evaluated on PartObjaverse-Tiny:

| Config | Route Important Components | Compressed Distant Components | Gating Multiplied To | Logits Activation | Load Balancing | Multi-Head Routing | CD ↓ | Fscore-0.1 ↑ | Fscore-0.05 ↑ |
|---|---|---|---|---|---|---|---|---|---|
| A (No Important Route) | ✗ | ✓ | Key | Sigmoid | ✓ | ✓ | 0.1969 | 0.6604 | 0.4750 |
| B (Discard Distant) | ✓ | ✗ | Key | Sigmoid | ✓ | ✓ | 0.1523 | 0.7494 | 0.5465 |
| C (Gate on Value) | ✓ | ✓ | Value | Sigmoid | ✓ | ✓ | 0.1519 | 0.7612 | 0.5531 |
| D (Softmax Activation) | ✓ | ✓ | Key | Softmax | ✓ | ✓ | 0.1451 | 0.7638 | 0.5539 |
| E (No Load Balancing) | ✓ | ✓ | Key | Sigmoid | ✗ | ✓ | 0.1361 | 0.7947 | 0.5975 |
| F (Single-Head Routing) | ✓ | ✓ | Key | Sigmoid | ✓ | ✗ | 0.1212 | 0.8215 | 0.6178 |
| **G (Full Model)** | **✓** | **✓** | **Key** | **Sigmoid** | **✓** | **✓** | **0.1180** | **0.8259** | **0.6233** |

At $N=32$ parts, MoCA executes global attention in 79 ms compared to PartCrafter's 142 ms, cutting global attention latency by nearly 45%.

### Key Findings

- **Top-k full routing and distant compression are both essential**: Omitting full routing (Config A) causes CD to degrade precipitously to 0.1969 (+66.8% error), proving that precise assembly hinges on high-resolution local exchange. Conversely, completely discarding unselected components (Config B) degrades CD to 0.1523, demonstrating that compressed coarse context is critical to prevent spatial drift.
- **Gating placement and activation functions govern convergence**: Modulating value vectors post-Softmax (Config C) invalidates attention distribution normalization, driving CD up to 0.1519. Furthermore, Softmax activation (Config D) dilutes gate weights under large $N$, whereas Sigmoid maintains active gradient flow.
- **Stochastic sampling mitigates MoE routing collapse**: Incorporating stochastic exploration during training (Config E vs. G) elevates Fscore-0.1 from 0.7947 to 0.8259 without auxiliary loss penalties.

## Highlights & Insights

- **Hierarchical context over binary pruning**: Rather than completely severing attention to non-neighboring components, MoCA retains compressed tokens, preserving global coordinate and semantic coherence while mitigating quadratic attention complexity.
- **Auxiliary-loss-free load balancing**: Adopting stochastic exploration during training and deterministic Top-k during inference resolves routing collapse without sensitive balancing loss hyperparameter tuning.
- **Unified architecture for parts and scene instances**: MoCA seamlessly models both part-level decomposition and multi-instance room layouts within a single framework, doubling maximum component capacity to 32 items.

## Limitations & Future Work

- **Reconstruction bottlenecks for diminutive components**: MoCA relies on a frozen global vecset VAE. When assets are partitioned into 32 tiny components, minimal local volumes may suffer from sparse surface point sampling in global coordinate space; fine-tuning the VAE on localized component coordinates presents a promising remedy.
- **PyTorch routing overhead**: While attention computation is halved, pure PyTorch indexing and sorting operations incur 36 ms of latency at $N=32$; future implementations could achieve higher throughput via custom Triton or CUDA fused kernels.
- **Integrating physical priors**: Scene generation currently relies on 2D instance masks; future work could integrate LLM spatial commonsense directly into the routing layer to eliminate mask prerequisites.

## Related Work & Insights

- **vs PartCrafter (Lin et al., 2025)**: PartCrafter concatenates all component tokens into dense attention with $O(N^2 L^2)$ complexity, limiting compositionality to coarse components ($<8$). MoCA compresses distant tokens and routes Top-k neighbors, doubling capacity to 32 fine-grained components.
- **vs MIDI (Huang et al., 2025)**: MIDI generates scene instances using dense attention but struggles beyond 20 objects, often yielding overlapping surfaces; MoCA achieves superior scene CD (0.1201 vs 0.1548) and Self-IoU (0.0006 vs 0.0011).
- **vs HoloPart / PartPacker (Yang et al., 2025; Tang et al., 2025)**: HoloPart relies on segment-then-complete pipelines that suffer from seam misalignment, while PartPacker lacks component count control. MoCA provides end-to-end controllable decomposition with minimal interpenetration.

## Rating

- Novelty: ⭐⭐⭐⭐⭐ Seamlessly adapts MoE routing and token compression to 3D compositional diffusion transformers, solving quadratic scaling bottlenecks.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluations across objects and complex scenes, detailed ablations, runtime breakdowns, and real-image tests.
- Writing Quality: ⭐⭐⭐⭐⭐ Clean formulation, clear architectural pipeline, and thoroughly analyzed empirical findings.
- Value: ⭐⭐⭐⭐⭐ Substantially scales multi-component 3D asset creation, offering actionable value for digital avatars, robotics, and game production pipelines.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ECCV 2026\] Penetration-Free Compositional 3D Generation via Gaussian Surface Offset](https://en.papernotes.org/ECCV2026/3d_generation/penetration-free_compositional_3d_generation_via_gaussian_surface_offset/)
- [\[CVPR 2026\] Sculpt4D: Generating 4D Shapes via Sparse-Attention Diffusion Transformers](https://en.papernotes.org/CVPR2026/3d_generation/sculpt4d_generating_4d_shapes_via_sparse-attention_diffusion_transformers/)
- [\[CVPR 2026\] Learning Hierarchical Hyperbolic Mixture Model for Part-aware 3D Generation](https://en.papernotes.org/CVPR2026/3d_generation/learning_hierarchical_hyperbolic_mixture_model_for_part-aware_3d_generation/)
- [\[ECCV 2026\] Inclusive Interactive Collisions for Multi-View Consistent Compositional 3D Generation](https://en.papernotes.org/ECCV2026/3d_generation/inclusive_interactive_collisions_for_multi-view_consistent_compositional_3d_gene/)
- [\[ECCV 2026\] Interact3D: Compositional 3D Generation of Interactive Objects](https://en.papernotes.org/ECCV2026/3d_generation/interact3d_compositional_3d_generation_of_interactive_objects/)

</div>

<!-- RELATED:END -->
