---
title: >-
  [Paper Note] ANCRe: Adaptive Neural Connection Reassignment for Efficient Depth Scaling
description: >-
  [NeurIPS 2026][Others][Residual Connections] Proves exponential convergence gaps induced by residual topology in deep networks and introduces ANCRe to adaptively reassign inter-layer shortcuts with negligible overhead.
tags:
  - Model Compression
  - Others
  - Residual Connections
  - Depth Scaling
  - Foundation Models
date: 2026-10-29
content_hash: 807e1fadf8dd37cf
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/model_compression/ancre_adaptive_neural_connection_reassignment_for_efficient_depth_scaling/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/model_compression/ancre_adaptive_neural_connection_reassignment_for_efficient_depth_scaling/) for clean math rendering, diagrams, and cross-venue search.

# ANCRe: Adaptive Neural Connection Reassignment for Efficient Depth Scaling

**Conference**: NeurIPS 2026  
**arXiv**: [2602.09009](https://arxiv.org/abs/2602.09009)  
**OpenReview**: [https://openreview.net/forum?id=PDLcIMayHD](https://openreview.net/forum?id=PDLcIMayHD)  
**Code**: [https://github.com/zhangyilang/ANCRe](https://github.com/zhangyilang/ANCRe)  
**Area**: Model Compression  
**Keywords**: Residual Connections, Depth Scaling, Neural Network Optimization, Adaptive Topology, Foundation Model Pre-training  
**Web**: [https://en.papernotes.org/NeurIPS2026/model_compression/ancre_adaptive_neural_connection_reassignment_for_efficient_depth_scaling/](https://en.papernotes.org/NeurIPS2026/model_compression/ancre_adaptive_neural_connection_reassignment_for_efficient_depth_scaling/)  

## TL;DR
Addressing the issue where deep layers in scaled foundation models often degrade into underutilized near-identity mappings, this paper theoretically proves that residual shortcut placement causes an exponential gap in convergence rates, and proposes Adaptive Neural Connection Reassignment (ANCRe) to dynamically learn inter-layer skip connections via ingoing normalization with under 1% overhead.

## Background & Motivation
Scaling network depth has been a primary engine driving the success of modern foundation models, with architectures steadily expanding their depth—LLaMA 3.1 scales from 32 layers at 8B up to 126 layers at 405B, and Diffusion Transformers scale from 12 to 28 layers. Theoretical results similarly establish that polynomially deep networks can express functions requiring exponential width in shallow counterparts. Nonetheless, empirical depth scaling is frequently suboptimal in practice: recent diagnostic studies reveal that removing an early layer in models like LLaMA 3.1 70B significantly disrupts subsequent outputs, whereas skipping deeper layers has negligible impact because they behave as near-identity mappings. In multimodal encoders, the richest semantic representations also emerge in intermediate stages rather than final layers, showing that modern architectures fail to exploit their deeper layers effectively.

The central tension behind this inefficiency lies in the default reliance on standard cascaded residual connections. While skip connections are universally adopted across ResNets and Transformers to smooth loss landscapes and circumvent vanishing gradients, their layout has remained an unquestioned design artifact—connecting strictly from block $i$ to block $i+1$. Existing theoretical and empirical literature treats the placement of residual shortcuts as fixed a priori, overlooking how residual connection topology itself fundamentally governs gradient routing and optimization trajectories. When residual topologies are suboptimal, the optimization dynamics in deep layers can become bottlenecked, leading to severe convergence degradation as depth increases.

This work revisits residual connections from the perspective of optimization and architecture co-design, demonstrating on linear neural networks that different residual topologies can induce an exponential gap in convergence rates—separating polynomial sublinear rates from exponential linear convergence. **Core idea: parameterize the entire inter-layer residual connectivity space and introduce Adaptive Neural Connection Reassignment (ANCRe), which dynamically learns a data-driven residual topology via ingoing normalization on the fly with less than 1% computation and memory overhead.**

## Method

### Overall Architecture
ANCRe relaxes the rigid, layer-to-layer cascaded residual topology by embedding all potential skip connections $i:j$ (where $0 \le i < j \le K$, with 0 representing the network input) into a continuous parameterization. For each candidate connection bridging source layer $i$ and target layer $j$, a learnable scalar coefficient $c_{ij}$ is optimized alongside model parameters. To preserve stable signal magnitudes across varying depths, ANCRe applies ingoing normalization through a temperature-scaled Softmax, routing a convex combination of previous representations into each block. When integrated into standard Transformers, ANCRe is inserted at the block level (specifically at the input of each Multi-Head Self-Attention module), leaving the inner operations of attention and feed-forward networks intact.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Features x0"] --> B["Residual Topology Parameterization<br/>Construct candidate shortcut pool ci,j"]
    B --> C["Ingoing Normalization & Routing<br/>Softmax convex combination preserves scale"]
    C --> D["Modular Integration & Aggregation<br/>Aggregate shallow representations at Block inputs"]
    D --> E["Forward Transformation & Loss Propagation<br/>Jointly optimize weights and topology coefficients"]
```

### Key Designs

**1. Theoretical Characterization of Residual Topology: Exponential Discrepancy in Convergence**

Standard deep learning intuition treats residual connections as uniform safeguards against vanishing gradients. The authors rigorously analyze continuous-time gradient flow on $K$-layer linear neural networks under whitened orthogonal data $\mathbf{X}\mathbf{X}^\top = \mathbf{I}_d$. They prove that shortcut placement alone determines the convergence regime: placing a single residual shortcut at the beginning $0:1$ (i.e., optimizing $\mathbf{W}_K \cdots \mathbf{W}_2 (\mathbf{W}_1 + \mathbf{I})$) yields an existence lower bound where gradient flow converges at best sublinearly:
$$\mathcal{L}_1(t) \ge \Omega\left(1/t^{\frac{K-1}{K-2}}\right)$$
which equals $\Omega(1/t^2)$ for $K=3$ and slows down toward $\Omega(1/t)$ as $K \to \infty$. Conversely, placing the shortcut across $0:K-1$ (i.e., $\mathbf{W}_K (\prod_{k=1}^{K-1} \mathbf{W}_k + \mathbf{I})$) provably guarantees a universal upper bound of linear convergence under sufficiently small initializations:
$$\mathcal{L}_2(t) \le \mathcal{L}_2(0) \exp\left(-2(1-\lambda)^2 t\right)$$
where $\lambda \in (0, 1)$ depends strictly on initialization norms. This theoretical divergence shows that residual topology is not a passive structural baseline, but a decisive optimization lever that determines whether depth assists or impedes training convergence.

**2. Ingoing Normalization Topology Parameterization: Stable Scaling via Depth Ensembles**

Rather than navigating a combinatorial search space of $2^{(K+1)K/2}$ discrete topologies, ANCRe parameterizes all directed pair connections $(i, j)$ with learnable logits $c_{ij}$. To ensure stable forward activations and backward gradient magnitudes throughout deep networks, ANCRe enforces an ingoing normalization constraint such that all incoming shortcuts to target layer $j$ form a convex combination:
$$\sum_{i=0}^{j-1} p_{ij} = 1, \quad 0 \le p_{ij} \le 1, \quad p_{ij} = \frac{\exp(c_{ij}/\tau)}{\sum_{k=0}^{j-1} \exp(c_{kj}/\tau)}$$
where $\tau > 0$ is a temperature hyperparameter (defaulting to 0.01 for LLMs and 0.1 for DiTs). This mechanism provides dual stability: algebraically, it bounds and standardizes the input variance to each layer regardless of depth; architecturally, it naturally forms an adaptive ensemble over network depths $\sum_{i=0}^{j-1} p_{ij} f_i(\mathbf{x})$, enabling deeper blocks to dynamically reuse raw low-level features directly from earlier layers.

**3. Lightweight Transformer Integration: Block-Level Sparse Adaptation**

When extending ANCRe to foundation model backbones, adding dense connections across every inner sublayer (both MHSA and FFN) creates unnecessary computational redundancy. Ablation studies reveal that routing connections exclusively to the inputs of Multi-Head Self-Attention modules (block-level granularity) achieves optimal perplexity gains, while FFN-level cross-layer shortcuts provide negligible improvement. Because ANCRe introduces only a scalar routing matrix $\mathbf{C} = \{c_{ij}\}$, a $K$-layer model requires merely $K(K+1)/2$ additional parameters (e.g., 300 scalar values for a 24-layer LLaMA model, representing under 0.0001% of the model size). The operations consist purely of scalar-matrix broadcasting and element-wise additions, preserving hardware execution efficiency with less than 1% throughput drop and below 0.01 GB peak VRAM increase. Furthermore, the design easily accommodates gradient checkpointing and pipeline parallelism by restricting connectivity to checkpointed stages.

## Key Experimental Results

### Main Results
ANCRe was evaluated on pre-training LLaMA language models of varying sizes on the C4 dataset using both standard full pre-training (FullPT) and low-rank gradient projection (GaLore), compared against vanilla cascaded connections, Hyper-Connections (HC), and manifold-constrained hyper-connections (mHC).

| Model Size | Depth | Tokens | Cascaded FullPT PPL (↓) | FullPT + HC | FullPT + mHC | FullPT + ANCRe (Ours) | PPL Reduction |
|---|---|---|---|---|---|---|---|
| LLaMA-60M | 8 | 1.1B | 30.39 | 29.86 | 30.21 | **29.62** | -0.77 |
| LLaMA-130M | 12 | 2.2B | 25.07 | 24.51 | 24.62 | **24.48** | -0.59 |
| LLaMA-350M | 24 | 6.4B | 19.00 | 18.58 | 18.93 | **18.32** | -0.68 |
| LLaMA-1B | 24 | 13.1B | 16.64 | 16.38 | 16.14 | **15.41** | **-1.23** |

Under GaLore pre-training, ANCRe consistently yielded validation improvements: 60M PPL dropped from 34.61 to 33.69, 130M from 25.56 to 24.68, 350M from 19.62 to 19.01, and 1B from 16.55 to 16.45. In terms of training convergence speed, ANCRe matched the final perplexity of cascaded baselines using on average 34.3% fewer training iterations, with the speedup expanding to 1.85× (46% fewer iterations) on the deeper LLaMA-1B.

Across other modalities and model architectures:
- **Diffusion Transformers (ImageNet-1K 256x256, cfg=1.5)**: On DiT-S/2, FID-50K improved from 45.78 to 42.99, IS increased from 33.48 to 35.04, and Precision rose from 46.08% to 48.53%. On DiT-B/2, FID dropped from 22.41 to 20.53, IS surged from 65.27 to 70.45, and Precision increased from 60.75% to 65.91%.
- **Reinforcement Learning with Deep ResNets**: In goal-conditioned sparse-reward locomotion and manipulation environments (Humanoid, Ant Big Maze, Arm Push Hard, Arm Binpick Hard), a 16-layer ResNet equipped with ANCRe matched or surpassed the task performance and sample efficiency of a standard 64-layer ResNet.

### Ablation Study

Ablation investigations on LLaMA-130M and 350M isolate the effects of normalizations, learnability, and hardware overhead.

| Configuration | Normalization | Connection Type | 130M PPL | 350M PPL | Training Stability & Behavior |
|---|---|---|---|---|---|
| No Normalization | None | All $i:j$ (Learnable) | Diverged | Diverged | Unbounded coefficient growth causes numeric explosion |
| Outgoing Normalization | $\sum_{j} p_{ij}=1$ | All $i:j$ (Learnable) | 25.03 | 18.63 | Outgoing energy bounded, but incoming scales fluctuate |
| **Ingoing Normalization** | $\sum_{i} p_{ij}=1$ | All $i:j$ (Learnable) | **24.48** | **18.32** | Preserves input layer variance; lowest validation PPL |
| Fixed Full Connectivity | Ingoing | All $c_{ij}=1/j$ | Diverged | Diverged | Uniform dense connections degrade representation learning |
| Learnable Cascaded Only | Scalar weight | Only $i:i+1$ | 27.18 | 21.72 | Weight scaling without topology reallocation underperforms |
| Fixed First + Previous | Ingoing | Fixed $0:j$ & $j-1:j$ | 25.44 | 19.94 | Hand-crafted heuristics fall short of learned routing |
| Topology Retraining | Ingoing | Freeze learned $p_{ij}$ | 24.48 | 18.49 | Retains virtually all gains; confirms structural value |

In hardware profiling on NVIDIA H100 GPUs:
- **LLaMA-350M (Depth 24)**: Cascaded baseline uses 26.60 GB VRAM with 99.9k tok/s throughput; HC requires 46.76 GB VRAM with throughput collapsing to 43.6k tok/s; ANCRe adds only 300 parameters, maintains 26.60 GB VRAM, and operates at 99.2k tok/s (<1% throughput change).
- **LLaMA-1B (Depth 24)**: Cascaded uses 30.38 GB VRAM at 17.3k tok/s; mHC consumes 58.50 GB VRAM at 10.3k tok/s; ANCRe keeps VRAM at 30.38 GB and preserves full throughput at 17.3k tok/s.

### Key Findings
- **Ingoing normalization is non-negotiable for scale**: Removing normalization causes rapid numerical divergence due to exponential compounding of multi-path activations. Outgoing normalization stabilizes training but exhibits higher loss variance compared to ingoing normalization, which stabilizes layer inputs directly.
- **Learned topologies display interpretable structure and high cross-seed stability**: Visualizing learned coefficient heatmaps $\log(p_{ij})$ reveals a strong global anchor connecting the initial layers (layers 0 and 1) directly to intermediate and deep blocks. Across 3 independent random seeds, pairwise Pearson correlations for learned coefficients reach 0.75-0.92, with dominant incoming shortcut paths agreeing across 73%-81% of layers.
- **Depth scaling efficiency increases with model depth**: The convergence speedup over cascaded baselines grows from 24% on 8-layer models to 46% on 24-layer models, confirming that standard cascaded residuals become more severely bottlenecked as depth increases.

## Highlights & Insights
- **Elevates residual topology from heuristic plumbing to a rigorous optimization frontier**: Proves analytically that the physical routing of residual connections fundamentally changes optimization dynamics from polynomial sublinear rates to exponential linear convergence.
- **Superior Pareto efficiency compared to multi-stream alternatives**: While methods like Hyper-Connections require multiple parallel residual streams that halve hardware throughput and double VRAM usage, ANCRe alters the inter-layer topology directly with trivial scalar operations, unlocking superior perplexity with zero practical memory or latency penalties.
- **Topology transferability enables decoupled training**: Because freezing learned connection weights and retraining from scratch preserves almost all performance gains, teams can identify optimal routing topologies on lightweight proxy models before launching large-scale pre-training runs.

## Limitations & Future Work
- **Theoretical scope is restricted to linear neural networks**: Current proofs of exponential convergence gaps assume linear activation functions and whitened orthogonal inputs. While empirical results validate the findings across complex transformers and diffusion models, theoretical dynamics for nonlinear activation functions and self-attention remain an open challenge.
- **Pipeline parallelism communications in massive models**: In extreme multi-node pipeline-parallel setups (e.g., 70B+ LLMs across multiple nodes), long-range inter-layer residual connections could cross pipeline stages and trigger inter-node communication overhead. Although entropy regularization is proposed to enforce sparsity, extensive large-scale pipeline evaluations remain future work.
- **Kernel fusion implications during auto-regressive decoding**: In deployment, accumulating skip connections from multiple upstream layers could marginally complicate fused residual kernels or KV-cache management during sequential token generation.

## Related Work & Insights
- **vs. Hyper-Connections (HC) & mHC**: HC and mHC expand intra-layer capacity by creating multiple parallel residual streams within each block, incurring substantial parameter and latency costs. ANCRe is orthogonal, focusing exclusively on inter-layer topology, incurring zero channel expansion and negligible hardware overhead.
- **vs. DenseNet**: DenseNet relies on channel concatenation across all preceding layers, causing feature dimensions and memory footprints to grow rapidly with depth. ANCRe employs addition coupled with convex ingoing normalization, keeping hidden dimensions strictly constant.
- **vs. Fixed Long-Range Shortcut Heuristics**: Ad-hoc architectural additions (such as manually adding skip connections every 4 layers) lack adaptability. Experiments show that fixed heuristics perform substantially worse than ANCRe's learned data-driven topologies.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes the first rigorous theoretical link between residual connection topology and exponential convergence gaps, backed by an elegant adaptive reassignment scheme.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive benchmarks spanning LLM pre-training across scales, DiT diffusion models, and deep ResNet reinforcement learning.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear narrative, elegant mathematical formulations, and precise ablation dissections.
- Value: ⭐⭐⭐⭐⭐ Offers an immediately actionable, near-zero-cost architectural enhancement for accelerating the pre-training of modern deep foundation models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Adaptive Width Neural Networks](../../ICLR2026/model_compression/adaptive_width_neural_networks.md)
- [\[CVPR 2026\] Adaptive Depth Lightweight RGB-T Tracking with Holistic Token Routing](../../CVPR2026/model_compression/adaptive_depth_lightweight_rgb-t_tracking_with_holistic_token_routing.md)
- [\[ICLR 2026\] A universal compression theory for lottery ticket hypothesis and neural scaling laws](../../ICLR2026/model_compression/a_universal_compression_theory_for_lottery_ticket_hypothesis_and_neural_scaling_.md)
- [\[AAAI 2026\] BD-Net: Has Depth-Wise Convolution Ever Been Applied in Binary Neural Networks?](../../AAAI2026/model_compression/bd-net_has_depth-wise_convolution_ever_been_applied_in_binary_neural_networks.md)
- [\[CVPR 2026\] Content-Adaptive Hierarchical Hyperprior for Neural Video Coding](../../CVPR2026/model_compression/content-adaptive_hierarchical_hyperprior_for_neural_video_coding.md)

</div>

<!-- RELATED:END -->
