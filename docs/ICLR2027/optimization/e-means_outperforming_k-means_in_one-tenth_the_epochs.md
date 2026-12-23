---
title: >-
  [Paper Note] e-means: Outperforming k-means (in one-tenth the epochs)
description: >-
  [ICLR 2027][Optimization & Theory][k-means Clustering] Mini-batch EMA clustering with cosine annealing, removal-cost dead-cluster revival, and scaling laws beats 25-epoch Lloyd k-means in 0.7-1.6 epochs with 12-102x GPU speedups.
tags:
  - ICLR 2027
  - Optimization & Theory
  - k-means Clustering
  - Exponential Moving Average
  - Scaling Laws
  - Approximate Nearest Neighbor Search
date: 2026-12-19
content_hash: 8316548b3361a6d2
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/optimization/e-means_outperforming_k-means_in_one-tenth_the_epochs/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/optimization/e-means_outperforming_k-means_in_one-tenth_the_epochs/) for clean math rendering, diagrams, and cross-venue search.

# e-means: Outperforming k-means (in one-tenth the epochs)

**Conference**: ICLR 2027  
**arXiv**: [2611.09501](https://arxiv.org/abs/2611.09501)  
**OpenReview**: [https://openreview.net/forum?id=pt14gnV3dl](https://openreview.net/forum?id=pt14gnV3dl)  
**Paper**: [Project Page](https://e-means.github.io)  
**Area**: Optimization & Theory  
**Keywords**: k-means clustering, exponential moving average, scaling laws, approximate nearest neighbor search, balanced clustering  
**Web**: [https://en.papernotes.org/ICLR2027/optimization/e-means_outperforming_k-means_in_one-tenth_the_epochs/](https://en.papernotes.org/ICLR2027/optimization/e-means_outperforming_k-means_in_one-tenth_the_epochs/)  

## TL;DR
This paper introduces `e-means`, a mini-batch exponential moving average (EMA) clustering algorithm equipped with cosine step-size annealing, removal-cost-based dead-cluster revival, dual train/test finalizers, and automatic hyperparameter scaling laws, beating 25-epoch Lloyd k-means (and often greedy k-means++) in 0.7–1.6 epochs with 12–102× GPU wall-clock speedups.

## Background & Motivation
Full-batch Lloyd k-means remains the workhorse for vector indexing, quantization, data curation, and LLM KV-cache compression, yet its cost grows prohibitively on billion-scale embedding collections with millions of centroids. Running the canonical 25 full passes over the dataset is expensive even on modern GPU clusters, and improving convergence quality with greedy k-means++ seeding introduces a sequential bottleneck that can take two orders of magnitude longer than clustering itself.

Existing mini-batch alternatives, led by MacQueen and Sculley's stochastic gradient rules, reduce latency by updating centroids per batch, but they typically plateau at higher distortion than full-batch Lloyd. More importantly, prior mini-batch methods offer no principled rule to adapt batch size and step size to the dataset size $n$, cluster count $k$, and epoch budget $T$, forcing practitioners into costly sweeps on every new dataset. Meanwhile, EMA centroid updates popularized in VQ-VAEs and neural audio codecs were designed for drifting latent distributions with fixed decay constants rather than static MSE minimization.

This paper recasts static k-means through the lens of modern deep learning optimization: because EMA keeps every centroid inside the convex hull of its assigned vectors, it tolerates the large batches and large step sizes that cause SGD and Adam to collapse on modern GPUs. **Core idea: combine cosine-annealed EMA centroid updates, removal-cost dead-cluster revival via principal-axis splitting, zero-overhead train/test finalization, and formulaic scaling laws over $(k, n, T)$ into `e-means`, extended with approximate IVF assignment (`e-means-ivf`) and dual-ascent balanced clustering (`e-means-balanced`).**

## Method

### Overall Architecture
Given $n$ vectors in $\mathbb{R}^d$, target cluster count $k$, and epoch budget $T$, `e-means` outputs $k$ centroids and point assignments without any user-side hyperparameter tuning. It first computes the batch size $B$ and peak step size $\alpha_0$ directly from fitted scaling laws and initializes centroids by uniform random sampling without replacement. Across $T$ shuffled epochs, each mini-batch assigns points to their nearest centroids (optionally accelerated by a two-level IVF index or shifted by per-cluster balancing biases), updates running cluster counts and sums with a cosine-annealed EMA, and triggers removal-cost dead-cluster revival every five batches. At the end of training, a lightweight finalizer computes either last-epoch cluster means for training MSE or slow-EMA centroids for out-of-sample generalization.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input vectors & (k, n, T)<br/>Random centroid init"] --> B["Automatic Hyperparameter Scaling Laws<br/>Power-law formula for B and α0"]
    B --> C["EMA Centroid Updates & Cosine Annealing<br/>Mini-batch assignment & N_j, S_j update"]
    C -->|Large-scale / Balanced| D["Scalable & Balanced Variants<br/>e-means-ivf / e-means-balanced"]
    D --> E["Removal-Cost Dead-Cluster Revival<br/>Every 5 batches, split donor along principal axis"]
    C -->|Every 5 batches| E
    E -->|Next batch| C
    E -->|Training done| F["Dual Finalization Strategies<br/>Last-epoch mean / Slow EMA"]
    F --> G["Output final centroids & assignments"]
```

### Key Designs

**1. Automatic Hyperparameter Scaling Laws: Eliminating Grid Search Across Problem Scales**

A major barrier to deploying mini-batch k-means in practice is that optimal batch sizes and learning rates shift dramatically with $n$, $k$, and $T$. To remove manual tuning, the authors run 75,000 optimization sweeps exclusively on the DEEP dataset spanning $10^5 \le n \le 10^8$ and $256 \le k \le 65{,}536$ (with $n/k \ge 8$) and fit two log-linear power laws: one predicting the optimal peak step $\alpha_0$ for any $(k, n, T, B)$, and one predicting the "knee" batch size $B$ where validation MSE rises by at most $+0.2\%$ above its floor:

$$\alpha_0 = \min\!\left(0.824\, k^{-0.46} B^{0.90} n^{-0.45} T^{-0.11},\; 1\right), \qquad B = 0.035\, k^{0.13} n^{0.88} T^{0.81}$$

The predicted $B$ is rounded to the nearest power of two and capped at $n$; for $n > 2\text{M}$, $B$ is divided by 8 ($b_c = 0.0044$) since smaller batches already saturate GPU throughput while improving quality. Despite being fitted on a single dataset, both laws extrapolate across unseen modalities (SIFT, SPACEV, DINO10B, VIBE) and orders-of-magnitude larger scales with median out-of-distribution regret of only 0.07% for $\alpha_0$ and 0.19% (0.07% at knee/8) for $B$.

**2. EMA Centroid Updates & Cosine Annealing: Stable Convergence at Hardware-Friendly Batch Sizes**

While SGD, Adam, and SparseAdam match EMA at small batches, they degrade or diverge at the large batches required for high GPU utilization because unconstrained gradient steps can push centroids outside the convex hull of assigned points. `e-means` maintains running counts $N_j$ and sums $S_j$ per cluster, initialized with $N_j = 10^{-10}$ and $S_j = N_j c_j^{(0)}$ so that initial centroids are read out exactly on step one while carrying negligible inertia thereafter. Given batch counts $n_j$ and sums $s_j$, the statistics update as:

$$N_j \leftarrow \gamma N_j + (1-\gamma) n_j, \qquad S_j \leftarrow \gamma S_j + (1-\gamma) s_j, \qquad c_j = \frac{S_j}{N_j}$$

Instead of keeping a constant decay as in VQ-VAE, the effective step size $\alpha = 1 - \gamma$ follows a cosine schedule from $\alpha_0$ down to $0.1\alpha_0$. This allows aggressive early exploration followed by fine-grained stabilization, lowering training MSE by 0.28%–0.92% across all eight tested configurations relative to a validation-tuned constant step while matching its test MSE.

**3. Removal-Cost Dead-Cluster Revival: Recycling Redundant Centroids Without Dropping Rare Clusters**

Empty or near-empty clusters waste representational capacity, yet reviving them by resampling random points (as in VQ-VAE) or thresholding raw cluster mass mistakenly discards small but isolated clusters that cover rare regions of the embedding space. Every five batches, `e-means` estimates each cluster's removal cost $R_i$ via an EMA of $\sum (d_2(x) - d_1(x))$—the error increase if its points fell back to their second-nearest centroids—and flags clusters with $R_i = 0$ or $R_i < 0.3\,R_{\mathrm{med}}$ as revival candidates. Simultaneously, it tracks each cluster's principal variance direction $U_j$ using an EMA version of Oja's rule, whose norm $\|U_j\|$ estimates the Gaussian split gain $(2/\pi)\|U_j\|$.

Candidates are sorted by ascending removal cost and paired with non-candidate donors sorted by descending split gain; a relocation occurs only if the donor's estimated error reduction exceeds the candidate's removal cost. Each accepted pair splits the donor along its principal axis $u_j$ to $c_j \pm \sqrt{2\|U_j\|/(\pi N_j)}\,u_j$ and halves the donor's running statistics. Over 90% of revivals occur within the first three checks, slashing dead-cluster rates on DEEP* 1M from 31.6% down to 0.1%.

**4. Scalable & Balanced Variants: `e-means-ivf` and `e-means-balanced`**

When $k$ reaches millions, exhaustive distance computation dominates runtime. `e-means-ivf` indexes the centroids with a two-level inverted file (IVF): $K_{\mathrm{IVF}}$ meta-centroids are trained once on a data sample before clustering, centroids are re-bucketed after updates, and each training point probes only the $L_{\mathrm{IVF}}$ nearest buckets, cutting per-batch distance computations from $kB$ to $BK_{\mathrm{IVF}} + kBL_{\mathrm{IVF}}/K_{\mathrm{IVF}}$. Combined with sequential SSD batch prefetching and multi-GPU centroid sharding, `e-means-ivf` clusters 10B DINOv3 vectors into 16.7M centroids on one 8-H100 node in 9.01 GPU-hours.

For retrieval indexes and sharded storage requiring uniform cluster sizes, `e-means-balanced` adds a learnable scalar bias $b_j$ per cluster so assignment minimizes $\|x - c_j\|^2 - b_j$. Acting as Lagrange multipliers for the equal-size constraint, biases are updated every batch via cheap dual ascent scaled by the running mean squared distance $\bar{D}$ and cosine decay $\sigma$, paired with a loosening capacity cap to prevent early collapse. Splitting $b_j$ into non-negative upper/lower parts further supports arbitrary size bands $[\ell\bar{c}, h\bar{c}]$. Training runs a 15-epoch joint phase followed by a 10-epoch frozen-centroid polishing phase; for IVF retrieval, dropping the biases at index time preserves zero query-time overhead while consistently boosting Recall@10.

**5. Dual Finalization Strategies: Zero-Cost Targeting of Train or Out-of-Sample MSE**

Because EMA weights retain historical lag, the paper introduces two negligible-cost finalizers that can even be produced simultaneously from one run. For training MSE (the default), last-epoch-mean records assignments during the final pass (locally reassigning stale points affected by late-epoch revivals) and replaces each centroid with the exact mean of its assigned points. For out-of-sample generalization, a parallel slow-EMA accumulator tracks assigned points with a slower constant decay without influencing assignments, acting as a regularizer whose test-MSE benefit grows as $n/k$ decreases.

### Loss & Training
The algorithm minimizes the standard k-means objective $\text{MSE}(X, \mathcal{C}) = \frac{1}{n}\sum_{i=1}^{n}\|x_i - c_{a(i)}\|^2$. Every experiment uses the scaling-law predictions for $B$ and $\alpha_0$ with zero per-dataset tuning and uniform random initialization (greedy k-means++ improves MSE by only 0.05%–0.07% while costing ~100× more wall-clock time than training). On GPU, custom NVIDIA CuTe DSL kernels fuse tiled distance computation and top-1 reduction in BF16, FP8 (E4M3), or INT8—computing centroid norms from the same quantized centroids as the dot product to preserve valid squared distances—while accumulating counts, sums, and EMA states in FP32. Across all tested benchmarks, FP8 and INT8 assignments stay within 0.11% of BF16 test MSE.

## Key Experimental Results

### Main Results
Evaluations span DEEP, SIFT, SPACEV, SimSearchNet++, the newly introduced 10B-vector DINO10B benchmark, and 11 VIBE embedding datasets. Table 1 (from Table 4 in the paper) reports the epochs and H100 wall-clock speedup required for `e-means` to beat Flash-KMeans at 25 epochs on test MSE:

| Scale $n$ | Clusters $k$ | DEEP* (ep / speedup) | DINO10B (ep / speedup) | SPACEV (ep / speedup) | SimSearchNet++ (ep / speedup) |
|-----------|--------------|----------------------|------------------------|-----------------------|-------------------------------|
| 1M | 16,384 | 1.4 / 14.8× | 1.2 / 19.6× | 1.6 / 15.2× | 1.2 / 13.4× |
| 10M | 65,536 | 1.4 / 29.8× | 1.0 / 31.8× | 1.4 / 21.7× | 0.9 / 35.0× |
| 100M | 262,144 | 1.4 / 35.2× | 1.0 / 38.9× | 1.2 / 40.2× | 0.9 / 53.4× |
| 1B (8 GPU) | 1,048,576 | 1.0 / 51.3× | 1.0 / 64.7× | 0.8 / 66.6× | 0.7 / 102.1× |

At fixed epoch budgets (Table 2, from Table 5; median test MSE over 10 seeds), randomly initialized `e-means` beats 25-iteration random Flash-KMeans in 3 epochs and outperforms 25-iteration greedy k-means++ Flash-KMeans in 5 epochs across all 8 configurations:

| Dataset ($n, k$) | Scale | e-means (3 ep) | e-means (5 ep) | Flash-KMeans rand (25 it) | Flash-KMeans k-means++ (25 it) |
|------------------|-------|----------------|----------------|---------------------------|--------------------------------|
| DEEP* (1M, 16k) | $10^{-1}$ | 3.8652 | **3.8584** | 3.8926 | 3.8706 |
| SIFT (1M, 16k) | $10^{-1}$ | 1.9601 | **1.9570** | 1.9709 | 1.9638 |
| SPACEV (1M, 16k) | $10^{3}$ | 7.1547 | **7.1343** | 7.2313 | 7.1952 |
| SimSearchNet++ (1M, 16k) | $10^{5}$ | 1.1285 | **1.1274** | 1.1356 | 1.1334 |
| DEEP* (10M, 65k) | $10^{-1}$ | 3.4081 | **3.4040** | 3.4231 | 3.4141 |
| SIFT (10M, 65k) | $10^{-1}$ | 1.9568 | **1.9542** | 1.9615 | 1.9607 |
| SPACEV (10M, 65k) | $10^{3}$ | 6.3223 | **6.3107** | 6.3764 | 6.3556 |
| SimSearchNet++ (10M, 65k) | $10^{5}$ | 1.0863 | **1.0849** | 1.0951 | 1.0914 |

On the full DINO10B dataset ($n = 10^{10}, k = 2^{24} \approx 16.7\text{M}$), exact 25-epoch Lloyd consumes 6,784 GPU-hours across 64 machines (test MSE $12.685 \times 10^4$), whereas `e-means-ivf` (IVF4096, $L_{\mathrm{IVF}}=4$) surpasses it in 1.5 epochs ($12.676 \times 10^4$, -0.064%) using only 9.01 GPU-hours on a single 8-GPU node (~1.1 hours wall-clock)—an 86× compute reduction over exact `e-means` (779 GPU-hours).

### Ablation Study
Component ablation on DEEP* ($n = 10^6, k = 16{,}384, T = 3$ epochs, median over 30 seeds; Table 1 in the paper):

| Config | Train MSE | Test MSE | Note |
|--------|-----------|----------|------|
| Full `e-means` | 0.3594 | 0.3865 | default recipe (random init + last-epoch mean) |
| w/o cosine schedule | 0.3606 (+0.33%) | 0.3865 (-0.01%) | retuned fixed step worsens train MSE |
| w/o dead-cluster revival | 0.3720 (+3.51%) | 0.3966 (+2.62%) | largest drop; 31.6% of clusters die |
| revival by resampling | 0.3692 (+2.74%) | 0.3928 (+1.62%) | VQ-VAE-style resampling still leaves 28.9% dead |
| w/o finalization | 0.3598 (+0.12%) | 0.3866 (+0.01%) | raw EMA centroids slightly hurt train MSE |
| slow EMA finalizer | 0.3629 (+0.98%) | **0.3859 (-0.17%)** | trades train MSE for better test generalization |
| k-means++ init | **0.3592 (-0.05%)** | 0.3863 (-0.07%) | marginal gain at ~100× initialization overhead |

### Key Findings
- **Dead-cluster revival drives the single largest gain**: disabling revival increases train/test MSE by +3.51%/+2.62% on DEEP* 1M and leaves over 5,100 clusters dead, while removal-cost selection with principal-axis splitting outperforms both mass-based revival and batch resampling.
- **Speedups widen with scale**: larger datasets yield more mini-batch updates per epoch, reducing the epochs needed to match 25-epoch Lloyd from 1.2–1.6 at 1M down to 0.7–1.0 at 1B, translating into 51–102× GPU speedups at 1B (and 12.2–22.8× GPU / 12.5–33.2× CPU speedups across the 11 VIBE datasets).
- **Superior converged optima**: across 40-seed convergence distributions and against exact global optima computed by the authors' dynamic-programming solver `OptiKM` at tiny scale ($n \le 40$), `e-means` consistently reaches lower losses than both random and greedy k-means++ Lloyd.
- **Balanced clusters directly improve IVF retrieval**: `e-means-balanced` attains near-exact balance ($\mathrm{IF}-1 \in [5\times 10^{-5}, 6\times 10^{-4}]$) within -1.5% to +0.9% of unbalanced Lloyd MSE; as an IVF index, it improves Recall@10 across all 16 tested configurations by +0.2 to +3.1 points while cutting scanned-vector variance (CV) by 80%–96%.

## Highlights & Insights
- **Scaling laws make mini-batch clustering plug-and-play**: condensing hyperparameter selection into two compact power laws fitted on a single dataset eliminates the tuning overhead that historically kept practitioners on full-batch Lloyd.
- **Convex-hull stability explains EMA's advantage over SGD/Adam**: Appendix G demonstrates that large-batch training demands large steps where SGD overshoots and collapses, whereas EMA's weighted average stays strictly inside the convex hull of assigned points—a principle directly transferable to large-batch codebook learning in VQ-VAEs and prototype-based routing.
- **Online Oja-rule axis splitting avoids covariance overhead**: estimating each cluster's principal axis via a first-order EMA lets `e-means` place split centroids at exact Gaussian half-means in $O(d)$ memory, removing over half a donor cluster's error in a single split while preserving small isolated clusters.
- **Dual-ascent biases unlock billion-scale balanced clustering**: inspired by auxiliary-loss-free MoE load balancing, adding one learnable scalar per cluster keeps mini-batch assignment fully parallel, bypassing the point-by-point sequential bottleneck of Exclusive Lasso and BKM revisited.

## Limitations & Future Work
- **No explicit dependence on intrinsic dimensionality**: the scaling laws were calibrated on high-dimensional real embeddings and omit local intrinsic dimensionality, which is difficult to estimate a priori; on synthetic isotropic Gaussian and uniform cube data, running too many epochs can slightly overfit test MSE.
- **IVF index parameters remain outside the scaling laws**: while core `e-means` requires no tuning, `e-means-ivf` still relies on sweeping $K_{\mathrm{IVF}}$ and $L_{\mathrm{IVF}}$ across scales to locate the optimal speed-accuracy operating point.
- **Integration with CPU pruning and streaming drift**: orthogonal accelerations such as ADSampling distance pruning (SuperKMeans) on CPU and adaptive cosine restarts for non-stationary data streams remain open directions for extending `e-means`.

## Related Work & Insights
- **vs Lloyd / Faiss / Flash-KMeans**: these libraries accelerate each full-batch pass via SIMD or fused GPU tiling, yet remain bound by 25+ epochs; `e-means` cuts the required epochs by an order of magnitude while matching Flash-KMeans's tiled CuTe kernel efficiency and converging to lower MSE.
- **vs Sculley (2010) / Staleness-Reduction (2024)**: classical mini-batch k-means uses decaying-step SGD that requires per-dataset tuning and typically converges to worse distortion than Lloyd; `e-means` resolves both issues via convex-hull-preserving cosine EMA, removal-cost revival, and universal scaling laws.
- **vs VQ-VAE EMA Codebooks**: VQ-VAE EMA tracks moving encoder distributions with fixed decay and random dead-code resampling; `e-means` specializes EMA to static MSE minimization with cosine annealing, principal-axis splitting, and train/test finalizers.
- **vs Exclusive Lasso / BKM Revisited**: prior balanced clustering methods couple point assignments via size penalties and must assign points sequentially; `e-means-balanced` preserves full mini-batch parallelism via dual bias updates and dominates their distortion-imbalance Pareto frontier.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Brings together EMA, cosine annealing, scaling laws, and dual balanced assignment into a remarkably cohesive re-engineering of classic k-means.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Exhaustive evaluation from 1M to 10B (including the new DINO10B benchmark), CPU/GPU kernels, IVF retrieval, and exact global optima via OptiKM.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp, well-structured, and balanced between algorithmic intuition, theoretical grounding, and low-level systems details.
- Value: ⭐⭐⭐⭐⭐ Strong candidate to replace 25-epoch Lloyd as the default large-scale clustering algorithm for vector search, quantization, and data curation.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Angle k-means: Accelerating Exact k-means via Angular Relationships](../../ICLR2026/optimization/angle_k-means.md)
- [\[ICLR 2026\] Scalable Second-Order Riemannian Optimization for K-means Clustering](../../ICLR2026/optimization/scalable_second-order_riemannian_optimization_for_k-means_clustering.md)
- [\[NeurIPS 2026\] Flash-KMeans: Fast and Memory-Efficient Exact K-Means](../../NeurIPS2026/optimization/flash_kmeans_fast_and_memory_efficient_exact_k_means.md)
- [\[AAAI 2026\] Convex Clustering Redefined: Robust Learning with the Median of Means Estimator](../../AAAI2026/optimization/convex_clustering_redefined_robust_learning_with_higher_order_norms_and_beyond.md)
- [\[ICLR 2027\] Stochastic Non-Smooth Convex Optimization with Unbounded Gradients](stochastic_non-smooth_convex_optimization_with_unbounded_gradients.md)

</div>

<!-- RELATED:END -->
