---
title: >-
  [Paper Note] Dependency-Guided Parallel Decoding in Discrete Diffusion Language Models
description: >-
  [NeurIPS 2026][LLM (Other)][discrete diffusion language models] To address the distributional mismatch caused by strongly dependent tokens in parallel unmasking for discrete diffusion language models, this paper proposes DEMASK, a lightweight dependency predictor that estimates pairwise conditional influence matrices in a single forward pass and greedily unmasks approximately independent positions with provable total variation error bounds, achieving a 1.7–2.2× speedup while…
tags:
  - "NeurIPS 2026"
  - "LLM (Other)"
  - "discrete diffusion language models"
  - "parallel decoding"
  - "dependency prediction"
  - "non-autoregressive generation"
  - "total variation distance bound"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_nlp/dependency_guided_parallel_decoding_in_discrete_diffusion_language_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_nlp/dependency_guided_parallel_decoding_in_discrete_diffusion_language_models/) for clean math rendering, diagrams, and cross-venue search.

# Dependency-Guided Parallel Decoding in Discrete Diffusion Language Models

**Conference**: NeurIPS 2026  
**arXiv**: [2604.02560](https://arxiv.org/abs/2604.02560)  
**Code**: [https://github.com/liranringel/DEMASK](https://github.com/liranringel/DEMASK)  
**Area**: LLM (Other)  
**Keywords**: discrete diffusion language models, parallel decoding, dependency prediction, non-autoregressive generation, total variation distance bound  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_nlp/dependency_guided_parallel_decoding_in_discrete_diffusion_language_models/](https://en.papernotes.org/NeurIPS2026/llm_nlp/dependency_guided_parallel_decoding_in_discrete_diffusion_language_models/)  

## TL;DR
To address the distributional mismatch caused by strongly dependent tokens in parallel unmasking for discrete diffusion language models, this paper proposes DEMASK, a lightweight dependency predictor that estimates pairwise conditional influence matrices in a single forward pass and greedily unmasks approximately independent positions with provable total variation error bounds, achieving a 1.7–2.2× speedup while matching or improving accuracy.

## Background & Motivation
Discrete diffusion language models (dLLMs) generate sequences by iteratively unmasking tokens, departing from the strict left-to-right autoregressive paradigm. By leveraging bidirectional context, dLLMs naturally offer the opportunity to unmask multiple tokens simultaneously within a single diffusion step, substantially cutting down the required number of forward passes. However, scaling parallel decoding exposes an inherent probabilistic flaw: while the true model conditional factorizes via the chain rule, parallel sampling independently draws from a factorized product of per-token marginal distributions across the selected positions. When selected positions exhibit strong mutual dependencies, treating them as conditionally independent causes severe output corruption. A quintessential failure appears in mathematical expressions like "1 + □ = □": both masked slots independently favor common digits such as "2" or "3", but parallel sampling often yields nonsensical combinations like "1 + 2 = 5" because neither position conditions on the other.

Prior decoding techniques attempt to mitigate this marginal-joint discrepancy indirectly through confidence heuristics (such as lowest entropy or highest top-1 probability), distribution stability across time (such as KL divergence in KLASS), or scheduled remasking. Because these methods treat each token in isolation without explicitly accounting for inter-token conditional dependence, parallel decoding performance degrades sharply as the number of parallel unmasked tokens increases. Conversely, methods that explicitly test or model token dependencies either incur heavy computational burdens (requiring $\mathcal{O}(\log |M|)$ forward passes per step) or rely on auxiliary autoregressive models that counteract the efficiency of discrete diffusion.

The core opportunity identified here is that if a model can rapidly detect which masked positions are approximately conditionally independent within the current context, they can be unmasked simultaneously with negligible distributional distortion. **Core idea: attach a lightweight bilinear dependency predictor to the top-layer hidden states of a frozen diffusion model to estimate pairwise total variation (TV) dependency matrices in a single forward pass, and employ a greedy selection strategy with confidence filtering to identify token subsets with cumulative dependency strictly bounded by $\tau$, theoretically bounding the total variation distance to the true joint distribution under a validated sub-additivity assumption.**

## Method

### Overall Architecture
DEMASK operates as an iterative diffusion decoding loop. Each denoising cycle consists of three sequential phases: single forward pass feature extraction, greedy subset selection, and parallel sampling with context updating. Given prompt tokens $X$ and previously resolved tokens $Y_U$, the frozen backbone executes a standard denoising forward pass to yield masked token probability distributions alongside final-layer hidden representations. The attached lightweight dependency predictor consumes these hidden states and computes a pairwise total variation dependency matrix $\hat{\mathbf{D}}$. Greedy subset selection then filters positions by top-1 confidence and iteratively gathers the largest subset $S$ whose accumulated pairwise dependency does not exceed a user-specified budget $\tau$. Finally, candidate tokens in $S$ are sampled in parallel and merged into the visible sequence until no masked tokens remain.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Context and Masked Sequence<br/>X, Y_U, M"] --> B["Forward Pass & Hidden State Extraction<br/>Obtain distributions P_hat and hidden states H"]
    B --> C["Bilinear Dependency Predictor<br/>Predict pairwise TV matrix D_hat"]
    C --> D["Greedy Position Subset Selection<br/>Confidence filtering and cumulative dependency bound"]
    D --> E["Parallel Sampling & State Update<br/>Sample at selected positions S and update Y_U"]
    E -->|Masked tokens remain| B
    E -->|M is empty| F["Output Final Generated Sequence"]
```

### Key Designs

**1. Bilinear Dependency Predictor: Single-Pass Estimation of Pairwise Total Variation Dependencies**

To avoid the prohibitive $\mathcal{O}(|M|)$ forward passes required to compute exact conditional distribution shifts for every masked position, DEMASK employs a lightweight module inspired by scaled dot-product attention. The true pairwise dependency of position $m_i$ on position $m_j$ is defined as the expected total variation (TV) distance between marginal and conditional distributions when token $y_{m_j}$ is revealed:
$$D_{i,j} = \mathbb{E}_{Y_{m_j} \sim P_\theta(\cdot \mid X, Y_U)} \left[ \text{TV}\left( P_\theta(Y_{m_i} \mid X, Y_U), P_\theta(Y_{m_i} \mid X, Y_U, Y_{m_j}) \right) \right]$$
The predictor attaches directly to the final-layer hidden representations $\mathbf{H} \in \mathbb{R}^{|M| \times d}$ at masked positions. Learned query and key projections $\mathbf{W}_Q, \mathbf{W}_K \in \mathbb{R}^{d \times d}$ project hidden states into an asymmetric bilinear score passed through a sigmoid function $\sigma(\cdot)$ to guarantee outputs strictly within $[0, 1]$. At inference time, the two projections are pre-multiplied into a single matrix $\mathbf{W} = \mathbf{W}_Q \mathbf{W}_K^\top$, allowing direct computation in a single matrix multiplication:
$$\hat{D}_{i,j} = \sigma\left( \frac{\mathbf{h}_i \mathbf{W} \mathbf{h}_j^\top}{\sqrt{d}} \right)$$
Diagonal entries are zeroed out as self-dependencies are irrelevant. For a 7B backbone with hidden dimension $d = 3584$, the predictor introduces only $2d^2 \approx 26\text{M}$ parameters, which is negligible relative to the base model.

**2. Greedy Position Subset Selection: Balancing Left-to-Right Prior, Confidence Filtering, and Cumulative Dependency Bounds**

Equipped with predicted matrix $\hat{\mathbf{D}}$ and token top-1 probabilities $p_{\text{top1}}$, the greedy selection algorithm begins by selecting the leftmost masked position $s_1 = \min(M)$. This incorporates the natural sequential structure of language reasoning, where preceding context anchors downstream semantics. Next, to prevent committing to tokens that are conditionally independent but inherently uncertain due to missing surrounding context, the algorithm filters unselected positions through a confidence threshold: $\mathcal{C} = \{c \in M \setminus S \mid p_{\text{top1}}[c] > \gamma\}$. From this candidate pool, it iteratively selects the position $c^*$ that minimizes the marginal increase in dependency against already chosen positions:
$$c^* = \arg\min_{c \in \mathcal{C}} \sum_{s \in S} \hat{D}_{\pi(c), \pi(s)}$$
The position $c^*$ is added to subset $S$ and its dependency is accumulated into $\mathcal{D}_{\text{accum}}$ as long as $\mathcal{D}_{\text{accum}} + \sum_{s \in S} \hat{D}_{\pi(c^*), \pi(s)} \le \tau$. When no candidate satisfies the threshold or when the candidate pool is exhausted, subset expansion terminates immediately, and the selected tokens are unmasked in parallel.

**3. Theoretical Guarantees via Sub-Additivity: Bounding Distributional Total Variation Distance**

Standard parallel decoding approximates the joint conditional $P_\theta(Y_S \mid X, Y_U)$ with the product of marginals $Q_\theta(Y_S \mid X, Y_U) = \prod_{i \in S} P_\theta(Y_i \mid X, Y_U)$. Under the sub-additivity assumption—stating that the joint TV influence of multiple preceding variables does not exceed the sum of individual pairwise TV distances:
$$\mathbb{E}_{Y_{s_{<t}}}\left[ \text{TV}\left( P_\theta(Y_{s_t} \mid X, Y_U), P_\theta(Y_{s_t} \mid X, Y_U, Y_{s_{<t}}) \right) \right] \le \sum_{j=1}^{t-1} D_{\pi(s_t), \pi(s_j)}$$
a telescoping sum over intermediate hybrid distributions combined with the triangle inequality establishes that $\text{TV}(P_\theta(Y_S \mid X, Y_U), Q_\theta(Y_S \mid X, Y_U)) \le \tau$. Through the maximal coupling theorem, this theoretical bound directly guarantees that the probability of parallel sampling deviating from true joint sampling is bounded by at most $\tau$.

### Loss & Training
The dependency predictor is trained through an efficient two-phase decoupled pipeline:
1. **TV Cache Generation**: On 100K prompt-response pairs from the Tulu 3 SFT Mixture, random masking ratios $t \sim \text{Uniform}(0, 1)$ are applied. For each masked position $m_j$, a realization $y_{m_j}$ is drawn from the model's conditional distribution, and full backbone forward passes compute the empirical TV distance $D_{i,j}(y_{m_j})$ across all positions $i$. Generating 500K cached samples requires 3.5 hours on 8 $\times$ H200 GPUs.
2. **Predictor Optimization**: Keeping the 7B backbone frozen in bfloat16, the 26M-parameter predictor is trained in float32 by minimizing the mean squared error over all off-diagonal pairs:
$$\mathcal{L} = \frac{1}{\sum_{b=1}^B (|M^{(b)}|^2 - |M^{(b)}|)} \sum_{b=1}^B \sum_{i \ne j} \left( \hat{D}_{i,j}^{(b)} - D_{i,j}^{(b)}(y_{m_j}^{(b)}) \right)^2$$
Because realizations $y_{m_j}$ are sampled directly from $P_\theta(\cdot \mid X, Y_U)$, the MSE objective naturally causes the predictor to converge to the conditional expectation $D_{i,j}$. Optimization uses AdamW with learning rate $10^{-5}$, weight decay 0.01, and a cosine learning rate schedule with 5% warmup for 5 epochs (taking approximately 95 minutes on 8 $\times$ H200 GPUs).

## Key Experimental Results

### Main Results
DEMASK is evaluated on Dream-7B across MMLU-Pro (reasoning), GSM8K (math), HumanEval (code), and MBPP (code). All methods uniformly incorporate an EOS early-stopping optimization. Speedups are normalized against the Entropy baseline (1 token per step). Average accuracy excludes GSM8K, which was reserved for hyperparameter tuning.

| Method | MMLU-Pro (%) | GSM8K (%) | HumanEval (%) | MBPP (%) | Avg (%) | Relative Speedup |
|---|---|---|---|---|---|---|
| Entropy (1 tok) | 43.9 ± 0.4 (1.0×) | 81.2 ± 1.1 (1.0×) | 53.7 ± 3.9 (1.0×) | 58.0 ± 2.2 (1.0×) | 51.8 | 1.0× |
| Entropy (2 tok) | 39.7 ± 0.4 (2.0×) | 76.7 ± 1.2 (2.2×) | 31.1 ± 3.6 (1.1×) | 43.8 ± 2.2 (1.3×) | 38.2 | 1.5× |
| Top-1 (1 tok) | 45.5 ± 0.4 (1.0×) | 81.2 ± 1.1 (1.0×) | 53.7 ± 3.9 (1.0×) | 58.0 ± 2.2 (1.0×) | 52.4 | 1.0× |
| Top-1 (2 tok) | 43.5 ± 0.4 (2.0×) | 76.7 ± 1.2 (2.1×) | 31.1 ± 3.6 (1.1×) | 43.8 ± 2.2 (1.4×) | 39.5 | 1.5× |
| Token Order (1 tok) | 45.7 ± 0.4 (1.3×) | 80.7 ± 1.1 (1.1×) | 55.5 ± 3.9 (1.3×) | 57.8 ± 2.2 (1.5×) | 53.0 | 1.3× |
| Token Order (2 tok) | 43.6 ± 0.4 (2.8×) | 73.8 ± 1.2 (2.1×) | 24.4 ± 3.4 (1.1×) | 40.8 ± 2.2 (1.5×) | 36.2 | 1.8× |
| KLASS (Kim et al., 2025) | 45.7 ± 0.4 (1.3×) | 82.0 ± 1.1 (1.1×) | 55.5 ± 3.9 (1.1×) | 58.2 ± 2.2 (1.6×) | 53.1 | 1.3× |
| **DEMASK (Ours)** | **47.5 ± 0.4 (1.7×)** | **82.8 ± 1.0 (1.8×)** | **54.9 ± 3.9 (1.7×)** | **57.6 ± 2.2 (2.2×)** | **53.3** | **1.9×** |

### Ablation Study
Evaluation of the EOS token early termination optimization, showing raw wall-clock generation time (in minutes) and task accuracy:

| Benchmark | DEMASK Acc (%) | DEMASK Time (min) | KLASS Acc (%) | KLASS Time (min) | Note |
|---|---|---|---|---|---|
| MMLU-Pro | 47.6 | 89.6 | 45.7 | 126.7 | DEMASK achieves both higher accuracy and lower runtime |
| GSM8K | 83.7 | 10.1 | 82.6 | 14.3 | DEMASK reduces inference latency by 29.4% over KLASS |
| HumanEval | 58.5 | 5.8 | 54.3 | 4.1 | Without EOS optimization, KLASS trivially unmasks trailing EOS tokens |
| MBPP | 56.6 | 19.3 | 57.0 | 6.9 | Long pre-allocated sequence buffers inflate unoptimized speedups in KLASS |

### Key Findings
- **Catastrophic Degradation of Unconstrained Parallelism**: Forcing naive 2-token unmasking per step severely degrades accuracy across all baselines (e.g., HumanEval accuracy for Top-1 drops from 53.7% to 31.1%). In contrast, DEMASK dynamically identifies truly independent subsets, maintaining 54.9% accuracy with a 1.7× speedup.
- **Empirical Validation of Sub-Additivity**: On 5,000 prompt-response pairs evaluated across various subset sizes $|S| \in \{1, \dots, 6\}$, empirical slack measurements $\text{RHS} - \text{LHS}$ demonstrate that violations of Assumption 4.1 occur in less than 6% of cases. Furthermore, mean slack expands as subset size grows, reinforcing the safety of the theoretical bound in practice.
- **Superior Pareto Frontier**: Hyperparameter sweeps across dependency threshold $\tau \in [0.001, 0.5]$ and confidence threshold $\gamma \in [0.1, 0.9]$ confirm that DEMASK strictly dominates KLASS across all accuracy-versus-diffusion-step trade-offs.

## Highlights & Insights
- **Pairwise TV Dependency Projection**: Formulating joint conditional divergence as an aggregated pairwise total variation problem enables accurate dependency modeling in $\mathcal{O}(1)$ forward passes instead of $\mathcal{O}(|M|)$ brute-force evaluations.
- **Bilinear Weight Fusion for Zero Latency Overhead**: Decoupling $\mathbf{W}_Q$ and $\mathbf{W}_K$ ensures smooth optimization during training, while pre-fusing them into $\mathbf{W} = \mathbf{W}_Q \mathbf{W}_K^\top$ eliminates redundant matrix operations during inference.
- **Rigorous Maximal Coupling Grounding**: Grounding the greedy cumulative bound $\tau$ in maximal coupling properties bridges heuristic parallel decoding algorithms with formal probabilistic guarantees.

## Limitations & Future Work
- **Theoretical Dependency on Zero Predictor Error**: Theorem 4.2 guarantees total variation bounds assuming the true matrix $\mathbf{D}$; the perturbation impact of generalization errors in $\hat{\mathbf{D}}$ lacks formal non-asymptotic bounds.
- **Single Backbone Exploration**: Current experiments are conducted exclusively on Dream-7B. Validating the methodology across scratch-trained masked diffusion models like LLaDA 8B and 100B remains future work.
- **Static Global Thresholds**: Hyperparameters $\tau$ and $\gamma$ remain constant throughout all diffusion steps, whereas schedule-adaptive thresholds that dynamically loosen or tighten according to corruption level $t$ could further optimize decoding velocity.

## Related Work & Insights
- **vs. KLASS (Kim et al., 2025)**: KLASS relies on temporal stability across adjacent denoising steps via KL divergence but evaluates tokens independently; DEMASK directly captures cross-token interactions, preventing coupled tokens from being sampled simultaneously.
- **vs. PUNT (Azangulov et al., 2025)**: PUNT performs divide-and-conquer conditional independence testing requiring $\mathcal{O}(\log |M|)$ forward passes per step; DEMASK predicts full dependencies in a single forward pass without recursive inference calls.
- **vs. APD (Israel et al., 2025)**: APD integrates an external autoregressive model to adjust joint probabilities; DEMASK operates entirely within the native diffusion model's latent representation via a lightweight 26M-parameter head.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulating single-pass TV dependency estimation and linking greedy cumulative bounds to total variation limits is an elegant and pioneering approach.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Comprehensive evaluation across reasoning, math, and code benchmarks, supported by Pareto sweeps and empirical sub-additivity validation.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear mathematical derivations, cohesive narrative flow, and precise architectural descriptions.
- Value: ⭐⭐⭐⭐⭐ Provides a crucial, mathematically grounded foundation for practical, lossless parallel generation in discrete diffusion LLMs.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] DMax: Aggressive Parallel Decoding for dLLMs](dmax_aggressive_parallel_decoding_for_dllms.md)
- [\[NeurIPS 2026\] DAWN: Dependency-Aware Fast Inference for Diffusion LLMs](dawn_dependency_aware_fast_inference_for_diffusion_llms.md)
- [\[NeurIPS 2026\] Constrained Decoding for Diffusion Language Models via Efficient Inference over Finite Automata](constrained_decoding_for_diffusion_language_models_via_efficient_inference_over.md)
- [\[NeurIPS 2026\] Confidence-Based Decoding is Provably Efficient for Diffusion Language Models](confidence_based_decoding_is_provably_efficient_for_diffusion_language_models.md)
- [\[NeurIPS 2026\] Continuous Diffusion Scales Competitively with Discrete Diffusion for Language](continuous_diffusion_scales_competitively_with_discrete_diffusion_for_language.md)

</div>

<!-- RELATED:END -->
