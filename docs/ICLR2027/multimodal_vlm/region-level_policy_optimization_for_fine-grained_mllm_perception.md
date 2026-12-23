---
title: >-
  [Paper Note] Region-Level Policy Optimization for Fine-grained MLLM Perception
description: >-
  [ICLR 2027][Multimodal VLM][Region-Level RL] Vision-RL2 optimizes a lightweight RoI proposal network via frozen-reader leave-one-out functional rewards and sparse visual encoding, surpassing full-budget backbones with ~4x fewer visual tokens.
tags:
  - ICLR 2027
  - Multimodal VLM
  - Region-Level RL
  - Fine-grained Perception
  - Visual Token Efficiency
date: 2026-12-19
content_hash: 7bf572cb4c5e4a96
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/multimodal_vlm/region-level_policy_optimization_for_fine-grained_mllm_perception/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/multimodal_vlm/region-level_policy_optimization_for_fine-grained_mllm_perception/) for clean math rendering, diagrams, and cross-venue search.

# Region-Level Policy Optimization for Fine-grained MLLM Perception

**Conference**: ICLR 2027  
**arXiv**: [2609.19745](https://arxiv.org/abs/2609.19745)  
**OpenReview**: [https://openreview.net/forum?id=YoY3Gk7Syu](https://openreview.net/forum?id=YoY3Gk7Syu)  
**Code**: [https://github.com/YuHengsss/VisionRL2](https://github.com/YuHengsss/VisionRL2)  
**Area**: Multimodal VLM  
**Keywords**: Multimodal Large Language Models, Fine-grained Visual Perception, Region-Level Reinforcement Learning, Sparse Visual Encoding, Visual Token Efficiency  
**Web**: [https://en.papernotes.org/ICLR2027/multimodal_vlm/region-level_policy_optimization_for_fine-grained_mllm_perception/](https://en.papernotes.org/ICLR2027/multimodal_vlm/region-level_policy_optimization_for_fine-grained_mllm_perception/)  

## TL;DR
This paper introduces Vision-RL2, a region-level policy optimization framework that trains a lightweight RoI proposal network using a frozen MLLM reader's leave-one-out answer likelihood changes and pairs it with sparse visual encoding, surpassing full-budget base models and fully fine-tuned SOTA methods with roughly $4\times$ fewer visual tokens and no region annotations.

## Background & Motivation
Multimodal large language models (MLLMs) still struggle with fine-grained visual perception—such as reading small text, spotting distant objects, and parsing cluttered high-resolution scenes—and the standard remedy is to raise input resolution through tiled or dynamic-resolution encoding. Because answer-relevant evidence usually occupies only a small fraction of a high-resolution image, scaling resolution uniformly inflates both vision-encoding and language-model prefilling costs. Through a controlled resolution diagnostic on ZoomBench with Qwen3.5-4B, the authors reveal a sharp asymmetry between the two operations behind fine-grained perception: at matched answer survival, localizing the region of interest (RoI) tolerates roughly $3$–$4\times$ stronger token compression than recognizing its content. This finding provides a quantitative foundation for resolution-decoupled inference that localizes from a coarse view and allocates fine resolution only to the selected evidence.

Existing routing and distillation approaches each face clear trade-offs. "Thinking-with-images" and coordinate-decoding methods (such as DeepEyes, P2R, and ViCrop) receive answer-level supervision directly, but they incur full-model passes, multi-round interaction, or autoregressive box decoding on every query and rely on the backbone's grounding ability. Privileged-view distillation methods (such as ZwZ and Vision-OPD) transfer answer-level signals offline but require full-parameter fine-tuning and do not expose a reusable lightweight localizer. SD-RPN offers a fast, decode-free routing head attached to intermediate MLLM layers by self-distilling response-to-image attention, yet its token-wise pseudo-labels inherit attention noise—retaining distracting regions while omitting weakly attended evidence. Because the predicted RoI map reaches the answer only through discrete binarization, region extraction, and crop re-encoding, gradients from the answer cannot flow back to the map, and open-ended fine-grained VQA rarely admits unique bounding-box annotations.

This paper bypasses coordinate annotations and non-differentiable cropping by treating spatially coherent regions as discrete actions and using a frozen MLLM reader's answer likelihood shift as functional credit. **Core idea: optimize a lightweight RoI proposal network via region-level reinforcement learning (Vision-RL2), where a frozen MLLM reader scores each coherent region by its leave-one-out functional contribution to the gold answer, combining noise-calibrated subtractive pruning, multi-depth attention-guided additive recovery, and inference-time sparse visual encoding without fine-tuning the backbone, sampling trajectories, or requiring region annotations.**

## Method

### Overall Architecture
Vision-RL2 builds upon the lightweight SD-RPN architecture: it reuses the first $B$ frozen MLLM layers as a feature backbone, attaches three trainable Transformer blocks, and predicts a dense RoI probability map from the final prefilling token of a low-resolution image while keeping the entire MLLM frozen during both training and inference. During training, a shared map-to-region operator extracts connected regions from both the current policy map and frozen response-to-image attention maps, and the frozen MLLM reader scores each region's leave-one-out functional contribution to the gold answer. Complementary subtractive and additive policy objectives then prune distracting proposals and recover missed evidence to update only the lightweight predictor. At inference time, the predictor runs in a single answer-free forward pass, and sparse visual encoding concentrates the fixed crop token budget exclusively on the foreground evidence while reusing the source image's KV cache.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Image & Question<br/>Low-Res Prefilling"] --> B["Lightweight RoI Predictor<br/>Dense RoI Probability Map"]
    B --> C["Region-Level Functional Contribution<br/>Connected Regions + Frozen-Reader Leave-One-Out"]
    C -->|Predicted Regions| D["Noise-Calibrated Subtractive Policy<br/>Control-Region Margin & Distractor Pruning"]
    C -->|Multi-Depth Residuals| E["Multi-Depth Attention-Guided Additive Policy<br/>Independent Recovery of Missed Evidence"]
    D --> F["Update Predictor Parameters Only<br/>Backbone MLLM Kept Frozen"]
    E --> F
    F -->|Single-Pass Inference| G["Sparse Visual Encoding & KV Reuse<br/>Foreground Zoom, Drop Background & Reuse KV"]
```

### Key Designs

**1. Region-Level Functional Contribution: Replacing geometric labels and response sampling with frozen-reader leave-one-out scoring**

Treating every grid cell of a dense RoI heatmap as an independent binary action causes an exponential action space and credits isolated cells that cannot form semantically coherent crops. Vision-RL2 instead converts spatial maps into connected visual regions via a shared map-to-region operator: it applies Gaussian smoothing ($\sigma_g = 1.0$), binarizes at a peak-relative threshold ($\rho = 0.3$), extracts connected components, and discards diffuse maps whose peak-to-mean ratio falls below $3.0$. For any retained set of regions, the union grid mask is upsampled to image resolution and pixels outside the mask are replaced with the per-channel image mean, producing a masked image $I[M]$ that serves as the sole visual input to the frozen reader.

To avoid costly autoregressive rollouts and sparse binary accuracy rewards, the frozen MLLM reader is teacher-forced on the gold answer tokens $y^\star$, and its functional score $h_\phi(M) = \operatorname{logit}(P_\phi(M))$ is defined as the log-odds of the geometric mean token probability. The leave-one-out functional contribution of any region $R$ relative to a reference mask $M_{\mathrm{ref}}$ is then the score drop caused by removing it (clipped to $[-5, 5]$):

$$\Delta_\phi(R \mid M_{\mathrm{ref}}) = h_\phi(M_{\mathrm{ref}}) - h_\phi(M_{\mathrm{ref}} \ominus R)$$

A positive value indicates that removing $R$ hurts support for the gold answer. Because the estimator is agnostic to how regions are generated and evaluates only one reference mask plus $n$ singleton removals ($n + 1$ reader passes total), it delivers dense, answer-level credit without combinatorial subset search, response sampling, or reasoning trajectories.

**2. Noise-Calibrated Subtractive Policy: Pruning spurious predictions against a sample-specific control margin**

From the current policy map, the top $K \le 6$ connected regions ranked by mean RoI logit form the intact prediction mask $M_{\mathrm{p}}$, and each region receives its leave-one-out contribution $\Delta_k^{\mathrm{p}}$. Because masking even irrelevant pixels causes small likelihood fluctuations whose scale varies by sample and backbone size, Vision-RL2 grows two area-matched control regions outside the dilated prediction in low-probability background ($\bm{P}_\theta < 0.02$). The maximum absolute score shift caused by adding a control region, scaled by $\kappa$ and capped at $b_{\max} = 1.0$, sets a sample-specific noise floor $b$.

Although connected-component extraction is non-differentiable, each region's mean logit $z_k$ remains differentiable. Vision-RL2 defines a categorical removal policy $\pi_\theta^{\mathrm{sub}}(a_k \mid x)$ via a softmax over score $0$ for keeping the intact prediction and $-z_k$ for removing region $k$ (restricted to removals that leave the foreground non-empty). The margin-calibrated advantage and policy loss are:

$$A_k^{\mathrm{p}} = \frac{b - \Delta_k^{\mathrm{p}}}{s_{\mathrm{p}} + \varepsilon_{\mathrm{adv}}}, \qquad \mathcal{L}_{\mathrm{sub}} = -\frac{1}{|\mathcal{K}|} \sum_{k \in \mathcal{K}} A_k^{\mathrm{p}} \log \pi_\theta^{\mathrm{sub}}(a_k \mid x)$$

All valid removals are evaluated deterministically rather than sampled. Regions whose contribution exceeds the noise floor ($\Delta_k^{\mathrm{p}} > b$) yield negative removal advantage and have their logits raised, whereas redundant or distracting regions are suppressed. This competitive softmax normalizer directly mirrors the mutually exclusive structure of singleton removals.

**3. Multi-Depth Attention-Guided Additive Policy: Recovering missed evidence from cross-layer response attention**

Pruning alone cannot repair proposals that omit necessary evidence. Because answer-relevant attention emerges at different network depths across samples, during training Vision-RL2 extracts frozen response-to-image attention maps from six evenly spaced MLLM layers (layers 7, 11, 15, 19, 23, and 27), runs them through the shared region operator, subtracts the already-predicted mask $M_{\mathrm{p}}$, merges overlapping residuals across layers, and retains up to $J \le 4$ supplementary candidates $\mathcal{R}_{\mathrm{s}}$.

Each supplementary region is scored by its leave-one-out contribution $\Delta_j^{\mathrm{s}} = \Delta_\phi(R_j^{\mathrm{s}} \mid M_{\mathrm{aug}})$ under the augmented reference mask $M_{\mathrm{aug}} = M(\mathcal{R}_{\mathrm{p}} \cup \mathcal{R}_{\mathrm{s}})$. Unlike the subtractive group, no control margin is applied—since remaining excluded is already the zero-gradient default for non-contributing regions, a margin would penalize genuine weak recoveries—and no shared softmax normalizer is used. Instead, each candidate is treated as an independent inclusion decision updated via its mean inclusion log-likelihood $\ell_\theta^+(R_j^{\mathrm{s}}) = \frac{1}{|R_j^{\mathrm{s}}|}\sum_{u \in R_j^{\mathrm{s}}} \log \bm{P}_\theta(u)$: positive contributions elevate missed evidence, while negative ones further suppress false candidates.

**4. Sparse Visual Encoding & KV Reuse: Spending the crop token budget purely on foreground evidence**

Standard two-stage pipelines densely re-encode the predicted bounding box, wasting crop tokens on background pixels inside the box. Using the RL-refined RoI prediction at inference, Vision-RL2 takes the single enclosing bounding box of all predicted foreground regions—preserving inter-region spatial relations within one shared coordinate frame rather than cropping regions independently—measures its foreground occupancy $\rho_{\mathrm{fg}} \in (0, 1]$, and re-encodes the crop at spatial zoom $\eta = \min(\sqrt{1/\rho_{\mathrm{fg}}}, \eta_{\max})$ while dropping all background tokens before both the vision encoder and the LLM.

Crucially, position embeddings in both the vision encoder and the LLM are assigned on the full zoomed bbox grid prior to dropping background tokens, making the sparse foreground sequence positionally indistinguishable from a dense encoding of the same crop. Because the area scales by $\eta^2$ while only a fraction $\rho_{\mathrm{fg}}$ of tokens is kept, the retained token count $\rho_{\mathrm{fg}}\eta^2 N_{\mathrm{crop}}$ approximately matches the dense crop budget $N_{\mathrm{crop}}$ while delivering $\eta\times$ finer spatial resolution on the evidence itself. In the second stage, source-image tokens are not re-encoded and their KV cache from the proposal pass is reused across part of the LLM layers; the 3-block RPN head routes in just 31–49 ms, roughly $30\times$ cheaper than attention-search or coordinate-decoding interfaces.

### Loss & Training
To prevent samples where the frozen reader assigns low probability to the gold answer under every mask from amplifying noise through within-group normalization, both policy losses are scaled by a detached attainability weight $w_i$ (the ratio of the sample's best subtractive-group gold probability to its exponential moving average, clipped to $[0, 3]$). A cell-wise Bernoulli KL anchor $\mathcal{L}_{\mathrm{KL}}$ toward the frozen initial SD-RPN map $\bm{P}_{\theta_0}$ prevents drift, and when a prediction collapses to a single component ($K_i = 1$) where no relative removal exists, $\mathcal{L}_{\mathrm{sub}}$ is zeroed and a binary cross-entropy term $\mathcal{L}_{\mathrm{K1}}$ against the binarized initial foreground preserves the proposal:

$$\mathcal{L}_i = \mathcal{L}_{\mathrm{KL},i} + w_i\left(\mathcal{L}_{\mathrm{sub},i} + \mathcal{L}_{\mathrm{add},i}\right) + \mathbf{1}[K_i = 1]\,\mathcal{L}_{\mathrm{K1},i}$$

Training uses only 7K QA pairs from VisualCoT (5K InfographicVQA, 1K TextVQA, and 1K DocVQA), selected from the top half of each 10K candidate pool ranked by initial SD-RPN region-removal reward standard deviation. All four backbones—Qwen3.5-4B/9B ($B=21$), Qwen2.5-VL-7B ($B=18$), and the encoder-free Gemma-4-12B ($B=27$)—share a single 1-epoch recipe: 576 source-image token limit, AdamW without weight decay, global batch size 32, peak learning rate $1.5 \times 10^{-5}$, cosine decay with 0.2 linear warmup, updating only the three attached predictor blocks.

## Key Experimental Results

### Main Results
Comparison under the shared 16,384 source-image token limit and free-form evaluation protocol (Table 1) across six high-resolution fine-grained perception benchmarks:

| Model | Size | V* Bench | ZoomBench | HR-Bench 4K | HR-Bench 8K | MME-RW EN | MME-RW CN | Average |
|-------|------|----------|-----------|-------------|-------------|-----------|-----------|---------|
| GPT-5.4 | — | 77.0 | 52.7 | 84.0 | 77.9 | 74.2 | 70.9 | 72.8 |
| Gemini-3.1-Pro | — | 88.0 | 61.2 | 89.6 | 86.9 | 76.5 | 73.3 | 79.3 |
| Qwen3.5 | 397B | 88.0 | 57.2 | 89.4 | 85.5 | 74.8 | 69.8 | 77.4 |
| DeepEyes (Qwen2.5-VL) | 7B | 85.9 | 46.5 | 75.1 | 72.6 | 64.1 | 64.1 | 68.1 |
| ZwZ (Qwen2.5-VL) | 7B | 86.9 | 55.6 | 75.9 | 72.4 | 65.0 | 63.5 | 69.9 |
| **Vision-RL2 (Qwen2.5-VL)** | **7B** | **91.6** | **59.8** | **78.8** | **75.0** | 62.2 | 58.7 | **71.0** |
| Qwen3.5 (Base) | 4B | 85.9 | 51.5 | 83.6 | 80.1 | 59.1 | 60.6 | 70.1 |
| Vision-OPD (Qwen3.5) | 4B | 90.6 | 59.5 | 82.0 | 79.1 | 74.2 | 70.6 | 76.0 |
| **Vision-RL2 (Qwen3.5)** | **4B** | **91.1** | **65.1** | **84.3** | **80.3** | 65.8 | 65.3 | 75.3 |
| Qwen3.5 (Base) | 9B | 83.8 | 54.9 | 84.9 | 83.5 | 72.5 | 67.9 | 74.6 |
| Vision-OPD (Qwen3.5) | 9B | 90.6 | 65.1 | 87.1 | 85.6 | 73.2 | 70.3 | 78.7 |
| **Vision-RL2 (Qwen3.5)** | **9B** | **95.3** | **68.4** | 86.8 | **86.1** | **73.4** | **70.6** | **80.1** |
| Gemma-4 (Base, 1120 tok) | 12B | 72.8 | 46.5 | 75.5 | 67.5 | 65.2 | 52.4 | 63.3 |
| SD-RPN (Gemma-4) | 12B | 78.0 | 57.0 | 82.4 | 77.5 | 65.7 | 53.1 | 69.0 |
| **Vision-RL2 (Gemma-4)** | **12B** | **82.2** | **60.7** | **85.0** | **79.4** | **67.6** | **61.6** | **72.8** |

### Ablation Study
Mechanism and RL design ablations on Qwen3.5-4B under the training-aligned short-answer protocol (576 source-token limit, Table 2; six-benchmark average including MME-RW-Lite and InfoVQA; sparse visual encoding disabled in the lower block):

| Config | V* Bench | ZoomBench | HR-4K | HR-8K | MME-RW Lite | InfoVQA | Average | $\Delta$ |
|--------|----------|-----------|-------|-------|-------------|---------|---------|----------|
| Qwen3.5-4B (Base) | 66.0 | 40.5 | 63.5 | 56.4 | 41.0 | 69.8 | 56.2 | — |
| SD-RPN | 82.7 | 55.6 | 71.1 | 63.3 | 48.9 | 78.1 | 66.6 | -3.0 |
| SD-RPN + R.L. (full RL recipe) | 82.2 | 58.7 | 77.3 | 69.1 | 50.4 | 80.1 | 69.6 | — |
| **SD-RPN + R.L. + S.E. (full model)** | **85.3** | **61.8** | **77.4** | **70.9** | **51.0** | **80.5** | **71.1** | **+1.5** |
| Reward: Generation accuracy | 80.6 | 53.3 | 73.9 | 65.1 | 50.7 | 80.5 | 67.3 | -2.3 |
| Reward: Raw log-probability | 81.7 | 53.1 | 75.8 | 67.6 | 50.0 | 80.4 | 68.1 | -1.5 |
| Actions: Singleton + pair removals | 83.3 | 56.7 | 76.8 | 69.8 | 51.4 | 80.5 | 69.7 | +0.1 |
| Actions: Cell-level keep-sets | 84.3 | 57.0 | 72.9 | 65.6 | 50.6 | 80.2 | 68.4 | -1.2 |
| Credit: No control-region margin ($\kappa=0$) | 82.2 | 54.2 | 76.0 | 69.1 | 49.7 | 79.8 | 68.5 | -1.1 |
| Credit: No additive group | 82.2 | 55.6 | 75.5 | 68.4 | 50.1 | 80.3 | 68.7 | -0.9 |

### Key Findings
- **Complementary gains with frozen-backbone efficiency**: Under the 576-token source limit, region-level RL adds +3.0 average points over SD-RPN and sparse visual encoding contributes an additional +1.5, totaling +14.9 over the frozen base model. At the 9B scale, Vision-RL2 reaches an 80.1 average—the highest in Table 1—outperforming Gemini-3.1-Pro (79.3) and fully fine-tuned Vision-OPD-9B (78.7) while updating an order of magnitude fewer parameters.
- **Reward formulation and action granularity matter**: Replacing the log-odds functional score with binary generation accuracy drops performance by -2.3 (zero relative credit when group outcomes tie), and raw mean log-probability drops -1.5 (saturated samples dominate gradients). Replacing coherent regions with cell-level keep-sets costs -1.2, while adding pairwise removals yields only +0.1 at significantly higher compute, validating singleton leave-one-out over connected regions.
- **Superior token and latency frontier**: Under the short-answer efficiency sweep, both 4B and 9B models at the 576-token limit surpass the 4,096-token base model by over 3 points using roughly one-quarter of the visual tokens and $2.3\times$ lower end-to-end latency; the 4B model matches 4,096-token SD-RPN accuracy with $4.2\times$ fewer visual tokens.
- **Comparison against visual token pruning**: On Qwen2.5-VL-7B at the 25% token tier, Vision-RL2 achieves 103.4% retention on the high-resolution suite (exceeding the full-budget base model) and holds 94%–99% retention on text-dense InfoVQA and OCRBench (where VisionZip collapses to 73.3% and 56.5%), trailing uniform pruning only on global-layout-heavy ChartQA at 25% budget.

## Highlights & Insights
- **Controlled empirical proof of localization-vs-recognition compression asymmetry**: By filtering out text-only solvable items and hard-capping crop tokens at 128, the authors isolate localization from recognition and quantify a $3$–$4\times$ compression tolerance gap, grounding resolution-decoupled inference in measurement rather than intuition.
- **Sampling-free, annotation-free region-level RL over dense heatmaps**: Scoring connected regions via a frozen reader's teacher-forced log-odds shifts sidesteps both non-differentiable cropping and unstable autoregressive RL rollouts, while area-matched control regions provide a clean, sample-adaptive noise floor.
- **Transferable "spend tokens on evidence, not area" sparse encoding**: Assigning full-grid position embeddings prior to dropping background tokens and zooming by $\sqrt{1/\rho_{\mathrm{fg}}}$ is minimally invasive and directly transferable to video keyframe magnification, long-document layout reading, or active embodied perception where relevant foregrounds are irregular.

## Limitations & Future Work
- **Frozen-reader capability ceiling**: Keeping the MLLM backbone frozen prevents the method from repairing intrinsic recognition weaknesses of smaller readers, visible on MME-RealWorld where 4B Vision-RL2 trails fully fine-tuned Vision-OPD-4B and 7B trails ZwZ-7B.
- **Global-layout tasks under extreme compression**: On ChartQA at a 25% token budget, heavy downsampling of the full image followed by localized zooming loses global structural alignment and underperforms uniform visual token pruning.
- **Supervision and diagnostic scope**: Although no bounding-box annotations are needed, training still requires QA pairs with gold answers for teacher-forced scoring, and the compression-asymmetry probe is conducted on a single backbone (Qwen3.5-4B) and benchmark (ZoomBench). Future work could combine lightweight RPN training with low-rank backbone adaptation (e.g., LoRA) or add a global-vs-local routing gate for chart-like layouts.

## Related Work & Insights
- **vs SD-RPN (ICLR 2026)**: SD-RPN self-distills response-to-image attention into a fast single-pass RoI predictor, but its token-wise pseudo-labels are never verified against the answer. Vision-RL2 starts from the SD-RPN checkpoint and applies answer-level region RL plus sparse visual encoding, preserving the 31–49 ms routing speed while eliminating distractors and recovering missed evidence.
- **vs Thinking-with-Images & Privileged-View Distillation (DeepEyes, ZwZ, P2R, Vision-OPD)**: Coordinate-decoding RL methods incur costly full-model routing passes and unstable full-model RL, whereas privileged-view distillation fine-tunes the entire MLLM without yielding a reusable localizer. Vision-RL2 keeps the backbone frozen and achieves higher accuracy at 9B with an order of magnitude fewer trainable parameters and $>2\times$ faster latency, trading off full-backbone adaptation on smaller readers.
- **vs Visual Token Pruning (VisionZip, DART)**: Token pruning still pays full vision-encoder compute before discarding tokens and degrades sharply on text-dense benchmarks. Vision-RL2 reallocates resolution before encoding to save compute in both the vision encoder and LLM, though uniform pruning remains stronger on global chart layouts under extreme 25% compression.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates a clean, annotation-free region-level RL framework over dense heatmaps using frozen-reader leave-one-out functional credit, control-region noise calibration, and complementary subtractive/additive policies.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Thoroughly evaluated across 6 high-resolution benchmarks and 4 diverse backbones (including encoder-free Gemma-4), complete with token/latency Pareto curves, routing latency breakdown, detailed ablations, and token-pruning comparisons.
- Writing Quality: ⭐⭐⭐⭐⭐ Motivated by a crisp controlled diagnostic and organized logically from formulation to ablations, with restrained math and candid discussion of limitations.
- Value: ⭐⭐⭐⭐⭐ Delivers roughly $4\times$ visual-token savings and state-of-the-art accuracy while training only 3 lightweight blocks without region labels, offering high practical value for efficient high-resolution MLLMs.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Catching the Details: Self-Distilled RoI Predictors for Fine-Grained MLLM Perception](../../ICLR2026/multimodal_vlm/catching_the_details_self-distilled_roi_predictors_for_fine-grained_mllm_percept.md)
- [\[CVPR 2026\] SketchVL: Policy Optimization via Fine-Grained Credit Assignment for Chart Understanding and More](../../CVPR2026/multimodal_vlm/sketchvl_policy_optimization_via_fine-grained_credit_assignment_for_chart_unders.md)
- [\[NeurIPS 2026\] PRPO: Perception-Reinforced Policy Optimization via Token-Level Dynamic Advantage Reshaping](../../NeurIPS2026/multimodal_vlm/prpo_perception-reinforced_policy_optimization_via_token-level_dynamic_advantage.md)
- [\[ICLR 2027\] Self-correction Optimization for Interleaved Multimodal Generation](self-correction_optimization_for_interleaved_multimodal_generation.md)
- [\[ECCV 2024\] Elysium: Exploring Object-level Perception in Videos via MLLM](../../ECCV2024/multimodal_vlm/elysium_exploring_object-level_perception_in_videos_via_mllm.md)

</div>

<!-- RELATED:END -->
