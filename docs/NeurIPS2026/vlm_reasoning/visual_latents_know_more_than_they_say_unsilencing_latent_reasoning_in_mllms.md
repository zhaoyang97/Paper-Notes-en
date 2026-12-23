---
title: >-
  [Paper Note] Visual Latents Know More Than They Say: Unsilencing Latent Reasoning in MLLMs
description: >-
  [NeurIPS 2026][VLM Reasoning][Multimodal Large Language Models] Addressing the optimization pathology where the autoregressive objective bypasses continuous visual latents via direct visual shortcuts—termed Silenced Visual Latents—this paper proposes a training-free, test-time framework that optimizes latent representations under frozen backbones via query-guided contrastive warm-up and confidence-progression reinforcement.
tags:
  - "NeurIPS 2026"
  - "VLM Reasoning"
  - "Multimodal Large Language Models"
  - "Latent Reasoning"
  - "Visual Chain-of-Thought"
  - "Test-Time Optimization"
  - "Shortcut Reliance"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/visual_latents_know_more_than_they_say_unsilencing_latent_reasoning_in_mllms/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/visual_latents_know_more_than_they_say_unsilencing_latent_reasoning_in_mllms/) for clean math rendering, diagrams, and cross-venue search.

# Visual Latents Know More Than They Say: Unsilencing Latent Reasoning in MLLMs

**Conference**: NeurIPS 2026  
**arXiv**: [2605.02735](https://arxiv.org/abs/2605.02735)  
**OpenReview**: [https://openreview.net/forum?id=RT4EGzFy8o](https://openreview.net/forum?id=RT4EGzFy8o)  
**Area**: Multimodal Reasoning  
**Keywords**: Multimodal Large Language Models, Latent Reasoning, Visual Chain-of-Thought, Test-Time Optimization, Shortcut Reliance  
**Web**: [https://en.papernotes.org/NeurIPS2026/vlm_reasoning/visual_latents_know_more_than_they_say_unsilencing_latent_reasoning_in_mllms/](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/visual_latents_know_more_than_they_say_unsilencing_latent_reasoning_in_mllms/)  

## TL;DR
Addressing the optimization pathology where the autoregressive objective bypasses continuous visual latents via direct visual shortcuts—termed Silenced Visual Latents—this paper proposes a training-free, test-time framework that optimizes latent representations under frozen backbones via query-guided contrastive warm-up and confidence-progression reinforcement.

## Background & Motivation
Multimodal Large Language Models (MLLMs) demonstrate impressive reasoning across scientific question answering, diagram comprehension, and geometric perception. To tackle challenging multi-step visual reasoning, explicit Chain-of-Thought (CoT) and visual scratchpads incorporate descriptive verbal reasoning steps or intermediate pixel-level image generations. However, discrete text tokens suffer from restricted representational bandwidth and excessively prolonged context windows, whereas explicit image rendering imposes prohibitive computational overhead. Continuous latent-space reasoning (e.g., Coconut, LVR, CoVT) has recently emerged as an appealing alternative, embedding continuous latent visual tokens to compactly integrate high-dimensional visual evidence without discrete token decoding.

Nonetheless, current latent visual reasoning frameworks suffer from an overlooked optimization pathology under joint training. Within a shared parameter space, model weights are simultaneously pulled toward two conflicting objectives: feature-level alignment between visual latents and pre-curated visual clues (such as ROIs or segmentation maps), and exact autoregressive prediction of target answer tokens. In-depth diagnosis reveals a counterintuitive dissociation: while visual latents become progressively better aligned with task-relevant visual evidence throughout training, answer accuracy fluctuates rather than improving monotonically. Layer-wise attention distributions and prediction logits indicate that the autoregressive loss rapidly exploits shortcuts grounded in the direct visual input, suppressing latent token utilization and driving them toward uninformative transition-like states (overwhelmingly favoring the delimiter `<latent_end>`). Consequently, latent representations are learned in a compromised state and systematically under-utilized at answer time, a phenomenon termed Silenced Visual Latents.

The crucial angle of attack lies in disentangling the optimization of latent representation quality from autoregressive answer prediction. Rather than updating shared backbone parameters where shortcuts naturally dominate, the backbone is kept completely frozen, shifting latent optimization directly to inference time on a per-instance basis. **The core idea is to keep MLLM backbone parameters frozen while optimizing visual latents at test time through a two-stage procedure: query-guided contrastive latent-visual alignment for semantic warm-up, followed by confidence-progression reward reinforcement to strictly route predictions through the latent reasoning substrate.**

## Method

### Overall Architecture
The proposed framework operates entirely at test time without gradient updates to the underlying MLLM parameters $\bm{\theta}$. The input comprises a visual patch sequence $\mathcal{V}=(\bm{v}_1, \dots, \bm{v}_N)$ and a text query $\mathcal{Q}$. Before generating the final answer sequence $\mathcal{A}$, the model allocates $K$ continuous latent slots $\mathcal{H}=(\bm{h}_1, \dots, \bm{h}_K)$ delimited by special boundary tokens. The optimization proceeds across two distinct stages: Stage I (Visual Latent Warm-up) scores image patches via query-guided attention and constructs disjoint positive and negative patch sets to semantically warm up latent representations while preventing latent collapse. Stage II (Latent-to-Answer Reinforcement) initializes from the Stage-I state and performs stochastic exploration using a confidence-progression reward that enforces decreasing prediction entropy across latent steps, compelling the frozen backbone to route answer decoding through the enriched latent chain.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multimodal Input Context<br/>Visual patch sequence + Text query"] --> B["Stage 1: Query-guided contrastive warm-up<br/>Attention scoring and chunk-wise pos/neg alignment"]
    B --> C["Stage 2: Confidence-progression reinforcement<br/>Entropy descent reward and NES local search"]
    C --> D["Autoregressive Answer Decoding<br/>Frozen backbone routes prediction through unsilenced latents"]
```

### Key Designs

**1. Query-guided chunk-wise contrastive latent warm-up: eliminating visual noise while preventing latent collapse**

Existing latent alignment strategies generally impose unidirectional positive alignment, which fails to suppress query-irrelevant visual clutter. Furthermore, allowing all latent tokens to share a common supervision pool causes them to collapse onto identical salient image patches. To resolve this, Stage I computes the cross-layer, cross-head attention matrix $\bm{A}$ between the query index set $\mathcal{I}_{\mathcal{Q}}$ and visual token indices $\mathcal{I}_{\mathcal{V}}$, calculating query-guided relevance scores:
$$s_n = \frac{1}{|\mathcal{I}_{\mathcal{Q}}|}\sum_{q\in\mathcal{I}_{\mathcal{Q}}}\bm{A}_{q,n}$$
Visual patches are sorted in descending order of $s_n$. Rather than sharing top-ranked patches, the ranked list is partitioned into mutually disjoint chunks, assigning unique positive sets $\mathcal{P}_k$ and negative sets $\mathcal{N}_k$ to each latent token $\bm{h}_k$. The latent states are then warmed up via a balanced contrastive objective:
$$\mathcal{H}_{\mathrm{sft}}^{*} = \arg\min_{\mathcal{H}} \left( -\frac{1}{K}\sum_{k=1}^K \log \frac{\beta \sum_{\bm{v}\in\mathcal{P}_k} \exp(\mathrm{sim}(\bm{h}_k, \bm{v})/\tau)}{\sum_{\bm{v}\in\mathcal{P}_k \cup \mathcal{N}_k} \exp(\mathrm{sim}(\bm{h}_k, \bm{v})/\tau)} \right)$$
where $\beta = (\texttt{pos\_num}+\texttt{neg\_num})/\texttt{pos\_num}$ balances set sizes. By optimizing solely $\mathcal{H}$ for a few steps (default $N_{\mathrm{sft}}=5$), this design filters distracting background content and enforces representational diversity across the latent reasoning sequence.

**2. Latent-to-answer reinforcement via confidence progression: enforcing active reasoning routing**

Even with enriched semantic content from Stage I, the backbone may still bypass latent tokens in favor of visual shortcut paths. Stage II directly promotes latent utilization during answer generation. Intuitively, an effective multi-step reasoning process should exhibit accumulating certainty, driving output token distributions to become progressively sharper as reasoning advances along the latent span. For a perturbed candidate $\tilde{\mathcal{H}}$, the design evaluates the top-$\delta$ prediction entropy $\mathcal{E}^{(k)} = -\sum_{j=1}^{\delta} \tilde{p}_j^{(k)} \log \tilde{p}_j^{(k)}$ at each latent position and formulates a progression reward:
$$R(\tilde{\mathcal{H}}) = \frac{1}{K-1} \sum_{k=1}^{K-1} \max\left(0, \mathcal{E}^{(k)} - \mathcal{E}^{(k+1)}\right)$$
This reward strictly penalizes entropy increases, rewarding transitions where prediction certainty steadily grows from $\bm{h}_1$ to $\bm{h}_K$. Starting from $\mathcal{H}_{\mathrm{sft}}^{*}$, latent vectors are updated across $N_{\mathrm{rl}}$ steps via Natural Evolution Strategies (NES) gradient estimation:
$$\mathcal{H}_{i+1} = \mathcal{H}_i + \frac{\alpha}{\sigma_i^2} \cdot R(\tilde{\mathcal{H}}_i) \cdot \bm{\epsilon}_i, \quad \bm{\epsilon}_i \sim \mathcal{N}(\bm{0}, \sigma_i^2 \bm{I})$$
As exploration radius $\sigma_i$ decays geometrically, this search escapes suboptimal plateaus and selects the optimal latent state $\mathcal{H}^*$ possessing the highest trajectory reward, guaranteeing that downstream answer generation actively relies on the completed latent reasoning chain.

### Loss & Training
The entire pipeline is execution-time and test-time only; model parameters remain completely frozen. Default latent length is set to $K=4$. In Stage I, chunk configurations are $\texttt{pos\_num}=2$, $\texttt{neg\_num}=4$, temperature $\tau=0.07$, and warm-up steps $N_{\mathrm{sft}}=5$. In Stage II, top-$\delta=10$ distribution entropy is evaluated across $N_{\mathrm{rl}}=15$ exploration steps. Test-time optimization runs efficiently on two NVIDIA H100 GPUs without additional parameter storage or fine-tuning infrastructure.

## Key Experimental Results

### Main Results
Evaluation spans eight diverse benchmarks across fine-grained visual perception, visual reasoning, comprehensive multi-discipline understanding, and mathematical reasoning. Experiments compare against both verbal CoT frameworks (MCoT, CCoT, ICoT) and continuous latent reasoning models (Monet, CoVT, LVR, LVRRF) across Qwen2.5-VL-7B and Qwen2.5-VL-3B.

| Dataset | Metric | Ours (Qwen2.5VL-7B) | Vanilla Baseline | Gain | Runner-up Baseline |
|---|---|---|---|---|---|
| Counting | Accuracy (%) | **68.33** | 65.00 | +3.33 | 68.33 (LVR / ICoT) |
| IQTest | Accuracy (%) | **31.33** | 22.67 | +8.66 | 30.67 (CoVT) |
| Relative Reflectance (RR) | Accuracy (%) | **44.78** | 38.90 | +5.88 | 43.28 (CCoT) |
| MMVP | Accuracy (%) | **73.00** | 68.67 | +4.33 | 72.67 (CoVT) |
| Hull-Bench | Accuracy (%) | **67.30** | 65.40 | +1.90 | 66.67 (LVR) |
| ScienceQA | Accuracy (%) | **84.20** | 82.30 | +1.90 | 83.90 (MCoT) |
| MM-Star | Accuracy (%) | 61.80 | 59.30 | +2.50 | **62.00** (CoVT) |
| MM-Vista | Accuracy (%) | 63.70 | 58.70 | +5.00 | **64.30** (CoVT) |

On Qwen2.5-VL-3B, the framework similarly claims first or second place across all eight benchmarks (e.g., reaching 32.00% on IQTest and 38.06% on RR). When applied to advanced reasoning-specialized models (VLAA-Thinking-7B and R1-OneVision-7B), it delivers notable gains on IQTest (+14.00% on R1-OneVision-7B, jumping from 22.67% to 36.67%), confirming strong model-agnostic generalizability.

### Ablation Study
Ablation analysis on Qwen2.5-VL-7B dissects the contributions of the individual optimization stages alongside latent length scaling $K$:

| Config | MMVP (%) | Hull-Bench (%) | ScienceQA (%) | MM-Vista (%) | Note |
|---|---|---|---|---|---|
| Vanilla baseline (Stage I ○, Stage II ○) | 68.67 | 65.40 | 82.30 | 58.70 | No latent optimization |
| Stage I contrastive warm-up only (Stage I ✓, Stage II ○) | 72.00 (+3.33) | 66.25 (+0.85) | 83.40 (+1.10) | 62.10 (+3.40) | Enhances latent semantics only |
| Full two-stage framework (Stage I ✓, Stage II ✓) | **73.00** (+4.33) | **67.30** (+1.90) | **84.20** (+1.90) | **63.70** (+5.00) | Synergistic semantic quality & answer utilization |

Scaling latent reasoning length $K$ on MMVP:
- $K=0$ (Vanilla): 68.67%
- $K=2$: Ours 72.33% vs. LVRRF 70.33%
- $K=4$: Ours 73.00% vs. LVRRF 71.33%
- $K=10$: Ours **73.67%** vs. LVRRF 71.67% (LVRRF saturates early and plateaus)

### Key Findings
- **Complementary stage dynamics**: Stage I enriches latent semantic relevance, while Stage II activates functional utilization during decoding. Coupling both yields strictly superior gains over either stage alone.
- **Overcoming latent saturation**: Prior joint-training methods (such as LVR) plateau rapidly as latent length $K$ increases. In contrast, test-time optimization stably scales reasoning capacity as $K$ expands from 2 to 10.
- **Attention relocation**: Cross-attention visualizations confirm that the two-stage optimization successfully redirects decoding attention toward the optimized latent tokens and away from direct visual patch shortcuts.
- **Superior token efficiency**: Evaluating accuracy gains normalized by output token count reveals an efficiency ratio of +0.75 for this method, markedly outperforming LVR (+0.62), CoVT (+0.54), and verbose verbal CoT baselines.

## Highlights & Insights
- **Diagnosing a fundamental pathology**: The work rigorously conceptualizes and empirically proves the "Silenced Visual Latents" pathology caused by competing optimization attractors in joint multimodal fine-tuning.
- **Elegant test-time formulation**: Bypassing expensive full-parameter retraining, the inference-time NES exploration directly unlocks latent potential while preserving the base model's general linguistic capabilities.
- **Confidence-progression reward**: Utilizing monotonic entropy descent as an intrinsic supervisory signal offers an unsupervised paradigm for steering continuous latent reasoning trajectories.

## Limitations & Future Work
- **Inference latency overhead**: Per-instance optimization introduces 20 forward/perturbation evaluation steps ($5+15$), increasing generation latency compared to greedy single-pass forward passes.
- **Hyperparameter sensitivity**: Patch chunk partition counts and noise scale schedules require empirical tuning across distinct visual domains.
- **Extension to embodied and video tasks**: Present evaluations center on single-image reasoning; expanding test-time continuous latent reasoning into temporal video sequences and embodied robotics remains a compelling next frontier.

## Related Work & Insights
- **vs Training-based latent reasoning (LVR, CoVT, Monet)**: Prior methods fine-tune backbone parameters using curated supervision (ROIs, depth, or edge maps), inadvertently creating visual shortcuts; this work keeps parameters frozen and optimizes latents at test time, preventing shortcut collapse.
- **vs Verbal Chain-of-Thought (MCoT, CCoT)**: Textual CoT frequently hallucinates fine details on perception-intensive benchmarks; continuous latent vectors preserve rich high-dimensional visual structures without context bloat.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates the silenced latent pathology and introduces a test-time disentangled optimization paradigm.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorously tested across 8 benchmarks, 4 model backbones, and multiple ablation axes.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally structured problem motivation, intuitive theoretical visualizations, and precise mathematical descriptions.
- Value: ⭐⭐⭐⭐⭐ Provides vital insights into test-time compute scaling and continuous reasoning mechanisms for multimodal foundation models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] More Than Meets the Eye? Uncovering the Reasoning-Planning Disconnect in Training Vision-Language Driving Models](more_than_meets_the_eye_uncovering_the_reasoning-planning_disconnect_in_training.md)
- [\[NeurIPS 2026\] What’s Holding Back Latent Visual Reasoning?](whats_holding_back_latent_visual_reasoning.md)
- [\[NeurIPS 2026\] What MLLMs Learn about When they Learn about Multimodal Reasoning](what_mllms_learn_about_when_they_learn_about_multimodal_reasoning.md)
- [\[NeurIPS 2026\] Does Seeing More Mean Knowing More? Mono-Anchored Advantage Normalization for Multi-Source Visual Reasoning](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/does_seeing_more_mean_knowing_more_mono_anchored_advantage_normalization_for_mul/)
- [\[NeurIPS 2026\] CoLVR: Enhancing Exploratory Latent Visual Reasoning via Contrastive Optimization](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/colvr_enhancing_exploratory_latent_visual_reasoning_via_contrastive_optimization/)

</div>

<!-- RELATED:END -->
