---
title: >-
  [Paper Note] Lost in Adaptation: Layer-Selective Recovery of Temporal Reasoning in Video-Language Models
description: >-
  [ICLR 2027][VLM Reasoning][Model Merging] MERIT uses CMA-ES and a perception-constrained objective to selectively merge self-attention layers between an adapted VLM and its pre-adaptation LLM, recovering temporal reasoning across 15 evaluations with zero inference overhead.
tags:
  - ICLR 2027
  - VLM Reasoning
  - Video-Language Models
  - Temporal Reasoning
  - Model Merging
date: 2026-12-19
content_hash: b6da9e1957d42ba4
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/vlm_reasoning/lost_in_adaptation_layer-selective_recovery_of_temporal_reasoning_in_video-langu/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/vlm_reasoning/lost_in_adaptation_layer-selective_recovery_of_temporal_reasoning_in_video-langu/) for clean math rendering, diagrams, and cross-venue search.

# Lost in Adaptation: Layer-Selective Recovery of Temporal Reasoning in Video-Language Models

**Conference**: ICLR 2027  
**arXiv**: [2604.11399](https://arxiv.org/abs/2604.11399)  
**OpenReview**: [https://openreview.net/forum?id=xjhDSxr3GE](https://openreview.net/forum?id=xjhDSxr3GE)  
**Area**: VLM Reasoning  
**Keywords**: Video-Language Models, Temporal Reasoning, Model Merging, Layer Selection, CMA-ES  
**Web**: [https://en.papernotes.org/ICLR2027/vlm_reasoning/lost_in_adaptation_layer-selective_recovery_of_temporal_reasoning_in_video-langu/](https://en.papernotes.org/ICLR2027/vlm_reasoning/lost_in_adaptation_layer-selective_recovery_of_temporal_reasoning_in_video-langu/)  

## TL;DR
This paper introduces MERIT, a gradient-free layer-selective model merging framework that uses CMA-ES under a perception-constrained objective to assign each self-attention layer a VLM-dominant or pre-adaptation LLM-dominant interpolation, recovering adaptation-degraded temporal reasoning across 3 VLM families and 5 video benchmarks (improving all 15 reasoning evaluations by up to 27.8% relative) with zero extra parameters or inference overhead.

## Background & Motivation
Multimodal adaptation equips pretrained large language models (LLMs) with visual and video understanding, yet it often weakens reasoning abilities acquired during language pretraining. This paper isolates that regression specifically in temporal reasoning (TR): on the text-only TempReason benchmark, the adapted language backbone of a video-language model (VLM) consistently underperforms its paired pre-adaptation LLM checkpoint. In video settings, this degradation manifests as a perception–reasoning gap where the VLM accurately recognizes visual objects and actions but fails to infer event order, state transitions, and cross-frame causal dependencies.

This diagnosis exposes a core tension: the competence needed for temporal reasoning still resides in the paired pre-adaptation LLM checkpoint, while the visual grounding and temporal perception (TP) required for video tasks reside in the adapted VLM checkpoint. Supervised fine-tuning (such as LoRA or full-parameter fine-tuning) on small diagnostic sets tends to overfit and hurt out-of-domain transfer, whereas existing global model merging methods apply a uniform compromise across the entire language stack or coarse module groups—ignoring that different layers vary widely in their sensitivity to multimodal adaptation and temporal reasoning.

The paper frames adaptation-induced TR degradation as a post-hoc, layer-selective capability recovery problem: rather than relearning reasoning from scratch, one can identify where pre-adaptation parameters should be restored while keeping multimodal perception intact. **Core idea: introduce MERIT, a gradient-free framework that searches over binary VLM-dominant vs. LLM-dominant self-attention layer recipes via CMA-ES under a one-sided perception-constrained objective on a small diagnostic set, compiling the winning recipe into a single VLM checkpoint with no inference overhead.**

## Method

### Overall Architecture
MERIT takes two frozen checkpoints sharing the same language backbone architecture: an adapted VLM $M$ and its paired pre-adaptation text-only LLM $N$. The framework operates in an offline search phase followed by direct checkpoint compilation. During search, an outer grid sweeps interpolation strengths while an inner CMA-ES optimizer evolves continuous gating vectors, thresholds them into binary layer-dominance patterns, interpolates the self-attention weights layer by layer, and evaluates each candidate on a compact diagnostic set of 55 TP and 177 TR examples using a perception-constrained objective. Once finished, the best recipe is compiled directly into a single merged VLM checkpoint with the exact same architecture and inference cost as the original VLM.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Frozen Paired Checkpoints<br/>Adapted VLM M + Pre-adaptation LLM N"] --> B["Layer-Selective Self-Attention Merging<br/>Binary layer pattern + interpolation α"]
    B --> C["Perception-Constrained Objective<br/>Evaluate fitness on 232 TP/TR examples"]
    C -->|Feedback fitness to update covariance| D["Evolutionary Recipe Search<br/>Outer α grid + inner CMA-ES"]
    D -->|Sample next candidate recipes| B
    D -->|Compile best recipe| E["Single Merged VLM Checkpoint<br/>Zero extra parameters or latency"]
```

### Key Designs

**1. Layer-Selective Self-Attention Merging: Decoupling where to restore from how strongly to mix**

Global backbone merging and uniform attention merging force every layer into the same trade-off between the two checkpoints, often eroding visual grounding when restoring reasoning. MERIT restricts intervention to the **self-attention layers** of the language backbone because cross-frame evidence selection and temporal-causal integration are primarily mediated by self-attention, while operating at layer granularity avoids both the coarseness of global merging and the massive, architecture-specific search space of head-level selection. Each merging recipe is parameterized by a binary dominance pattern $\hat{\mathbf{u}} \in \{0,1\}^L$ and an interpolation strength $\alpha \in [0,1]$. For continuous evolutionary search, a gating vector $\mathbf{u} \in [0,1]^L$ is thresholded at $0.5$ to obtain $\hat{u}_\ell$, and the self-attention parameters at layer $\ell$ are constructed as:

$$\theta_{\ell}=\begin{cases}(1-\alpha)\theta^{M}_{\ell}+\alpha\theta^{N}_{\ell},&\hat{u}_{\ell}=1,\\ \alpha\theta^{M}_{\ell}+(1-\alpha)\theta^{N}_{\ell},&\hat{u}_{\ell}=0.\end{cases}$$

This formulation exhibits an exact complement symmetry: $(\hat{\mathbf{u}}, \alpha)$ and $(\mathbf{1}-\hat{\mathbf{u}}, 1-\alpha)$ yield the exact same merged checkpoint. Consequently, the search can be restricted to $\alpha \in [0.5, 1]$ without any loss of expressivity. Within this half-interval, $\hat{u}_\ell=1$ marks an LLM-dominant layer (restoring pre-adaptation reasoning) and $\hat{u}_\ell=0$ marks a VLM-dominant layer (preserving multimodal grounding), with both branches collapsing to a single midpoint at $\alpha=0.5$. All non-attention components—including MLPs and the visual encoder—remain untouched from the adapted VLM.

**2. Perception-Constrained Objective: Asymmetrically rewarding reasoning recovery while protecting perception**

Capability recovery is inherently asymmetric: the goal is to recover weakened TR without sacrificing the TP competence gained during multimodal adaptation. Optimizing TR accuracy alone risks drifting too close to the text-only LLM and degrading visual perception. MERIT therefore defines a one-sided perceptual degradation term relative to the unmodified VLM baseline, $D_{\mathrm{TP}}(g)=\max(0, \mathrm{Acc}^{\mathrm{base}}_{\mathrm{TP}}-\mathrm{Acc}_{\mathrm{TP}}(g))$, which penalizes drops below baseline TP while never discouraging recipes that also improve perception. The resulting black-box fitness objective is:

$$\mathcal{F}(g)=\mathrm{Acc}_{\mathrm{TR}}(g)-\lambda D_{\mathrm{TP}}(g)$$

In practice, $\lambda$ is set to $55/177$, matching the ratio of TP (55) to TR (177) diagnostic examples so that losing one TP example carries the same penalty as gaining one TR example. Crucially, the 232 diagnostic examples act purely as black-box selection signals with no gradient updates, ensuring that performance gains stem from recombining existing capabilities in $M$ and $N$ rather than fitting new parameters to the diagnostic set.

**3. Evolutionary Recipe Search: Navigating interacting layer decisions with CMA-ES**

For a 28-layer (LongVA-7B, InternVL3-8B) or 36-layer (Qwen3-VL-4B) language backbone, fixing $\alpha \neq 0.5$ induces a combinatorial space of $2^{28}$ (over 268 million) to $2^{36}$ discrete recipes. Because layer interventions interact non-linearly and the objective is non-differentiable with respect to discrete assignments, MERIT exploits complement symmetry to run independent CMA-ES searches over an outer grid of five mixing strengths $\alpha \in \{1.0, 0.9, 0.8, 0.7, 0.6\}$, plus a single evaluation at $\alpha=0.5$.

At each fixed $\alpha$, CMA-ES maintains a multivariate distribution over continuous gating vectors with population size $\lambda_{\mathrm{pop}} = 4 + \lfloor 3 \ln L \rfloor$, thresholds samples into binary patterns, evaluates $\mathcal{F}(g)$, and adapts its covariance matrix to capture dependencies across layers. Caching fitness values for repeated discrete patterns and precomputing visual-processor outputs provides a 2–3× speedup. All optimization cost is incurred offline, and the top recipe is compiled directly into one standard VLM checkpoint with no adapters, ensembles, or extra decoding steps.

### Loss & Training
MERIT requires no gradient updates and introduces zero trainable parameters. Implemented on top of `mergekit-evolve`, each fixed-$\alpha$ CMA-ES run evaluates at most 1,600 candidates, giving a full-grid upper bound of 8,001 evaluations ($5 \times 1{,}600 + 1$) that can be parallelized across $\alpha$. On InternVL3-8B with 4 NVIDIA A100-SXM4-80GB GPUs and 16 parallel workers, one fixed-$\alpha$ search takes approximately 1.7 hours (~8.5 hours sequentially across all five values). All evaluations use deterministic decoding (temperature 0), with up to 128 frames for LongVA and 64 frames for InternVL3 and Qwen3-VL.

## Key Experimental Results

### Main Results
MERIT is evaluated across three VLM families paired with their official pre-adaptation LLMs: LongVA-7B (Qwen2-7B-Instruct), InternVL3-8B (Qwen2.5-7B-Instruct), and Qwen3-VL-4B-Instruct (Qwen3-4B-Instruct-2507). Recipes are selected exclusively on 232 Video-MME TP/TR examples and then frozen for zero-shot transfer to four unseen benchmarks (LongVideoBench, LVBench, MMBench-Video, Video-Holmes). MMBench-Video reports mean LLM-as-a-judge scores on $\{0,1,2,3\}$; all other columns report accuracy (%) with relative gains over Base in parentheses:

| Model | Method | Video-MME TP (Diag.) | Video-MME TR (Diag.) | Video-MME Others (Held-out) | LongVideoBench Relation | LVBench TR | MMBench-Video TR | Video-Holmes Overall |
|-------|--------|----------------------|----------------------|-----------------------------|-------------------------|------------|------------------|----------------------|
| **LongVA-7B** | Base | 60.0 | 40.1 | 55.0 | 48.0 | 45.3 | 1.05 | 15.2 |
| | LoRA (232 ex.) | 72.7 | 53.1 | 54.7 | 47.2 | 45.3 | 1.04 | 14.5 |
| | FFT (232 ex.) | 81.8 | 64.4 | 53.0 | 35.5 | 41.8 | 0.98 | 4.7 |
| | Full-backbone ($\alpha$-tuned) | 60.0 | 40.1 | 55.0 | 47.9 | 44.8 | 1.08 | 14.6 |
| | All-attention ($\alpha$-tuned) | 61.8 | 39.5 | 55.2 | 48.0 | 46.3 | 1.08 | 15.4 |
| | Random-$k$ ($\alpha$-tuned) | 59.6±0.8 | 40.8±0.9 | 54.8±0.5 | 48.2±0.7 | 45.3±1.8 | 1.07±0.01 | 15.8±2.5 |
| | **MERIT** | **61.8 (+3.0%)** | **49.7 (+23.9%)** | **55.3 (+0.5%)** | **48.6 (+1.3%)** | **46.8 (+3.3%)** | **1.09 (+3.8%)** | **18.9 (+24.3%)** |
| **InternVL3-8B** | Base | 74.5 | 52.0 | 67.4 | 54.8 | 51.2 | 1.44 | 36.5 |
| | LoRA (232 ex.) | 83.6 | 71.2 | 67.4 | 54.4 | 52.2 | 1.42 | 36.2 |
| | FFT (232 ex.) | 85.5 | 71.2 | 66.3 | 52.2 | 50.2 | 1.41 | 35.7 |
| | Full-backbone ($\alpha$-tuned) | 76.4 | 53.1 | 67.3 | 55.1 | 50.7 | 1.44 | 36.3 |
| | All-attention ($\alpha$-tuned) | 76.4 | 54.2 | 67.3 | 54.8 | 50.2 | 1.44 | 36.2 |
| | Random-$k$ ($\alpha$-tuned) | 78.6±2.3 | 53.1±0.9 | 67.3±0.3 | 55.2±0.5 | 48.1±0.8 | 1.44±0.02 | 36.5±0.5 |
| | **MERIT** | **81.8 (+9.8%)** | **57.6 (+10.8%)** | **67.9 (+0.7%)** | **55.2 (+0.7%)** | **53.2 (+3.9%)** | **1.46 (+1.4%)** | **37.2 (+1.9%)** |
| **Qwen3-VL-4B** | Base | 69.1 | 45.2 | 65.3 | 56.0 | 39.3 | 1.08 | 31.5 |
| | LoRA (232 ex.) | 76.4 | 57.1 | 65.0 | 55.5 | 42.3 | 1.24 | 32.0 |
| | FFT (232 ex.) | 85.5 | 70.6 | 64.1 | 51.5 | 43.3 | 1.11 | 30.7 |
| | Full-backbone ($\alpha$-tuned) | 67.3 | 45.8 | 64.7 | 55.9 | 33.3 | 1.26 | 31.2 |
| | All-attention ($\alpha$-tuned) | 67.3 | 44.1 | 65.5 | 56.3 | 43.3 | 1.27 | 31.9 |
| | Random-$k$ ($\alpha$-tuned) | 69.5±1.5 | 44.4±1.1 | 62.4±2.6 | 56.2±0.3 | 41.5±1.4 | 1.26±0.08 | 31.7±0.7 |
| | **MERIT** | **70.9 (+2.6%)** | **46.9 (+3.8%)** | **64.6 (-1.1%)** | **56.9 (+1.6%)** | **46.3 (+17.8%)** | **1.38 (+27.8%)** | **32.9 (+4.4%)** |

### Ablation Study
On InternVL3-8B, fixing MERIT's discovered binary layer pattern $\hat{\mathbf{u}}^*$ while varying the merged parameter module (each with $\alpha$ retuned on the 232-example diagnostic set), and comparing CMA-ES against uniform random search under the same 1,600-candidate budget and $\alpha=0.9$:

| Config | Best $\alpha$ | Video-MME TR | Video-MME Overall | LVBench TR | LVBench Overall | Video-Holmes Overall | Note |
|--------|---------------|--------------|-------------------|------------|-----------------|----------------------|------|
| Base | – | 52.0 | 66.5 | 51.2 | 44.8 | 36.5 | unmodified VLM |
| Attention only (MERIT) | 0.9 | **57.6** | **67.5** | **53.2** | **45.0** | **37.2** | strongest transferable recovery |
| MLP only | 0.1 | 52.0 | 66.5 | 49.8 | 44.6 | 36.5 | no TR gain; -1.4 on LVBench TR |
| Attention + MLP | 0.3 | 54.8 | 66.7 | 51.2 | 44.6 | 36.7 | forced smaller $\alpha$, weaker transfer |
| Full block | 0.3 | 54.8 | 66.7 | 50.7 | 44.7 | 36.7 | below Base on LVBench TR |
| Random Search (1,600 budget) | 0.9 | 54.8±0.6 | 66.4±0.4 | 49.7±1.8 | 43.8±0.6 | 36.6±0.6 | lags CMA-ES under matched budget |

Note: Table 4 in the paper reports 67.9 for InternVL3-8B MERIT Video-MME Overall, whereas Tables 6 and 11 report 67.5; all TR and cross-benchmark conclusions remain consistent.

### Key Findings
- **Consistent recovery across all 15 evaluations and scaling to 14B**: MERIT improves reasoning-aligned metrics across all 3 models × 5 benchmarks while preserving or improving TP on Video-MME (+2.6% to +9.8%) and keeping held-out Others within -1.1% to +0.7%. Scaling validation on InternVL3-14B confirms the same trend, lifting Video-MME TR from 59.3 to 66.7, LVBench TR from 48.8 to 50.7, and Video-Holmes from 37.3 to 38.0.
- **Stronger diagnostic fit does not mean better recovery**: Trained on the same 232 examples, LoRA and FFT achieve much higher in-sample TP/TR accuracy (e.g., FFT pushes LongVA-7B TR to 64.4), yet transfer poorly to unseen benchmarks—LongVA-7B FFT collapses from 15.2 to 4.7 on Video-Holmes. Because MERIT only recombines existing checkpoint weights, it avoids overfitting the diagnostic set.
- **Both layer identity and module type matter**: Even after tuning $\alpha$ independently for Full-backbone, All-attention, and Random-$k$, all baselines remain below MERIT. Likewise, applying MERIT's layer mask to MLP, Attention+MLP, or Full-block parameters forces much smaller $\alpha$ values (0.1–0.3) and weakens transfer. Discovered recipes are model-specific (LongVA-7B selects 11 layers at $\alpha=1.0$, InternVL3-8B selects 9 layers at $\alpha=0.9$, Qwen3-VL-4B selects 16 layers at $\alpha=1.0$), and three independent CMA-ES trials converge to the exact same final recipe per model.
- **Causal validation and language-backbone closure**: Suppressing self-attention outputs ($\kappa \to 0$) on MERIT-selected layers in the unmodified VLM degrades LVBench Reasoning far faster than Others (on LongVA-7B at $\kappa=0.4$, Reasoning drops 35.1% vs. 2.7% for Others; on InternVL3-8B at $\kappa=0$, 58.2% vs. 35.2%). On text-only TempReason, MERIT also repairs the degraded language backbone (+9.63% overall EM on InternVL3-8B, and surpassing the original LLM on LongVA-7B). Frame-level gradient attribution further shows that repaired models shift support away from misleading local cues toward temporally distributed, causally relevant events.

## Highlights & Insights
- **End-to-end diagnosis–repair–verification loop**: The paper first isolates language-side TR degradation on text-only TempReason, then repairs video TR via MERIT, and finally closes the loop with text-only re-evaluation, causal layer-masking interventions, and frame-level attribution. This elevates the work from empirical model merging to mechanistic capability recovery.
- **Clean mathematical pruning and asymmetric objective**: Exploiting the exact complement symmetry between $(\hat{\mathbf{u}}, \alpha)$ and $(\mathbf{1}-\hat{\mathbf{u}}, 1-\alpha)$ halves the $\alpha$ search grid with zero loss in expressivity. Pairing the one-sided degradation term $\max(0, \mathrm{Acc}^{\mathrm{base}}_{\mathrm{TP}}-\mathrm{Acc}_{\mathrm{TP}}(g))$ with sample-ratio weighting $\lambda=55/177$ eliminates brittle penalty tuning and avoids penalizing recipes that simultaneously boost perception.
- **Broad transferability to other adaptation-induced regressions**: Whenever a paired pre-adaptation checkpoint and compact target/preservation diagnostic sets are available, this layer-selective self-attention CMA-ES recipe can be directly transferred to recover math reasoning, code generation, long-context retrieval, or safety alignment lost during multimodal adaptation—with zero inference cost.

## Limitations & Future Work
- **Reliance on paired checkpoints and clean benchmark diagnostics**: MERIT assumes access to an architecturally matched pre-adaptation LLM and clean TP/TR diagnostic labels, which excludes closed-weight models or natively joint-pretrained multimodal models. Replacing benchmark labels with weaker supervision, synthetic diagnostics, or preference signals is a natural next step.
- **Expressivity constraints of binary patterns and a shared $\alpha$**: Each layer currently chooses between only $\alpha$ and $1-\alpha$ under a single global mixing coefficient. While compact and tractable, jointly optimizing per-layer continuous interpolation weights or finer sub-module structures via more sample-efficient black-box optimizers could yield further gains.
- **Minor trade-offs on non-target metrics for smaller models**: On Qwen3-VL-4B, although all five reasoning metrics improve substantially (up to +27.8% on MMBench-Video TR), Video-MME Others dips by 1.1% and LongVideoBench Overall dips by 2.1%. Incorporating a small set of general-capability anchor examples into the constraint term could further stabilize non-target metrics.

## Related Work & Insights
- **vs. Global / Module-Group Multimodal Merging (e.g., Bring Reason to Vision, REMEDY)**: Prior multimodal merging methods typically interpolate entire backbones or coarse module groups, or inject reasoning from external specialized LLMs. MERIT instead draws from the VLM's own paired pre-adaptation checkpoint at self-attention layer granularity, explicitly balancing TR recovery against TP preservation.
- **vs. Neuron-Level Forgetting Mitigation (Locate-then-Merge) & Evolutionary Merging**: Locate-then-Merge operates at neuron granularity to counter catastrophic forgetting, while general evolutionary model merging targets broad multi-task composition. MERIT tailors CMA-ES with a one-sided perception constraint to layer-level self-attention recovery, achieving architecture portability and strong cross-benchmark transfer from just 232 examples.
- **vs. Supervised Fine-Tuning & Inference-Time Methods (LoRA/FFT, Video Contrastive Decoding)**: Small-sample SFT overfits the diagnostic set and requires backpropagation, whereas inference-time decomposition or contrastive decoding adds latency. MERIT pays an offline search cost once and deploys as a single unmodified VLM checkpoint, outperforming matched-data LoRA and FFT on unseen benchmarks.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Clear problem framing that turns adaptation-induced temporal reasoning loss into a tractable, layer-selective post-hoc recovery problem.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 3 VLM families plus 14B scaling, 5 video benchmarks, text-only TempReason, $\alpha$-controlled baselines, module ablations, causal masking, and frame attribution.
- Writing Quality: ⭐⭐⭐⭐⭐ Tightly structured narrative linking diagnosis, formulation, empirical transfer, and mechanistic verification with thorough appendices.
- Value: ⭐⭐⭐⭐☆ Practical, gradient-free, zero-overhead repair method requiring only 232 diagnostic examples, with high reuse potential for post-hoc VLM maintenance.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICML 2026\] Temporal-Aware Reasoning Optimization for Video Temporal Grounding](../../ICML2026/vlm_reasoning/temporal-aware_reasoning_optimization_for_video_temporal_grounding.md)
- [\[CVPR 2026\] Learning Transferable Temporal Primitives for Video Reasoning via Synthetic Videos](../../CVPR2026/vlm_reasoning/learning_transferable_temporal_primitives_for_video_reasoning_via_synthetic_vide.md)
- [\[ICLR 2027\] VisualTrust: Video Reasoning under On-Screen Claim Framing](visualtrust_video_reasoning_under_on-screen_claim_framing.md)
- [\[ICLR 2026\] GTR-Bench: Evaluating Geo-Temporal Reasoning in Vision-Language Models](../../ICLR2026/vlm_reasoning/gtr-bench_evaluating_geo-temporal_reasoning_in_vision-language_mod.md)
- [\[CVPR 2025\] Coarse Correspondences Boost Spatial-Temporal Reasoning in Multimodal Language Models](../../CVPR2025/vlm_reasoning/coarse_correspondences_boost_spatial-temporal_reasoning_in_multimodal_language_m.md)

</div>

<!-- RELATED:END -->
