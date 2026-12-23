---
title: >-
  [Paper Note] TorchUMM: A Unified Multimodal Model Codebase for Evaluation, Analysis, and Post-training
description: >-
  [NeurIPS 2026][multimodal_vlm][TorchUMM] The first unified codebase spanning evaluation, mechanistic analysis, and post-training across understanding, generation, and editing for unified multimodal models, uncovering a decoupling between architectural unification and representational alignment.
tags:
  - NeurIPS 2026
  - multimodal_vlm
  - TorchUMM
  - Unified Multimodal Models
  - Evaluation Benchmark
  - Post-training
date: 2026-10-30
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/torchumm_a_unified_multimodal_model_codebase_for_evaluation_analysis_and_post-tr/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/torchumm_a_unified_multimodal_model_codebase_for_evaluation_analysis_and_post-tr/) for clean math rendering, diagrams, and cross-venue search.

# TorchUMM: A Unified Multimodal Model Codebase for Evaluation, Analysis, and Post-training

**Conference**: NeurIPS 2026  
**arXiv**: [2604.10784](https://arxiv.org/abs/2604.10784)  
**Code**: [https://github.com/AIFrontierLab/TorchUMM](https://github.com/AIFrontierLab/TorchUMM)  
**Area**: Multimodal VLM  
**Keywords**: unified multimodal models, evaluation benchmark, post-training, modality gap, representation alignment  
**Web**: [https://en.papernotes.org/NeurIPS2026/multimodal_vlm/torchumm_a_unified_multimodal_model_codebase_for_evaluation_analysis_and_post-tr/](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/torchumm_a_unified_multimodal_model_codebase_for_evaluation_analysis_and_post-tr/)  

## TL;DR
Presents TorchUMM, the first standardized codebase spanning evaluation, mechanistic analysis, and post-training across 15 unified multimodal models, 12 benchmark suites, and 5 post-training methods, demonstrating that strong architectural unification does not guarantee representational unification.

## Background & Motivation
Recent breakthroughs in unified multimodal models (UMMs) have spurred rapid architectural exploration, with the goal of building foundation models that seamlessly integrate multimodal perception (such as visual question answering and complex visual reasoning), visual generation (text-to-image synthesis), and instruction-based image editing within a shared backbone. However, the evaluation landscape for UMMs remains highly fragmented. Different research efforts evaluate isolated facets using disparate benchmarks, conflicting data preprocessing routines, model-specific inference interfaces, and non-standard decoding configurations. This fragmentation produces brittle or localized "SOTA" claims that fail to capture a model's true holistic multi-task capabilities.

At the same time, the field widely embraces "tighter architectural unification" (such as full parameter sharing across token sequences in autoregressive transformers or unified diffusion language models) under the implicit prior that joint modeling naturally yields bidirectional multimodal synergy. Yet the community lacks a modular, controlled, and extensible codebase to systematically verify this assumption: when understanding and generation objectives are forcibly optimized within shared parameters, how does the latent representation geometry actually behave? Furthermore, do popular post-training techniques (such as SFT, UniCoT, and RecA) foster balanced capabilities, or do they trigger severe cross-task trade-offs?

To address these fragmented pipelines and unverified assumptions, this work develops a modular, four-layer toolkit named TorchUMM. **Core idea: by establishing a standardized four-layer toolkit covering understanding, generation, and editing under unified inference protocols, TorchUMM enables controlled multi-task benchmarking and reveals through mechanistic probing that architectural unification can paradoxically widen the practical modality gap and impede test-time reasoning scaling.**

## Method

### Overall Architecture
TorchUMM employs a decoupled four-layer modular software design engineered to integrate heterogeneous UMM backbones, diverse evaluation benchmarks, and downstream post-training pipelines with minimal engineering overhead. The framework ingests standardized YAML configurations specifying inference, evaluation, or training hyperparameters, normalizes them through a shared adapter layer, and routes them to task-specific execution pipelines, outputting structured benchmark scores, representation probing metrics, and fine-tuned model checkpoints.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}%%
flowchart TD
    A["Multimodal Requests & Configs<br/>(Inference/Eval/Train YAML)"] --> B["1. Backbone Adapter Protocol<br/>standardized device mapping/tokenizer/attention"]
    B --> C["2. Unified Inference & Eval Pipeline<br/>standardized routing for understanding/generation/editing"]
    C --> D["3. Modular Post-Training Suite<br/>SFT / RecA / UniCoT / IRG / UniGame"]
    D --> E["4. Cross-Modal Alignment Probing<br/>latent dynamics / CMAM metric / CoT traces"]
    E --> F["Evaluation Reports & Latent Space Geometry"]
```

### Key Designs

**1. Backbone Adapter Protocol: Abstracting heterogeneous architectures into a uniform interface**  
Current UMM backbones span discrete token autoregressive architectures (e.g., Emu3, Janus-Pro), hybrid autoregressive-diffusion/flow models (e.g., Show-o2, Bagel, OmniGen2), and diffusion-only models (e.g., MMaDA). Each possesses idiosyncratic tensor formats, decoding loops, and classifier-free guidance mechanisms. TorchUMM defines an abstract `BackboneAdapter` protocol that encapsulates device mapping, multimodal tokenization, attention variations, and KV-cache handling inside self-contained modules under `src/umm/backbones/`. Upstream evaluation scripts interact solely with a standardized `InferenceRequest`, allowing researchers to swap models by modifying only the backbone name in a YAML configuration file.

**2. Three-Task Evaluation Pipeline: Enabling controlled, multi-dimensional benchmarking**  
To prevent single-task evaluations from obscuring cross-capability degradation, TorchUMM standardizes execution across three primary multimodal tasks: multimodal understanding (MME, MMMU, MMBench, MathVista, MM-Vet, MMStar), text-to-image generation (DPG-Bench, GenEval, WISE), and image editing (GEdit-Bench, ImgEdit). For benchmarks requiring two-stage evaluations or external scoring models, TorchUMM wraps official evaluation protocols into thin, consistent harnesses that enforce uniform input preprocessing, prompt formatting, and structured output logging (JSON/JSONL/XLSX), eliminating evaluation bias stemming from disparate prompt scaffolds.

**3. Modular Post-Training Suite: Decoupling training loops from downstream evaluation**  
To systematically assess how adaptation strategies influence model capabilities, TorchUMM provides a modular post-training suite natively supporting five prominent methods: Supervised Fine-Tuning (SFT), Interleaving Reasoning for Generation (IRG), Unified Chain-of-Thought (UniCoT), Reconstruction Alignment (RecA), and Self-Play Training (UniGame). The training loops are isolated under `src/umm/post_training/`, and generated checkpoints can be immediately plugged into the evaluation pipeline by updating model paths in the evaluation config, guaranteeing strict parity in data splits and optimizer parameters.

**4. Cross-Modal Alignment Margin (CMAM): Quantifying the effective internal modality gap**  
To rigorously determine whether architectural unification genuinely closes the representational gap between vision and language, the paper introduces the Cross-Modal Alignment Margin (CMAM) probe. Evaluated on UEval traces, the model's own $(prompt, image\text{ }answer, text\text{ }answer)$ outputs are re-encoded through its multimodal understanding pathway. At layer $\ell$, $L_2$-normalized pooled representations of the text-answer span $\hat{z}^{\ell}_{t,i}$ and image-answer span $\hat{z}^{\ell}_{v,i}$ are extracted. CMAM measures how much closer a matched text-image pair is compared to mismatched pairs from different samples:

$$\mathrm{CMAM}^{\ell}=\frac{1}{N}\sum_{i=1}^{N}\cos\left(\hat{z}^{\ell}_{t,i},\hat{z}^{\ell}_{v,i}\right)-\frac{1}{N(N-1)}\sum_{i\neq j}\cos\left(\hat{z}^{\ell}_{t,i},\hat{z}^{\ell}_{v,j}\right)$$

A larger $\mathrm{CMAM}^{\ell}$ indicates tighter text-image alignment and a smaller effective internal modality gap. This metric provides a direct geometric lens into whether aggressive parameter sharing induces cross-modal interference.

### Loss & Training
TorchUMM standardizes training pipelines across both cross-entropy autoregression and diffusion/flow-matching denoising losses. In RecA, bidirectional cycle-consistency regularization is combined with standard understanding objectives. UniGame optimizes competitive game-theoretic objectives using the model's own discriminator and generator heads. UniCoT and IRG leverage structured multi-turn traces for sequence-level optimization. Distributed execution is natively integrated with PyTorch FSDP and DeepSpeed to support scalable multi-GPU cluster runs.

## Key Experimental Results

### Main Results
Using TorchUMM, 15 unified multimodal models were benchmarked under identical preprocessing and inference settings. The table below reports representative results on text-to-image generation (GenEval, WISE) and multimodal understanding (MME Perception/Cognition, MathVista):

| Model | Params | Architecture | GenEval (↑) | WISE (↑) | MME-P (↑) | MME-C (↑) | MathVista (↑) |
|---|---|---|---|---|---|---|---|
| Show-o | 1.3B | AR + Diffusion | 65.06 | 0.304 | 1188.5 | 244.6 | 29.0 |
| Janus-Pro | 7B | AR | 78.92 | 0.381 | 1547.9 | 293.2 | 42.8 |
| OmniGen2 | 7B | AR + Diffusion | 78.53 | 0.403 | 1584.4 | 614.6 | 63.5 |
| Bagel | 14B | AR + Diffusion | 78.81 | 0.399 | 1691.5 | 695.4 | 71.6 |
| Ovis-U1 | 3.6B | AR + Diffusion | 90.05 | 0.376 | 1547.6 | 575.4 | 68.5 |
| Emu3.5 | 34B | AR | 81.83 | 0.633 | 832.2 | 271.4 | 30.6 |
| MMaDA | 8B | Diffusion | 46.12 | 0.656 | 939.0 | 241.4 | 24.9 |
| DeepGen | 5B | AR + Diffusion | 86.59 | 0.547 | — | — | — |

In instruction-based image editing (GEdit-Bench and ImgEdit), Emu3.5 achieved top overall performance (GEdit-EN Overall 7.56, ImgEdit MultiTurn 4.89), followed closely by DeepGen (GEdit-EN Overall 7.33). Meanwhile, models such as OmniGen2 and Bagel displayed a prominent gap between Semantic Correctness (SC) and Perceptual Quality (PQ) (e.g., OmniGen2 scored 6.49 in SC vs. 7.18 in PQ on GEdit-EN).

### Ablation Study
Using TorchUMM's post-training suite on Bagel (14B), the effects of various post-training methods across generation, knowledge, and understanding benchmarks were systematically evaluated:

| Post-Training Variant | DPG (Gen) | GenEval (Gen) | WISE (Knowledge) | UEval (Unified) | MMMU (Und) | MathVista (Und) |
|---|---|---|---|---|---|---|
| Bagel (Base) | 84.11 | 78.81 | 0.399 | 30.9 | 0.519 | 71.6 |
| + RecA | 85.20 | 83.05 | 0.423 | 31.0 | 0.523 | 51.6 |
| + UniCoT | 83.52 | 77.91 | 0.404 | 31.8 | 0.531 | 73.0 |
| + SFT | 83.02 | 78.03 | 0.227 | 31.4 | 0.526 | 73.1 |
| + IRG | 81.82 | 72.06 | 0.384 | 9.1 | 0.480 | 68.0 |
| + UniGame | 65.77 | 85.80 | 0.403 | 31.0 | 0.524 | 72.2 |

Across other backbones, SFT led to even more severe performance collapses: on TokenFlow, DPG dropped precipitously from 71.29 to 22.16; on Show-o2 (7B), GenEval declined from 59.87 to 52.13.

### Key Findings
- **Fragmented capability landscape and trade-offs**: No single model dominates across understanding, generation, and editing. Emu3.5 excels at knowledge-intensive generation (WISE 0.633) and editing, yet records the lowest perception score on MME (832.2) among models with vision encoders. Conversely, Bagel leads understanding benchmarks (MME P/C 1691.5 / 695.4) but shows modest generation compositionality.
- **Scale is not a reliable capability predictor**: The 3.6B Ovis-U1 outperforms 7B Janus-Pro and 34B Emu3.5 on GenEval (90.05) and MathVista (68.5), demonstrating that clean data mixtures and balanced architectures trump sheer parameter count.
- **Architectural vs. representational unification decoupling**: Comparative analysis across MMaDA (high architectural sharing), Show-o2 (intermediate sharing), and OmniGen2 (modular low sharing) reveals that OmniGen2 achieves the highest instruction-following precision on UEval, retains backbone consistency under query perturbations, generates visible CoT reasoning traces (median length 220 tokens vs. 2/5 tokens), and exhibits the largest CMAM margin (0.126 vs. 0.030 and 0.019). Aggressive parameter sharing can widen the effective modality gap prior to reaching critical scale and data quality thresholds.

## Highlights & Insights
- **CMAM geometric alignment probe**: Introduced a quantitative metric based on closed-loop self-re-encoding of generation traces to measure effective multimodal alignment margins directly in the latent space.
- **Challenging the architectural unification dogma**: Demonstrated that architectural unification does not equate to representational unification; excessive parameter sharing can overwrite valuable reasoning dynamics inherited from pretrained language backbones.
- **Reproducible multimodal post-training**: Standardized the evaluation of SFT, RecA, UniCoT, IRG, and UniGame, uncovering that naive SFT frequently triggers severe cross-task capability regression.

## Limitations & Future Work
- **Restricted to publicly released weights**: Model comparisons rely on official checkpoints; controlled pretraining sweeps isolating the effects of pretraining data mixtures and tokenization schemes remain unexplored.
- **Limited to static 2D vision and text**: Dynamic video understanding/generation, audio reasoning, and physical embodiment trajectories are not yet covered.
- **Future directions**: Developing soft-decoupled cross-attention modules that prevent cross-task interference during joint post-training while maintaining unified inference interfaces.

## Related Work & Insights
- **vs VLMEvalKit / OpenCompass**: Existing evaluation toolkits cater almost exclusively to perception and VQA benchmarks, omitting text-to-image generation and instruction-based editing pipelines; TorchUMM provides the first comprehensive end-to-end framework covering the full spectrum of UMM capabilities.
- **vs UniG2U-bench / RealUnify**: While recent benchmarks assess unification theoretically, they do not provide a general-purpose, multi-model execution engine or post-training suite; TorchUMM operationalizes these benchmarks within an extensible, modular codebase.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Built the first comprehensive codebase unifying UMM evaluation, post-training, and mechanistic probing, introducing the insightful CMAM alignment metric.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorously evaluated 15 foundation backbones across 12 benchmarks and 5 post-training methods with granular ablation data.
- Writing Quality: ⭐⭐⭐⭐⭐ Well-structured, lucid exposition connecting behavioral failure modes with latent representation geometry.
- Value: ⭐⭐⭐⭐⭐ Provides crucial software infrastructure and foundational insights for the evolving unified multimodal modeling research community.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Steering Visual Generation in Unified Multimodal Models with Understanding Supervision](steering_visual_generation_in_unified_multimodal_models_with_understanding_super.md)
- [\[NeurIPS 2026\] Behavior Pack Optimization for Video MLLM Post-Training](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/behavior_pack_optimization_for_video_mllm_post-training/)
- [\[ICLR 2026\] Visual Jigsaw Post-Training Improves MLLMs](../../ICLR2026/multimodal_vlm/visual_jigsaw_post-training_improves_mllms.md)
- [\[AAAI 2026\] Revisiting the Data Sampling in Multimodal Post-training from a Difficulty-Distinguish View](../../AAAI2026/multimodal_vlm/revisiting_the_data_sampling_in_multimodal_post-training_from_a_difficulty-disti.md)
- [\[CVPR 2026\] Factorize, Reconstruct, Enhance: A Unified Framework for Multimodal Sentiment Analysis](../../CVPR2026/multimodal_vlm/factorize_reconstruct_enhance_a_unified_framework_for_multimodal_sentiment_analy.md)

</div>

<!-- RELATED:END -->
