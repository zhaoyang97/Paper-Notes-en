---
title: >-
  [Paper Note] The Silent Hyperparameter: Quantifying the Impact of Inference Backends on LLM Reproducibility
description: >-
  [NeurIPS 2026][LLM (Other)][LLM Evaluation] Demonstrates that inference engines are a silent hyperparameter causing up to 16.6% benchmark shifts under fixed weights and greedy decoding.
tags:
  - NeurIPS 2026
  - LLM (Other)
  - LLM Evaluation
  - Inference Engines
  - Reproducibility
date: 2026-10-30
content_hash: 52a13dfa8bc94e02
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_nlp/the_silent_hyperparameter_quantifying_the_impact_of_inference_backends_on_llm_re/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_nlp/the_silent_hyperparameter_quantifying_the_impact_of_inference_backends_on_llm_re/) for clean math rendering, diagrams, and cross-venue search.

# The Silent Hyperparameter: Quantifying the Impact of Inference Backends on LLM Reproducibility

**Conference**: NeurIPS 2026  
**arXiv**: [2605.19537](https://arxiv.org/abs/2605.19537)  
**OpenReview**: [https://openreview.net/forum?id=1gtJHlEFQQ](https://openreview.net/forum?id=1gtJHlEFQQ)  
**Area**: LLM (Other)  
**Keywords**: LLM Evaluation, Inference Engines, Reproducibility, System Optimizations, Error Cascades  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_nlp/the_silent_hyperparameter_quantifying_the_impact_of_inference_backends_on_llm_re/](https://en.papernotes.org/NeurIPS2026/llm_nlp/the_silent_hyperparameter_quantifying_the_impact_of_inference_backends_on_llm_re/)  

## TL;DR
This paper systematically quantifies the impact of inference engines on LLM evaluation reproducibility, demonstrating that holding model weights, decoding parameters, and hardware strictly constant, swapping only the inference backend causes benchmark scores to shift by up to 16.6 percentage points due to hidden defaults and compounding numerical drift.

## Background & Motivation
In large language model (LLM) research and benchmarking, the community heavily relies on standardized leaderboards such as GSM8K, GPQA, and LiveCodeBench to track algorithmic progress, where state-of-the-art claims are frequently separated by mere fractions of a percentage point. To mitigate the immense compute and memory footprint of modern frontier models during evaluation, practitioners have broadly migrated to specialized, high-performance inference backends (e.g., vLLM, SGLang, llama.cpp, LMDeploy, and Ollama). These software systems leverage paged attention, customized CUDA kernels, reduced-precision arithmetic, and advanced memory scheduling to maximize serving throughput. However, standard experimental practices have long rested on an unexamined assumption: that executing identical model weights under greedy decoding across different inference engines yields mathematically and semantically identical outputs.

This implicit trust creates a profound scientific reproducibility crisis. Autoregressive sequence generation is an intrinsically non-linear, compounding process. Subtle numerical deviations introduced by floating-point non-associativity, reduction tree variations in custom CUDA kernels, or engine-specific preprocessing can flip a single top-1 token log-probability at an early decoding step, subsequently cascading into an entirely divergent generation trajectory. Consequently, reported performance variations across models may not stem from novel architectures or superior training paradigms, but rather from the numerical artifacts of the specific inference software used during testing. Beyond benchmark rankings, this instability poses critical risks in production: safety alignments or medical accuracy verified on a reference library (e.g., HuggingFace transformers) may silently degrade when deployed on high-throughput engines, exposing an unmonitored "deployment gap."

Furthermore, a large-scale literature survey of over 35,000 papers published at top machine learning conferences between 2023 and 2025 reveals that even among 9,018 papers conducting local LLM inference, the overwhelming majority fail to specify the underlying inference engine, version, or execution environment. The community has treated inference engines as passive, transparent infrastructure. **Core idea: define the inference backend as a critical, previously unacknowledged "silent hyperparameter," and systematically disentangle backend-induced evaluation discrepancies into correctable systematic defaults and optimization-induced numerical drift through rigorously controlled cross-engine benchmarks and fine-grained ablation tracing.**

## Method

### Overall Architecture
The authors establish an end-to-end, strictly controlled empirical framework designed to isolate the inference engine as the sole experimental variable. The pipeline accepts two primary model archetypes (standard general-purpose models and deep chain-of-thought reasoning models) and evaluates them across representative benchmarks spanning mathematical reasoning, graduate-level science, factual retrieval, and code generation. All experiments are executed within a standardized Docker container (Ubuntu 22.04, Python 3.12) running on a single, fixed NVIDIA H100 GPU.

The execution workflow comprises three principal stages: first, an aligned multi-backend execution framework standardizes prompt templates, precision formats, and decoding rules, executing five widely used inference engines alongside the HuggingFace transformers gold reference; second, a multi-dimensional divergence and cascade evaluation protocol captures both macro-level accuracy, disagreement rates, and sequence length deviations, as well as micro-level first-token divergence indices, prefix log-probability RMSE, and Top-5 token Jaccard similarities; finally, an operator-level root cause isolation and attribution pipeline decouples systematic engine defaults from intrinsic hardware-acceleration drift.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Standardized Model Weights (FP16) + Jinja2 Prompt Templates<br/>Standard Benchmarks (GSM8K, GPQA, SimpleQA, LiveCodeBench)"] --> B["Controlled Multi-Backend Execution Framework<br/>Fixed H100 GPU & Greedy Decoding, Aligning 5 Engines with Gold Reference"]
    B --> C["Multi-Dimensional Divergence & Cascade Evaluation<br/>Tracing Logprob RMSE, Top-5 Jaccard, Token Divergence Index, & Disagreement"]
    C --> D["Root Cause Isolation & Attribution<br/>Ablating Hidden Preprocessing Defaults vs. High-Throughput Kernel Drift"]
    D --> E["Output: Inference Stack Hyperparameter Analysis & Reproducibility Guidelines"]
```

### Key Designs

**1. Controlled Multi-Backend Execution Framework: isolating the inference engine by fixing weights, prompts, and hardware**

To rigorously ensure that all observed discrepancies originate exclusively from engine implementation choices rather than extraneous variables, the framework enforces a standardized experimental protocol. Five popular standalone inference engines are benchmarked: vLLM (v0.10.2), SGLang (v0.5.2), LMDeploy (v0.10.1), llama.cpp (llama_cpp_python v0.3.16), and Ollama (v0.13.5), benchmarked against HuggingFace transformers (v4.57.0) as the reference implementation. Evaluated models encompass standard architectures (Llama 3.1 8B, Qwen3 4B, Qwen3 30B) and long-context reasoning models (DeepSeek R1 Distill Qwen 7B, Qwen3 Thinking 30B).

The framework enforces four strict standardization constraints: first, deterministic greedy decoding ($\text{temperature}=0$) is mandated across all generations, and each configuration is evaluated across twelve independent random seeds to detect hardware-level non-determinism; second, models are loaded strictly in FP16 precision (GGUF-FP16 for llama.cpp and Ollama) to eliminate low-bit quantization artifacts; third, to prevent chat template parser variations across engines, Jinja2 chat templates are extracted directly from the official model tokenizer and applied externally prior to passing raw prompt strings to the engines; fourth, batch size is fixed to 1 to neutralize continuous batching and inter-request scheduling interference.

**2. Multi-Dimensional Divergence & Cascade Evaluation: capturing the continuum from micro-drift to macro-divergence**

Recognizing that autoregressive generation compounds errors over time, the evaluation protocol establishes a multi-tier metric hierarchy spanning probabilities, tokens, sequences, and downstream task outcomes. At the sequence and task level, beyond standard accuracy and F1 scores, the framework measures the ground-truth-independent Disagreement Rate:
$$D = \frac{1}{N} \sum_{i=1}^{N} \mathbf{1}(y_i \neq y_{i, \text{ref}})$$
This metric directly captures how the inference backend reshapes the model's effective decision boundary. Additionally, the signed bias and absolute magnitude of generated sequence lengths are tracked relative to an "ideal zone" of $\pm 25$ tokens to expose truncation or structural degeneration in reasoning chains.

At the token and probability levels, the framework introduces the Token Divergence Index and its Normalized Divergence Score:
$$S = \frac{k}{\max(|y|, |y_{\text{ref}}|)} \in [0, 1]$$
where $k$ denotes the position of the first mismatched token between backend output $y$ and reference $y_{\text{ref}}$. Values of $S \to 1$ signify that divergence occurs late in the sequence, whereas $S \to 0$ reflects immediate, fatal divergence. On the matching prefix preceding token $k$, the framework computes the Logprob Root Mean Squared Error (RMSE) of top-1 token log-probabilities to quantify raw numerical drift, paired with the Top-5 Token Jaccard Similarity to monitor whether the overall distribution profile is preserved.

**3. Root Cause Isolation & Attribution: disentangling correctable defaults from intrinsic numerical drift**

Through targeted single-variable ablation experiments on GSM8K using Llama 3.1 8B and DeepSeek R1, the framework systematically separates the drivers of divergence into two distinct classes. The first category comprises Systematic Engine Defaults—hidden, pre-generation configurations that are fully correctable once identified. Specifically, Ollama forcibly prepends an extraneous Begin-Of-Sequence (BOS) token even when invoked with `raw=True`, and LMDeploy silently injects a BOS token for DeepSeek R1. Furthermore, Ollama enforces an undocumented default repetition penalty of 1.1, which severely impairs chain-of-thought generation by penalizing repetitive reasoning and self-reflection loops.

The second category comprises Optimization-Induced Numerical Variance, which represents intrinsic mathematical divergence stemming from high-throughput system optimizations. Prefix Caching partitions prompts into chunked blocks, fundamentally altering the reduction tree summation order in attention kernels; CUDA Graphs enforce static memory reuse and kernel execution reordering; and kernel-level tie-breaking mechanisms introduce subtle divergences. Under FP16 precision, when two candidate tokens share identical logits, PyTorch deterministically selects the smaller token ID, whereas LMDeploy employs a multi-threaded Top-K kernel ($K=1$) whose hardware race conditions produce arbitrary selections. Layer-wise forward pass tracking confirms that no single layer fails; rather, floating-point drift accumulates continuously across model depth until flipping top-1 token decisions.

## Key Experimental Results

### Main Results
All evaluations were executed on a single NVIDIA H100 GPU across five inference engines and the HuggingFace transformers reference under unified FP16 precision and greedy decoding (averaged over 12 seeds). The benchmarks span GSM8K (math), GPQA Diamond (science), SimpleQA Verified (factuality), and LiveCodeBench v6 (code generation).

| Model | Benchmark | transformers (ref) | llama.cpp | LMDeploy | Ollama | SGLang | vLLM | Max - Min Spread |
|---|---|---|---|---|---|---|---|---|
| **Qwen3 4B** | GPQA (Acc %) | 35.86 ± 0.00 | **38.89 ± 0.00** | 35.35 ± 0.00 | 37.88 ± 0.00 | 34.85 ± 0.00 | 34.81 ± 0.55 | 04.08 |
| | GSM8K (Acc %) | **90.83 ± 0.00** | 90.45 ± 0.00 | 90.45 ± 0.00 | 90.75 ± 0.00 | 90.45 ± 0.00 | 90.47 ± 0.15 | 00.38 |
| | SimpleQA (F1) | **05.91 ± 0.09** | 05.79 ± 0.07 | 05.89 ± 0.10 | 05.81 ± 0.09 | 05.52 ± 0.06 | 05.83 ± 0.09 | 00.40 |
| | LiveCodeBench (pass@1 %) | 29.71 ± 0.00 | 30.29 ± 0.00 | 30.86 ± 0.00 | 29.14 ± 0.00 | 30.29 ± 0.00 | **32.33 ± 0.38** | 03.19 |
| **Llama 3.1 8B** | GPQA (Acc %) | 24.75 ± 0.00 | 23.74 ± 0.00 | **25.76 ± 0.00** | 22.22 ± 0.00 | 23.23 ± 0.00 | **25.76 ± 0.00** | 03.54 |
| | GSM8K (Acc %) | 84.23 ± 0.00 | 84.15 ± 0.00 | **84.53 ± 0.00** | 74.30 ± 0.00 | 84.23 ± 0.00 | 83.85 ± 0.00 | **10.24** |
| | SimpleQA (F1) | 01.81 ± 0.12 | 01.97 ± 0.15 | 01.89 ± 0.23 | **02.64 ± 0.12** | 01.84 ± 0.13 | 02.06 ± 0.11 | 00.83 |
| | LiveCodeBench (pass@1 %) | 17.71 ± 0.00 | 17.71 ± 0.00 | **18.29 ± 0.00** | 13.14 ± 0.00 | **18.29 ± 0.00** | **18.29 ± 0.00** | 05.14 |
| **Qwen3 30B** | GPQA (Acc %) | 45.45 ± 0.00 | 42.42 ± 0.00 | 40.40 ± 0.53 | **45.45 ± 0.00** | 41.41 ± 0.00 | 40.15 ± 1.44 | 05.30 |
| | GSM8K (Acc %) | 91.74 ± 0.00 | 91.74 ± 0.00 | 91.79 ± 0.10 | **91.81 ± 0.00** | 91.74 ± 0.00 | 91.72 ± 0.10 | 00.09 |
| | SimpleQA (F1) | 22.63 ± 0.10 | 22.98 ± 0.13 | 22.82 ± 0.11 | 22.91 ± 0.11 | **23.00 ± 0.08** | 22.66 ± 0.18 | 00.38 |
| | LiveCodeBench (pass@1 %) | 38.29 ± 0.00 | 37.14 ± 0.00 | 36.57 ± 0.84 | 38.86 ± 0.00 | 37.71 ± 0.00 | **39.14 ± 1.55** | 02.57 |
| **DeepSeek R1 Distill Qwen 7B** | GPQA (Acc %) | 33.33 ± 0.00 | 31.82 ± 0.00 | **35.86 ± 0.00** | 27.27 ± 0.00 | 31.31 ± 0.00 | 33.84 ± 0.00 | 08.59 |
| | GSM8K (Acc %) | **78.47 ± 0.00** | 78.24 ± 0.00 | 73.54 ± 0.00 | 61.87 ± 0.00 | 78.24 ± 0.00 | 78.32 ± 0.00 | **16.60** |
| | SimpleQA (F1) | **04.88 ± 0.14** | 03.88 ± 0.24 | 04.36 ± 0.08 | 04.86 ± 0.19 | 04.36 ± 0.18 | 04.74 ± 0.19 | 01.00 |
| | LiveCodeBench (pass@1 %) | 20.57 ± 0.00 | 22.86 ± 0.00 | 22.29 ± 0.00 | 19.43 ± 0.00 | 22.29 ± 0.00 | **25.14 ± 0.00** | 05.71 |
| **Qwen3 Thinking 30B** | GPQA (Acc %) | 71.72 ± 0.00 | 70.71 ± 0.00 | 69.70 ± 0.00 | 72.22 ± 0.00 | **72.73 ± 0.00** | 69.28 ± 2.56 | 03.45 |
| | GSM8K (Acc %) | **94.39 ± 0.00** | 94.24 ± 0.00 | 94.01 ± 0.11 | 94.01 ± 0.00 | 94.31 ± 0.00 | 94.16 ± 0.15 | 00.38 |
| | SimpleQA (F1) | **28.71 ± 0.20** | 28.62 ± 0.28 | 27.65 ± 0.32 | 27.33 ± 0.34 | 27.99 ± 0.24 | 28.43 ± 0.36 | 01.37 |
| | LiveCodeBench (pass@1 %) | **61.71 ± 0.00** | 57.71 ± 0.00 | 60.52 ± 1.47 | 56.00 ± 0.00 | 61.14 ± 0.00 | 60.33 ± 1.15 | 05.71 |

### Ablation Study
To quantify the impact of isolated engine defaults and hardware optimizations, ablation experiments were performed on GSM8K using Llama 3.1 8B and DeepSeek R1 Distill Qwen 7B (Table 7):

| Inference Engine | Ablated Feature / Optimization | Llama 3.1 8B Original (%) | Llama 3.1 8B Ablated (%) | Llama 3.1 8B Shift $\Delta$ | DeepSeek R1 7B Original (%) | DeepSeek R1 7B Ablated (%) | DeepSeek R1 7B Shift $\Delta$ |
|---|---|---|---|---|---|---|---|
| **llama.cpp** | Disable Prefix Caching | 84.15 | 84.08 | -0.07 | 78.24 | 78.70 | +0.46 |
| **Ollama** | Disable Prefix Caching | 74.30 | 73.24 | -1.06 | 61.87 | 61.41 | -0.47 |
| | Remove Hidden BOS Token | 74.30 | 82.64 | **+8.34** | 61.87 | 69.22 | **+7.35** |
| | Disable Repetition Penalty (1.1 $\to$ 1.0) | 74.30 | 75.97 | **+1.67** | 61.87 | 73.54 | **+11.67** |
| **SGLang** | Disable Prefix Caching | 84.23 | 83.85 | -0.48 | 78.24 | 78.54 | +0.30 |
| | Disable CUDA Graphs | 84.23 | 84.23 | 0.00* | 78.24 | 78.24 | 0.00* |
| **vLLM** | Disable Prefix Caching | 83.85 | 84.31 | +0.46 | 78.32 | 78.32 | 0.00 |
| | Disable CUDA Graphs | 83.85 | 84.00 | +0.15 | 78.32 | 78.47 | +0.15 |
| **LMDeploy** | Patch Argmax Kernel Tie-Breaking | 84.53 | 84.08 | -0.45 | 73.54 | 73.62 | +0.06 |
| | Remove Hidden BOS Token | – | – | – | 73.54 | 78.24 | **+4.70** |

*Note:* While overall accuracy remained identical for SGLang with CUDA graphs disabled, structural divergence was observed at the token and logit levels.

### Key Findings
- **Inference backend choice shifts benchmark rankings substantially**: On GSM8K with DeepSeek R1 7B, the performance spread across backends reaches 16.60 percentage points (78.47% on transformers vs. 61.87% on Ollama). For Llama 3.1 8B, the spread is 10.24 percentage points, exceeding standard margins separating SOTA models.
- **Disagreement rates far exceed accuracy differences**: DeepSeek R1 on Ollama exhibits a 27.37% disagreement rate against transformers on GSM8K, generating discordant answers on over 360 out of 1,319 questions despite superficially similar aggregate scores on other benchmarks.
- **Reasoning models suffer massive chain-of-thought collapse**: While standard models maintain output lengths within the $\pm 25$ token ideal zone, reasoning models experience drastic length swings. On GPQA, Ollama generates DeepSeek R1 outputs that are, on average, over 9,000 tokens shorter than the reference, collapsing the reasoning trajectory.
- **Divergence occurs early and cascades irreversibly**: Token-level analysis indicates that on challenging tasks like GPQA, Llama 3.1 on Ollama diverges as early as the 12th generated token. Due to autoregressive conditioning, early single-token flips cascade into completely disjoint generations.
- **Robustness across hardware and decoding strategies**: Testing on NVIDIA L40 GPUs (Ada Lovelace) yielded consistent, slightly higher variance (up to 17.21% Max-Min difference on GSM8K). Furthermore, introducing stochastic temperature sampling ($T=0.7$) maintained an engine-induced spread of 16.30%, demonstrating that backend variance is an inherent software property rather than an artifact of greedy decoding or specific hardware architectures.
- **Severe underreporting in published research**: The systematic survey of 35,000 ML papers revealed that of 9,018 verified local-LLM inference papers, only 3,860 (~42.8%) provide dependency specifications (Tier 3), leaving over a third of released codebases impossible to faithfully reconstruct.

## Highlights & Insights
- **Inference backends established as a first-class "silent hyperparameter"**: Challenges the field's uncritical treatment of inference engines as transparent computational utilities by proving that backend selection reshapes decision boundaries as decisively as sampling temperatures or prompt phrasing.
- **Uncovering critical implementation bugs and hidden defaults**: Precision root cause analysis successfully isolated Ollama's undocumented 1.1 repetition penalty and forced BOS insertion, as well as LMDeploy's hidden BOS injection and race-condition-prone Top-K kernel, recovering up to 11.67% accuracy upon ablation.
- **Connecting low-level CUDA optimizations to high-level safety vulnerabilities**: Demonstrates on JailbreakBench that DeepSeek R1's attack success rate (ASR) fluctuates by 8.9 percentage points purely due to the inference engine, exposing a critical deployment gap between research alignment and production serving.

## Limitations & Future Work
- **Lower bound nature of controlled evaluation**: To enforce strict scientific controls, evaluations were restricted to batch size = 1 and greedy decoding; real-world production environments with dynamic continuous batching and multi-tenant scheduling likely experience even greater non-determinism.
- **Sub-optimality of greedy decoding for reasoning models**: Forcing $T=0$ can induce repetition loops or early termination in certain reasoning models trained with RL, potentially accentuating sensitivity to backend token penalties.
- **Opacity of closed-source engines**: Proprietary cloud inference providers lack source access, precluding fine-grained layer-by-layer kernel tracing.
- **Future directions**: The authors advocate for standardizing Docker environment publication, exposing backend system fingerprints in API metadata, and implementing strict, deterministic validation modes within high-performance inference engines.

## Related Work & Insights
- **vs LLM Evaluation Reproducibility (Blackwell et al., 2024; Biderman et al., 2024)**: Previous studies focused on prompt phrasing sensitivity, benchmark ambiguity, random seeds, and floating-point non-associativity; this work is the first to isolate and quantify the inference software engine itself as a dominant source of evaluation variance.
- **vs Inference Performance Benchmarks (Chitty-Venkata et al., 2024; Kurtic et al., 2025; Wang et al., 2026)**: Prior systems research evaluated engines strictly on throughput, latency, and memory footprints, or assessed lossy low-bit quantization; this paper investigates output equivalence and numerical drift under full FP16 precision.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates the "silent hyperparameter" thesis, fundamentally challenging the field's blind spots.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous evaluation across 5 engines, 5 architectures, 4 benchmarks, 35,000 surveyed papers, and low-level kernel ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Flawless narrative architecture, precise technical exposition, and crystal-clear metric formulation.
- Value: ⭐⭐⭐⭐⭐ Essential guidance for benchmark integrity, scientific reproducibility, and AI safety alignment in production.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] DAWN: Dependency-Aware Fast Inference for Diffusion LLMs](dawn_dependency_aware_fast_inference_for_diffusion_llms.md)
- [\[ACL 2025\] Understanding Silent Data Corruption in LLM Training](../../ACL2025/llm_nlp/understanding_silent_data_corruption_in_llm_training.md)
- [\[ICML 2026\] On the Limits of LLM Adaptability: Impact of Model-Internalized Priors on Annotation](../../ICML2026/llm_nlp/on_the_limits_of_llm_adaptability_impact_of_model-internalized_priors_on_annotat.md)
- [\[AAAI 2026\] Quantifying Conversational Reliability of Large Language Models under Multi-Turn Interaction](../../AAAI2026/llm_nlp/quantifying_conversational_reliability_of_large_language_models_under_multi-turn.md)
- [\[NeurIPS 2026\] Constrained Decoding for Diffusion Language Models via Efficient Inference over Finite Automata](constrained_decoding_for_diffusion_language_models_via_efficient_inference_over.md)

</div>

<!-- RELATED:END -->
