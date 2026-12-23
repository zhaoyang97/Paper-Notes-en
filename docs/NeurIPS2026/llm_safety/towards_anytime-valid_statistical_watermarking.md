---
title: >-
  [Paper Note] Towards Anytime-Valid Statistical Watermarking
description: >-
  [NeurIPS 2026][LLM Safety][Statistical Watermarking] The first e-value-based anchored watermarking framework unifying optimal coupling with anytime-valid sequential hypothesis testing.
tags:
  - NeurIPS 2026
  - LLM Safety
  - Statistical Watermarking
  - E-values
  - Anytime-Valid Inference
date: 2026-10-30
content_hash: b3f10928e46927a1
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_safety/towards_anytime-valid_statistical_watermarking/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_safety/towards_anytime-valid_statistical_watermarking/) for clean math rendering, diagrams, and cross-venue search.

# Towards Anytime-Valid Statistical Watermarking

**Conference**: NeurIPS 2026  
**arXiv**: [2602.17608](https://arxiv.org/abs/2602.17608)  
**OpenReview**: [https://openreview.net/forum?id=xbsjNKS4Iq](https://openreview.net/forum?id=xbsjNKS4Iq)  
**Paper**: [https://arxiv.org/abs/2602.17608](https://arxiv.org/abs/2602.17608)  
**Area**: LLM Safety  
**Keywords**: statistical watermarking, e-values, anytime-valid inference, anchor distribution, speculative sampling  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_safety/towards_anytime-valid_statistical_watermarking/](https://en.papernotes.org/NeurIPS2026/llm_safety/towards_anytime-valid_statistical_watermarking/)  

## TL;DR
Addressing the fundamental limitation of fixed-horizon testing and invalid early stopping in statistical watermarking, this paper introduces Anchored E-Watermarking, the first e-value-based framework that solves a minimax log-growth rate problem in closed form, enabling anytime-valid sequential detection with a 13%–15% reduction in token consumption.

## Background & Motivation
The remarkable fluency of Large Language Models (LLMs) has amplified societal risks surrounding generative misuse, ranging from automated disinformation campaigns to academic plagiarism and recursive training data poisoning. To verify machine-generated provenance, statistical watermarking has emerged as a theoretically grounded paradigm. By coupling generated tokens with pseudorandom seeds during decoding, watermarking introduces a subtle distributional bias that an authorized detector can reliably verify via hypothesis testing. However, existing statistical watermarking approaches suffer from two fundamental limitations: first, sampling distribution design lacks a unified optimality principle, relying on heuristic green-red list rules even when employing auxiliary anchor models; second, the detection framework is intrinsically decoupled from the autoregressive, variable-length nature of modern text generation.

In realistic provenance auditing, a detector receives a continuous stream of tokens and seeks to terminate as soon as the evidence becomes decisive (early stopping). Yet, standard watermarking frameworks rely strictly on fixed-horizon p-values. Continuously monitoring test statistics and stopping whenever a threshold is reached constitutes "p-hacking", which destroys theoretical Type-I error control; conversely, conservative corrections like Bonferroni adjustments severely compromise statistical power.

To bridge this methodological divide, the paper shifts the detection paradigm from classical p-values to e-values grounded in game-theoretic statistics. E-values form non-negative supermartingales under the null hypothesis, and via Ville's inequality, they guarantee rigorous Type-I error control under arbitrary, data-dependent optional stopping. **The core idea is to develop the Anchored E-Watermarking framework, formulating the interaction between the generator's coupling and the detector's e-value as a minimax log-growth rate game, which yields closed-form solutions for both the optimal test statistic and the maximal coupling generator while establishing the information-theoretic limit of sample efficiency.**

## Method

### Overall Architecture
Anchored E-Watermarking assumes both the generator and detector share access to an anchor distribution $p_0 \in \Delta(\mathcal{V})$ (e.g., an efficient open-source model such as Phi-3 or Qwen). The target model distribution $q$ is assumed to reside within a $\delta$-neighborhood $\mathcal{Q}(p_0, \delta) = \{q \in \Delta(\mathcal{V}) : \|q - p_0\|_1 \le \delta\}$. At generation time, the generator constructs a joint coupling $w \in \mathcal{P}(p_0, q)$ preserving the exact target marginal $q(v)$ to guarantee distortion-free generation. At detection time, the detector operates in a model-agnostic manner (without observing the exact $q$) and evaluates the observed token-seed pair $(v, s)$ using an optimal non-negative e-value $e^*(v, s)$.

During streaming inference, the detector accumulates the log-wealth process $W_n = \sum_{t=1}^n \log e^*(v^t, s^t)$. As soon as $W_n \ge \log(1/\alpha)$ (equivalent to the cumulative e-value reaching $1/\alpha$), the detector triggers early stopping and rejects the null hypothesis $\mathbf{H}_0$, certifying the text as watermarked with a false positive probability strictly bounded by $\alpha$ via Ville's inequality.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Context & Anchor Distribution p0<br/>Shared lightweight reference model"] --> B["Extreme Coupling Generator<br/>Construct maximal coupling w* and sample (v, s)"]
    B --> C["Distortion-Free Output Stream<br/>Exact marginal matching q(v)"]
    C --> D["Streaming Optimal E-Value Scorer<br/>Evaluate e*(v, s) and accumulate log-wealth"]
    D -->|Wn >= log 1/alpha| E["Anytime-Valid Early Stopping<br/>Reject null and confirm watermark"]
    D -->|Wn < log 1/alpha| F["Ingest Next Token<br/>Type-I error strictly preserved"]
```

### Key Designs

**1. Minimax Robust Log-Optimality: Maximizing capital growth under worst-case targets**

Rather than optimizing classical fixed-sample power, sequential hypothesis testing adopts the Kelly criterion to maximize the expected log-growth rate under the alternative hypothesis. To respect model-agnosticity—where the true $q$ remains unknown to the detector—the problem is cast as a minimax saddle-point optimization:
$$\sup_{e \in \mathcal{E}} \inf_{q \in \mathcal{Q}(p_0, \delta)} \sup_{w \in \mathcal{P}(p_0, q)} \sum_{v, s \in \mathcal{V}} w(v, s) \log e(v, s)$$
Here, $\mathcal{E}$ is the set of all non-negative scoring functions whose expected value under the null is uniformly bounded by 1 across the entire uncertainty polytope $\mathcal{Q}(p_0, \delta)$. The environment chooses the worst-case target distribution within the $\ell_1$-ball, while the generator optimizes coupling $w$ given $q$. This formulation generalizes GROW (Growth Rate Optimality in the Worst-case) into an active setting where the alternative itself is optimized.

**2. Closed-Form Optimal E-Value and Provable Optimality of Speculative Decoding: Eliminating heuristic gaps**

By characterizing the extreme points of the $\ell_1$ polytope and decomposing transport flows across permutation cycles, Theorem 4.1 establishes the explicit closed-form solution for the optimal e-value:
$$e^*(v, s) = \begin{cases} \frac{1 - \delta/2}{p_0(s)}, & s = v \\ \frac{\delta}{2(n-1) p_0(s)}, & s \neq v \end{cases}$$
where $n = |\mathcal{V}|$. When the observed token matches the random seed, the score rewards evidence inversely proportional to the anchor probability; when mismatched, it applies a controlled penalty. Crucially, the inner optimizer $w^*$ corresponds precisely to the maximal coupling implemented by speculative decoding. This establishes that prior heuristic sampling schemes (such as SEAL) were generating optimal couplings, but their ad-hoc detection statistics were suboptimal; $e^*(v, s)$ provides the exact missing piece.

**3. Anytime-Valid Stopping Time Bounds: Information-theoretic sample complexity limits**

Using test supermartingale properties and Ville's inequality, the log-growth rate under the alternative achieves the optimal rate:
$$J^* = H(p_0) + \left(1 - \frac{\delta}{2}\right) \log\left(1 - \frac{\delta}{2}\right) + \frac{\delta}{2} \log\left(\frac{\delta}{2(n-1)}\right) = H(p_0) - H(\nu_\delta)$$
which mirrors the capacity of an Additive Noise Channel $Y = X \oplus Z$. Theorem 4.3 further derives matching upper and lower bounds on the expected stopping time against an adaptive adversary who dynamically updates the target distribution at each step:
$$\lim_{\alpha \to 0} \frac{\mathbb{E}[\tau_\alpha(e^*)]}{\log(1/\alpha)} = \frac{1}{J^*}$$
This guarantees that the single-step greedy e-value $e^*$ is globally optimal across sequential horizons under arbitrary adaptive distribution shifts.

### Loss & Training
This method operates entirely during inference time and requires no fine-tuning or parameter updates on the target language model. The only hyper-parameters are the anchor robustness radius $\delta$ (set to 0.3 in empirical evaluations) and the significance level $\alpha$ (set to 0.02). At each autoregressive decoding step, the generator queries the anchor model for $p_0$, performs maximal coupling sampling, and outputs tokens with zero additional gradient training overhead.

## Key Experimental Results

### Main Results
On the MarkMyWords benchmark, Llama2-7B-chat ($T = 0.7$) serves as the target generator and Phi-3-mini-128k-instruct serves as the anchor. Evaluations span diverse adversarial perturbations (character typos, word synonym swaps, and semantic paraphrasing). Detection is performed under sequential testing with early stopping (baselines use Bonferroni anytime adjustments with $p_k < \frac{\alpha}{k(k+1)}$) under a fixed Type-I error $\alpha = 0.02$.

| Scheme | Test Type | Quality (↑) | Detection Token Size (Median ↓) | Relative Token Reduction |
|---|---|---|---|---|
| Exponential (Aaronson) | Fixed / Bonferroni | 0.907 | $\infty$ (Detection failed) | - |
| Binary (Christ et al.) | Fixed / Bonferroni | 0.919 | $\infty$ (Detection failed) | - |
| Inverse Transform (Kuditipudi et al.) | Fixed / Bonferroni | 0.917 | 734.0 | - |
| Distribution Shift (Kirchenbauer et al.) | Fixed / Bonferroni | 0.912 | 145.0 | - |
| SEAL (Huang et al., 2025) | Heuristic Anchor Detection | 0.901 | 84.5 | Baseline |
| **Anchored E-Watermarking (Ours)** | **Anytime-Valid E-Value** | **0.919** | **72.0** | **-14.8%** |

### Ablation Study
The impact of generation temperature $T \in \{0.3, 0.7, 1.0\}$ (governing output entropy) on sequential detection token budgets is ablated below:

| Config / Temperature | SEAL (Huang et al.) | Distribution Shift | Ours (Theorem 4.1) | Efficiency Gain Note |
|---|---|---|---|---|
| Low Entropy ($T = 0.3$) | 106.0 | 112.5 | **97.0** | 9 tokens saved vs. SEAL (-8.5%) |
| Standard ($T = 0.7$) | 84.5 | 145.0 | **72.0** | 12.5 tokens saved vs. SEAL (-14.8%) |
| High Entropy ($T = 1.0$) | 133.0 | 317.0 | **97.5** | 35.5 tokens saved vs. SEAL (-26.7%) |

### Key Findings
- **Superiority over heuristic baselines**: Within the identical speculative sampling pipeline, the theoretically optimal e-value consistently outperforms SEAL across all temperatures, decreasing median detection tokens from 84.5 to 72.0 at $T = 0.7$ and halving the sample requirements compared to unanchored methods.
- **Robustness across entropy regimes**: When temperature increases to 1.0, baseline token requirements blow up (Distribution Shift degrades to 317 tokens), whereas Anchored E-Watermarking leverages the higher anchor entropy $H(p_0)$ to keep the token horizon below 97.5.
- **Immunity to tail perturbations**: Because optional stopping terminates the test as soon as cumulative wealth reaches $1/\alpha$, adversarial edits or truncations injected into subsequent sentences cannot invalidate an already confirmed detection.

## Highlights & Insights
- **Pioneering e-values for LLM watermarking**: Resolves the long-standing tension between streaming text audits and rigorous Type-I error control by introducing test supermartingales and Ville's inequality.
- **Theoretically unifying generation and detection**: Unveils the mathematical connection showing that speculative decoding is the exact minimax optimal coupling, while replacing ad-hoc detection statistics with a closed-form e-value.
- **Direct transferability to streaming auditing**: The formulation naturally extends to real-time audio deepfake monitoring, streaming code provenance verification, and dynamic alignment audits.

## Limitations & Future Work
- **Dual-model inference footprint**: Both generation and verification require hosting the auxiliary anchor model (e.g., Phi-3), which increases VRAM requirements in edge-computing scenarios.
- **Extreme out-of-domain shift**: The growth guarantees rely on the target remaining within the anchor's $\delta$-neighborhood; severe domain divergence (e.g., highly specialized code or rare languages) may reduce growth rates, although Type-I error validity remains strictly preserved.
- **Strategic adversaries**: Future extensions could explore game-theoretic formulations where an attacker actively learns the anchor distribution to craft targeted evasions.

## Related Work & Insights
- **vs Kirchenbauer et al. (2023)**: Kirchenbauer et al. rely on fixed-horizon hash lists where continuous monitoring inflates false positive rates; this work provides provably valid anytime-stopping without p-value degradation.
- **vs Kuditipudi et al. (2023)**: While inverse transform watermarking achieves distortion-free generation, its sample complexity is heavy (hundreds of tokens); anchoring against $p_0$ drastically improves sample efficiency.
- **vs SEAL (Huang et al., 2025)**: SEAL proposed speculative sampling for watermarking but evaluated detection heuristically; this paper derives the exact minimax optimal detector, cementing the theoretical foundation.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First application of e-values and supermartingale stopping theory to LLM statistical watermarking.
- Experimental Thoroughness: ⭐⭐⭐⭐ Rigorously validated on synthetic 2-token toy distributions and the realistic MarkMyWords benchmark.
- Writing Quality: ⭐⭐⭐⭐⭐ Elegant mathematical derivations accompanied by clear information-theoretic intuitions.
- Value: ⭐⭐⭐⭐⭐ Essential foundation for reliable, sample-efficient, and streaming-compliant AI provenance frameworks.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Adaptive Auditing of AI Systems with Anytime-Valid Guarantees](adaptive_auditing_of_ai_systems_with_anytime-valid_guarantees.md)
- [\[NeurIPS 2026\] TRACE: Structure-Aware Character Encoding for Robust and Generalizable Document Watermarking](https://en.papernotes.org/NeurIPS2026/llm_safety/trace_structure-aware_character_encoding_for_robust_and_generalizable_document_w/)
- [\[NeurIPS 2026\] A Statistical Framework for Algorithmic Collective Action with Multiple Collectives](https://en.papernotes.org/NeurIPS2026/llm_safety/a_statistical_framework_for_algorithmic_collective_action_with_multiple_collecti/)
- [\[NeurIPS 2026\] MC$^2$Mark: Distortion-Free Multi-Bit Watermarking for Long Messages](mc2mark_distortion-free_multi-bit_watermarking_for_long_messages.md)
- [\[NeurIPS 2026\] Auditing Cross-Lingual Fairness in Language Model Watermarking](https://en.papernotes.org/NeurIPS2026/llm_safety/auditing_cross-lingual_fairness_in_language_model_watermarking/)

</div>

<!-- RELATED:END -->
