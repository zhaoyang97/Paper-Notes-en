---
title: >-
  [Paper Note] Tight End-to-End Accounting for Differentially Private Synthetic Data
description: >-
  [ICLR 2027][Safety][Differential Privacy] Derives tight f-DP, GDP, and PLD analyses for bounded-range mechanisms and introduces AIM-GDP and MixCal for tight end-to-end privacy accounting in synthetic data pipelines.
tags:
  - ICLR 2027
  - Safety
  - Differential Privacy
  - Privacy Accounting
  - Synthetic Data
date: 2026-12-19
content_hash: 9e791cfe257016d3
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_safety/tight_end-to-end_accounting_for_differentially_private_synthetic_data/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_safety/tight_end-to-end_accounting_for_differentially_private_synthetic_data/) for clean math rendering, diagrams, and cross-venue search.

# Tight End-to-End Accounting for Differentially Private Synthetic Data

**Conference**: ICLR 2027  
**arXiv**: [2610.17249](https://arxiv.org/abs/2610.17249)  
**OpenReview**: [https://openreview.net/forum?id=XDED9vSNBq](https://openreview.net/forum?id=XDED9vSNBq)  
**Code**: [https://github.com/google/dpsynth](https://github.com/google/dpsynth)  
**Area**: Safety  
**Keywords**: Differential Privacy, Privacy Accounting, Gaussian Differential Privacy, Privacy Loss Distribution, Synthetic Data  
**Web**: [https://en.papernotes.org/ICLR2027/llm_safety/tight_end-to-end_accounting_for_differentially_private_synthetic_data/](https://en.papernotes.org/ICLR2027/llm_safety/tight_end-to-end_accounting_for_differentially_private_synthetic_data/)  

## TL;DR
This paper establishes tight $f$-DP, GDP, and PLD characterizations for bounded-range and preprocessing primitives, and builds AIM-GDP and MixCal on top of them to deliver tighter end-to-end privacy accounting, lower noise, attack-aware calibration, and tight auditing across discrete, end-to-end tabular, and multimodal synthetic data pipelines.

## Background & Motivation
Composability is one of the defining strengths of differential privacy (DP), yet realistic synthetic data pipelines combine highly heterogeneous primitives: numerical columns require DP quantiles for discretization, open-set categorical columns require private partition selection for domain discovery, tabular synthesizers like AIM alternate between Exponential and Gaussian mechanisms inside a fully adaptive loop, and multimodal pipelines like ACTG chain tabular synthesis with DP-SGD fine-tuning of language models. Because these building blocks have historically been analyzed under disparate frameworks—bounded range (BR) and zero-concentrated DP (zCDP) for private selection, Rényi DP (RDP) for earlier DP-SGD, and privacy loss distributions (PLDs) for modern DP-SGD—composing them forces practitioners to fall back to a "lowest common denominator" representation (typically zCDP or RDP), introducing analytical slack and unnecessarily inflating noise at the same $(\varepsilon,\delta)$ target.

This tension is particularly acute in AIM, the state-of-the-art marginal-based synthesizer for discrete tabular data. AIM operates as a fully adaptive composition where roughly 90% of the privacy budget is spent on Gaussian marginal measurements and only 10% on Exponential marginal selection. Standard AIM tracks privacy via zCDP, which tightly characterizes the Exponential mechanism but loses precision on the trade-off curve of the Gaussian mechanism—creating slack both inside AIM itself and whenever AIM is composed with DP-SGD. Gaussian DP (GDP) optimally characterizes the Gaussian mechanism and composes cleanly under both fully adaptive and PLD frameworks, yet no general GDP or PLD analysis existed for BR mechanisms without special structural assumptions. Even with component PLDs in hand, calibrating noise parameters across heterogeneous mechanisms according to desired budget weights under a target $(\varepsilon^\star,\delta^\star)$ remained an open practical hurdle.

The paper tackles both theoretical accounting and practical calibration in one unified framework. **Core idea: derive tight $f$-DP, GDP, and PLD characterizations for bounded-range mechanisms alongside PLD-compatible analyses for partition selection and Poisson subsampling, then instantiate a GDP-native variant of AIM (AIM-GDP) and a binary-search calibration algorithm (MixCal) that bridges additive budget weights with exact end-to-end PLD accounting.**

## Method

### Overall Architecture
The framework spans three layers: foundational accounting primitives, algorithmic instantiation, and end-to-end synthetic data pipelines. At the base, the authors derive tight $f$-DP/GDP/PLD bounds for $\nu$-BR mechanisms and extend PLD accounting to arbitrary Poisson-subsampled mechanisms, private partition selection (Threshold Gaussian), and partitioned group privacy. Built on these bounds, AIM-GDP tracks fully adaptive synthesis budgets natively in squared GDP units ($\mu^2$), while MixCal maps user-specified component weights onto exact PLD-calibrated noise scales. Together, they support discrete tabular synthesis, end-to-end mixed-type tabular synthesis with DP preprocessing, and multimodal text synthesis combining AIM-GDP with DP-SGD.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Raw Mixed Data<br/>numerical / open-set / text"] --> B["Tight f-DP/GDP/PLD Bounds<br/>for BR & Preprocessing Primitives"]
    B --> C["GDP-Native Synthesizer AIM-GDP<br/>fully adaptive μ² budget tracking"]
    B --> D["Heterogeneous Calibrator MixCal<br/>dummy additive budget + PLD search"]
    C --> D
    D -->|tabular / mixed data| E["End-to-End Tabular Synthesis<br/>attack-aware calibration & auditing"]
    D -->|composed with DP-SGD LLM| F["Multimodal Text Synthesis<br/>enables Random Allocation"]
```

### Key Designs

**1. Tight $f$-DP/GDP/PLD Bounds for BR & Preprocessing Primitives: Eliminating lowest-common-denominator slack**

To free the Exponential mechanism from zCDP-only composition, the authors start from the $\nu$-BR hypothesis-testing lower bound and derive the pointwise-tight trade-off function $f(\alpha)$, privacy profile $\delta(\varepsilon)$, and dominating PLD density $g_\nu(x)$ over the entire class of $\nu$-BR mechanisms:

$$f(\alpha)=\frac{1-\alpha}{\alpha e^{\nu}+1-\alpha},\qquad g_{\nu}(x)=\frac{e^{x/2}}{2(e^{\nu/2}-e^{-\nu/2})}\,\mathds{1}_{[-\nu,\nu]}(x)$$

Using the convexity of the inverse Mills ratio, they further prove that every $\nu$-BR mechanism satisfies $\mu$-GDP with $\mu = -2\Phi^{-1}\!\left(\frac{1}{e^{\nu/2}+1}\right)$. Notably, the dominating PLD has support $[-\nu,\nu]$—meaning it corresponds to $2\nu$-BR rather than $\nu$-BR, because no single $\nu$-BR mechanism simultaneously attains the lower envelope at every $\alpha$. While this implies that $k$-fold PLD convolution is suboptimal for purely homogeneous BR compositions, empirical and analytical comparisons show that the GDP bound strictly improves upon zCDP in fully adaptive mixed compositions dominated by Gaussian noise (such as AIM's 90/10 split), and the PLD bound strictly outperforms zCDP in non-fully-adaptive preprocessing workloads.

To make real-world pipelines fully composable inside libraries such as `dp_accounting`, Appendix B supplies three additional building blocks: a hockey-stick divergence conversion that lifts any arbitrary mechanism's privacy profile to its Poisson-subsampled counterpart (moving beyond additive Gaussian/Laplace mechanisms); a Blackwell-informativeness proof showing that Threshold Gaussian partition selection is dominated by the product of a Gaussian pair and a failure event $(\mathsf{Bern}(\tau),\mathsf{Bern}(0))$; and a white-box $k\nu$-BR group-privacy bound for running $\nu$-BR mechanisms across disjoint data partitions, directly covering recursive-median DP quantiles under multi-record user contributions.

**2. GDP-Native Synthesizer AIM-GDP: Moving fully adaptive marginal synthesis into Gaussian coordinates**

Standard AIM iteratively selects the worst-approximated marginal via the Exponential mechanism, measures it with Gaussian noise, updates a Probabilistic Graphical Model (PGM), and anneals per-round budgets until exhaustion. Tracking this fully adaptive loop in zCDP units ($\rho$) introduces slack on the Gaussian steps, which account for 90% of the total budget, inflating measurement noise at a fixed $(\varepsilon,\delta)$ target.

AIM-GDP preserves AIM's select-measure-generate loop and annealing schedule intact, but replaces the zCDP ledger with additive squared GDP units ($\mu^2$). Each Gaussian measurement with noise scale $\sigma_t$ consumes exactly $1/\sigma_t^2$, while each Exponential selection with parameter $\nu_t$ consumes $b(\nu_t)=\big(2\Phi^{-1}(\frac{1}{e^{\nu_t/2}+1})\big)^2$, calibrated via its closed-form inverse $b^{-1}(\cdot)$ during initialization and final-step budget exhaustion. Because Gaussian measurements dominate AIM's budget, switching to GDP yields lower per-step noise and slightly more iterations at negligible runtime overhead. Just as importantly, a native $\mu$-GDP guarantee unlocks two capabilities unavailable to zCDP-based AIM: direct attack-aware calibration to operational membership inference attack (MIA) risk targets (e.g., attack advantage or TPR at low FPR), and tight end-to-end empirical auditing alongside effortless PLD composition in downstream pipelines.

**3. Heterogeneous Calibrator MixCal: Bridging additive budget weights with exact PLD accounting**

Composing DP quantiles, Threshold Gaussian domain discovery, AIM-GDP, and DP-SGD via PLD convolution yields tight privacy accounting, but inverting that process—assigning concrete noise parameters to each stage so that the composed PLD hits a target $(\varepsilon^\star,\delta^\star)$ while respecting a desired split such as 10% preprocessing and 90% synthesis—has no direct analytical decomposition in PLD space.

MixCal resolves this by introducing a scalar "dummy" budget $b$ expressed in any additive privacy notion (such as zCDP or GDP). Given user-specified weights $w_1,\dots,w_k$ summing to 1, MixCal assigns each component $b_i = w_i b$, maps $b_i$ to component noise parameters (which need only be approximate, e.g., treating Threshold Gaussian as plain Gaussian for allocation when $\tau$ is tiny), and evaluates the exact composed privacy cost $\varepsilon(b)$ via PLD accounting. Because formal validity rests solely on the final PLD evaluation, a simple binary search finds the largest $b$ with $\varepsilon(b)\le \varepsilon^\star$. This retains intuitive proportional budget allocation while capturing the full precision of PLD accounting—and in multimodal ACTG pipelines, it unlocks Random Allocation DP-SGD, which is only analyzable via PLD.

### Loss & Training
The method leaves underlying model objectives unchanged and focuses on accounting and budget calibration. AIM-GDP retains AIM's default hyperparameters (`MAX-SIZE=80MB`, $T=16d$, Gaussian share $\alpha=0.9$). In end-to-end mixed-type tabular synthesis, MixCal uses zCDP as the dummy budget with a 10%/90% split between DP preprocessing (4-level recursive-median DP quantiles yielding 16 bins for numerical columns; Threshold Gaussian for open-set categoricals) and AIM-GDP. For multimodal text generation, the authors replicate the ACTG pipeline on bioRxiv abstracts using Gemma 3 1B with LoRA (rank 8, $\alpha=16$, dropout 0.05), splitting the dummy budget 71%/29% between AIM-GDP and DP-SGD (batch size 448, $T=512$ iterations / 8 epochs, clipping norm 1, cosine LR starting at $3\times 10^{-4}$).

## Key Experimental Results

### Main Results
Mean marginal total-variation (TV) errors averaged across four tabular datasets (Adult, Fire, Page blocks, Gas) and four privacy budgets $\varepsilon\in\{0.5,1,2,5\}$ at $\delta=10^{-5}$ with five runs per setting (Table 3):

| Setting | Algorithm | 1-way | 2-way | 3-way | Full | #Marginals | Time (s) |
|---------|-----------|-------|-------|-------|------|------------|----------|
| Discrete | AIM (zCDP) | 0.0035 | 0.0224 | 0.0556 | 0.0451 | 40.33 | 399.2 |
| Discrete | AIM-GDP (Ours) | **0.0033** | **0.0216** | **0.0542** | **0.0439** | 40.68 | 404.6 |
| End-to-end | AIM (RDP) | 0.0038 | 0.0284 | 0.0763 | 0.0613 | 42.20 | 426.3 |
| End-to-end | AIM-GDP + MixCal (Ours) | **0.0036** | **0.0274** | **0.0746** | **0.0599** | 42.38 | 444.8 |

In the multimodal ACTG text-generation pipeline on bioRxiv ($T=512, K=8, \delta=10^{-6}$), replacing RDP+AIM with PLD+MixCal+AIM-GDP substantially lowers DP-SGD noise multipliers $\sigma_{\mathrm{SGD}}$ (Table 4) and consistently improves MAUVE scores:

| Privacy Budget $\varepsilon$ | RDP (Poisson) | PLD (Poisson, Ours) | PLD (Random Alloc., Ours) |
|------------------------------|---------------|---------------------|---------------------------|
| 1 | 2.34 | **2.18** | 2.25 |
| 2 | 1.40 | 1.32 | **1.30** |
| 4 | 0.97 | 0.92 | **0.89** |
| 8 | 0.74 | 0.71 | **0.69** |

### Ablation Study
Targeted diagnostic and capability evaluations isolate the practical impact and boundaries of each component:

| Evaluation Axis | Comparison | Key Metric / Result | Note |
|-----------------|------------|---------------------|------|
| Attack-aware calibration (Adult) | Standard $(\varepsilon,\delta)$ conversion vs. direct GDP calibration | **51%** utility gain at equal attack advantage | Avoids looseness from translating $(\varepsilon,\delta)$ to MIA risk |
| End-to-end auditing | Full adaptive AIM-GDP (10,000 runs, XGBoost MIA) | Empirical $\mu_{\mathrm{emp}}=0.50$ vs. theoretical $\mu=0.53$ | First tight audit of full AIM including adaptive selection |
| Poisson subsampling | 64 Exponential mechanisms (16 cols × 4 quantile levels), PLD vs. RDP | **5.6%** lower $\varepsilon$ at $q=1$; **66.7%** at $q=2^{-6}$ | Gains grow sharply as sampling rate decreases |
| 1-way measurement recycling | Reusing preprocessing stats to skip 1-way AIM step vs. naive split | Helps in 1D, **no meaningful gain** inside full AIM | Honestly reported negative result; higher-order marginals dominate error |

### Key Findings
- **Drop-in utility gain without behavioral drift**: Diagnostic runs on Adult ($\varepsilon=1$, 25 seeds) show AIM-GDP injects less noise per step and runs slightly more rounds (40.68 vs. 40.33) while selecting nearly the same marginals as standard AIM, cutting full marginal error by 3% on discrete data and over 2% end-to-end at comparable runtime.
- **Clear regime boundary between GDP and zCDP**: Numerical comparisons (Fig. 4) confirm that GDP beats zCDP in fully adaptive mixed compositions specifically when Gaussian steps consume most of the budget (as in AIM's 90% split); if Exponential mechanisms dominate, zCDP remains tighter.
- **Numerical preprocessing is the main end-to-end bottleneck**: Relative to discrete benchmarks, end-to-end errors actually drop on predominantly categorical datasets (Adult, Fire) but rise on predominantly numerical ones (Page blocks, Gas), pointing to DP discretization as a key bottleneck.
- **PLD unlocks stronger subsampling schemes**: Moving ACTG from RDP to PLD not only tightens Poisson subsampling across all $\varepsilon$ values, but also enables Random Allocation DP-SGD, which yields the lowest noise multipliers at $\varepsilon \in \{2,4,8\}$.

## Highlights & Insights
- **Decoupling budget allocation from exact accounting via MixCal**: Using an additive dummy budget merely as a 1D search coordinate while delegating formal validity to exact PLD accounting is an elegant, general pattern that transfers directly to any multi-stage DP system (e.g., private feature selection + DP-SGD + model ensembling).
- **Mixture decomposition of the Laplace PLD**: Appendix A.2 shows that the Laplace PLD is an exact convex mixture of the Randomized Response PLD and the derived $\nu$-BR PLD, explaining why using Laplace as a dominating PLD for BR mechanisms is strictly loose and clarifying the geometry of classical DP primitives.
- **Operational risk calibration and tight auditing for adaptive synthesizers**: Native GDP accounting brings AIM directly into the $f$-DP hypothesis-testing lens, enabling the first tight end-to-end audit of fully adaptive AIM ($\mu_{\mathrm{emp}}=0.50$ vs. $\mu=0.53$) and allowing practitioners to calibrate synthetic data directly to MIA risk instead of opaque $\varepsilon$ values.

## Limitations & Future Work
- **Not universally tighter than zCDP**: In fully adaptive workflows dominated by Exponential mechanisms (e.g., interactive statistical queries) or homogeneous BR compositions beyond low counts, zCDP or optimal homogeneous bounds can outperform the proposed GDP/PLD bounds.
- **Manual component weights in MixCal**: MixCal calibrates noise tightly for any fixed weight vector (such as 10%/90% or 71%/29%), but leaves principled or automatic selection of optimal weights across pipeline stages to future work.
- **Residual internal heterogeneity and truncated LLM training**: AIM-GDP still mixes Exponential and Gaussian primitives internally (leaving room to compare against all-Gaussian AIM variants), numerical discretization remains a bottleneck in end-to-end tabular pipelines, and the ACTG demonstration trains for 8 epochs rather than the original paper's 80 epochs.

## Related Work & Insights
- **vs AIM (McKenna et al., 2022)**: Standard AIM uses zCDP for its fully adaptive Exponential+Gaussian loop, incurring Gaussian trade-off slack and impeding PLD composition with DP-SGD; AIM-GDP swaps in native $\mu^2$ accounting as a drop-in replacement that lowers marginal error by 2%–3% and enables tight auditing and attack-aware calibration.
- **vs ACTG (Hu et al., 2026)**: ACTG chains AIM with DP-SGD for attribute-conditioned synthetic text but had to fall back to RDP accounting because AIM only offered zCDP; pairing AIM-GDP with MixCal moves the full pipeline to PLD accounting, cutting $\sigma_{\mathrm{SGD}}$ across all privacy levels and enabling Random Allocation.
- **vs Dong et al. (2020) / Harrison & Manurangsi (2026a)**: Prior work gives optimal homogeneous non-adaptive BR composition or exact zCDP bounds for BR, neither of which composes seamlessly with heterogeneous primitives like DP-SGD and Threshold Gaussian; this work trades minor slack in purely homogeneous BR regimes for unified PLD and fully adaptive GDP composability.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Fills a clear theoretical gap with tight $f$-DP/GDP/PLD bounds for BR mechanisms and introduces the clean, broadly reusable MixCal calibration scheme.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers discrete tabular, end-to-end mixed tabular, large-scale Poisson subsampling, multimodal LLM synthesis, attack-aware calibration, and a 10,000-run tight audit, with only the ACTG epoch count scaled down.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp motivation, well-structured proofs and pseudocode in the appendices, and candid reporting of regime boundaries and negative results (measurement recycling).
- Value: ⭐⭐⭐⭐⭐ Open-sourced in `google/dpsynth` and compatible with `dp_accounting`, making AIM-GDP and MixCal immediately practical upgrades for real-world DP synthetic data pipelines.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Differentially Private Synthetic Data from Sliced Chebyshev Moments](differentially_private_synthetic_data_from_sliced_chebyshev_moments.md)
- [\[ICLR 2027\] Differentially Private Mixing of Public Datasets Improves Private Learning](differentially_private_mixing_of_public_datasets_improves_private_learning.md)
- [\[ACL 2026\] Beyond End-to-End: Dynamic Chain Optimization for Private LLM Adaptation on the Edge](../../ACL2026/llm_safety/beyond_end-to-end_dynamic_chain_optimization_for_private_llm_adaptation_on_the_e.md)
- [\[ACL 2026\] Differentially Private Synthetic Text Generation for Retrieval-Augmented Generation (RAG)](../../ACL2026/llm_safety/differentially_private_synthetic_text_generation_for_retrieval-augmented_generat.md)
- [\[ICML 2025\] POPri: Private Federated Learning using Preference-Optimized Synthetic Data](../../ICML2025/llm_safety/popri_private_federated_learning_using_preference-optimized_synthetic_data.md)

</div>

<!-- RELATED:END -->
