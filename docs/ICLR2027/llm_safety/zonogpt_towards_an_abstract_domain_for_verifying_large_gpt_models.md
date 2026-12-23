---
title: >-
  [Paper Note] ZonoGPT: Towards An Abstract Domain for Verifying Large GPT Models
description: >-
  [ICLR 2027][LLM Safety][Neural Network Verification] ZonoGPT introduces a structured zonotope abstract domain with depth-independent memory and fused attention/LayerNorm transforms, certifying 1,339 of 2,880 instances up to 24-block HuggingFace GPT-2 Medium.
tags:
  - ICLR 2027
  - LLM Safety
  - Neural Network Verification
  - Abstract Domain
  - Structured Zonotope
  - GPT-2
date: 2026-12-19
content_hash: a86993ec463f62bd
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_safety/zonogpt_towards_an_abstract_domain_for_verifying_large_gpt_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_safety/zonogpt_towards_an_abstract_domain_for_verifying_large_gpt_models/) for clean math rendering, diagrams, and cross-venue search.

# ZonoGPT: Towards An Abstract Domain for Verifying Large GPT Models

**Conference**: ICLR 2027  
**arXiv**: [2609.34457](https://arxiv.org/abs/2609.34457)  
**OpenReview**: [https://openreview.net/forum?id=AV3WQu1TNa](https://openreview.net/forum?id=AV3WQu1TNa)  
**Area**: LLM Safety  
**Keywords**: Neural Network Verification, Abstract Domain, Structured Zonotope, GPT-2, Certified Robustness  
**Web**: [https://en.papernotes.org/ICLR2027/llm_safety/zonogpt_towards_an_abstract_domain_for_verifying_large_gpt_models/](https://en.papernotes.org/ICLR2027/llm_safety/zonogpt_towards_an_abstract_domain_for_verifying_large_gpt_models/)  

## TL;DR
ZonoGPT introduces a structured zonotope abstract domain for large GPT models that combines shared/local generator decomposition, post-block generator reduction, and fused Attention and LayerNorm transforms to maintain depth-independent memory, becoming the first verifier to scale to standard HuggingFace GPT-2 Medium (24 blocks, 300M+ parameters) and certifying 1,339 of 2,880 text and vision instances (46.5%) while all baselines certify none.

## Background & Motivation
Transformer-based models—especially GPT architectures—now power reasoning, coding, and multimodal agentic systems, yet adversarial prompts can flip predictions or bypass safety guardrails, and local open-weight deployment circumvents cloud moderation. Empirical evaluation only exposes failures on tested inputs and cannot deliver auditable pre-deployment guarantees. Neural Network Verification (NNV) seeks formal proofs of robustness, safety, or fairness over entire input neighborhoods, but existing Transformer verifiers remain far from standard large architectures: general-purpose abstract domains and solvers such as DeepZ and $\alpha\beta$-CROWN exhaust memory as sequence length and depth grow; Shi et al. and PBVerifier handle at most three simplified blocks; and DeepT scales to 12 blocks only under heavily shrunken configurations and restricted perturbations—leaving standard HuggingFace GPT-2 models out of reach.

Precision across deep stacks poses an equally severe obstacle. Over-approximation error compounds through every successive nonlinear layer. Compositional verifiers like CoVeNN avoid out-of-memory failures by splitting networks across blocks, yet falling back to interval bounds at block boundaries destroys cross-layer correlations and collapses precision. Meanwhile, recent relaxations that tighten isolated operators such as softmax or $QK^\top$ do not preserve shared noise symbols between the attention branch and the residual skip connection, causing bounds to diverge rapidly beyond a few layers.

This paper targets standard pre-LayerNorm GPT architectures with a tailored abstract domain. **Core idea: represent hidden states with a structured zonotope (shared generators + per-token local generators + interval remainder) paired with post-block generator reduction to make space complexity independent of network depth, while applying Taylor-based fused transforms to strongly coupled Attention residuals and LayerNorm and sequential symbol-preserving affine transforms to MLP-GELU.**

## Method

### Overall Architecture
Given a standard GPT-2 network composed of $T$ residual components $F = \Phi_T \circ \cdots \circ \Phi_1$ and an $\ell_\infty$ input ball $(x_0, r)$, ZonoGPT initializes the input as a structured zonotope containing only local generators, propagates it through each residual component, and concretizes the final state into output bounds $(\underline{y}, \overline{y})$. Before entering each component, any leftover interval radius is losslessly converted into diagonal local generators so the skip connection and nonlinear branch share identical noise symbols. Attention residual blocks are bounded via a single fused Jacobian-plus-remainder transform, whereas MLP residual blocks fuse LayerNorm and propagate the affine maps and GELU sequentially. After every component, generator reduction caps the shared and local generator counts by folding excess terms back into the interval radius, keeping memory bounded and independent of depth $L$.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Perturbation Ball (x0, r)"] --> B["Structured Zonotope Representation<br/>Shared G + Local L + Interval b"]
    B --> C["Interval-to-Local Conversion<br/>Share noise symbols across residual branches"]
    C -->|Attention residual| D["Fused Attention Residual Transform<br/>Center + JVP + Zero-Sum Softmax Generators"]
    C -->|MLP residual| E["Fused LayerNorm & Sequential Affine GELU<br/>Tokenwise Taylor LN + Partition/ReLU GELU"]
    D --> F["Generator Reduction<br/>Keep Top-m shared & Top-q local generators"]
    E --> F
    F -->|Next residual block| C
    F -->|Final block done| G["Concretize Output Bounds (y_lb, y_ub)"]
```

### Key Designs

**1. Structured Zonotope Representation: Decoupling Cross-Token and Intra-Token Correlations**

Standard DeepZ flattens an $S \times d$ token sequence into $Sd$ dense generators of $Sd$ coefficients each, demanding $S^2 d^2 \cdot 8\text{ B} = 1152\text{ GiB}$ at the input of GPT-2 Small ($S=512, d=768$) even though each input coordinate initially affects only its own token. ZonoGPT separates error sources into three structured terms:

$$\mathcal{Z}(c, G, L, b) = \left\{ c + \sum_{j=1}^{m} G_j \epsilon_j + \sum_{s=1}^{S} \operatorname{emb}_s(L_s \epsilon_s^{\mathrm{loc}}) + e : \|\epsilon\|_\infty \le 1,\ \|\epsilon_s^{\mathrm{loc}}\|_\infty \le 1,\ |e| \le b \right\}$$

Here $c$ is the center; $G$ holds at most $m$ shared generators that capture cross-token correlations mixed by attention; $L_s$ stores $q_s$ local generators embedded solely into row $s$ via $\operatorname{emb}_s$ without storing cross-token zeros (cutting the GPT-2 Small input footprint to $2.25\text{ GiB}$); and $b \ge 0$ absorbs remaining independent error as an interval. This layout avoids quadratic-in-sequence dense storage while retaining the symbol correlations that tighten downstream bounds.

**2. Fused Attention Residual Transform: Jointly Bounding Skip and Attention with Zero-Sum Softmax Generators**

In a pre-LayerNorm attention residual block $A(x) = x + W_o \operatorname{concat}(P_h V_h) + b_o$, the bilinear products $QK^\top$ and $PV$ and row-wise softmax tightly couple tokens while sharing the input with the skip path $x$. Operator-wise over-approximation injects fresh independent generators at each nonlinearity and loses branch cancellation (in the paper's 2-token example, DeepZ expands to 34 generators and yields $[-1.24, 1.98]$, failing to prove $>0$). ZonoGPT instead treats the entire attention residual as a single fused map via first-order Taylor expansion around center $c$: it evaluates $A(c)$ directly, propagates every input generator $H_j$ through both the skip and attention branches via a Jacobian-vector product $J_A(c)H_j = H_j + J_B(c)H_j$, and bounds the nonlinear remainder $e_A = A(x) - A(c) - J_A(c)(x-c)$ via Theorem 1 into softmax error $e_P V$, value error $P e_V$, and cross-change product $\delta P \delta V$:

$$|e_A| \le |W_o| \operatorname{concat}\!\left( R_P |V| + P R_V + (f_P + R_P)(f_V + R_V) \right)$$

To tighten the dominant softmax term further, ZonoGPT exploits the fact that every softmax row sums to $1$, implying its remainder satisfies the zero-sum identity $\sum_j (e_P)_{ihj} = 0$. Subtracting any key-independent offset $a_{ih}$ from each projected center value $\bar{v}_{hj} = W_o^{(h)} V_{hj}(c)$ leaves the weighted sum unchanged: $\sum_j (e_P)_{ihj}\bar{v}_{hj} = \sum_j (e_P)_{ihj}(\bar{v}_{hj} - a_{ih})$. Choosing $a_{ih}$ as the elementwise weighted median with weights $(R_P)_{ihj}$ minimizes the output radius and encodes the softmax error as local generators rather than a coarse interval—shrinking the 2-token example bound from $[-1.24, 1.98]$ to $[0.11, 0.69]$. For local input generators, only the source-token row of $J_A(c)\operatorname{emb}_s(L_{s,k})$ remains local, while cross-token leakage is folded into $b_A$.

**3. Fused LayerNorm & Sequential Affine GELU: Matching Transform Granularity to Operator Coupling**

The MLP residual $M(x) = x + W_2 g(W_1 \operatorname{LN}(x) + b_1) + b_2$ combines two fundamentally different nonlinearities. LayerNorm couples all coordinates within each token through their shared mean and variance, so bounding its sub-operations separately forfeits cancellation. By contrast, the surrounding linear layers are exact on zonotopes and tanh-GELU acts coordinatewise without bilinear mixing. ZonoGPT therefore bounds LayerNorm as one tokenwise Taylor-fused transform—retaining exact Jacobian images $J_{\mathrm{LN}}(c_s)H_j$ for every generator and isolating only the second-order remainder $R_N$ in the interval—and then propagates the affine maps and GELU sequentially before adding the skip connection.

For tanh-GELU over each preactivation interval $[\ell_k, u_k]$, ZonoGPT sets the linear slope to the secant $a_k = \frac{g(u_k) - g(\ell_k)}{u_k - \ell_k}$ and bounds the residual $q(t) = g(t) - a_k t$ by intersecting two sound enclosures: (i) partitioning $[\ell_k, u_k]$ into $K=32$ uniform subintervals and bounding linear interpolation error via an analytic upper bound on $|g''(t)|$, and (ii) using the global identity $g(t) = \operatorname{ReLU}(t) - e_{\mathrm{relu}}(t)$ (with $0 \le e_{\mathrm{relu}}(t) \le e_{\max} \approx 0.1703$) evaluated at the interval endpoints and zero. Centering the intersected residual interval $[r_k^{\mathrm{lb}}, r_k^{\mathrm{ub}}]$ yields an affine envelope that preserves all incoming noise symbols while appending only diagonal local generators $\operatorname{diag}(d_s)$. All soundness theorems (LayerNorm, affine GELU, fused Attention, and sequential/fused MLP) are mechanized in Lean 4 without `sorry`.

**4. Generator Conversion & Reduction: Achieving Depth-Independent Space Complexity**

Before each block transform, Lemma 1 losslessly converts the interval term $|e_s| \le b_s$ into diagonal local generators $[L_s \mid \operatorname{diag}(b_s)]$ with $b_s \leftarrow 0$, allowing the skip and nonlinear branches to share those symbols (and satisfying the $b=0$ precondition of fused attention soundness). After each block, ZonoGPT ranks generators by summed absolute magnitude, keeps at most $m$ shared generators and $q$ local generators per token, and adds the absolute values of discarded generators into $b$ (sound by Lemma 2). In experiments, the combined generator pool is capped at $512\text{ MiB}$, setting $m + q \le C = \max\{64, \lfloor 2^{29}/(4Sd) \rfloor\}$ with $m = \min(\hat{m}, C)$ and $q = \min(\hat{q}, C - m)$. Total space complexity is $O(Sd(m+q+1) + Sd^2 + HS^2 d)$—completely independent of network depth $L$, compared to $O(L S^2 d^2)$ for DeepZ.

### A Worked Example
Section 3 walks through a 2-token, $d=2$, single-head attention residual block with center $c = [[0, 0], [0.7, -0.8]]$, $\ell_\infty$ radius $r = 0.02$, and target property $[A(x)]_{1,1} > 0$. At the input, DeepZ stores 16 coefficients whereas ZonoGPT stores 8 local coefficients. Propagating operator by operator, DeepZ introduces fresh generators at LayerNorm, $QK^\top$, and softmax, expanding to 34 generators and concretizing to $[A(X)]_{1,1} \in [-1.24, 1.98]$, which fails to certify positivity. ZonoGPT evaluates $A(c)$, carries the input generators jointly through the skip and attention paths via $J_A(c)G$, and encodes the softmax remainder with weighted-median local generators, yielding $[A(X)]_{1,1} \in [0.11, 0.69]$ and proving $[A(x)]_{1,1} > 0$.

## Key Experimental Results

### Main Results
The evaluation covers 2,880 verification instances across official HuggingFace GPT-2 Small (width 768, 12 heads, 2/4/8/12 blocks) and GPT-2 Medium (width 1024, 16 heads, 2/4/8/24 blocks, up to 353.8M parameters) on a single RTX 4090 (24 GB VRAM). MNIST maps 28 image rows to tokens under full-image $\ell_\infty$ pixel perturbations (784 dimensions), while SST models are trained from scratch with IBP and evaluated under $\ell_\infty$ perturbations on 1 or 3 token embeddings across radii $\epsilon \in [10^{-5}, 10^{-3}]$. All external baselines certify 0 instances: DeepZ and $\alpha\beta$-CROWN run out of memory on every configuration, while IBP and CoVeNN produce overly loose bounds. ZonoGPT-A (fused Attention, sequential MLP) certifies 1,339 of 2,880 instances (46.5%).

| Dataset | Model | Blocks | IBP (Solved / s) | DeepZ / $\alpha\beta$-CROWN | CoVeNN (Solved / s) | ZonoGPT-M (Solved / s) | ZonoGPT-D (Solved / s) | ZonoGPT-F (Solved / s) | ZonoGPT-A (Solved / s) |
|---|---|---|---|---|---|---|---|---|---|
| MNIST | GPT-2 Small | 2 | 0 / 3.6 | OOM | 0 / 5769.8 | 36 / 215.3 | 36 / 826.2 | 108 / 544.5 | **144** / 1507.2 |
| MNIST | GPT-2 Small | 12 | 0 / 18.3 | OOM | 0 / 33440.1 | 0 / 1232.9 | 0 / 4435.2 | 54 / 6688.8 | **72** / 15862.0 |
| MNIST | GPT-2 Medium | 2 | 0 / 3.6 | OOM | 0 / 10472.1 | 36 / 291.9 | 36 / 729.3 | 108 / 788.3 | **126** / 1463.0 |
| MNIST | GPT-2 Medium | 24 | 0 / 39.2 | OOM | 0 / 71257.8 | 0 / 2612.2 | 0 / 9595.7 | **9** / 5105.6 | **9** / 28909.9 |
| SST | GPT-2 Small | 2 | 0 / 50.2 | OOM | 0 / 8122.4 | 24 / 112.5 | 50 / 581.9 | 87 / 790.2 | **94** / 1962.7 |
| SST | GPT-2 Small | 12 | 0 / 68.5 | OOM | 0 / 41694.3 | 0 / 1022.4 | 0 / 3992.4 | 72 / 12677.0 | **84** / 17096.6 |
| SST | GPT-2 Medium | 2 | 0 / 66.5 | OOM | 0 / 15233.8 | 42 / 143.5 | 66 / 729.9 | 91 / 1027.2 | **108** / 2105.2 |
| SST | GPT-2 Medium | 24 | 0 / 112.2 | OOM | 0 / 149360.1 | 0 / 1507.0 | 0 / 8472.1 | 24 / 18784.8 | **25** / 29873.8 |
| **Total (all 16 configs)** | **All Models** | **2–24** | **0 / 688.8** | **OOM** | **0 / 569409.8** | **139 / 11657.6** | **201 / 46720.8** | **1120 / 83479.4** | **1339 / 157325.4** |

### Ablation Study
Comparing the four internal variants—D (Decomposed, neither fused), M (fused MLP only), F (Full, both fused), and A (fused Attention only, sequential MLP)—isolates the contribution of each block transform across depth and perturbation radius:

| Config | Total Solved (/2880) | Deep 4–24 Blocks (/2160) | Solved at $\epsilon=10^{-4}$ | Solved at $\epsilon=5\times 10^{-4}$ | Median Time / Inst. | Note |
|---|---|---|---|---|---|---|
| ZonoGPT-D (Decomposed) | 201 (7.0%) | 13 (0.6%) | ~0 | 0 | 11s | No fused attention; collapses on deep models |
| ZonoGPT-M (Fused MLP) | 139 (4.8%) | 1 (0.05%) | ~0 | 0 | 3s | Fastest variant, worst precision |
| ZonoGPT-F (Full Fused) | 1120 (38.9%) | 726 (33.6%) | 228 | 9 | 21s | Fused attention unlocks depth; MLP remainder hurts large radii |
| **ZonoGPT-A (Fused Attn)** | **1339 (46.5%)** | **867 (40.1%)** | **305** | **68** | **38s** | Best precision; +19.6% verified over ZonoGPT-F |

### Key Findings
- **Fused attention is indispensable for deep Transformers**: On models with 4 or more blocks (2,160 instances), ZonoGPT-A certifies 867 instances (40.1%), whereas unfused-attention variants certify fewer than 1% (13 for ZonoGPT-D and 1 for ZonoGPT-M) and drop to near zero by $\epsilon=10^{-4}$.
- **Sequential MLP outperforms fused MLP, especially at larger radii**: ZonoGPT-A certifies 19.6% more instances than ZonoGPT-F overall (1,339 vs. 1,120), with the gap widening sharply as perturbation grows (305 vs. 228 at $\epsilon=10^{-4}$; 68 vs. 9 at $\epsilon=5\times 10^{-4}$), because exact affine propagation plus elementwise GELU avoids the quadratic curvature remainder of block-level MLP Taylor expansion.
- **Clear runtime-precision trade-off**: Fusing the MLP cuts median per-instance runtime from 38s (ZonoGPT-A) to 21s (ZonoGPT-F), while CoVeNN incurs the highest overhead (median >150s, 569k s total) yet still certifies zero instances due to interval loss between blocks.

## Highlights & Insights
- **Coupling-aware transform granularity instead of uniform fusion**: Rather than fusing every residual block blindly, the paper matches the abstraction to operator structure—whole-block JVP fusion for bilinearly coupled attention, but fused LayerNorm plus sequential exact affine and GELU for the MLP—delivering a 19.6% gain over full fusion.
- **Weighted-median centering via softmax zero-sum error**: Recognizing that $\sum_j (e_P)_{ihj} = 0$ allows subtracting the elementwise weighted median $a_{ih}$ from projected center values before forming local generators, tightening softmax remainders cleanly with an idea transferable to other normalized attention mechanisms.
- **Lean 4 mechanization catches subtle soundness pitfalls**: Mechanizing LayerNorm, GELU, fused attention, and MLP soundness theorems in Lean 4 without `sorry` not only certifies the math but explicitly exposed that the softmax Taylor radius $M$ must be computed row-wise rather than elementwise.

## Limitations & Future Work
- **Model scale and task scope remain early-stage**: Although GPT-2 Medium (353.8M parameters) is a major milestone for NNV, it is still orders of magnitude smaller than modern frontier LLMs, and all benchmarks evaluate single-pass classification heads rather than autoregressive decoding with KV caches.
- **Sensitivity to depth, radius, and verification-aware training**: On 24-block GPT-2 Medium, certification rates drop to 9/180 (MNIST) and 25/180 (SST), and the SST classifiers were trained from scratch with IBP; certified robustness on unmodified pretrained weights remains an open challenge.
- **Runtime overhead and floating-point rigor**: Deep configurations still require tens to hundreds of seconds per instance, and auxiliary numerical bounds such as $e_{\max}$ use floating-point arithmetic with an outward margin rather than directed rounding; future directions include jointly over-approximating cached KV states for autoregressive generation and extending to Diffusion Transformers (DiT).

## Related Work & Insights
- **vs DeepZ / $\alpha\beta$-CROWN**: Classical zonotope and polytope branch-and-bound verifiers run out of memory on standard GPT-2 widths and sequence lengths due to dense generator growth or back-substitution; ZonoGPT decouples memory from depth via shared/local generators and post-block reduction, scaling to 24-block GPT-2 Medium on a 24 GB GPU.
- **vs CoVeNN**: CoVeNN scales via compositional assume-guarantee splitting but drops to intervals across block boundaries, yielding 0/2,880 verified instances here; ZonoGPT preserves budgeted shared and local generators across blocks to maintain tight correlations.
- **vs DeepT / PBVerifier / Shi et al.**: Prior Transformer verifiers rely on simplified LayerNorm, lack GELU support, or target BERT-style post-LayerNorm with isolated operator relaxations; ZonoGPT handles standard HuggingFace pre-LayerNorm GPT-2 with full LayerNorm and tanh-GELU and fuses the entire attention residual.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Well-motivated structured zonotope domain with coupling-aware block transforms, zero-sum softmax centering, and Lean 4 mechanization.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Strong 2,880-instance benchmark up to 24-block GPT-2 Medium with clean ablations, though SST relies on IBP training from scratch and omits autoregressive decoding.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear narrative, illuminating 2-token numerical example, and rigorous appendix proofs with Lean references.
- Value: ⭐⭐⭐⭐⭐ First formal verification tool to reach standard 300M+ parameter HuggingFace GPT-2 models on consumer hardware, opening a concrete path toward auditable LLM safety.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2025\] Approximate Domain Unlearning for Vision-Language Models](../../NeurIPS2025/llm_safety/approximate_domain_unlearning_for_visionlanguage_models.md)
- [\[ICLR 2027\] Defenses at Odds: Measuring and Explaining Defense Conflicts in Large Language Models](defenses_at_odds_measuring_and_explaining_defense_conflicts_in_large_language_mo.md)
- [\[ACL 2026\] SWAN: Semantic Watermarking with Abstract Meaning Representation](../../ACL2026/llm_safety/swan_semantic_watermarking_with_abstract_meaning_representation.md)
- [\[ICLR 2027\] OLMo-Detect: A Multi-Stage, Confounder-Controlled Benchmark for Membership Inference on Large Language Models](olmo-detect_a_multi-stage_confounder-controlled_benchmark_for_membership_inferen.md)
- [\[ICLR 2027\] Is Forgetting Unified? Exploring Concept Unlearning in Unified Multimodal Models](is_forgetting_unified_exploring_concept_unlearning_in_unified_multimodal_models.md)

</div>

<!-- RELATED:END -->
