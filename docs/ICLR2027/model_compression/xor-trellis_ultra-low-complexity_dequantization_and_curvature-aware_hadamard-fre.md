---
title: >-
  [Paper Note] XOR-Trellis: Ultra-Low-Complexity Dequantization and Curvature-Aware Hadamard-Free LLM Quantization
description: >-
  [ICLR 2027][Model Compression][Trellis-Coded Quantization] Hardware-friendly XOR-Trellis FP4 dequantizer and LDL diagonal curvature-aware Viterbi search achieve accurate ~2.25-bit Hadamard-free LLM weight quantization with ~14 XOR2 gates per weight.
tags:
  - ICLR 2027
  - Model Compression
  - Model Quantization
  - Trellis-Coded Quantization
  - Rotation-Free Quantization
  - FP4 Dequantization
date: 2026-12-19
content_hash: b11714e11002d2f1
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/model_compression/xor-trellis_ultra-low-complexity_dequantization_and_curvature-aware_hadamard-fre/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/model_compression/xor-trellis_ultra-low-complexity_dequantization_and_curvature-aware_hadamard-fre/) for clean math rendering, diagrams, and cross-venue search.

# XOR-Trellis: Ultra-Low-Complexity Dequantization and Curvature-Aware Hadamard-Free LLM Quantization

**Conference**: ICLR 2027  
**arXiv**: [2610.00432](https://arxiv.org/abs/2610.00432)  
**OpenReview**: [https://openreview.net/forum?id=bITW1JwxpG](https://openreview.net/forum?id=bITW1JwxpG)  
**Area**: Model Compression  
**Keywords**: Model Quantization, Trellis-Coded Quantization, Rotation-Free Quantization, Curvature-Aware Optimization, FP4 Dequantization  
**Web**: [https://en.papernotes.org/ICLR2027/model_compression/xor-trellis_ultra-low-complexity_dequantization_and_curvature-aware_hadamard-fre/](https://en.papernotes.org/ICLR2027/model_compression/xor-trellis_ultra-low-complexity_dequantization_and_curvature-aware_hadamard-fre/)  

## TL;DR
XOR-Trellis pairs a hardware-efficient FP4 trellis dequantizer (~14 XOR2 gates + a $4\times 4$ lookup) with an offline curvature-aware Viterbi path search driven by LDL diagonal sensitivities, achieving accurate ~2.25-bit Hadamard-free LLM weight quantization that outperforms rotated QTIP, YAQA, and LLVQ baselines.

## Background & Motivation
Autoregressive LLM decoding is heavily memory-bandwidth bound, making weight-only post-training quantization (PTQ) central to fast deployment. At extreme bit widths around 2 bits, scalar quantization degrades sharply, while conventional vector quantization (VQ) suffers from exponential codebook growth with vector dimension. Trellis-coded quantization (TCQ) sidesteps this blow-up by coupling consecutive quantization choices through a finite-state path and storing only low-bit transitions, as demonstrated in LLMs by QTIP.

Deploying high-dimensional trellis quantization in practice, however, hits two bottlenecks. First, compressed transitions must be reconstructed into numerical weights at the parallel consumption rate of modern GPUs, NPUs, and vector CPUs; computed dequantizers such as QTIP's 3INST require multiple 32-bit add/subtract ops, bit manipulation, and an FP16 addition per weight (~33–55k logic-gate equivalents), making wide parallel replication expensive. Second, leading ultra-low-bit methods (QTIP, QuaRot, SpinQuant) rely on randomized Hadamard transforms (RHTs) or learned rotations to disperse outliers and homogenize sensitivity, introducing inference-time overhead whenever rotations cannot be absorbed into adjacent layers.

The authors identify that sensitivity to removing RHT is not intrinsic to trellis coding, but stems largely from an **objective mismatch** between outer second-order PTQ and inner discrete path search: LDLQ uses $H=LDL^\top$ to weight errors by model impact, whereas standard Viterbi path selection minimizes isotropic Euclidean distortion—a mismatch that RHT only partially masks by flattening coordinate sensitivities. **Core idea: retain the original coordinate space offline by injecting the LDL diagonal curvature $D$ into the Viterbi branch cost alongside block energy ordering, while replacing expensive runtime decoders with shallow masked-parity XOR logic (~14 XOR2 gates) indexing four rank-interleaved FP4 local palettes.**

## Method

### Overall Architecture
XOR-Trellis co-designs offline model-aware quantization and online ultra-low-complexity reconstruction as two cleanly separated stages. Offline, feature blocks are reordered by descending Hessian energy before LDLQ factorization and error feedback, and a diagonal-curvature-weighted Viterbi search selects optimal 2-bit trellis transitions to produce ~2.25 effective bits per weight (2-bit transitions plus one E5M3 scale per group of 32 weights). Online, the runtime decoder reconstructs FP4 weights in wide parallel using only shallow XOR parity gates and a fixed $4\times 4$ palette lookup, storing no Hessian metadata and requiring no online Hadamard transforms.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Original Weights W & Hessian H"] --> B["Energy-Ordered LDLQ<br/>Sort blocks by descending energy & LDL"]
    B --> C["Curvature-Aware Viterbi Path Search<br/>D-weighted branch cost for 2-bit path"]
    C --> D["Compressed Bitstream<br/>2-bit trellis transitions + E5M3 scales"]
    D --> E["XOR-Trellis FP4 Dequantizer<br/>Masked parity + permutation + 4x4 LUT"]
    E --> F["Parallel Reconstructed FP4 Weights"]
```

### Key Designs

**1. Energy-Ordered LDLQ: prioritizing high-curvature blocks for downstream error compensation**

In the unrotated coordinate space, feature blocks exhibit highly uneven curvature. Quantizing blocks in arbitrary column order can either let earlier low-importance errors pollute sensitive blocks or leave high-curvature blocks near the end where few remaining dimensions exist to absorb their residuals through triangular feedback $L$.

The method defines the energy of each feature block $\mathcal{B}_b$ as the trace of its corresponding Hessian submatrix:

$$E_b = \operatorname{tr}(H_{\mathcal{B}_b, \mathcal{B}_b}) = \sum_{i \in \mathcal{B}_b} H_{ii}$$

Both weights and Hessian are consistently permuted in descending order of $E_b$ prior to LDL factorization so that the most sensitive blocks are quantized first and their errors can be compensated by subsequent lower-curvature blocks, after which the original feature order is restored. This reordering is purely offline and incurs zero extra bits or runtime decoding cost.

**2. Curvature-Aware Viterbi Path Search: resolving the second-order vs. discrete-search objective mismatch without RHT**

Second-order PTQ minimizes the local quadratic proxy $e^\top H e$, which under $H = LDL^\top$ rewrites exactly as $(L^\top e)^\top D (L^\top e)$. While the triangular factor $L$ captures cross-coordinate error coupling and is already exploited by LDLQ's sequential feedback, the diagonal factor $D$ measures the relative cost of remaining residual errors. Conventional Viterbi decoding ignores $D$ and minimizes unweighted Euclidean error $\sum_i (z_i - \hat{z}_i(\pi))^2$, effectively treating the residual metric as isotropic. The paper proves that the suboptimality of Euclidean path selection under the diagonal-curvature objective is bounded by the diagonal anisotropy $\kappa_D = d_{\max}/d_{\min}$, explaining why removing RHT—which increases anisotropy—causes Euclidean search to mis-rank paths.

XOR-Trellis keeps the LDLQ-adjusted targets $z_i$, trellis topology, and decoder mapping unchanged, replacing only the scalar branch distortion with a $D$-weighted objective:

$$\pi_D \in \arg\min_{\pi} \sum_i D_{ii}\bigl(z_i - \hat{z}_i(\pi)\bigr)^2$$

Because the weighted cost remains additive across transitions, the standard Viterbi dynamic program, state count, and asymptotic complexity are preserved, and $D_{ii}$ is never stored in the deployed model. Notably, when RHT is enabled, basis mixing already homogenizes sensitivities and alters within-block coupling so unweighted Euclidean search remains preferable; $D$-weighting is specifically applied in the rotation-free regime.

**3. XOR-Trellis FP4 Dequantizer: shallow parity logic and locally optimal palettes for parallel reconstruction**

In a $K=2$ 16-bit bitshift trellis, each state combines a 14-bit sliding history $h$ with a 2-bit current branch $b \in \{0,1,2,3\}$, spanning $2^{16}=65{,}536$ nominal states. Materializing a full lookup table is prohibitive, while arithmetic hashes like QTIP-3INST create compute bottlenecks at inference. Moreover, unstructured mappings frequently assign duplicate or nearly identical values to the four outgoing branches of a given history, wasting local Viterbi search freedom.

Targeting hardware-native FP4 (E2M1), the authors partition the 16 sorted FP4 payloads by rank modulo four into four disjoint local palettes: $P_0=[-6,-1.5,0,2]$, $P_1=[-4,-1,0.5,3]$, $P_2=[-3,-0.5,1,4]$, and $P_3=[-2,0,1.5,6]$. They prove that under uniform palette selection and scalar squared error, this rank-interleaved partition is pointwise optimal for every real target $x$ and achieves the maximum possible minimum within-palette spacing of 1.5, guaranteeing four well-separated values spanning both signs at every state. Four masked parity (XOR-reduce) functions over $h$ using masks `{0x1089, 0x2112, 0x0A24, 0x2441}` produce palette-selection bits $p_0,p_1$ and branch-permutation bits $q_0,q_1$:

$$p = p_0 \mid (p_1 \ll 1), \qquad b' = b \oplus (q_0 \mid (q_1 \ll 1)), \qquad \hat{w} = P_p[b']$$

Linear-rank checks over $\mathbb{F}_2$ screen out masks with short-window deterministic degeneracies. Exhaustive enumeration over all 65,536 states confirms that all 16 state bits actively influence the output and both signed and absolute-value transition correlations are exactly 0.000000. In hardware, the pre-lookup logic requires only ~14 two-input XOR (XOR2) gates plus a tiny fixed $4\times 4$ FP4 lookup, scaling effortlessly to wide parallel datapaths.

### A Worked Example
During offline Viterbi search, consider two candidate residuals of equal magnitude $|e_i| = |e_j| = 0.1$ where coordinate $i$ has diagonal sensitivity $D_{ii} = 8 D_{jj}$. Standard Euclidean Viterbi assigns identical cost to both, whereas curvature-aware Viterbi penalizes coordinate $i$ eight times more heavily, steering the discrete path to spend its limited reconstruction freedom protecting the sensitive direction.

At runtime, suppose a 16-bit trellis state splits into 14-bit history $h$ and current 2-bit branch $b = 2$ (binary `10`). Combinational logic computes the four masked parities of $h$ in parallel: if $(p_0, p_1) = (1, 0)$ and $(q_0, q_1) = (1, 1)$, the active palette is $P_1 = [-4, -1, 0.5, 3]$ and the permuted entry index is $b' = 2 \oplus 3 = 1$. The fixed $4\times 4$ table directly outputs the FP4 payload $-1.0$, which is scaled by the group's shared E5M3 factor for the 32-weight block and fed into the GEMM engine.

## Key Experimental Results

### Main Results
All experiments evaluate weight-only PTQ at ~2.25 effective bits/weight ($L/K/V=16/2/1$, one E5M3 scale per 32 weights, 384 RedPajama calibration sequences, no fine-tuning) on WikiText-2 (WT2) and C4 perplexity (PPL) plus average zero-shot raw accuracy across five tasks (ArcC, ArcE, BoolQ, HSwag, PiQA).

| Model | Method | Rotation | WT2 PPL ↓ | C4 PPL ↓ | 0-Shot Avg. (%) ↑ |
|-------|--------|----------|-----------|----------|-------------------|
| Llama-3.1-8B | BF16 | – | 5.84 | 8.43 | 71.03 |
| Llama-3.1-8B | QTIP-3INST | Hadamard | 8.48 | 11.93 | 63.82 |
| Llama-3.1-8B | XOR-Trellis | Hadamard | 8.10 | 11.45 | 63.74 |
| Llama-3.1-8B | XOR-Trellis | None | 8.69 | 12.23 | 61.82 |
| Llama-3.1-8B | XOR-Trellis + D-weighted | None | 8.06 | 11.40 | 64.12 |
| Llama-3.1-8B | XOR-Trellis + D-weighted + energy ordering | None | **8.00** | **11.34** | **64.90** |
| Llama-3.1-8B-Instruct | BF16 | – | 7.22 | 10.44 | 71.32 |
| Llama-3.1-8B-Instruct | QTIP-3INST | Hadamard | 10.57 | 14.92 | 66.17 |
| Llama-3.1-8B-Instruct | XOR-Trellis + D-weighted | None | **9.64** | **13.66** | 65.99 |
| Llama-3.1-8B-Instruct | XOR-Trellis + D-weighted + energy ordering | None | 9.73 | 13.70 | **66.76** |
| Llama-3.1-70B-Instruct | BF16 | – | 3.52 | 6.46 | 80.63 |
| Llama-3.1-70B-Instruct | QTIP-3INST | Hadamard | 6.31 | 8.02 | 77.96 |
| Llama-3.1-70B-Instruct | XOR-Trellis + D-weighted | None | 5.62 | 7.58 | **78.43** |
| Llama-3.1-70B-Instruct | XOR-Trellis + D-weighted + energy ordering | None | **5.52** | **7.41** | 77.94 |

Comparisons against YAQA (using matched two-sided YAQA-2S Hessians on Llama-3.1-8B-Instruct) and LLVQ (on Llama-2-7B) confirm that rotation-free XOR-Trellis + D-weighted surpasses both rotated and unrotated baselines:

| Benchmark Setting | Method | Rotation | WT2 PPL ↓ | C4 PPL ↓ | 0-Shot Avg. (%) ↑ |
|-------------------|--------|----------|-----------|----------|-------------------|
| Llama-3.1-8B-Instruct (YAQA-2S) | YAQA-3INST | Hadamard | 9.57 | 13.75 | 66.85 |
| Llama-3.1-8B-Instruct (YAQA-2S) | YAQA-3INST | None | 15511.81 | 8986.10 | 32.93 |
| Llama-3.1-8B-Instruct (YAQA-2S) | YAQA-3INST + D-weighted | None | 6500.82 | 3745.74 | 32.75 |
| Llama-3.1-8B-Instruct (YAQA-2S) | XOR-Trellis | None | 9.61 | 13.63 | 66.48 |
| Llama-3.1-8B-Instruct (YAQA-2S) | XOR-Trellis + D-weighted | None | **8.96** | 12.90 | **67.98** |
| Llama-2-7B | QTIP-3INST | Hadamard | 6.95 | – | 59.73 |
| Llama-2-7B | LLVQ (shape-gain, 2-bit gain) | None | 7.27 | – | – |
| Llama-2-7B | LLVQ (shape-gain, 2-bit gain) | Input+Output | 6.83 | – | 60.64 |
| Llama-2-7B | LLVQ (shape-gain, 0-bit gain) | Input+Output | 6.48 | – | – |
| Llama-2-7B | XOR-Trellis + D-weighted | None | **6.41** | – | **61.75** |

### Ablation Study
The table below summarizes component and rotation-interaction ablations on Llama-3.1-8B alongside hardware reconstruction complexity:

| Config / Dimension | Key Metric | Note |
|--------------------|------------|------|
| XOR-Trellis (No RHT, unweighted) | WT2 PPL 8.69 / Avg. 61.82% | Removing Hadamard degrades accuracy markedly |
| XOR-Trellis (No RHT + D-weighted) | WT2 PPL 8.06 / Avg. 64.12% | -0.63 PPL over unweighted, beating rotated baseline |
| XOR-Trellis (No RHT + D-weighted + energy ordering) | WT2 PPL 8.00 / Avg. 64.90% | Further -0.06 PPL and +0.78% avg. accuracy |
| XOR-Trellis (Hadamard, unweighted) | WT2 PPL 8.10 / Avg. 63.74% | Unweighted Euclidean works well after RHT |
| XOR-Trellis (Hadamard + D-weighted) | WT2 PPL 8.20 | Adding D-weighting after RHT slightly hurts |
| QTIP-3INST dequantizer hardware | ~33–55k gate equivalents / weight | ~12 32-bit add/sub + 1 FP16 add per weight |
| XOR-Trellis dequantizer hardware | ~14 XOR2 gates + 4×4 LUT | 512 weights/cycle occupies $1{,}917\,\mu\mathrm{m}^2$ on N3P |

### Key Findings
- **Diagonal $D$-weighting drives rotation-free recovery**: Across Llama-3.1, Llama-3.2, Llama-2, Qwen3-8B, and Mistral-7B, removing RHT consistently hurts unweighted XOR-Trellis (e.g., Llama-3.2-1B-Instruct WT2 PPL jumps from 22.89 to 30.04), whereas $D$-weighting recovers the loss and outperforms rotated QTIP-3INST.
- **Decoder structure and curvature weighting are complementary**: Under YAQA-2S Hessians, removing RHT causes YAQA-3INST to collapse (15511.81 PPL), and adding $D$-weighting alone still fails to recover it (6500.82); XOR-Trellis stays stable without rotation (9.61) and improves to 8.96 with $D$-weighting.
- **Anisotropy analysis validates the mechanism**: Across all 224 projection matrices of Llama-3.1-8B, robust diagonal anisotropy $A_D = P_{95}(D_{ii})/P_5(D_{ii})$ correlates positively with both no-RHT $D$-weighting gain (Spearman $\rho=0.545$) and legacy RHT gain ($\rho=0.629$). However, its negative correlation with no-RHT $D$-weighting's margin over legacy RHT ($\rho=-0.291$) shows diagonal weighting does not capture all off-diagonal effects of RHT.
- **Energy ordering helps in most but not all settings**: It brings further gains on Llama-3.1-8B, 70B, Llama-3.2-1B, Qwen3-8B, and Mistral-7B, while slightly increasing PPL on Llama-3.1-8B-Instruct (9.64 → 9.73, though avg. accuracy rises from 65.99% to 66.76%) and Llama-3.2-3B-Instruct.

## Highlights & Insights
- **Local palette geometry matters more than global histograms alone**: In a 2-bit trellis, Viterbi only sees four conditional choices per step, so duplicate or tightly clustered local values waste search freedom. Proving pointwise one-step optimality and maximal 1.5 spacing for rank-modulo-four FP4 palettes turns codebook design into a clean geometric principle.
- **Reframing RHT's hidden role in trellis quantization**: Rather than viewing Hadamard transforms purely as outlier suppressors, the paper reveals that RHT also homogenizes diagonal Hessian curvature to mask the mismatch with Euclidean Viterbi—immediately suggesting an offline, zero-runtime-cost replacement.
- **Clean offline/online separation with broad format transferability**: Keeping all curvature awareness offline reduces runtime reconstruction to ~14 XOR2 gates and a tiny table. As noted in the paper's preliminary FP8 (E4M3, 16-palette) check, the same construction naturally extends to other microscaling formats (MXFP4/NVFP4) and custom accelerators.

## Limitations & Future Work
- **Diagonal-only curvature ignores residual off-diagonal coupling**: As candidly analyzed in Appendix E, $D$-weighting cannot capture off-diagonal correlations within a block; for instance, layer-0 O projection has very high anisotropy ($\log A_D=4.96$) yet legacy RHT still substantially outperforms no-RHT $D$-weighting. Exploring lightweight block-diagonal or low-rank corrections is a natural next step.
- **Within-group outlier compression persists without rotation**: Shared 32-weight E5M3 scales remain sensitive to isolated outliers in the unrotated domain, compressing smaller weights near zero; combining XOR-Trellis with sparse outlier handling or adaptive grouping could narrow the remaining gap to BF16.
- **Lack of end-to-end accelerator throughput benchmarks and fine-tuning results**: While N3P standard-cell synthesis ($1{,}917\,\mu\mathrm{m}^2$ for 512 weights/cycle) demonstrates hardware compactness, end-to-end GPU/NPU token/s latency measurements and combinations with post-quantization fine-tuning (e.g., PV-Tuning) remain untested.

## Related Work & Insights
- **vs QTIP**: QTIP pioneered bitshift trellis-coded quantization for LLMs but relies on RHT incoherence processing and a heavy 3INST arithmetic decoder; XOR-Trellis cuts decoder complexity by orders of magnitude (~14 XOR2 gates + $4\times 4$ LUT) and eliminates RHT via $D$-weighted Viterbi while achieving lower perplexity.
- **vs YAQA**: YAQA improves adaptive rounding through Kronecker-factored two-sided Hessian sketches that better approximate end-to-end loss, yet still collapses without RHT under 3INST; XOR-Trellis is orthogonal and directly stacks with YAQA-2S Hessians to reach the best reported score (8.96 PPL on Llama-3.1-8B-Instruct).
- **vs LLVQ**: LLVQ leverages the 24-dimensional Leech lattice and Spherical GPTQ for low-bit PTQ, but its strongest results still rely on input/output rotations; fully rotation-free XOR-Trellis + D-weighted outperforms even input+output rotated LLVQ on Llama-2-7B perplexity and zero-shot accuracy.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pinpoints the second-order vs. Euclidean Viterbi objective mismatch and elegantly unifies rank-interleaved FP4 palettes, $\mathbb{F}_2$ rank screening, and 14-gate hardware dequantization.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers Llama-2/3.1/3.2, Qwen3, and Mistral against QTIP/YAQA/LLVQ, backed by a 224-matrix mechanistic study and N3P synthesis, though real-device end-to-end throughput benchmarks are missing.
- Writing Quality: ⭐⭐⭐⭐⭐ Crystal-clear problem framing, balanced theory and intuition, and commendably honest discussion of counterexamples and limitations in the appendices.
- Value: ⭐⭐⭐⭐⭐ Offers a practical, rotation-free ~2-bit quantization path tailored to next-generation block-scaled FP4 accelerators such as Blackwell and Rubin.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Towards Quantization-Aware Training for Ultra-Low-Bit Reasoning LLMs](../../ICLR2026/model_compression/towards_quantization-aware_training_for_ultra-low-bit_reasoning_llms.md)
- [\[ICLR 2027\] Disaggregated Quantization: Specializing LLM Prefill and Decode](disaggregated_quantization_specializing_llm_prefill_and_decode.md)
- [\[ICLR 2027\] Understanding the Weight Averaging Mechanism in LLM Training for Post-Training Quantization](understanding_the_weight_averaging_mechanism_in_llm_training_for_post-training_q.md)
- [\[NeurIPS 2025\] LittleBit: Ultra Low-Bit Quantization via Latent Factorization](../../NeurIPS2025/model_compression/littlebit_ultra_low-bit_quantization_via_latent_factorization.md)
- [\[ICLR 2026\] SERQ: Saliency-Aware Low-Rank Error Reconstruction for LLM Quantization](../../ICLR2026/model_compression/serq_saliency-aware_low-rank_error_reconstruction_for_llm_quantization.md)

</div>

<!-- RELATED:END -->
