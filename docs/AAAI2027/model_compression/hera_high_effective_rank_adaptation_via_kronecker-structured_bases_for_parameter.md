---
title: >-
  [Paper Note] HERA: High Effective Rank Adaptation via Kronecker-Structured Bases for Parameter-Efficient Fine-Tuning
description: >-
  [AAAI 2027][Model Compression][Parameter-Efficient Fine-Tuning] HERA uses Kronecker-structured orthogonal bases and spectral entropy regularization to learn high-effective-rank updates with a compact adapter.
tags:
  - AAAI 2027
  - Model Compression
  - Parameter-Efficient Fine-Tuning
  - Effective Rank
  - Kronecker Product
content_hash: d7324d454b029bc5
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/model_compression/hera_high_effective_rank_adaptation_via_kronecker-structured_bases_for_parameter/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/model_compression/hera_high_effective_rank_adaptation_via_kronecker-structured_bases_for_parameter/) for clean math rendering, diagrams, and cross-venue search.

# HERA: High Effective Rank Adaptation via Kronecker-Structured Bases for Parameter-Efficient Fine-Tuning

**Conference**: AAAI 2027 (acceptance reported by the authors only)  
**arXiv**: [2612.10249](https://arxiv.org/abs/2612.10249)  
**Area**: Model Compression  
**Keywords**: parameter-efficient fine-tuning, effective rank, Kronecker product, orthogonal bases  
**Web**: [https://en.papernotes.org/AAAI2027/model_compression/hera_high_effective_rank_adaptation_via_kronecker-structured_bases_for_parameter/](https://en.papernotes.org/AAAI2027/model_compression/hera_high_effective_rank_adaptation_via_kronecker-structured_bases_for_parameter/)  

## TL;DR

HERA builds input and output bases for weight updates from Kronecker products of small orthogonal factors and uses spectral entropy regularization to distribute update strength; on Gemma-7B and LLaMA-3-8B, it leads the reported baselines in average accuracy on both mathematical and commonsense reasoning.

## Background & Motivation

LoRA leaves pretrained weights unchanged and learns two thin matrices whose product is added to the original weight. This form of parameter-efficient fine-tuning (PEFT) makes task-specific adapters easy to store, but the intermediate width sets both the parameter budget and an upper bound on the update's algebraic rank. Affecting more independent directions by increasing this width requires expanding both factors. MELoRA accommodates more directions with a block-diagonal structure, which limits cross-block interactions; RandLoRA instead uses multiple fixed bases and learns the scaling coefficients that combine them.

Removing the algebraic rank cap does not guarantee that the added directions matter. An update can have many nonzero singular values and still act mostly along the few largest ones. HERA separates these problems: structured orthogonal bases determine which directions the update can use, and diagonal coefficients determine how strongly it uses each one. Orthogonality does more than constrain the matrices: it lets the coefficient magnitudes directly represent the update's singular values without decomposing a large matrix at every step.

**Core Idea**: Fix a random orthogonal input basis, learn an orthogonal output basis, and regularize the entropy of the diagonal scaling coefficients to obtain compact updates without a LoRA-style low-rank cap.

## Method

### Overall Architecture

For each selected attention projection, the adapter branch expresses activations in fixed orthogonal input coordinates, applies diagonal spectral scaling, and maps the result back through a learnable output basis. The projection output adds the frozen weight branch and the adapter branch; spectral entropy regularization acts on the coefficients only during training. After fine-tuning, the update can be merged into the original weight, and an ordinary linear layer still produces the adapted projection activations at inference time.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    X["Input activations"] --> V["Fixed Input Basis"]
    V --> D["Diagonal Spectral Scaling"]
    D --> U["Learnable Output Basis"]
    D -.->|Training only| R["Spectral Entropy Regularization"]
    X --> F["Frozen weight branch"]
    U --> Y["Sum for projection output"]
    F --> Y
```

### Key Designs

**1. Fixed Input Basis: Avoid learning a dense projection**

Let $d_i$ and $d_o$ be the input and output widths of the original projection weight $W_0$. HERA constructs the input basis $V$ as the Kronecker product of two small random orthogonal matrices and freezes both factors throughout training. Applying $V^\top$ to the input activations changes coordinates rather than discarding them in advance; which input directions can actually reach the output depends on the subsequent rectangular diagonal scaling. Orthogonality carries over from the small factors to the Kronecker product, so the complete basis need not be stored at full size.

Both sides share a single $k$, which must divide both $d_i$ and $d_o$. The two input factors are square with sides $k$ and $d_i/k$, respectively, so freezing them does not eliminate storage: the adapter still needs both. The large basis is also left implicit in computation: activations are reshaped into smaller matrices and multiplied on both sides to apply the equivalent transformation (Eq. (14)).

**2. Diagonal Spectral Scaling: Control each input–output direction pair**

HERA writes the update as $\Delta W=U\Sigma V^\top$, where $\Sigma$ is rectangular and diagonal. Each diagonal coefficient connects an input basis direction to the output basis direction with the same index; the bases do not determine the strength of those connections. The coefficients may be negative, reversing the contribution along that direction. Because both bases are orthogonal, the coefficient magnitudes are the corresponding singular values, with no sorting required. There are $m=\min(d_o,d_i)$ available pairs, and the algebraic rank can reach $m$ if all coefficients are nonzero. Allowing full rank does not mean the adapter can represent every full-rank matrix: the pairing and Kronecker structure still restrict the update family.

**3. Learnable Output Basis: Adapt directions only on the output side**

HERA freezes the random orthogonal input basis and trains only the unconstrained matrices underlying the two output Kronecker factors and the signed spectral coefficients. Each unconstrained matrix is converted to an orthogonal factor by taking its skew-symmetric part and applying the Cayley transform, rather than projecting the basis back to the orthogonal space only after training:

$$
S=\tfrac12(M-M^\top),\qquad Q=(I-S)(I+S)^{-1}.
$$

This lets the output directions adapt to the task without losing the interpretation of coefficient magnitudes as singular values. Each projection trains only $m+k^2+(d_o/k)^2$ parameters; adapter storage must also count the $k^2+(d_i/k)^2$ frozen input factor entries. The factor side length $k$ is not the rank: the parameter count need not increase monotonically across its valid values.

**4. Spectral Entropy Regularization: Make more directions contribute to the update**

For a nonzero update, first normalize coefficient magnitudes as $p_j=|\sigma_j|/\sum_{\ell=1}^{m}|\sigma_\ell|$. Effective rank is the exponential of the Shannon entropy of these weights: $\operatorname{erank}(\Delta W)=\exp(-\sum_{j=1}^{m}p_j\log p_j)$. This separates having many nonzero directions from using those directions evenly: uniformly scaling all magnitudes leaves effective rank unchanged, whereas making one coefficient larger relative to the rest concentrates the spectrum.

Training adds a weighted negative entropy term $\mathcal L_{\mathrm{rank}}=\sum_{j=1}^{m}p_j\log p_j$. Minimizing negative entropy encourages a flatter spectrum; it neither sets the overall update norm nor replaces the task loss that guides task accuracy.

### A Worked Example

Consider an illustration, not an experiment from the paper: let $d_i=8$, $d_o=4$, and $k=2$. The fixed input basis uses $2\times2$ and $4\times4$ factors, and the output basis uses two $2\times2$ factors. The rectangular diagonal scaling lets only four input coordinates connect to the output basis. If the four spectral magnitudes are equal and nonzero, both algebraic and effective rank are $4$. If one magnitude dominates and the other three remain nonzero, the algebraic rank is still $4$, but effective rank approaches $1$. This is why removing the algebraic rank cap is not enough.

### Loss & Training

Training starts with all spectral coefficients at zero so the adapter initially contributes nothing and the model begins from its pretrained behavior. The weighted spectral entropy term is added after warm-up (Algorithm 1 and adjacent text). The normalization in Eq. (10) cannot be applied directly to an all-zero spectrum. Training adds the two branch outputs before computing the task loss, then updates the spectral coefficients and unconstrained output matrices. After weight merging, inference requires neither spectral entropy nor a Cayley transform.

Experiments apply adapters only to the attention query, key, and value projections. The main text and Appendix C report AdamW, no weight decay, batch size $16$, sequences of at most $256$ tokens, learning rate warm-up over $100$ steps, and $1$ epoch of training. The learning rate warm-up setting should not be taken as a separately specified start step for spectral entropy regularization.

## Key Experimental Results

### Main Results

Each domain uses one shared training set: Math10K with six evaluation subtasks for mathematics, and about 170K training examples with eight evaluation subtasks for commonsense. The accuracies below are the task averages reported in Tables 1–2 (aggregated over three seeds). Parameter counts refer to trainable parameters, not total backbone parameters or complete adapter storage. The comparison uses the baseline with the highest reported average accuracy for the same backbone and domain; budgets are not strictly matched.

| Backbone | Domain | HERA $k=128$: accuracy / params | HERA $k=256$: accuracy / params | Best baseline: accuracy / params | $k=256$ gap (pp) |
|---|---|---:|---:|---|---:|
| Gemma-7B | Math | 73.12% / 1.72M | 73.56% / 5.78M | TopLoRA: 73.11% / 6.88M | +0.45 |
| LLaMA-3-8B | Math | 71.93% / 1.81M | 73.31% / 6.50M | KronA: 71.88% / 6.30M | +1.43 |
| Qwen2.5-14B | Math | 80.16% / 2.79M | 80.37% / 9.80M | TopLoRA: 80.52% / 14.6M | −0.15 |
| Gemma-7B | Commonsense | 87.71% / 1.72M | 88.30% / 5.78M | TopLoRA: 87.97% / 6.88M | +0.33 |
| LLaMA-3-8B | Commonsense | 86.21% / 1.81M | 86.81% / 6.50M | LoRA: 86.72% / 18.9M | +0.09 |
| Qwen2.5-14B | Commonsense | 91.40% / 2.79M | 91.72% / 9.80M | TopLoRA: 91.85% / 14.6M | −0.13 |

### Ablation Study

The table summarizes Table 3: mathematical reasoning on Gemma-7B with $k=128$. Variants that change which bases are trainable still learn the spectral coefficients; the non-orthogonal variant substitutes random matrices for the orthogonal bases.

| Config | Average accuracy | Change from full model (pp) |
|---|---:|---:|
| Full model: freeze $V$, train $U$ | 73.12% | 0.00 |
| Freeze $U$ and $V$ | 69.21% | −3.91 |
| Freeze $U$, train $V$ | 71.55% | −1.57 |
| Train $U$ and $V$ | 72.27% | −0.85 |
| Remove spectral entropy regularization | 71.96% | −1.16 |
| Substitute non-orthogonal random matrices | 67.51% | −5.61 |

### Key Findings

- On LLaMA-3-8B mathematical reasoning, HERA reaches 73.31% average accuracy with 6.50M trainable parameters, 1.43 percentage points ahead of KronA, the strongest baseline in the table. HERA does not lead on every backbone: Table 2 ranks Qwen2.5-14B commonsense results at 91.85% for TopLoRA, 91.73% for MELoRA, and 91.72% for HERA.
- In the Gemma-7B math ablation, substituting non-orthogonal random matrices causes the largest drop, and learning both bases does not beat learning only the output basis. This supports the design choice in this setting, but does not show that all models should freeze the input basis or that spectral entropy alone accounts for the non-orthogonal variant's drop.
- Figure 2's LLaMA-3-8B math analysis shows that a larger spectral entropy weight generally raises effective rank but accuracy fluctuates. After dividing layer-wise effective rank by the projection's maximum possible rank, HERA still uses more directions than low-rank LoRA. This is a trend, not a monotonic causal relationship.
- In Table 4's Gemma-7B math experiment on an A800, the two HERA configurations use 57.1 GB and 57.2 GB and train in 11.0 and 12.0 minutes, respectively. LoRA ($r=16$) uses 57.4 GB and takes 10.0 minutes. Fewer trainable parameters do not imply faster training or smaller deployed weights.

## Highlights & Insights

- Orthogonal bases allow spectral regularization to operate on a short vector. Without orthogonality, taking the entropy of normalized diagonal magnitudes no longer guarantees that the regularizer measures the actual update's singular value distribution.
- The experiments separate parameter count, algebraic rank, and effective rank. Reporting all three for another structured adapter can reveal cases where the parameterization permits many directions but training uses only a few.
- Freezing the input side reduces the trainable variables rather than directly narrowing the input representation. It differs from freezing all update directions and training only spectral coefficients, a distinction that affects performance in the ablation.

## Limitations & Future Work

- Kronecker structure on both sides and the shared divisibility requirement constrain the update family and the valid hyperparameters. The parameter budget can be computed from layer shape, but the experiments do not establish effectiveness on irregular widths or outside the attention projections.
- Results cover mathematical and commonsense tasks on three backbones, and the efficiency table covers only one backbone and hardware setting. Appendix Tables 5–6 give HERA's three-seed standard deviations but do not by themselves establish whether small differences from individual baselines are significant.
- The authors propose combining HERA with quantization to further reduce memory usage, but do not test that combination. Comparisons across projection scopes with the same trainable budget and timing conditions could also distinguish the roles of the learned output basis, spectral entropy, and actual compute cost.

## Related Work & Insights

- **vs LoRA**: LoRA factor width directly caps algebraic rank. HERA controls parameter count through structure without using the same width as a direct cap on rank, but it needs to construct the orthogonal factors during training.
- **vs RandLoRA**: RandLoRA learns scaling over several fixed bases. HERA fixes the input basis but adapts the output directions and explicitly shapes the singular value distribution.
- **vs KronA**: Both use Kronecker products to save parameters. HERA applies them to orthogonal bases on both sides, so the diagonal coefficient magnitudes represent singular values rather than simply using Kronecker structure to produce an update.

## Rating

- Novelty: 4/5. The orthogonal Kronecker bases and effective-rank constraint complement one another, although their mathematical ingredients have precedents.
- Experimental Thoroughness: 4/5. Includes cross-backbone comparisons, ablations, and seed variation, with more limited coverage of efficiency and transfer.
- Writing Quality: 4/5. Explains the spectrum, parameter counts, and training procedure clearly, but the relationship between the two warm-up settings should not be inferred from the text.
- Value: 4/5. Provides a mergeable high-rank adapter with a tight budget and a way to diagnose which directions it uses.
