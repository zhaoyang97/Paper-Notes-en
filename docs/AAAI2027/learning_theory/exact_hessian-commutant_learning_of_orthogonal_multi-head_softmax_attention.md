---
title: >-
  [Paper Note] Exact Hessian-Commutant Learning of Orthogonal Multi-Head Softmax Attention
description: >-
  [AAAI 2027][Others][Identifiability] Joint Hessian commutation identifies orthogonal attention heads, and scalar readings complete merged parameter recovery.
tags:
  - AAAI 2027
  - Others
  - Multi-Head Attention
  - Parameter Identifiability
  - Hessian
content_hash: d995a7933133ed69
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/learning_theory/exact_hessian-commutant_learning_of_orthogonal_multi-head_softmax_attention/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/learning_theory/exact_hessian-commutant_learning_of_orthogonal_multi-head_softmax_attention/) for clean math rendering, diagrams, and cross-venue search.

# Exact Hessian-Commutant Learning of Orthogonal Multi-Head Softmax Attention

**Conference**: AAAI 2027 (acceptance reported by the authors; not independently verified)  
**arXiv**: [2612.11244](https://arxiv.org/abs/2612.11244)  
**Code**: [https://github.com/anetigone/hessian-commutant-attention](https://github.com/anetigone/hessian-commutant-attention)  
**Area**: Learning Theory  
**Keywords**: multi-head attention, parameter identifiability, Hessian, commutant, spectral perturbation  
**Web**: [https://en.papernotes.org/AAAI2027/learning_theory/exact_hessian-commutant_learning_of_orthogonal_multi-head_softmax_attention/](https://en.papernotes.org/AAAI2027/learning_theory/exact_hessian-commutant_learning_of_orthogonal_multi-head_softmax_attention/)  

## TL;DR

When each head occupies its own orthogonal input subspace and its score matrix is invertible there, the joint Hessian commutant reveals the head decomposition, scalar readings complete exact merged parameter recovery, and spectral gaps determine whether noisy recovery can be certified.

## Background & Motivation

Multi-head attention adds the contributions of its heads, without marking which part of the scalar output came from which head.
Even the full input–output function does not necessarily reveal the internal parameters: a change of basis inside the query and key projections can preserve scores, and overlapping heads can cancel one another's score information.
The paper therefore aims to recover only the merged score matrices and value vectors, up to head permutation, rather than the original projection factors.

Bhattamishra et al. had derived the two-token Hessian block structure and proposed joint block diagonalization to find orthogonal heads.
The missing step is that the existence of shared blocks does not imply that a given family of matrices uniquely identifies them. One probe can share eigenvalues across heads and act on only a few directions inside each head.
**Core Idea: characterize the linear maps that commute with the entire Hessian family, prove that they can only rescale each head independently, and use scalar observations to recover the value information missing from second derivatives.**

## Method

### Overall Architecture

The paper analyzes a restricted scalar-output layer. The last token supplies the query, each head computes logits with its merged score matrix $W_h$ and scalar token values with $v_h$, and the layer sums the softmax-weighted results across heads.
Unknown orthogonal subspaces $U_h$ partition the entire input space. Both the input and output support of $W_h$ lie within its head, and $v_h$ is nonzero and lies in the same subspace. The main theorem also assumes invertibility on that subspace, without requiring symmetry or equal head widths.
Two-Token Hessian Probes produce observations with a common block structure. Spectral Separation via the Commutant recovers the subspaces; repeated-token scalar readings and Hessian blocks then enable Within-Head Parameter Reconstruction.
The diagram depicts parameter identification in the idealized query model, not layer training or a forward pass.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Two-token query model"] --> B["Two-Token Hessian Probes"]
    B --> C["Spectral Separation<br/>via the Commutant"]
    A --> E["Repeated-token scalar readings"]
    C --> D["Within-Head<br/>Parameter Reconstruction"]
    B --> D
    E --> D
    D --> F["Merged score matrices<br/>and value vectors"]
```

### Key Designs

**1. Two-Token Hessian Probes: make orthogonal head support visible in the curvature**

Each probe starts with two copies of a coordinate vector, keeps the second token fixed, and takes second derivatives along the coordinate directions of the first token.
Fixing the query makes the difference of the two logits depend only on the first token's displacement $z$. The first token's attention weight is the sigmoid of that difference, while the difference between the two token values is linear in $z$.
At zero displacement, the product of these first-order terms gives the Hessian. Scaling by four cancels the sigmoid derivative at zero. With $w_{h,j}=W_he_j$, the scaled matrix is

$$
M_j=\sum_h\bigl(w_{h,j}v_h^\top+v_hw_{h,j}^\top\bigr).
$$

The two vectors in each symmetric sum of outer products belong to the same head, so there are no cross-head blocks, and each curvature block has rank at most two.
The rank limit describes one observation, not the head width. The method looks at curvature across coordinate anchors to cover different score directions within each head.

**2. Spectral Separation via the Commutant: find a matrix with just one eigenvalue per head**

Imposing the linear constraints $AM_j=M_jA$ for all observations yields the commutant. The paper proves that under full excitation, this space is spanned exactly by the orthogonal head projectors.
The proof eliminates two kinds of freedom. First, a linear combination of the observations can excite just one head in the proof, with zero response from the others. Since its score directions span the head and its value is nonzero, no commuting map can send part of that head into another.
Second, within one head, selecting the value vector as the score direction yields a rank-one map along the value direction. Multiplying that map with other symmetric sums of outer products produces arbitrary within-head rank-one maps. A map commuting with all of them must be a scalar multiple of the identity.

The commutant dimension is the head count $H$. The algorithm weights an arbitrary basis by increasing powers of a parameter $t$, and the difference between any two head scalars is a nonzero polynomial of degree at most $H-1$.
Thus checking at most $1+(H-1)\binom{H}{2}$ distinct integers finds a combination with $H$ distinct eigenvalues. Its eigenspaces give the heads, and the eigenvalue multiplicities give their widths.
No individual input Hessian needs to separate the heads by itself.

**3. Within-Head Parameter Reconstruction: use scalar information to remove a second-order ambiguity**

The Hessian sees products of score directions and value vectors. Flipping both signs leaves this information unchanged.
With identical tokens, their values agree within each head, so the output is independent of how softmax splits its weights. These readings determine the coordinates of the total value vector $s$, and orthogonal projection picks out $v_h=P_hs$.

Next restrict the observation to its head, with $S=P_hM_jP_h$ and $v=v_h$. Multiplying on the right by $v$ gives the target column plus a term along $v$; a quadratic form removes that term:

$$
W_he_j=\frac{Sv}{\lVert v\rVert^2}-\frac{v^\top Sv}{2\lVert v\rVert^4}v.
$$

This is another reason each value vector must be nonzero, and it explains why small value vectors destabilize recovery. The output is the set of merged parameters in the original input coordinates, not the original query, key, and value factors, which the function does not uniquely determine.

### A Worked Example

Appendix A.1 gives two line heads. The first scaled Hessian is $36I/5$ and does not distinguish the lines. The second has eigenvalues $48/5$ and $-27/5$ on the two lines, revealing their projectors.
The two scalar readings are $1/5$ and $18/5$. Projecting the total value vector recovers the individual values. Flipping both the score matrix and value vector of the first head leaves both Hessians unchanged but changes the first scalar reading to $-17/5$.
One observation happens to separate the heads in this example. In general the joint commutation constraints are needed.

## Key Experimental Results

### Main Results

Table 2 in Section 6 tests the numerical implementation of the exact algorithm on synthetic orthogonal attention layers. Each head-width profile uses 40 models. After matching heads, the authors take the worst-head projector error in operator norm, relative Euclidean value error, and relative Frobenius score error, then report medians across models. All three error columns are in units of $10^{-15}$; timings come from the rectangular-system SVD implementation.

| Head widths | Projector error | Value error | Score error | Time (ms) |
|---|---:|---:|---:|---:|
| 2–2 | 0.86 | 0.62 | 0.68 | 0.814 |
| 2–2–2 | 1.38 | 1.27 | 1.33 | 1.62 |
| 3–3–2 | 1.97 | 1.92 | 1.82 | 4.99 |
| 4–3–3 | 2.38 | 1.80 | 1.95 | 12.0 |
| 3–3–3–3 | 3.66 | 3.19 | 3.35 | 26.5 |

The head count was correct in all 200 synthetic models, with a reported maximum error of $7.83\times10^{-13}$.
The exact version in Theorem 4.2 uses $d$ Hessian calls and $d$ scalar calls, all at length two. A Hessian call returns a full matrix, not a single scalar reading.

### Ablation Study

This table summarizes sensitivity to the conditions tested in Section 6, not ablation of training modules. Orthogonality and invertibility are identification assumptions: weakening them affects identifiability and certification, rather than a downstream task score.

| Condition change | Observation | Implication |
|---|---|---|
| Reduce the smallest score singular value of a four-dimensional head from $10^{-1}$ to $10^{-8}$ | Log–log slope of the gap against the smallest singular value: 0.99996 | The gap governing subspace stability shrinks as the block approaches degeneracy |
| Reduce that singular value to zero | Commutant dimension grows from 2 to 3; $\sigma_3=0$, with median $\sigma_4$ of 0.8722 | An extra null direction appears; a large first positive singular value does not preserve the original count |
| Use only noisy observations and error budgets; 20 three-head models at 4 noise levels | Of 80 runs, 72 certified counts and 60 certified projectors; at the highest tested noise $\eta=10^{-2}$, there were 12 count certificates and no projector certificates | Determining the head count and certifying the projectors are separate tasks |
| Align or independently rotate the key, query, and value input spaces of four width-eight heads | Across 20 seeds, the respective conditions always gave 4 and 1 components, with median relative held-out prediction errors of $2.10\times10^{-14}$ and 0.386 | Orthogonal support cannot be assumed for arbitrary multi-head layers |

### Key Findings

- Under noise, the paper approximates the exact commutant with the subspace corresponding to the smallest singular values of the commutation operator. Theorem 5.1 relates the subspace error to the noise budget relative to the gap above zero. Projector certification also requires checking the gaps between eigenvalue groups of the selected approximate commuting matrix.
- With only scalar readings, the centered-difference error bound includes a truncation term that shrinks with the square of the step size and a noise term that grows with its inverse square. Section 6 reports a log–log slope of 0.24737 for the best grid step against the noise level and 0.49882 for the corresponding error.
- In the four-dimensional scalar-noise experiment, at $\tau=10^{-8}$ the median relative score error was $1.21\times10^{-4}$ but the median bound was 1.58. Validity does not imply tightness. At $\tau=10^{-6}$, none of the 15 runs certified the head count.

## Highlights & Insights

- The target is not a set of common eigenvectors of the Hessians, but the blocks they preserve jointly. Commutation constraints turn a family of matrices that need not commute within heads into a spectral object suitable for separating the blocks.
- Repeated-token readings and Hessians provide complementary information: the former identify the values, while the latter couple them with score directions. Adding second-order observations alone cannot resolve the joint sign ambiguity.
- The two spectral gaps serve different purposes: the commutation operator gap protects the estimated matrix space, while the selected commuting matrix's gap protects the estimated projectors. This distinction explains why a noisy run can certify a count without certifying projectors.

## Limitations & Future Work

- Invertibility is sufficient for the main algorithmic theorem, not necessary in every dimension. Section 3.3 shows that two-dimensional heads require full rank, whereas higher-dimensional heads can use the value direction to complete the score range. At most one one-dimensional head in the entire model may have zero score for the same commutant characterization to hold.
- The guarantees depend on chosen two-token inputs and full affine second-order observations, or on scalar readings with usable noise and derivative budgets. Passive identification remains unsolved, and polynomial arithmetic complexity in an exact-real spectral model is not a finite-precision cost estimate.
- The larger simulations use known generating factors for matrix–vector products. The timings exclude acquiring dense Hessians from a real layer. Measuring derivative acquisition separately and locating the regime where near-orthogonal support retains a useful spectral gap are natural next steps.

## Related Work & Insights

- **vs Bhattamishra et al. (2026)**: The prior work derives the two-token Hessian relation and proposes simultaneous block diagonalization. This paper proves when the joint commutant separates heads exactly and establishes exact recovery with an unknown head count.
- **vs Kim and Kim (2026)**: That work groups general heads by equal score matrices into a canonical representation and uses rational interpolation with a known canonical head count. This paper trades stronger orthogonal support assumptions for length-two queries and recovery with an unknown count. Their observation types differ, so the call totals are not directly comparable.

## Rating

- Novelty: 4/5 — Beyond the existing Hessian identity, the commutant characterization resolves when the blocks are uniquely identifiable.
- Experimental Thoroughness: 4/5 — The evaluation covers synthetic and trained layers and noisy certification, but not the cost of obtaining dense second-order observations from a real layer.
- Writing Quality: 4/5 — The mathematical conditions, algorithm, and numerical evaluation are distinct; reproduction requires separating experiments aided by ground truth from those using only observations.
- Value: 4/5 — The results give explicit identifiability and conditioning analyses for restricted attention layers, without directly extending to standard overlapping heads.
