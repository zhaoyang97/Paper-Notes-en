---
title: >-
  [Paper Note] The Geometry of Logic: Stratification Induces Semantic Structure and Robust Reasoning
description: >-
  [ICLR 2027][Interpretability][Geometric Stratification] Proposes STRAT to partition Transformer residual streams into orthogonal Data and Type subspaces, eliminating Data-Control Interference for 35x lower OOD arithmetic error from 10 examples and +26.00 pp accuracy across 11 logic datasets.
tags:
  - ICLR 2027
  - Interpretability
  - Geometric Stratification
  - Mechanistic Interpretability
  - Symbolic Reasoning
date: 2026-12-19
content_hash: 91db129d62195aa9
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/interpretability/the_geometry_of_logic_stratification_induces_semantic_structure_and_robust_reaso/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/interpretability/the_geometry_of_logic_stratification_induces_semantic_structure_and_robust_reaso/) for clean math rendering, diagrams, and cross-venue search.

# The Geometry of Logic: Stratification Induces Semantic Structure and Robust Reasoning

**Conference**: ICLR 2027  
**arXiv**: [2609.32927](https://arxiv.org/abs/2609.32927)  
**OpenReview**: [https://openreview.net/forum?id=kNE7WNxuZK](https://openreview.net/forum?id=kNE7WNxuZK)  
**Area**: Interpretability  
**Keywords**: Geometric Stratification, Data-Control Disentanglement, Mechanistic Interpretability, Topological Locking, Symbolic Reasoning  
**Web**: [https://en.papernotes.org/ICLR2027/interpretability/the_geometry_of_logic_stratification_induces_semantic_structure_and_robust_reaso/](https://en.papernotes.org/ICLR2027/interpretability/the_geometry_of_logic_stratification_induces_semantic_structure_and_robust_reaso/)  

## TL;DR
This paper introduces STRAT, an architecture that explicitly partitions the Transformer residual stream into mutually orthogonal Data and Type subspaces to eliminate Data-Control Interference, achieving a 35x reduction in median OOD arithmetic error from just 10 training examples and a +26.00 percentage-point mean accuracy gain over standard Transformers across 11 logic datasets.

## Background & Motivation
Transformer models exhibit striking fluency on symbolic tasks such as code generation and arithmetic, yet it remains unresolved whether they execute genuine algorithmic reasoning or merely approximate logic through massive statistical correlations. Mechanistic interpretability has shown that Transformers can sometimes undergo grokking—transitioning from memorization to discrete circuits such as Induction Heads or internal world models—and the Linear Representation Hypothesis attributes this to concepts occupying orthogonal directions in activation space. In standard Transformers, however, this geometric separation must be carved out against the gradient noise of high-variance numerical data, which may explain why emergent reasoning typically requires enormous datasets and abrupt phase transitions.

The authors first prove by hand-constructing weights that a single 6-dimensional Transformer block can in principle instantiate a zero-error "Geometric ALU": numerical payloads and discrete boolean flags occupy orthogonal dimensions, ALiBi relative attention binds each operand to its nearest operator, and a Sigmoid-gated FFN executes a "Cut-and-Paste" subtraction by moving subtracted values to an accumulator register. Yet when the authors run an exhaustive ablation across 12 standard deep-learning interventions—covering input scaling, LayerNorm, curriculum learning, frozen oracle attention, frozen ideal logic, orthogonality regularization, signal boosting, and bias initialization—totaling 600 training runs on signed summation, not a single model discovers the geometric solution from scratch. The failure is not caused by insufficient scale or optimization noise, but by a structural pathology of unityped vector spaces dubbed **Data-Control Interference**: high-variance numerical payloads drown out low-variance boolean control flags, forcing every baseline into one of three topological traps—the Linear Trap ($y \approx x$ shortcutting), the Gradient Wall (saturated gates blocking upstream routing gradients), or the Open Gate Trap (gates collapsing into linear pass-throughs).

Because conflating values and control signals in a single vector space makes simplicity bias structurally inevitable, the authors take a constructive turn: make geometric stratification an architectural primitive rather than waiting for scale to induce it. **Core idea: introduce STRAT (STratified Registers And Types), which physically separates the residual stream into orthogonal Data (Value) and Type (Control) subspaces—restricting attention exclusively to Type and driving a topology-aware GLU gate solely from Type to modulate Data—thereby deleting linear interpolation shortcuts from the hypothesis space and creating a noise-free "Gradient Highway" that locks into generalizable logic from tiny datasets.**

## Method

### Overall Architecture
STRAT partitions the residual stream $\mathbb{R}^{d_{model}}$ into two non-mixing orthogonal strata: a Value/Data Stratum ($V$) holding mutable numerical payloads or registers, and a Type Stratum ($T$) holding discrete roles and control signals. At the input, a hybrid embedding injects raw numerical values directly into $V$ and discrete operator or structural encodings into $T$. Each STRAT block then executes two decoupled phases: Disentangled Control Attention updates only $T$ by routing type signals across neighboring tokens while leaving $V$ untouched, and a Topology-Aware GLU Router reads only the updated $T$ to gate linear transformations applied solely to $V$. Finally, a task-specific readout—global sum pooling for arithmetic, or classification-token / per-cell Data decoding for logic benchmarks—produces the output.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Sequence<br/>Numbers & Discrete Tokens"] --> B["Hybrid Stratified Embedding<br/>Data for Values / Type for Control"]
    B --> C["Disentangled Control Attention<br/>Route & Update Type Subspace Only"]
    C --> D["Topology-Aware GLU Router<br/>Type Gates / Data Transforms"]
    D --> E["Task Readout<br/>Global Sum or Data Decoding"]
```

### Key Designs

**1. Hybrid Stratified Embedding: Severing value-control mixing at the input**

Standard Transformers project every token into a single dense space, irreversibly entangling numerical magnitudes with discrete control flags from the very first layer. STRAT instead assigns disjoint coordinate subsets to the Data and Type strata right at the input. In the core arithmetic setting (STRAT-Lite), raw scalar magnitudes of numerical literals are injected via a fixed identity mapping into a reserved Value dimension (such as $D_0$) so the model perceives exact quantities without embedding distortion, while downstream transformations on $V$ remain fully learnable. Operators and structural roles live exclusively in the Type dimensions ($D_1 \dots D_4$). On broader benchmarks such as Sudoku, SAT, and board games, immutable structural constraints (cell coordinates, given clues, clause delimiters) are placed in Type, while mutable registers and scratchpad channels reside in Data.

STRAT supports both fixed oracle Type encodings and randomly initialized Latent Types ($\mathcal{N}(0, 0.02)$). Remarkably, under random initialization without any semantic labels, gradient descent autonomously organizes the Type subspace into clean logical geometry: in signed arithmetic, Plus and Minus converge to antipodal vectors ($v_+ \approx -v_-$) to maximize the GLU decision margin, while in a 15-item Selective Summation ("Grocery List") task, two distinct distractor categories collapse onto a shared null-space manifold (centroid distance $< 0.01$), achieving 99.6% OOD accuracy.

**2. Disentangled Control Attention: Creating a noise-free Gradient Highway**

In a unityped space, even granting a standard Transformer perfect frozen attention (Config Bfa) fails out of distribution because high-magnitude payloads overwhelm weak routing updates and distort downstream gate gradients. STRAT restricts self-attention strictly to the Type Stratum: queries, keys, and values are computed solely from $x_T$, combined with ALiBi linear distance decay ($B_{i,j} = -\lambda |i-j|$) so operands preferentially bind to their nearest governing operator. The attention residual updates only $x_T$, leaving $x_V$ completely invariant during this phase:

$$A = \text{Softmax}\left(\frac{Q(x_T)K(x_T)^\top}{\sqrt{d_{type}}} + \text{ALiBi}\right), \quad x_T^{(l)} \leftarrow x_T^{(l)} + A \cdot V(x_T)$$

This structural barrier eliminates Data-Control Interference and establishes a protected "Gradient Highway." Because attention gradients depend exclusively on low-variance Type embeddings, routing decisions are mathematically Value-Invariant: scaling test inputs by 50x (from $[0, 100]$ to $[2000, 5000]$) cannot perturb attention patterns or accidentally trigger control pathways.

**3. Topology-Aware GLU Router: Enforcing relational parametricity via gated interference**

Once operands have acquired their neighbor's operator type, the network must conditionally transform the numerical payload. STRAT replaces the standard FFN with a Topology-Aware GLU whose two branches observe disjoint strata: the Sigmoid gate reads only the updated Type state to compute a soft boolean switch in $(0, 1)$, while the value branch reads only the Data state to compute the payload update, which is then added residually back into $V$:

$$g = \sigma(W_{gate}x_T + b_{gate}), \quad v' = W_{val}x_V, \quad x_V^{(l+1)} \leftarrow x_V^{(l)} + g \odot v'$$

Crucially, STRAT-Lite omits shared LayerNorm (and deeper multi-task STRAT models apply separate LayerNorm modules to Type and Data) so high-variance numerical values cannot suppress low-variance Type signals through coupled variance normalization. Because $W_{gate}$ cannot inspect $x_V$, linear curve-fitting ($y \approx Wx+b$) is removed from the hypothesis space, leaving additive destructive interference ("Cut-and-Paste") as the only viable path to zero loss. Forensic inspection of 50 converged seeds reveals two symmetric topological attractors governed by readout sign initialization: a Standard Attractor (add by default, open gate on Minus to cancel $D_0$ and paste a negative copy into $D_5$) and a Mirror Attractor (subtract by default, invert the Plus flag inside attention $W_V$ to trigger a double-negative cancellation).

### A Worked Example
Tracing the arithmetic expression `12 + 3 - 5` through STRAT-Lite in the Standard Attractor:
1. **Stratified Input**: Numeric tokens `12`, `3`, and `5` receive their scalar values in Data channel $D_0$ and set `Is_Num=1` in Type; operators `+` and `-` have zero in $D_0$ and activate `Is_Add`, `Is_Sub`, and `Is_Op` in Type.
2. **Control Routing**: Disentangled Control Attention with ALiBi binds each operand to its nearest preceding operator. Token `3` fetches the `+` flag into its Type stream and token `5` fetches the `-` flag, while all $D_0$ payloads remain untouched.
3. **Gated Execution & Readout**: In the GLU Router, the gate reads only Type. Tokens `12` and `3` keep their gates closed ($g \approx 0$), preserving `12` and `3` in $D_0$. Token `5` satisfies the subtraction condition and opens its gate ($g \approx 1$), writing $-1.01 \times 5$ back into $D_0$ (canceling/cutting it to $\approx 0$) and pasting $-0.85 \times 5$ into scratchpad $D_5$. Global sum readout then computes $y \approx 1.00 \sum D_0 + 1.18 \sum D_5 \approx 12 + 3 - 5 = 10$.

### Loss & Training
Arithmetic experiments optimize MSE loss; in the extreme-sample "Topological Locking" sweep, models train on just $N=10$ sequences ($x \in [0, 100]$) for 2,000 full-batch epochs into a hyper-overfitting regime (training MSE $\approx 0$) before OOD evaluation on $x \in [2000, 5000]$. Across the 11 diverse logic datasets, STRAT and the Transformer baseline share identical 10 base examples (plus identical label-preserving augmentations where used), depth, head count, FFN hidden widths, optimizer (Adam/AdamW at learning rate $10^{-3}$ or $10^{-2}$), gradient clipping (norm 1.0), and final-checkpoint evaluation across 10 paired seeds (41–50). STRAT uses strictly fewer trainable parameters than the matched Transformer on all 11 datasets (e.g., 396,335 vs. 805,349 on Sudoku; 1,648 vs. 5,310 on SATBench).

## Key Experimental Results

### Main Results
Evaluated across 11 datasets spanning 10 symbolic and tabular reasoning tasks (trained from only 10 base examples per dataset; mean ± SEM over 10 seeds), STRAT outperforms the matched Transformer on every ID and OOD benchmark while dropping only 2.39 percentage points under distribution shift (versus 11.75 pp for the Transformer):

| Dataset | Metric | STRAT (ID / OOD) | Transformer (ID / OOD) | Gain ($\Delta$ ID / $\Delta$ OOD) |
|---------|--------|------------------|------------------------|-----------------------------------|
| SATNet Sudoku | Exact-Board Acc (%) | **86.58 ± 1.08** / **83.80 ± 1.30** | 27.92 ± 4.97 / 10.18 ± 2.36 | +58.66 / +73.62 |
| SATBench | Acc (%) | **92.33 ± 1.36** / **90.50 ± 2.15** | 65.64 ± 5.38 / 64.48 ± 5.40 | +26.69 / +26.02 |
| SATLIB | Acc (%) | **99.98 ± 0.02** / **99.96 ± 0.04** | 62.67 ± 5.58 / 56.18 ± 4.91 | +37.31 / +43.78 |
| Tic-Tac-Toe Endgame | Acc (%) | **98.19 ± 0.00** / **94.64 ± 0.00** | 80.91 ± 2.53 / 60.49 ± 5.47 | +17.28 / +34.15 |
| Game of Life | Exact-Board Acc (%) | **88.71 ± 2.72** / **79.26 ± 12.99** | 80.54 ± 2.64 / 69.08 ± 12.89 | +8.16 / +10.18 |
| PMLB Parity5 | Acc (%) | **96.94 ± 0.06** / **97.12 ± 0.25** | 84.56 ± 2.48 / 44.81 ± 10.13 | +12.38 / +52.31 |
| PMLB M-of-N | Acc (%) | **100.00 ± 0.00** / **100.00 ± 0.00** | 86.65 ± 4.14 / 78.23 ± 5.24 | +13.35 / +21.77 |
| PMLB MONK-2 | Acc (%) | **90.86 ± 3.04** / **90.92 ± 3.07** | 62.01 ± 5.13 / 61.99 ± 5.22 | +28.84 / +28.93 |
| PMLB LED24 | Acc (%) | **100.00 ± 0.00** / **100.00 ± 0.00** | 56.01 ± 2.14 / 45.76 ± 6.06 | +43.99 / +54.24 |
| PMLB ThreeOf9 | Acc (%) | **80.18 ± 0.57** / **73.12 ± 0.88** | 59.30 ± 2.17 / 51.18 ± 5.03 | +20.88 / +21.94 |
| SPECT Heart | Acc (%) | **94.91 ± 1.05** / **93.05 ± 0.15** | 76.50 ± 2.63 / 71.04 ± 1.35 | +18.40 / +22.01 |
| **11-Dataset Average** | **Mean Acc (%)** | **93.51** / **91.13** (-2.39) | 67.52 / 55.77 (-11.75) | **+26.00** / **+35.36** |

### Ablation Study
In the $N=10$ arithmetic Topological Locking sweep (400 random seeds per model), STRAT is handicapped with randomly initialized latent types while Baseline (Config A) receives explicit oracle one-hot types; specialized arithmetic baselines NAC and NALU are also compared under the same budget:

| Config | OOD MAE (P10 / P25 / Median) | Strict Acc (MAE < 20) | Logic Acc (MAE < 100) | Note |
|--------|------------------------------|-----------------------|-----------------------|------|
| Baseline (Config A) | 5,072 / 6,268 / 9,046 | 0% | 0% | 100% trapped in linear interpolation |
| LSTM-controlled NAC | 4,120 / 5,083 / 5,819 | 0% | 0.25% | Fails to extrapolate from $N=10$ |
| LSTM-controlled NALU | 4,973 / 5,327 / 5,770 | 0% | 0% | >22x higher median OOD error than STRAT |
| STRAT Flat (2D/1H) | 33 / 80 / 293 | 5% | 31% | Planar 2D Type subspace still locks reliably |
| STRAT Flat MH (2D/2H) | 38 / 97 / 314 | 2% | 27% | Second head offers no gain at 2D bottleneck |
| STRAT Compact (3D/1H) | 34 / 77 / 266 | 3% | 31% | 3D orthogonal simplex matches 4D stability |
| STRAT Std (4D/1H) | **33** / **77** / **258** | 4% | **31%** | 35x lower median OOD MAE than Transformer |

### Key Findings
- **"Dishonest successes" expose Magnitude Leaks**: In the 12-configuration failure taxonomy, Config Bfa (frozen oracle attention: ID MAE 6.2, OOD 11,817) and Config Cb (manually balanced operating point: ID MAE 1.8, OOD 11,916) appear to solve training yet explode OOD. Without stratification, dense layers still exploit value magnitude as a proxy for control boundaries.
- **Soft regularization cannot replace hard stratification**: Penalizing value-to-gate weights via $\lambda \sum (W_{gate}[:, D_0])^2$ (Config Bortho, OOD median 9,750) or combining it with signal boosting (Config Cc, OOD median 5,611) fails to prevent shortcutting. Physical architectural disconnection is required.
- **Minimal orthogonal dimensionality suffices**: Compressing the Type Stratum from 4D down to 2D preserves the 31% logic-locking rate and P10 OOD MAE of 33. The elevated median (258) stems from occasional 10-example draws lacking operator diversity rather than an architectural ceiling.
- **Near-SOTA performance from 10 base examples**: On the five datasets retaining original prediction targets, STRAT matches or approaches full-dataset SOTA using 10 base examples with rule-preserving augmentations—matching 100.00% ID/OOD accuracy on PMLB M-of-N with under 9% of the training data and reaching 86.58% exact-board accuracy on SATNet Sudoku with 0.1% of the base puzzles.

## Highlights & Insights
- **Programming-language-theory diagnosis of neural reasoning**: Framing standard Transformer failures as Data-Control Interference in a unityped space—and STRAT as enforcing Relational Parametricity—offers a crisp theoretical lens. It explains why standard fixes like LayerNorm, scaling, and curricula all fail to eliminate simplicity bias.
- **Reframing sample efficiency as a topological property**: Rather than waiting for massive data to trigger grokking, STRAT shows that deleting shortcut solutions from the hypothesis space forces gradient descent into the exact logical minimum from just 10 examples.
- **Emergent semantic structure from information bottlenecks**: Shielding the Type subspace from numerical noise turns it into a "pressure vessel" that spontaneously induces antipodal operator geometry and distractor null-space collapse. This directly suggests hybrid System 1 / System 2 architectures where perceptual front-ends feed symbolic types into value-invariant STRAT reasoning blocks.

## Limitations & Future Work
- **The "Sigmoid Tax" of analog gating**: Even when STRAT locks onto the right logic, soft Sigmoid saturation leaves residual numerical error (MAE $\approx 25$–$33$ on OOD arithmetic). Annealing gates toward hard Heaviside step functions late in training is needed to crystallize zero-error discrete circuits.
- **Reliance on hand-specified Type/Data partitions on complex tasks**: While latent type discovery is demonstrated on arithmetic and selective summation, all 11 benchmarks in Section 7 supply predefined task-specific Type/Data encodings (and rule-preserving symmetry augmentations on several tasks). Discovering Data-Type partitions automatically in unstructured domains like natural language remains open.
- **Small-scale symbolic scope**: Experiments are confined to compact models (1.6k–396k parameters) on formal logic, arithmetic, and tabular rules. Testing whether frontier LLMs contain implicit stratified strata—or benefit from explicit STRAT layers at scale—is left for future work.

## Related Work & Insights
- **vs Grokking & Relative Positional Encodings (Power et al., 2022; Shaw et al., 2018; Ruoss et al., 2023)**: Prior work often attributes arithmetic OOD failure to positional encoding limits or slow grokking dynamics; this paper demonstrates that even with ALiBi and oracle routing, unityped spaces still fail due to Data-Control Interference, offering a direct architectural remedy.
- **vs NALU / NAC (Trask et al., 2018; Madsen & Johansen, 2020)**: NALU and NAC pursue value-invariant arithmetic through specialized arithmetic cells, whereas STRAT achieves relational parametricity using standard attention and GLU primitives while cutting median OOD MAE by over 22x compared to LSTM-controlled NAC/NALU at $N=10$.
- **vs Mechanistic Interpretability & Copy-Suppression Heads (Elhage et al., 2022; McDougall et al., 2023)**: Copy-Suppression Heads in GPT-2 suppress naive copying by routing negative updates; STRAT's learned "Cut-and-Paste" attractors suggest such destructive interference is a fundamental geometric primitive for algorithmic manipulation in residual streams.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Brings type theory and relational parametricity into Transformer residual-stream design with an unusually clean mechanistic diagnosis.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Thorough 12-config failure taxonomy, 400-seed locking sweeps, and 11 diverse benchmarks, though complex tasks still rely on predefined Type/Data encodings and small-scale models.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally structured narrative moving smoothly from existence proof and failure forensics to architecture, weight inspection, and multi-task evaluation.
- Value: ⭐⭐⭐⭐☆ Provides a compelling, reusable architectural prior for data-efficient, value-invariant symbolic reasoning and mechanistic interpretability research.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] The Geometry of Reasoning: Flowing Logics in Representation Space](../../ICLR2026/interpretability/the_geometry_of_reasoning_flowing_logics_in_representation_space.md)
- [\[ICLR 2026\] Interpretable 3D Neural Object Volumes for Robust Conceptual Reasoning](../../ICLR2026/interpretability/interpretable_3d_neural_object_volumes_for_robust_conceptual_reasoning.md)
- [\[ACL 2025\] Towards Explainable Temporal Reasoning in Large Language Models: A Structure-Aware Generative Framework](../../ACL2025/interpretability/towards_explainable_temporal_reasoning_in_large_language_models_a_structure-awar.md)
- [\[CVPR 2026\] VIRO: Robust and Efficient Neuro-Symbolic Reasoning with Verification for Referring Expression Comprehension](../../CVPR2026/interpretability/viro_robust_and_efficient_neuro-symbolic_reasoning_with_verification_for_referri.md)
- [\[ICLR 2027\] Bilinear autoencoders find interpretable manifolds](bilinear_autoencoders_find_interpretable_manifolds.md)

</div>

<!-- RELATED:END -->
