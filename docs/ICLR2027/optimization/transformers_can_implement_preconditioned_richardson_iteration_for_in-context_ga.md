---
title: >-
  [Paper Note] Transformers Can Implement Preconditioned Richardson Iteration for In-Context Gaussian Kernel Regression
description: >-
  [ICLR 2027][Optimization & Theory][In-Context Learning] Explicitly constructs a standard softmax-attention + ReLU MLP transformer implementing inexact row-sum preconditioned Richardson iteration for Gaussian KRR with O(log(1/epsilon)) depth and O(sqrt(N/epsilon)) width, backed by layerwise GPT-2 probing diagnostics.
tags:
  - ICLR 2027
  - Optimization & Theory
  - In-Context Learning
  - Kernel Ridge Regression
  - Preconditioned Richardson Iteration
date: 2026-12-19
content_hash: b15427eeaaa24294
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/optimization/transformers_can_implement_preconditioned_richardson_iteration_for_in-context_ga/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/optimization/transformers_can_implement_preconditioned_richardson_iteration_for_in-context_ga/) for clean math rendering, diagrams, and cross-venue search.

# Transformers Can Implement Preconditioned Richardson Iteration for In-Context Gaussian Kernel Regression

**Conference**: ICLR 2027  
**arXiv**: [2605.08475](https://arxiv.org/abs/2605.08475)  
**OpenReview**: [https://openreview.net/forum?id=q8pW2J584L](https://openreview.net/forum?id=q8pW2J584L)  
**Area**: Optimization & Theory  
**Keywords**: in-context learning, Gaussian kernel ridge regression, preconditioned Richardson iteration, softmax attention, ReLU spline approximation  
**Web**: [https://en.papernotes.org/ICLR2027/optimization/transformers_can_implement_preconditioned_richardson_iteration_for_in-context_ga/](https://en.papernotes.org/ICLR2027/optimization/transformers_can_implement_preconditioned_richardson_iteration_for_in-context_ga/)  

## TL;DR
This paper explicitly constructs a standard single-head softmax-attention transformer with ReLU MLPs whose forward pass approximately executes row-sum preconditioned Richardson iteration on the dual Gaussian kernel linear system with $\mathcal{O}(\log(1/\epsilon))$ depth and $\mathcal{O}(\sqrt{N/\epsilon})$ MLP width, and empirically demonstrates via layerwise probing that GPT-2-style transformers pretrained on Gaussian-process regression progressively align with the exact Gaussian KRR estimator across depth.

## Background & Motivation
In-context learning (ICL) enables a pretrained transformer to infer predictions for a new query from prompt examples in a single forward pass without updating its weights. For linear regression and related linear tasks, mechanistic theory has already established clean algorithmic interpretations, showing that transformer layers can realize gradient descent, preconditioned gradient descent, and Newton-type iterations. For nonlinear ICL, however, the underlying computational mechanism remains far less settled. Kernel ridge regression (KRR) provides an ideal nonlinear testbed: it is nonlinear in the inputs yet mathematically explicit, and on Gaussian process (GP) regression tasks its solution coincides exactly with the Bayes posterior mean.

Existing theoretical analyses of nonlinear ICL largely operate in the primal reproducing kernel Hilbert space (RKHS), casting attention as kernel or functional gradient descent. Yet strict convergence guarantees in that line typically require replacing standard softmax with kernelized (unnormalized) attention; when standard softmax is retained, it corresponds to kernel gradient descent with a context-adaptive learning rate, leaving open whether an unmodified softmax-attention transformer with ReLU MLPs can implement a convergent KRR solver with end-to-end prediction-error guarantees without directly exposing the softmax denominator. Meanwhile, it also remains unclear empirically how closely standard GPT-style transformers trained from scratch align with exact Gaussian KRR layer by layer.

Rather than descending a primal RKHS objective, this paper reformulates the mechanism question around solving the dual kernel linear system $({\bm{K}}+\lambda{\bm{I}}){\bm{w}}={\bm{y}}$. The authors observe that when raw attention logits equal $-\|{\bm{x}}_i-{\bm{x}}_j\|^2/(2v^2)$, softmax normalization directly outputs the row-normalized kernel matrix ${\bm{D}}^{-1}{\bm{K}}$ with ${\bm{D}}=\mathrm{diag}({\bm{K}}\mathbf{1})$, which acts naturally as a row-sum preconditioner for the dual system. **Core idea: pair standard softmax attention for cross-token row-normalized kernel multiplications with a dummy token and single-hidden-layer ReLU spline MLPs for intra-token scalar arithmetic, thereby realizing inexact row-sum preconditioned Richardson iteration for Gaussian KRR end to end inside an unmodified transformer forward pass.**

## Method

### Overall Architecture
Given $N$ context examples $\{({\bm{x}}_i, y_i)\}_{i=1}^N$, a test query ${\bm{x}}_{N+1}$, and a prepended dummy token ${\bm{x}}_0=\mathbf{0}$, the input matrix ${\bm{Z}}\in\mathbb{R}^{(d+11)\times(N+2)}$ stores each token's input vector, label, dual-weight iterate $w_i$, squared norm $\|{\bm{x}}_i\|^2$, five scratchpad slots, structural indicators $s_i, t_i$ for the dummy and test tokens, and a constant $1$. The constructed single-head transformer stacks $2L+5$ standard blocks across three sequential phases—read-in, iteration, and read-out: it first recovers approximations of the row-sum preconditioner and data term, next runs $L$ steps of inexact preconditioned Richardson updates to approximate the exact dual coefficients ${\bm{w}}^*$, and finally removes the softmax normalization factor at the test token to output an $\epsilon$-accurate approximation to $\sum_{i=1}^N w_i^*\mathcal{K}({\bm{x}}_i,{\bm{x}}_{N+1})$.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Sequence Z<br/>dummy token + N samples + query token"] --> B["Dual System & Row-Sum Preconditioning<br/>3 read-in blocks: recover D⁻¹ and ηD⁻¹y via dummy token"]
    B --> C["Iterative Solver Phase<br/>2L blocks: softmax computes -D⁻¹Kw, MLP updates w"]
    C --> D["1D ReLU Spline Scalar Approximation<br/>MLPs approximate x/(1-x), x², 1/x via adaptive splines"]
    D --> E["Read-Out & Denormalization<br/>2 read-out blocks: recover unnormalized kernel prediction"]
    E --> F["Query Prediction readout(TF(Z))<br/>end-to-end ε-error bound"]
```

### Key Designs

**1. Dual System & Row-Sum Preconditioning: Turning Softmax Normalization into a Preconditioner**

In primal RKHS analyses, the row-sum denominator of softmax attention is a nuisance that induces context-dependent step sizes, while exposing the denominator for exact division breaks the standard transformer block. By switching to the dual linear system $({\bm{K}}+\lambda{\bm{I}}){\bm{w}}={\bm{y}}$ (with $\lambda=\lambda_0 N$) and left-multiplying by ${\bm{D}}^{-1}=\mathrm{diag}({\bm{K}}\mathbf{1})^{-1}$, the paper obtains the row-sum preconditioned Richardson iteration:

$${\bm{w}}^{(\ell+1)}={\bm{w}}^{(\ell)}+\eta\bigl({\bm{D}}^{-1}{\bm{y}}-{\bm{D}}^{-1}({\bm{K}}+\lambda{\bm{I}}){\bm{w}}^{(\ell)}\bigr)$$

Under this dual formulation, softmax normalization is no longer an obstacle; it directly produces the cross-token operator ${\bm{D}}^{-1}{\bm{K}}$. Moreover, compared with plain Richardson iteration whose stability threshold $2/\mathrm{eig}_{\max}({\bm{S}})$ shrinks markedly as prompt length $N$ grows, row-sum preconditioning keeps the admissible step-size threshold nearly constant across $N$, allowing a single fixed step size $\eta$ to work across context lengths.

To extract the diagonal entries ${\bm{D}}_{ii}^{-1}$ without altering softmax, the first read-in block exploits the prepended dummy token ${\bm{x}}_0=\mathbf{0}$ ($s_0=1$): queries and keys are projected so that sample-sample inner products equal $-\|{\bm{x}}_i-{\bm{x}}_j\|^2/(2v^2)$ while any inner product involving the dummy token equals $0$, and only the dummy token carries a non-zero value vector. Standard softmax then outputs $k_i = 1/(1+\sum_{j'=1}^N \mathcal{K}({\bm{x}}_i,{\bm{x}}_{j'}))$ exactly. Its accompanying MLP approximates the 1D map $x/(1-x)$ to obtain $\alpha_i \approx {\bm{D}}_{ii}^{-1}$, followed by two MLP-only blocks that zero out the test slot $\alpha_{N+1}$ and approximate the fixed data term $\beta_i \approx \eta y_i \alpha_i$.

**2. Iterative Solver Phase: Functional Decomposition of Attention and MLP in Inexact Richardson Updates**

Each Richardson step combines a cross-token kernel contraction with tokenwise scalar arithmetic. The construction realizes one iteration with a pair of standard blocks that cleanly separate these roles: the first block's single-head softmax attention masks out both the dummy and test tokens and sets values to $-w_j$, computing $p_i = -{\bm{D}}_{ii}^{-1}\sum_{j=1}^N \mathcal{K}({\bm{x}}_i,{\bm{x}}_j)w_j$ exactly, while its MLP zeroes out $p_{N+1}$ so the test token never drifts from zero weight.

The second (MLP-only) block performs the remaining local update at every training token: it expresses the product $w_i\alpha_i$ via the polarization identity $uv=\frac{1}{4}[(u+v)^2-(u-v)^2]$, combines the cached $\beta_i$ and fresh $p_i$ through the residual connection to update $w_i \leftarrow w_i + \Delta w_i$, and resets the $p_i$ scratchpad slot to zero for the next iteration. Because the ReLU MLPs introduce small approximation errors, the network executes an inexact preconditioned Richardson iteration. Using Weyl's inequality on the symmetrized error-propagation matrix ${\bm{A}}$, the authors prove that for any step size $0 < \eta < (\lambda_0\epsilon_{\mathrm{flip}} + 1 + \lambda_0/\kappa_{\min})^{-1}$, $\|{\bm{A}}\|_{2\to 2} \le 1 - \eta\lambda_0(1-\epsilon_{\mathrm{flip}}) < 1$ and all iterates remain uniformly bounded ($\|{\bm{w}}^{(\ell)}\|_\infty \le B_w$), so $L=\mathcal{O}(\log(1/\epsilon))$ iterations ($2L$ blocks) suffice to drive the iteration error below $\epsilon$.

**3. 1D ReLU Spline Scalar Approximation: Tightening MLP Width to $\mathcal{O}(\sqrt{N/\epsilon})$**

Prior ICL constructions often invoke dimension-free single-layer ReLU approximation theorems, which are non-constructive and require width $\mathcal{O}(\log(1/\epsilon)/\epsilon^2)$ for accuracy $\epsilon$. Here, the authors observe that all MLPs in the solver only need to approximate three specific smooth 1D scalar functions on bounded intervals: $x/(1-x)$ (recovering ${\bm{D}}_{ii}^{-1}$ in read-in), $x^2$ (implementing multiplications $y_i\alpha_i$, $w_i\alpha_i$, and the final product), and $1/x$ (denormalization in read-out).

By representing continuous piecewise-linear splines on adaptive grids (chosen via de Boor's equidistribution principle) directly as single-hidden-layer ReLU networks, the construction explicitly specifies every weight and tightens the width per 1D approximation from $\mathcal{O}(\epsilon^{-2})$ to $\mathcal{O}(\epsilon^{-1/2})$. Accounting for the interval bounds and error tolerances across all blocks yields an overall maximum MLP width of $W=\mathcal{O}(\sqrt{N/\epsilon}/(\lambda_0^{3/2}\kappa_{\min}))$. When the KRR regularization parameter $\lambda=\sigma^2$ is held fixed as $N$ grows (so $\lambda_0=\lambda/N$), the sufficient depth and width scale as $L=\mathcal{O}(N\log(N/\tilde{\epsilon}))$ and $W=\mathcal{O}(N^{11/4}/\sqrt{\tilde{\epsilon}})$, qualitatively matching the empirical finding that longer prompts require deeper layers.

**4. Read-Out & Denormalization: Recovering Unnormalized Kernel Predictions from Softmax**

After $L$ iterations, the training tokens hold dual coefficients ${\bm{w}}^{(L)}$ close to ${\bm{w}}^*$, yet applying softmax attention at the test token ${\bm{x}}_{N+1}$ inevitably scales the kernel sum by its normalization denominator. By masking only the dummy token (leaving the test token unmasked so its self-kernel contributes $1$ to the denominator), the first read-out block's attention layer computes $\widehat{p}_{N+1}=k_{N+1}\sum_{j=1}^N \mathcal{K}({\bm{x}}_{N+1},{\bm{x}}_j)w_j^{(L)}$, where $k_{N+1}=1/(1+\sum_{j'=1}^N \mathcal{K}({\bm{x}}_{N+1},{\bm{x}}_{j'}))$ was already cached during read-in.

The same block's MLP approximates $1/x$ to produce $\widehat{k}_{N+1}\approx 1/k_{N+1}$, and a final MLP-only block approximates the product $\widehat{k}_{N+1}\widehat{p}_{N+1}$ via squared differences of $\widehat{k}_{N+1}/N \pm \widehat{p}_{N+1}$ and writes the result into the test token's label coordinate. Combining the contractive iteration error with the spline approximation errors establishes the end-to-end guarantee $|\mathrm{readout}(\mathrm{TF}({\bm{Z}})) - \sum_{i=1}^N w_i^*\mathcal{K}({\bm{x}}_i,{\bm{x}}_{N+1})| \le C_{\mathrm{sys}}\epsilon$, where $C_{\mathrm{sys}}$ is independent of prompt length $N$.

### Loss & Training
In the empirical study, standard GPT-2-style decoder-only transformers (12 layers, 8 heads, $d_{\mathrm{model}}=256$, $d_{\mathrm{ff}}=1024$, Pre-LN, GELU, causal mask, learned absolute positional embeddings) are pretrained from scratch rather than initialized from the theoretical weights. Training tasks are dynamically sampled from a zero-mean Gaussian process $f\sim\mathrm{GP}(0,\mathcal{K})$ with Gaussian kernel bandwidth $v=1$, input dimension $d=5$, maximum context length $N=40$, and observation noise $\sigma_{\mathrm{train}}=0.05$ across three input distributions: Uniform $\mathrm{Unif}([-1,1]^d)$, Gaussian $\mathcal{N}(0,0.6^2{\bm{I}}_d)$, and Spherical $\mathrm{Unif}(\mathbb{S}^{d-1})$. Models are trained for 500,000 steps with AdamW (initial learning rate $10^{-4}$ cosine-annealed to $10^{-5}$, weight decay $10^{-4}$, batch size 64) minimizing causal noisy-label MSE under a context-length curriculum ($n_{\mathrm{start}}=11$, increasing by $\Delta n=2$ every $2{,}000$ steps up to $N=40$). For layerwise diagnostics, the backbone is frozen and a separate linear probe is trained per layer for 500,000 steps.

## Key Experimental Results

### Main Results
The paper reports its empirical findings primarily through layerwise curves averaged over 5 evaluation seeds (256 fresh GP sequences per seed) without summary numerical tables. The table below consolidates the main theoretical scaling bounds and the primary empirical comparisons (layerwise prediction MSE, induced-weight cosine similarity $\mathrm{SimW}$, and comparisons against five classical KRR solvers):

| Evaluation Axis / Method | Setting or Scaling Bound | Key Observations & Conclusions |
|---|---|---|
| Constructed Transformer (fixed $\lambda_0$) | Depth $2L+5$, $L=\mathcal{O}(\log(1/\epsilon)/\lambda_0)$; Width $W=\mathcal{O}(\sqrt{N/\epsilon}/(\lambda_0^{3/2}\kappa_{\min}))$ | End-to-end prediction error $\le C_{\mathrm{sys}}\epsilon$, with $C_{\mathrm{sys}}$ independent of prompt length $N$ |
| Constructed Transformer (fixed $\lambda=\sigma^2$) | $L=\mathcal{O}(N\log(N/\tilde{\epsilon}))$; $W=\mathcal{O}(N^{11/4}/\sqrt{\tilde{\epsilon}})$ | Sufficient depth grows with context length $N$, qualitatively matching deeper convergence on longer prompts |
| GPT-2 Layerwise MSE (Spherical / Gaussian / Uniform) | $n\in\{2,10,15,20,25,30,35,40\}$, 12-layer probe readouts | MSE decreases steadily with depth (steepest in early layers); shorter contexts reach exact-KRR MSE sooner, and final layers approach exact KRR across all context lengths |
| GPT-2 Induced-Weight $\mathrm{SimW}$ | $P=200$ probe queries, ridge recovery ($\tau=10^{-5}$), $n=40$ | Cosine similarity with exact Gaussian KRR dual weights increases monotonically across depth for all three input distributions; longer contexts require greater depth for comparable alignment |
| Comparison with 5 Classical KRR Solvers | Plain/Preconditioned Richardson, CG, GD, Nesterov GD | Deeper transformer layers generally match later solver iterates; late-layer best-match $\mathrm{SimW}$ values cluster tightly across all five solvers as they converge to the same exact-KRR endpoint |

### Ablation Study

| Config | Experimental Setup | Key Observation & Note |
|---|---|---|
| Random backbone + transferred probes | Freeze a randomly initialized backbone and apply probes trained on the trained backbone ($n=40$) | $\mathrm{SimW}$ stays near zero across all layers and MSE remains at its initial-layer level for all three distributions |
| Random backbone + retrained probes | Freeze a randomly initialized backbone and retrain layerwise linear probes for 500,000 steps ($n=40$) | $\mathrm{SimW}$ still stays near zero with no MSE decline, ruling out probe-induced KRR fitting |
| Native final readout (w/o linear probes) | Apply the trained final LayerNorm and prediction head directly to each intermediate hidden state (Spherical, $n=40$) | Intermediate MSE is noisier, but late layers closely match probe MSE and preserve the layerwise $\mathrm{SimW}$ ascent |
| Kernel-mismatch ablation (Arc-cosine) | Keep trained model and Gaussian GP data fixed, but evaluate exact KRR and weight recovery with the arc-cosine kernel | $\mathrm{SimW}$ with arc-cosine KRR is much lower and declines in later layers; MSE separates clearly, confirming specificity to the data-generating Gaussian kernel |
| Test-noise sweep ($\sigma_{\mathrm{test}}$) | Fix $\sigma_{\mathrm{train}}=0.05$, vary $\sigma_{\mathrm{test}}$, and measure $\mathrm{MSE}_{\mathrm{TF}}/\mathrm{MSE}_{\mathrm{KRR}}$ with $\lambda=\sigma_{\mathrm{train}}^2$ | Late-layer ratio moves toward $1$; stays $>1$ at small $\sigma_{\mathrm{test}}$ and drops $<1$ at large $\sigma_{\mathrm{test}}$, consistent with finite depth (early stopping) acting as extra regularization |

### Key Findings
- Linear probes calibrate rather than fabricate alignment: transferring or retraining probes on a randomly initialized backbone keeps $\mathrm{SimW}$ near zero at every layer, while applying the model's native final readout head directly to intermediate layers reproduces the same rising $\mathrm{SimW}$ trajectory.
- Kernel specificity and finite-depth regularization: the arc-cosine mismatch confirms that deeper layers refine specifically toward Gaussian KRR rather than arbitrary kernel estimators, and the $\sigma_{\mathrm{test}}$ sweep supports viewing the trained transformer as a finite-iterate KRR solver with fixed $\lambda=\sigma_{\mathrm{train}}^2$ where finite depth acts like early stopping.
- Output-level $\mathrm{SimW}$ cannot uniquely identify the internal solver: because all five classical solvers converge to the same exact KRR solution, late-layer transformer weights align similarly well with all of them, and plain vs. preconditioned Richardson have comparable condition numbers and convergence rates here. Consequently, the specific identification of preconditioned Richardson comes from the constructive theory linking softmax normalization to row-sum preconditioning.

## Highlights & Insights
- **Shifting from primal RKHS descent to the dual kernel system**: Instead of treating the softmax denominator as an obstacle to kernel gradient descent, the paper recognizes ${\bm{D}}^{-1}{\bm{K}}$ as the row-sum preconditioner of the dual system $({\bm{K}}+\lambda{\bm{I}}){\bm{w}}={\bm{y}}$, aligning standard attention directly with a convergent linear solver.
- **Sharp, constructive MLP widths via 1D adaptive splines**: By reducing all tokenwise arithmetic to three smooth 1D functions ($x/(1-x)$, $x^2$, $1/x$) and using de Boor equidistributed linear splines, the paper tightens ReLU MLP width from the standard dimension-free $\mathcal{O}(\epsilon^{-2})$ down to $\mathcal{O}(\sqrt{N/\epsilon})$ with explicit weights.
- **Reusable architectural tricks for standard-transformer constructions**: Prepending a dummy token (analogous to a BOS token) to extract the softmax normalizer $k_i$ without modifying attention, combined with polarization-based multiplication in ReLU MLPs, offers a clean template for constructing other iterative numerical solvers inside unmodified transformers.
- **Disciplined empirical framing**: The authors explicitly distinguish what the experiments prove (progressive depthwise refinement toward exact Gaussian KRR) from what the theory proves (inexact preconditioned Richardson as an achievable mechanism), avoiding the common overclaim that output-similarity plots identify the exact learned algorithm.

## Limitations & Future Work
- Gap between theoretical construction and pretrained models: the explicit network relies on hard-coded squared norms $\|{\bm{x}}_i\|^2$, a dummy token, tailored masks, and alternating attention/MLP-only blocks, whereas the empirical models are standard multi-head causal GPT-2 transformers; whether pretrained weights internally implement preconditioned Richardson remains open.
- Reliance on Gaussian kernels and bounded-data constants: matching softmax exponentials to $\mathcal{K}({\bm{x}}_i,{\bm{x}}_j)$ relies on the quadratic expansion of $\|{\bm{x}}_i-{\bm{x}}_j\|^2$, and the bounds depend on $\kappa_{\min}=\exp(-2B_x^2/v^2)$, causing $C_{\mathrm{sys}}$ and MLP width to grow exponentially if $B_x/v$ is large.
- Narrow empirical scale and figure-only reporting: all experiments use synthetic low-dimensional ($d=5$), short-context ($N=40$) GP tasks and present results solely as plots without tabular numerical metrics or tests on higher dimensions and non-Gaussian kernels.
- Promising future directions include extending the solver construction beyond RKHS to reproducing kernel Banach spaces (RKBS), as noted by the authors, and developing causal mechanistic interventions to distinguish competing iterative solvers inside trained multi-head transformers.

## Related Work & Insights
- **vs Cheng et al. (2024) / Sander & Peyré (2024) / Dragutinović et al. (2025)**: These works interpret attention as primal RKHS functional/kernel gradient descent, requiring kernelized attention without softmax normalization for convergence guarantees; this paper moves to the dual linear system to establish end-to-end error bounds for standard softmax attention with ReLU MLPs.
- **vs Kang et al. (2026) (concurrent work)**: Kang et al. independently connect attention normalization to preconditioned Richardson for GP posterior prediction, but modify the architecture to assume direct access to context-dependent denominators and exact division; this paper preserves standard softmax + ReLU MLP blocks using a dummy token and spline approximations, analyzes inexact error propagation, and evaluates standard GPT-2 models trained from scratch.
- **vs Ahn et al. (2023) / Fu et al. (2024) / Cole et al. (2026)**: Prior constructions showed that linear-attention transformers can execute preconditioned gradient descent, Newton steps, or modified Richardson iteration for linear tasks; this work extends quantitative iterative-solver constructions to nonlinear Gaussian KRR with standard softmax attention and clarifies the attention-vs-MLP division of labor.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Reframing softmax normalization as a row-sum preconditioner on the dual KRR system, paired with dummy-token normalizer recovery and 1D ReLU splines, is clean and original.
- Experimental Thoroughness: ⭐⭐⭐☆☆ Well-structured probing, random-backbone, native-readout, kernel-mismatch, noise-sweep, and five-solver diagnostics, though restricted to synthetic $d=5, N=40$ GP tasks with figure-only results.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear narrative, self-contained formal proofs in Appendices A–C, and notably honest framing of what empirical diagnostics can and cannot establish.
- Value: ⭐⭐⭐⭐☆ Provides a solid theoretical foundation for understanding nonlinear in-context learning and depth-width scaling in standard softmax-attention transformers.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICML 2025\] Can Transformers Learn Full Bayesian Inference In Context?](../../ICML2025/optimization/can_transformers_learn_full_bayesian_inference_in_context.md)
- [\[ICLR 2027\] A Banach-Space Theory of Markovian Halpern Iteration for Non-Expansive Maps](a_banach-space_theory_of_markovian_halpern_iteration_for_non-expansive_maps.md)
- [\[ICLR 2027\] Diffusion Removes Langevin's Conditioning Dependence: A Sharp Gaussian Analysis](diffusion_removes_langevins_conditioning_dependence_a_sharp_gaussian_analysis.md)
- [\[ICLR 2027\] Moment-Accurate Gaussian Mixtures for Constant-Step Stochastic Approximation](moment-accurate_gaussian_mixtures_for_constant-step_stochastic_approximation.md)
- [\[ICLR 2027\] Acceleration and its Limits in Gaussian Variational Inference](acceleration_and_its_limits_in_gaussian_variational_inference.md)

</div>

<!-- RELATED:END -->
