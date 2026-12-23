---
title: >-
  [Paper Note] Emergent World Models in Grid Walkers: An Exactly Solvable Case Study
description: >-
  [ICLR 2027][Interpretability][Emergent World Models] Decoder-only transformers trained on exactly solvable 2D constrained random walks build a shared post-attention spatiotemporal coordinate system (x/t, y/t, log t) via uniform averaging and use it causally for prediction.
tags:
  - ICLR 2027
  - Interpretability
  - Emergent World Models
  - Mechanistic Interpretability
  - Predictive Statistics
date: 2026-12-19
content_hash: 1e59638f488ca4d9
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/interpretability/emergent_world_models_in_grid_walkers_an_exactly_solvable_case_study/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/interpretability/emergent_world_models_in_grid_walkers_an_exactly_solvable_case_study/) for clean math rendering, diagrams, and cross-venue search.

# Emergent World Models in Grid Walkers: An Exactly Solvable Case Study

**Conference**: ICLR 2027  
**arXiv**: [2603.16689](https://arxiv.org/abs/2603.16689)  
**OpenReview**: [https://openreview.net/forum?id=tZVMivkWpv](https://openreview.net/forum?id=tZVMivkWpv)  
**Area**: Interpretability  
**Keywords**: Emergent World Models, Mechanistic Interpretability, Predictive Statistics, Uniform Attention Circuit, Causal Subspace Intervention  
**Web**: [https://en.papernotes.org/ICLR2027/interpretability/emergent_world_models_in_grid_walkers_an_exactly_solvable_case_study/](https://en.papernotes.org/ICLR2027/interpretability/emergent_world_models_in_grid_walkers_an_exactly_solvable_case_study/)  

## TL;DR
Using a family of exactly solvable 2D constrained random walks, this paper shows that decoder-only transformers trained solely on next-token prediction form a task-shared post-attention coordinate system $(x_t/t, y_t/t, \log t)$ via uniform averaging and use it causally for prediction, cleanly separating what sufficient statistic the task requires from how architecture and tokenization determine its geometric form.

## Background & Motivation
Autoregressive sequence models trained only to predict the next token frequently develop internal representations whose geometry mirrors the latent environment, as observed in Othello-GPT, chess models, spatial navigation, and large language models. In parallel, computational mechanics and predictive-geometry research has argued that sequence models encode the sufficient statistics or belief-state simplex governing the future distribution. Yet in complex domains like board games or natural language, the exact generative law is intractable, leaving two foundational questions unresolved: which predictive statistic of the past is actually encoded, and why do independently trained networks converge to a particular representational geometry?

The core bottleneck is that emergent world representations arise from an entangled interaction among data statistics, architectural inductive bias, tokenization, and training dynamics. Without an exact Bayes-optimal reference distribution, it is difficult to vary these factors independently: linear decodability alone does not prove causal use during computation, and cross-model similarity cannot easily disentangle constraints imposed by the task from preferences imposed by the architecture.

Drawing inspiration from model organisms in biology, the authors design a minimal yet analytically tractable family of constrained random walks on a 2D square lattice ("grid walkers"). In the fully observed variants, the walker's current position and elapsed time $(x_t, y_t, t)$ form an exact sufficient statistic for the entire future distribution, and every ground-truth probability can be computed without approximation via dynamic programming or exact Bayesian filtering. **Core idea: use exactly solvable 2D constrained random walks as a controlled testbed combining bidirectional linear probes, causal subspace interventions, first-layer circuit analysis, and partial-observability, architectural, and tokenization ablations to disentangle predictive sufficient statistics from their architectural geometric realization.**

## Method

### Overall Architecture
Rather than proposing a new training algorithm, this work establishes an end-to-end analytical and mechanistic framework built around an exactly solvable stochastic process. Exact prefix marginals and next-step laws are computed via dynamic programming (finite-horizon Doob $h$-transforms) or exact Bayesian filtering across four increasingly complex walker variants, and decoder-only transformers alongside controlled architectural variants are trained from scratch on next-token prediction. The analysis then probes residual streams bidirectionally and measures cross-model linear CKA, reverse-engineers the first attention block's uniform-averaging circuit that constructs $(x_t/t, y_t/t, \log t)$, verifies causal usage through subspace steering and ablation, and finally isolates the roles of latent variables (Walker M), linear vs. nonlinear aggregation layers, and egocentric turn tokens (`F`/`L`/`R`).

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["2D Lattice Walk Sequences<br/>L / D / O / M Variants"] --> B["Exactly Solvable Grid Walker Family<br/>DP & Exact Bayesian Ground-Truth Laws"]
    B --> C["First-Layer Spatiotemporal Coordinate Circuit<br/>Uniform Averaging + Additive Value Writes -> (x/t, y/t, log t)"]
    C --> D["Downstream MLP & LayerNorm<br/>Nonlinear Map to Task-Specific Effective Field q_t"]
    C --> E["Bidirectional Probing & Causal Subspace Interventions<br/>Encode/Decode R² + CKA + Steering/Ablation"]
    D --> E
    E --> F["Controlled Factor Decomposition<br/>Latent Variables / Linear vs. Nonlinear Layers / Turn Tokens"]
```

### Key Designs

**1. Exactly Solvable Grid Walker Family: Building a Controlled Testbed with Analytic Sufficient Statistics**

To ensure both world states and predictive laws are known without sampling approximation, the authors define horizon-$T=20$ random walks on $\mathbb{Z}^2$ starting at $(0,0)$ that must reach an endpoint set $\mathcal{P}$ while avoiding a set of forbidden "holes" $\mathcal{O}$. Models observe move prefixes $s_t = (c_1, \dots, c_t)$ over four lattice displacements (`L`, `R`, `D`, `U`), where exact prefix marginals and conditional next-step distributions follow from a dynamic-programming path-count propagator $H_{\mathcal{O}}^{\bm{p}}(\tau, z)$. Using diagonal increments $\Delta u = \Delta x + \Delta y$ and $\Delta v = \Delta x - \Delta y$, any four-way next-step distribution is parameterized by a 3D "effective field" $\bm{q}_t = (q_u, q_v, q_{uv})$:

$$\Pr(\Delta \mid s_t; \mathcal{P}, \mathcal{O}) = \frac{\exp(-q_u \Delta u - q_v \Delta v - q_{uv} \Delta u\,\Delta v)}{\sum_{\Delta'} \exp(-q_u \Delta u' - q_v \Delta v' - q_{uv} \Delta u'\,\Delta v')}$$

This separates the statistic sufficient only for the next step ($\bm{q}_t$) from the world-state statistic $(x_t, y_t, t)$ sufficient for the entire future. Four variants systematically increase complexity on the same lattice: Walker L (single endpoint at $(0,0)$, no holes), Walker D (double endpoints at $(\pm 4, 0)$, breaking diagonal factorization so $q_{uv} \neq 0$), Walker O (holes at $(\pm 1,0), (\pm 3,0)$, creating distinct positions that share identical next-step laws), and Walker M (partially observed masked walks with latent layouts).

**2. First-Layer Spatiotemporal Coordinate Circuit: Constructing $(x_t/t, y_t/t, \log t)$ via Uniform Averaging and Additive Value Writes**

To explain why independently trained transformers across seeds and variants consistently converge to $(x_t/t, y_t/t, \log t)$ rather than raw $(x_t, y_t, t)$, the authors decompose each head's value-write vector $w(c_i, i) = v(c_i, i) W_O$ into token and position components. Three clean mechanistic properties emerge across all fully observed variants: first, the attention head averages approximately uniformly over causal positions $1, \dots, t$; second, value writes decompose additively as $w(c_i, i) \approx b + \bm{a}_{c_i} + \bm{p}_i$ with negligible token–position interaction (under $2\times 10^{-5}$ of centered variance in Walker L); third, direction codes arrange opposite lattice moves at opposite poles of a 2D subspace (mean opposite-move cosine $-0.995$ by end of training), yielding a direct linear readout of normalized displacement plus a path-independent time code:

$$\bm{o}_t^{\mathrm{attn}} \approx b + \frac{1}{t}\sum_{i=1}^{t} \bm{a}_{c_i} + \frac{1}{t}\sum_{i=1}^{t} \bm{p}_i \simeq b + A\frac{\bm{x}_t}{t} + \bm{h}_t$$

Here $\bm{h}_t = \frac{1}{t}\sum_{i=1}^{t}\bm{p}_i$ is the running average of position codes, whose step increments decay roughly as $1/(t+1)$ and closely track $\log t$ at context length $K=8$ (becoming closer to linear for Walker L at $K=16$). Because uniform averaging over value-coded tokens is an especially simple computation for a single attention head, this convergence aligns with the simplicity bias hypothesis. Downstream MLPs and LayerNorms then supply the nonlinear transformation that bends these shared world coordinates into each variant's specific effective field $\bm{q}_t$.

**3. Bidirectional Probing & Causal Subspace Interventions: Establishing Low-Dimensional Span and Causal Use**

High decoding $R^2$ from activations to target variables neither rules out extraneous variance nor proves that downstream layers causally rely on the decoded subspace. The paper pairs two directional affine probes under 10-fold held-out-state cross-validation: **decoding** (activations $\to$ targets) checks recoverability, while **encoding** (targets $\to$ individual activations) verifies that the 3D state coordinates linearly span almost the entire post-attention residual variance. Cross-seed and cross-variant state-mean linear CKA quantifies geometric alignment. Crucially, to test causal use without altering the input tokens, the authors perform **state steering** $\bm{a} + W_z(\bm{z}_d - \bm{z}_o)$ and **state ablation** $(I - P_z)\bm{a}$ strictly within the 3D fitted subspace (both after and before $W_O$), benchmarking against full activation patching, norm-matched orthogonal random steering, and rank-3 random ablation. Only when steering redirects output probabilities toward the donor's exact law and ablation severely degrades prediction does the statistic qualify as a causally active world model.

**4. Controlled Factor Decomposition: Isolating Latent Variables, Architectural Primitives, and Tokenization**

To map the boundaries of this mechanism, the authors vary three factors one at a time. Under **partial observability**, Walker M concatenates eight 12-step return loops ($K=96$) sharing a hidden layout of three masking cells that replace outgoing move tokens with `MASK`; position and time no longer suffice, requiring joint Bayesian filtering over position and layout in context, yet the analysis checks whether the spatial map persists and remains causally used. Under **architectural ablations**, the authors remove position embeddings or replace softmax attention with normalized/unnormalized linear attention, diagonal and selective state-space layers (SSMs), tanh RNNs, LSTM cells, and purely linear RNNs with linear readouts, testing whether linear weighted-sum aggregation is what produces affine world coordinates. Under **tokenization shifts**, Walker L is rewritten in egocentric tokens—forward (`F`) and quarter turns (`L`, `R`)—so each forward step's lattice direction depends on all prior turns; no single-layer token average can recover the egocentric coordinates $(a_t, b_t)$ that govern the next token, revealing how multi-block nonlinear computation takes over.

### Loss & Training
All transformers use TransformerLens `HookedTransformer` (decoder-only, LayerNorm, ReLU MLP, no BOS token) trained from scratch with next-token cross-entropy averaged uniformly across context positions and minibatches. For Walkers L, D, and O, the default context length is $K=8$ ($K=16$ for route-generalization and time-code checks), sweeping $L\in\{1,2\}$, $H\in\{1,2\}$, and $d_{\mathrm{head}}\in\{32,64,128\}$ ($d_{\mathrm{mlp}} = 4 d_{\mathrm{model}}$), with 10 independent seeds per main $d_{\mathrm{head}}=64$ configuration. Optimization uses AdamW ($\beta_1=0.9, \beta_2=0.95$, zero weight decay, peak LR $10^{-4}$, 3% warmup with cosine decay to 10%) at batch size 256 for 700,000 updates (Walker M uses $L=H=4, d_{\mathrm{model}}=128, K=96$ for 1,000,020 updates). Validation performance is reported as normalized cross-entropy $\mathrm{CE}_{\mathrm{model}}/H(c_{t+1}\mid s_t)$, where 1.000 is Bayes optimal.

## Key Experimental Results

### Main Results
Every transformer in the 36-model architecture sweep and 50-run main seed suite converges within $1.5\times 10^{-4}$ of the Bayes-optimal normalized loss (L $\approx 1.000011$, D $\approx 1.000005$, O $\approx 1.000019\text{--}1.000138$). Table 1 summarizes first-block post-attention encoding and causal ablation at $d_{\mathrm{head}}=64$ (10 seeds each): the 3D coordinates $(x_t/t, y_t/t, \log t)$ explain 88.6%–98.3% of individual activation variance with under 1.3% within-state path variance, state steering redirects predictions toward the donor law in 92.4%–100% of interventions (matching full activation patching at 94.4%–100%, vs. 0.0%–17.4% for orthogonal random edits), and state ablation degrades predictions worse than uniform guessing (ratio $>1$) across architectures.

| Model ($d_{\mathrm{head}}=64$) | Encoding $R^2$ (10-seed mean) | Within-state Var (%) | State Ablation KL / Uniform ($\downarrow$ better) | Random Rank-3 Ablation KL / Uniform |
|---|---|---|---|---|
| Walker L (1L1H) | 0.9809 [0.9779–0.9858] | 0.206 | 1.026 [0.999–1.161] | 0.009 [0.001–0.044] |
| Walker D (1L1H) | 0.9828 [0.9789–0.9865] | 0.218 | 1.194 [1.074–1.317] | 0.010 [0.004–0.024] |
| Walker O (1L1H) | 0.9027 [0.8602–0.9184] | 0.830 | 2.958 [1.185–6.275] | 0.168 [0.061–0.463] |
| Walker O (1L2H) | 0.8858 [0.8644–0.9051] | 0.404 | 5.184 [2.914–8.898] | 0.064 [0.019–0.192] |
| Walker O (2L2H) | 0.9391 [0.9103–0.9575] | 0.111 | 6.416 [1.080–15.722] | 0.027 [0.005–0.120] |

Table 2 compares replacing softmax attention in the 1L1H transformer with alternative aggregation layers (medians over 10 seeds). Layers that compute a weighted sum of per-step encodings (linear attention, diagonal SSM) preserve near-affine spatiotemporal representations ($R^2 \ge 0.968$), with normalized linear attention matching softmax at 0.996–0.998 linear CKA. Nonlinear recurrences (tanh RNN, LSTM) keep position and time decodable and achieve strong predictive accuracy, but their activation geometry is markedly less affine (0.745–0.888 median; 72%–92% full range).

| Aggregation Layer (with pos. emb.) | Affine Encoding $R^2$ (L / D) | Linear CKA vs. Softmax (L / D / O) | Time Decode $R^2$ w/o Pos. Emb. (L / D) | Excess Loss Ratio vs. Softmax (L / D / O) |
|---|---|---|---|---|
| Softmax attention | 0.998 / 0.997 | — | -0.27 / -0.27 | 1.00 / 1.00 / 1.00 |
| Normalized linear attention | 0.994 / 0.994 | 0.996 / 0.997 / 0.998 | -0.27 / -0.27 | 1.00 / 1.00 / 0.93 |
| Unnormalized linear attention | 0.983 / 0.998 | 0.830 / 0.830 / 0.680 | 1.000 / 0.999 | 0.80 / 1.04 / 0.88 |
| Diagonal state space (SSM) | 0.968 / 0.977 | 0.920 / 0.920 / 0.950 | 1.000 / 1.000 | 0.88 / 0.99 / 1.19 |
| Selective state space | 0.946 / 0.948 | 0.780 / 0.780 / 0.580 | 1.000 / 1.000 | 1.32 / 1.27 / 2.35 |
| tanh RNN cell | 0.880 / 0.875 | — | 0.977 (L & D pooled) | 1.76 (L&D) / 0.67 (O) |
| LSTM cell | 0.888 / 0.745 | — | 0.997 (L & D pooled) | 0.97 (L&D) / 0.50 (O) |

### Ablation Study
Table 3 summarizes the three targeted ablations: removing position embeddings, switching to egocentric turn tokens (`F`/`L`/`R`), and introducing latent masking layouts (Walker M). Removing position embeddings eliminates the time code ($\log t$ $R^2 \le 0.24$) and multiplies excess loss by 53–164× while leaving $x_t/t, y_t/t$ intact ($R^2 \ge 0.96$). With turn tokens, absolute lattice coordinates $(x,y)$ are never linearly decodable at any layer ($R^2 \le 0.15$); two-layer models instead solve the task nonlinearly across two blocks (block 1 encodes turn balance $h$, block 2 attention sums $h$ over forward moves into $S$, and block 2 MLP recovers egocentric coordinates $(a,b)$).

| Ablation / Control Setting | Headline Predictive Metric | Key Representational Metric | Note |
|---|---|---|---|
| No position embedding (L / D / O-2L2H) | Excess loss 120× / 76× / 53× | $x/t,y/t$ $R^2\ge 0.96$; $\log t$ $R^2\le 0.24$ | Time code vanishes; slot replaced by horizontal-move fraction |
| Turn tokens · 1 layer (16 configs) | KL / pos-blind KL 0.056–0.74 | $(a,b)$ $R^2$ 0.36–0.70; $(x,y)\le 0.08$ | Single block cannot compose turns and forward steps |
| Turn tokens · 2 layers (14 configs) | KL / pos-blind KL 0.0051–0.10 | $(a,b)$ $R^2$ 0.72–0.96; $(x,y)\le 0.10$ | Egocentric $(a,b)$ emerges linearly only after second MLP |
| Turn tokens · 4× init scale (8 configs) | KL / pos-blind KL 0.68–2.03 | $(a,b)$ $R^2$ 0.15–0.26; $(x,y)\le 0.01$ | Large init blocks circuit formation without matched 4× LR |
| Walker M (restricted pool, 10 seeds) | Norm. CE 1.0013–1.0019 | State-mean $R^2=0.96$; raw $0.72\to 0.91$ | Spatial map persists & steers outputs (53–87%); Bayesian ICL rate |

### Key Findings
- **Shared world state precedes task-specific readout**: Post-attention state-mean linear CKA reaches 0.954–1.000 across seeds and 0.924–0.997 across Walkers L, D, and O-2L2H, while the next-step effective field $\bm{q}_t$ remains poorly decodable ($R^2 \le 0.77$). Downstream MLPs then warp this shared geometry into variant-specific fields that become linearly decodable at the final LayerNorm in all 150 models ($R^2 \ge 0.84$).
- **Out-of-support generalization and transient layout generalization**: With 10% of 8-step routes withheld at $K=16$, over 99.99% of unseen routes still map to the correct endpoint cluster; feeding illegal steps onto Walker O's holes decodes to the occupied hole cell and produces continuations closest to removing only that hole. In Walker M, however, `MASK` recovery on 8 locations never masked during training peaks at 92% around 150k steps before dropping to 72% at 1M steps—not from sequence overfitting, but from converging ever more tightly to a training prior that forbids masks at excluded cells.
- **Linear aggregation sets coordinate geometry, while nonlinearity enables prediction**: Unnormalized linear attention and diagonal SSMs sum rather than average token vectors, encoding raw $(x_t, y_t)$ and preserving time even without position embeddings. Conversely, purely linear RNNs with linear readouts represent $(x_t, y_t, t)$ almost exactly ($R^2 \ge 0.98$) yet suffer 43–156× higher excess loss than GRUs because linear logits cannot capture nonlinear interactions such as $\mathrm{artanh}$ drift coupling.
- **Subtle attention non-uniformity compensates for LayerNorm shrinkage**: In single-head $d_{\mathrm{head}}=32, 64$ models, forming a logarithmic time code requires a large first position embedding, which shrinks the first move's direction code by 12% and 5% via LayerNorm; attention spontaneously assigns 15% and 6% extra weight to token 1 to restore equal move weighting, and forcing exact uniform attention inflates excess loss by 36× and 5×.

## Highlights & Insights
- **Pairing bidirectional $R^2$ with causal subspace interventions**: Standard probing checks only activations $\to$ features, risking false positives from correlated but unused features. Combining encoding $R^2$ (>88%–98% of residual variance) with 3D subspace steering and ablation provides a rigorous template for verifying genuine, causally active world models.
- **Clean separation of "what" vs. "how" in world representations**: The paper's sharpest insight is that the predictive sufficient statistic fixes *what* information must be carried (lattice state or egocentric position), whereas architectural primitives (normalized average vs. unnormalized sum vs. gated recurrence) and tokenization select *how* that information is geometrically encoded.
- **Transient out-of-distribution generalization erased by Bayesian prior fitting**: Walker M's 92% $\to$ 72% recovery drop on excluded masking cells while training-prior KL monotonically improves illustrates how early emergent generalization can be overwritten as a model becomes a better Bayesian estimator of a restricted training distribution.

## Limitations & Future Work
- **Small-scale toy domain and shallow networks**: All experiments rely on 2D additive lattice walks with short horizons ($K=8, 16, 96$) and small 1–4 layer models, with architectural replacements tested only in single-layer networks; how multi-layer depth and large-scale pretraining organize complex coupled world models remains open.
- **Simple latent structure**: Even with Walker M's hidden masking layout and turn tokens, the underlying dynamics remain far simpler than context-free grammars or real-world physical environments with sparse observations and proliferating latent variables.
- **Gap to intractable real-world distributions**: Exact subspace fitting and KL evaluation here depend on dynamic programming and exact Bayesian filtering; scaling this methodology to language or multimodal models without tractable laws will require approximate factorized belief-state identification.

## Related Work & Insights
- **vs Othello-GPT & chess world models (Li et al., 2023; Nanda et al., 2023b; Karvonen, 2024)**: Prior board-game studies demonstrated linearly decodable, intervenable board states but lacked exact analytic future distributions; grid walkers close this loop by equating the emergent spatial map with an exact predictive sufficient statistic and explaining the first-layer circuit that builds it.
- **vs belief-state geometry (Shai et al., 2024; Piotrowski et al., 2025; Riechers et al., 2025)**: Those works showed transformers and RNNs represent belief-state simplices on stationary ergodic HMMs; this study extends the perspective to non-stationary finite-horizon spatial processes and demonstrates how architecture and tokenization reshape the resulting coordinate geometry.
- **vs in-context grid learning and manifold steering (Park et al., 2025; Wurgaft et al., 2026)**: Recent work observed approximate isometry between spatial representations and next-token prediction manifolds in in-context walks; this paper further shows that the shared spatiotemporal map forms strictly upstream of task-specific next-step geometry and persists approximately orthogonally to layout inference under partial observability.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Unifies emergent world models, computational mechanics, and mechanistic interpretability in an analytically solvable testbed that cleanly separates task constraints from architectural geometry.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Covers multi-variant sweeps, 10-seed statistics, bidirectional probes, dual-site causal interventions, training dynamics, Bayesian ICL controls, six architectural replacements, and turn tokens.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear, restrained, and transparent—from exact derivations in the appendices to honest analysis of the negative transient-generalization result in Walker M.
- Value: ⭐⭐⭐⭐⭐ Establishes a clean, reproducible "model organism" and diagnostic methodology for studying how sequence models form and causally use world models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ACL 2026\] Understanding or Memorizing? A Case Study of German Definite Articles in Language Models](../../ACL2026/interpretability/understanding_or_memorizing_a_case_study_of_german_definite_articles_in_language.md)
- [\[ICML 2025\] Do Sparse Autoencoders Generalize? A Case Study of Answerability](../../ICML2025/interpretability/do_sparse_autoencoders_generalize_a_case_study_of_answerability.md)
- [\[ICLR 2027\] ReGraph: A Computational Account of Emergent Generalization in the "What" and "Where" Dual Visual Streams](regraph_a_computational_account_of_emergent_generalization_in_the_what_and_where.md)
- [\[ICLR 2027\] Subliminal Learning Through Mechanism Reuse: How Models Can Transmit Hidden Traits In Unrelated Data](subliminal_learning_through_mechanism_reuse_how_models_can_transmit_hidden_trait.md)
- [\[ACL 2026\] On Emergent Social World Models -- Evidence for Functional Integration of Theory of Mind and Pragmatic Reasoning in Language Models](../../ACL2026/interpretability/on_emergent_social_world_models_--_evidence_for_functional_integration_of_theory.md)

</div>

<!-- RELATED:END -->
