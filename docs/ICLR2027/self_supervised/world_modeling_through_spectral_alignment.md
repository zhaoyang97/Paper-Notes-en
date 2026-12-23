---
title: >-
  [Paper Note] World Modeling Through Spectral Alignment
description: >-
  [ICLR 2027][Self-Supervised Learning][World Models] SpecWM aligns JEPA world model embeddings to a teacher similarity kernel, boosting CEM planning success over LeWorldModel to 68% on OGBench Cube, 77% on Scene, and 51% on CALVIN.
tags:
  - ICLR 2027
  - Self-Supervised Learning
  - World Models
  - Spectral Representation Learning
  - JEPA
date: 2026-12-19
content_hash: 7a6f02d5e6d08da9
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/self_supervised/world_modeling_through_spectral_alignment/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/self_supervised/world_modeling_through_spectral_alignment/) for clean math rendering, diagrams, and cross-venue search.

# World Modeling Through Spectral Alignment

**Conference**: ICLR 2027  
**arXiv**: [2610.15429](https://arxiv.org/abs/2610.15429)  
**OpenReview**: [https://openreview.net/forum?id=OYNwdjRvQZ](https://openreview.net/forum?id=OYNwdjRvQZ)  
**Code**: [https://anonymous.4open.science/r/SpecWM/](https://anonymous.4open.science/r/SpecWM/)  
**Area**: Self-Supervised Learning  
**Keywords**: World Models, Spectral Representation Learning, JEPA, Kernel Alignment, Visual Planning  
**Web**: [https://en.papernotes.org/ICLR2027/self_supervised/world_modeling_through_spectral_alignment/](https://en.papernotes.org/ICLR2027/self_supervised/world_modeling_through_spectral_alignment/)  

## TL;DR
This paper introduces SpecWM, a spectral alignment framework for JEPA world models that shapes latent geometry via a target similarity kernel; using only a self-supervised temporal kernel from trajectory ordering, it raises CEM visual planning success over LeWorldModel from 52% to 68% on OGBench Cube, 49% to 77% on OGBench Scene, and 29% to 51% on CALVIN.

## Background & Motivation
A latent world model must retain enough state information to predict the consequences of actions while discarding high-dimensional, task-irrelevant pixel details. Joint Embedding Predictive Architectures (JEPAs) avoid pixel reconstruction by predicting future representations directly in latent space, yet removing reconstruction leaves the training signal underspecified. Recent methods such as LeJEPA and LeWorldModel achieve stable, collapse-free training by regularizing the latent distribution toward an isotropic Gaussian. However, preventing representation collapse does not guarantee that control-relevant scene information is preserved—what an encoder retains is still dictated implicitly by self-prediction. In visual manipulation, an encoder can easily distinguish robot joint configurations while ignoring the objects and fixtures the robot must manipulate.

The core tension is that marginal distribution regularizers constrain global latent statistics without specifying which pairs of observations should be close or distinct. Reverting to pixel or state reconstruction sacrifices the abstraction benefits of JEPAs, whereas relying purely on implicit self-prediction offers neither transparent control over representation content nor a clean way to leverage available supervision when metadata exists.

This paper approaches the problem through spectral representation learning, making the pairwise sample relationships that are usually implicit in contrastive and non-contrastive objectives explicit. Because many self-supervised objectives recover spectral embeddings of an underlying similarity graph, one can invert the perspective: define a teacher similarity kernel encoding desired observation relationships and train the world model encoder to reproduce that kernel in its embedding geometry. **Core idea: construct a target similarity kernel from teacher distances (ranging from physical metadata to purely self-supervised trajectory ordering), align the encoder's double-centered Gram matrix to the kernel's spectral geometry, and jointly train an action-conditioned latent predictor for downstream planning.**

## Method

### Overall Architecture
SpecWM coordinates two coupled pathways: spectral geometry shaping for the visual encoder and action-conditioned dynamics prediction in latent space. Given observation trajectories and action sequences, a teacher distance (supervised physical metadata or unsupervised trajectory-local temporal/quasimetric distance) is converted into a Laplacian similarity kernel, double-centered, and spectrally tempered into a target matrix. A ViT encoder maps observations to RMS-normalized embeddings whose double-centered Gram matrix regresses the target kernel, while a Transformer dynamics predictor forecasts future latents conditioned on actions. At inference time, the trained encoder and predictor plug directly into Cross-Entropy Method (CEM) planning, scoring candidate action sequences by cosine similarity between predicted terminal latents and the goal observation embedding.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Observation Trajectories + Actions"] --> B["Teacher Kernel Construction and Spectral Tempering<br/>distance → Laplacian kernel → centering / tempering"]
    A --> C["ViT Visual Encoder + RMS Norm"]
    B --> D["Double-Centered Gram Matrix Spectral Alignment<br/>match student inner products to target kernel"]
    C --> D
    C --> E["Action-Conditioned Prediction Anchor and Joint Optimization<br/>Transformer forecasts future latents"]
    B -->|trajectory-local only| F["Multiscale and Underspecified Trajectory Kernel Design<br/>omit cross-clip pairs + CALVIN distant sampling"]
    F --> D
    D --> G["Joint Backprop to Encoder and Predictor"]
    E --> G
    G --> H["CEM Visual Planning<br/>cosine similarity to goal embedding"]
```

### Key Designs

**1. Teacher Kernel Construction and Spectral Tempering: Explicitly specify representation geometry without letting dominant eigenvectors monopolize the loss**

To convert arbitrary pairwise distances into similarities, SpecWM applies a Laplacian kernel $K_{ij} = \exp(-d(x_i, x_j)/\sigma)$ with bandwidth $\sigma$ set to the median teacher distance over the defined pairs. Unlike a Gaussian kernel, the Laplacian kernel maintains a non-zero slope $-1/\sigma$ at zero distance, keeping nearby states distinguishable while pushing pairs several $\sigma$ apart near zero. Because raw kernel entries are strictly positive, regressing $K$ directly would emphasize a shared positive baseline rather than relative variations; the target is therefore double-centered into $\tilde{K}$.

Even after centering, a few leading eigenvalues can dominate $\tilde{K}$, allowing the encoder to achieve low squared error while ignoring secondary directions that encode crucial object states. In the fully specified setting, SpecWM eigendecomposes $\tilde{K} = U\Lambda U^\top$, retains the top $m=128$ positive eigenvalues raised to power $\alpha=1/2$ (the matrix square root), and trace-normalizes the result:

$$K^\alpha = n \frac{U \Lambda^\alpha U^\top}{\mathrm{tr}\,\Lambda^\alpha}$$

This balances dominant and secondary spectral directions. Formally, Theorem 1 shows that the global minimizers of the resulting spectral objective are row-rescaled, orthogonally rotated spectral embeddings of $K^\alpha$, and Theorem 2 proves that when the kernel is built from centered unit-norm labels, those labels are linearly recoverable with zero error from any fixed-norm global minimizer.

**2. Double-Centered Gram Matrix Spectral Alignment: Reproduce target inner products while filtering out nuisance variations**

Given encoder outputs $h_i$, SpecWM first rescales each embedding to the norm prescribed by the target diagonal, $\bar{h}_i = \sqrt{K^\alpha_{ii}} \frac{h_i}{\|h_i\|}$, computes the student Gram matrix $S = \bar{H}\bar{H}^\top$, double-centers it into $\tilde{S}$, and minimizes the Frobenius discrepancy:

$$\mathcal{L}_{\mathrm{spec}} = \|\tilde{S} - K^\alpha\|_F^2$$

Pinning the diagonal lengths to $K^\alpha_{ii}$ is essential: although double centering is not injective on its own, combined with the diagonal constraint it guarantees that $\mathcal{L}_{\mathrm{spec}} = 0$ if and only if $S = K^\alpha$. Moreover, under a nuisance coverage assumption (any pair of nuisance values individually possible at two states can also co-occur within a trajectory visiting both states), Theorem 3 proves that zero expected spectral loss forces the encoder to be almost-surely invariant to task-irrelevant nuisance components to which the teacher kernel is invariant, grounding JEPA's selective invariance in explicit conditions.

**3. Action-Conditioned Prediction Anchor and Joint Optimization: Couple spectral geometry with multi-step latent dynamics**

Spectral alignment alone trains an encoder, but model-based planning requires an action-conditioned dynamics predictor. SpecWM applies parameter-free RMS normalization to encoder outputs so every latent has fixed norm $\sqrt{d}$—an operation that leaves the spectral loss invariant while stabilizing the scale seen by the predictor and planner. A 6-layer action-conditioned Transformer then predicts the next latent from a history of 3 sampled observations and an action block, trained jointly with a row-wise cosine similarity prediction anchor:

$$\mathcal{L} = \mathcal{L}_{\mathrm{spec}} - \lambda \sum_i \big(\cos(G, H')\big)_i$$

Unlike stop-gradient self-supervised schemes, the prediction loss backpropagates through both the current observation and the next-observation target embeddings. Appendix ablations confirm that placing a stop-gradient on $H'$ generally degrades CEM planning success, indicating positive synergy between dynamical predictability and spectral geometry. During planning, CEM rolls out candidate action sequences for $T$ steps and ranks them by cosine similarity to the goal embedding.

**4. Multiscale and Underspecified Trajectory Kernel Design: Approximate the behavioral successor measure from frame order alone and handle sparse object motion**

When ground-truth physical metadata (state, proprioception, or depth) is unavailable, SpecWM constructs unsupervised, underspecified kernels defined strictly within each trajectory: a temporal kernel using frame-index separation $d(x_i, x_j) = |i-j|$, and a symmetrized quasimetric kernel $d(x_i, x_j) = d_q(x_i \to x_j) + d_q(x_j \to x_i)$ learned via quasimetric RL with an IQE head. In this underspecified regime, cross-trajectory pairs are omitted, spectral tempering and diagonal rescaling are dropped, and each clip's squared error is normalized by the mean squared magnitude of its centered target, allowing the model to form cross-trajectory abstractions freely.

Theorem 4 explains why the simple temporal kernel drives strong planning: under a stationary Markov data-collection policy with finite state space and stationary distribution $\mu$, defining discount $\gamma = e^{-1/\sigma}$, the scaled expected temporal target $T R_T(x, x')$ converges as trajectory length $T \to \infty$ to a symmetrized likelihood ratio of the behavioral successor measure $M^\beta$:

$$T R_T(x, x') \longrightarrow \frac{M^\beta(x, x')}{\mu(x')} + \frac{M^\beta(x', x)}{\mu(x)} - \frac{\mathbf{1}[x=x']}{\mu(x)}$$

Thus, maximizing cosine similarity to a goal embedding aligns planning scores with bidirectional discounted reachability under the data distribution. For CALVIN, where blocks often remain static within short clips, SpecWM augments each clip with 8 distant frames sampled 300–3,000 raw frames away from the same episode (used only in the spectral loss, requiring no actions) and averages two Laplacian kernels with bandwidths $\sigma_1=7$ and $\sigma_2=45$ to capture both fine arm motions and long-range block displacements.

### Loss & Training
SpecWM shares its backbone with LeWorldModel: a randomly initialized ViT-T/14 (192-dim output) with a $192 \to 2048 \to 192$ projection MLP (LayerNorm in SpecWM vs. BatchNorm in LeWM), a $1\times 1$ Conv1D + 768-dim MLP action encoder, and a 6-layer, 16-head action-conditioned Transformer predictor. Models are trained for 33,375 updates using MuonAdamW with 552 base clip frames per update ($24 \times 23$ clips; 744 total frames on CALVIN including the 8 distant frames per clip), spectral loss weight $\lambda_{\mathrm{spec}}=1$ on Cube/Scene and $2$ on CALVIN, and cosine prediction-anchor weight $2$. To improve predictor generalization to off-policy random actions, official datasets are augmented with equal-sized failure rollouts generated by injecting Gaussian action noise after random onset times (1M failure frames each for Scene and Cube; ~1.79M for CALVIN).

## Key Experimental Results

### Main Results
Evaluated on 100 fixed goal-reaching tasks per environment across OGBench Cube, OGBench Scene, and CALVIN, reporting mean CEM planning success rate over the 20k, 24k, and 28k checkpoints and 3 seeds (300 candidates, 30 CEM iterations, 30 elites, horizon 5 action blocks):

| Dataset | Metric | SpecWM (Temporal) | LeWorldModel | Gain |
|---------|--------|-------------------|--------------|------|
| OGBench Cube | CEM Planning Success | 68% | 52% | +16% |
| OGBench Scene | CEM Planning Success | 77% | 49% | +28% |
| CALVIN | CEM Planning Success | 51% | 29% | +22% |
| 3-Env Average | CEM Planning Success | 65.3% | 43.3% | +22.0% (~+21% avg with Quasimetric) |

### Ablation Study
Linear probe $R^2$ (ridge regression across 5 episode-grouped splits) on held-out OGBench Scene episodes across supervised/unsupervised and fully specified/underspecified kernels (from Table 1):

| Config (Kernel) | Scene (avg) | cube | arm | drawer | window | buttons | Note |
|-----------------|-------------|------|-----|--------|--------|---------|------|
| Full-spec State | 0.93 | 0.96 | 0.73 | 0.99 | 0.99 | 0.99 | Full physical state supervision; highest average $R^2$ |
| Underspec State | 0.85 | 0.57 | 0.69 | 0.98 | 0.99 | 1.00 | Trajectory-local only; sharp drop on small cube |
| Underspec Temporal | 0.84 | 0.79 | 0.67 | 0.91 | 0.87 | 0.96 | Zero extra labels; matches Underspec State and beats it on cube |
| Underspec Quasimetric | 0.78 | 0.51 | 0.66 | 0.90 | 0.88 | 0.94 | Slightly weaker than temporal, especially on cube |
| Full-spec Depth | 0.50 | 0.09 | 0.59 | 0.87 | 0.91 | 0.04 | Captures large geometry (drawer/window) but misses small objects |
| Full-spec Proprio | 0.16 | 0.08 | 0.67 | 0.01 | 0.00 | 0.02 | Retains robot arm pose while discarding scene objects |
| Underspec Proprio | 0.16 | 0.10 | 0.69 | 0.01 | 0.00 | 0.02 | Nearly identical to full-spec proprio, supporting Theorem 3 |
| Underspec Depth | 0.15 | 0.09 | 0.60 | 0.01 | 0.01 | 0.01 | Trajectory-local depth loses most scene fixture states |

### Key Findings
- **Kernel choice tightly governs what information is retained**: Proprioceptive kernels preserve only the robot arm ($R^2 = 0.67$–$0.69$) while pushing drawer, window, and button probes near zero; depth kernels preserve large fixtures (window 0.91, drawer 0.87) while ignoring buttons (0.04) and the cube (0.09), directly confirming selective invariance.
- **Linear probing accuracy does not directly predict planning success**: SpecWM does not consistently beat LeWorldModel on manipulated-object position probing, yet substantially outperforms it in CEM planning. Planning benefits from embedding similarity reflecting reachability (via the successor-measure connection) rather than mere linear coordinate decodability.
- **Simple temporal ordering matches learned quasimetrics**: Without training a separate QRL teacher network, the frame-index temporal kernel matches or exceeds the quasimetric kernel on both probing (Scene avg 0.84 vs. 0.78) and planning.
- **Gains are robust to potential confounders**: Appendix ablations show that failure rollouts help both models without explaining the gap between them, that CEM metric choice (L2 vs. cosine) and projection normalization (BatchNorm vs. LayerNorm) have minor effects, and that stopping gradients through next-state prediction targets generally lowers planning success.
- **Empirical spectral recovery aligns with theory**: In the fully specified setting, eigenvalue-weighted mean linear probe $R^2$ on kernel eigenvectors reaches 0.965 (State), 0.987 (Proprio), and 0.992 (Depth), with strongest recovery on leading eigenvectors.

## Highlights & Insights
- **Turning implicit spectral SSL into a controllable world-model interface**: Rather than relying on heuristic augmentations or marginal Gaussian regularization to decide what a JEPA retains, SpecWM exposes the teacher similarity kernel as a unified, explicit knob covering both physical metadata and purely self-supervised trajectory order.
- **Theoretical bridge from temporal kernels to the behavioral successor measure**: Theorem 4 explains why a minimal $|i-j|$ Laplacian kernel outperforms isotropic Gaussian anti-collapse regularization in visual planning—its population target is a symmetrized likelihood ratio of discounted visitation probabilities, making cosine similarity a natural goal-reaching metric.
- **Action-free distant sampling for slow-changing scene states**: Augmenting CALVIN clips with 8 distant same-episode frames solely for the spectral loss—paired with a two-scale Laplacian kernel—cleanly solves the static-object blind spot of short video clips and transfers readily to other long-horizon video world models.

## Limitations & Future Work
- **Gap between theoretical assumptions and practical underspecified training**: Theorems 1, 2, and 5 assume fully specified kernels with tempering and diagonal rescaling, while Theorem 4 omits centering/tempering under a finite stationary Markov chain; how the best-performing underspecified temporal kernel generalizes across trajectories remains less formally understood.
- **Coverage condition excludes persistent trajectory-level confounders**: Theorem 3's invariance guarantee does not cover nuisance attributes that vary across episodes but stay fixed within each episode (e.g., constant background identity or lighting), so trajectory-local temporal kernels may still encode episode-level visual distractors.
- **Reliance on failure rollouts and environment-specific kernel tuning**: Both models benefit from synthetic noised-action failure rollouts, and CALVIN requires manual multiscale bandwidths and distant-frame sampling; future work could explore language-grounded semantic kernels and adaptive multiscale kernels for large-scale passive video pretraining.

## Related Work & Insights
- **vs LeWorldModel / LeJEPA**: Both train reconstruction-free JEPA world models end-to-end, but LeJEPA/LeWM rely on isotropic Gaussian regularization (SIGReg) solely to prevent collapse without specifying pairwise geometry; SpecWM explicitly aligns embedding inner products to a target kernel, yielding large planning gains on multi-object manipulation scenes.
- **vs DINO-WM**: DINO-WM freezes a pretrained visual backbone and learns dynamics on top of general-purpose features, whereas SpecWM trains encoder and dynamics jointly from scratch and demonstrates how task-aligned spectral kernels steer representation content specifically for control.
- **vs Contrastive RL / Forward-Backward / TD-JEPA**: Those methods learn successor-related representations via contrastive negative sampling or temporal-difference objectives; SpecWM shows that simple within-trajectory Gram-matrix regression against a temporal Laplacian kernel recovers a symmetrized successor-measure ratio without explicit value learning.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Introduces spectral kernel alignment as a clean, explicit representation-shaping principle for JEPA world models and proves its connection to the behavioral successor measure.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Evaluates three visual manipulation benchmarks and carefully ablates metrics, normalization, failure data, and stop-gradient; broader comparisons against non-JEPA baselines (e.g., DINO-WM, TD-MPC2) and visual distractor shifts would strengthen it further.
- Writing Quality: ⭐⭐⭐⭐⭐ Tightly integrates formal theory, intuitive explanations, and empirical diagnostics with complete proofs and reproducibility details in the appendices.
- Value: ⭐⭐⭐⭐⭐ Offers a simple, theoretically grounded recipe for controlling what latent world models preserve, with direct relevance to both self-supervised representation learning and model-based control.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2025\] CheXWorld: Image World Modeling for Radiograph Representation Learning](../../CVPR2025/self_supervised/chexworld_exploring_image_world_modeling_for_radiograph_representation_learning.md)
- [\[ICLR 2027\] Predictive Closure: A Set-Level Characterization of JEPA’s Feature Selection](predictive_closure_a_set-level_characterization_of_jepas_feature_selection.md)
- [\[CVPR 2026\] Spectral Mixture-of-Experts for Continual Learning](../../CVPR2026/self_supervised/spectral_mixture-of-experts_for_continual_learning.md)
- [\[ICML 2025\] AdaWorld: Learning Adaptable World Models with Latent Actions](../../ICML2025/self_supervised/adaworld_learning_adaptable_world_models_with_latent_actions.md)
- [\[ICLR 2026\] Disentanglement of Variations with Multimodal Generative Modeling](../../ICLR2026/self_supervised/disentanglement_of_variations_with_multimodal_generative_modeling.md)

</div>

<!-- RELATED:END -->
