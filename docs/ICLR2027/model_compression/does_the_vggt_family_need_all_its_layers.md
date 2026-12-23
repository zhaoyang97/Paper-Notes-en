---
title: >-
  [Paper Note] Does the VGGT Family Need All Its Layers?
description: >-
  [ICLR 2027][Model Compression][Layer Pruning] Systematic layer-redundancy study of VGGT, pi3, and VGGT-Omega revealing an early-wide/late-narrow two-region pattern, enabling O(L^2)/CKA two-interval pruning and token-type-aware closed-form recovery that cuts up to 44.5% aggregator parameters without retraining.
tags:
  - ICLR 2027
  - Model Compression
  - Layer Pruning
  - 3D Reconstruction
  - Closed-Form Calibration
date: 2026-12-19
content_hash: e98f25fe7ecd0138
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/model_compression/does_the_vggt_family_need_all_its_layers/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/model_compression/does_the_vggt_family_need_all_its_layers/) for clean math rendering, diagrams, and cross-venue search.

# Does the VGGT Family Need All Its Layers?

**Conference**: ICLR 2027  
**arXiv**: [2609.36842](https://arxiv.org/abs/2609.36842)  
**OpenReview**: [https://openreview.net/forum?id=FVjawByGSK](https://openreview.net/forum?id=FVjawByGSK)  
**Area**: Model Compression  
**Keywords**: Layer Pruning, VGGT Family, 3D Reconstruction, Closed-Form Calibration, Layer Redundancy  
**Web**: [https://en.papernotes.org/ICLR2027/model_compression/does_the_vggt_family_need_all_its_layers/](https://en.papernotes.org/ICLR2027/model_compression/does_the_vggt_family_need_all_its_layers/)  

## TL;DR
This paper probes layer redundancy across VGGT, $\pi^3$, and VGGT-$\Omega$ via 3,018 interval deletions, uncovers a consistent early-broad and late-narrow two-region redundancy structure, and turns it into an $O(L^2)$/CKA two-interval pruning pipeline with adaptive token-type-aware closed-form recovery that removes up to 44.5% of aggregator parameters using just 100 calibration scenes and zero end-to-end retraining.

## Background & Motivation
Feed-forward 3D geometry transformers such as VGGT, $\pi^3$, and VGGT-$\Omega$ (the VGGT family) jointly predict camera poses and dense 3D structure from multi-view images in a single forward pass, achieving stronger accuracy as their multi-view aggregators scale deeper and wider. However, scaling depth for training does not mean every block is indispensable at inference. Existing acceleration efforts for the VGGT family—such as token pruning or merging (e.g., FastVGGT) and post-training quantization (e.g., QuantVGGT)—leave the parameter count intact, leaving the fundamental question of architectural depth redundancy largely unexplored.

Prior studies on LLMs frequently locate removable layers in middle-to-late blocks, while some ViT analyses report deep-layer feature stabilization; yet recent findings show that LLM redundancy shifts with calibration objectives and ViT similarity depends heavily on architecture and pretraining. Consequently, existing heuristics do not prescribe where to prune multi-view 3D geometry transformers. Even after restricting pruning to contiguous blocks, searching over two separated intervals still faces $O(L^4)$ combinatorial complexity, and repairing boundary activation mismatches through knowledge distillation or LoRA fine-tuning requires costly iterative retraining.

Rather than assuming a redundancy pattern a priori, the authors exhaustively map all single-interval deletions across three backbones, four indoor/outdoor datasets, and seven geometric metrics, and build a training-free compression pipeline directly around the observed structure. **Core idea: exploit the VGGT family's universal early-broad / late-narrow two-region redundancy and approximate additivity of interval degradation to cut two-interval pruning search from $O(L^4)$ to $O(L^2)$ (or under one hour via a one-forward-pass CKA proxy), then restore boundary representations with an adaptive, token-type-aware closed-form ridge regression without end-to-end retraining.**

## Method

### Overall Architecture
Targeting the multi-view aggregator of pretrained VGGT ($L=48$), $\pi^3$ ($L=36$), and VGGT-$\Omega$ ($L=48$) while keeping the image encoder and prediction heads unchanged, the framework executes a two-stage training-free pipeline: structured interval selection followed by closed-form boundary recovery. Given roughly 100 calibration scenes, the selector identifies up to two separated contiguous intervals to bypass—either by summing measured single-interval normalized degradations in $O(L^2)$ evaluations or via a one-forward-pass CKA representation proxy. Each removed interval is then repaired sequentially from shallow to deep using adaptive token-type-aware linear mappings fitted in closed form to match intact-model activations.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Pretrained VGGT-Family Aggregator<br/>+ 100 Calibration Scenes"] -->|High-accuracy mode| B["Two-Region Redundancy Probing & Additive Search<br/>Measured single-interval sum O(L²)"]
    A -->|Low-cost mode| C["One-Forward-Pass CKA Proxy<br/>Cached feature similarity + token-region selection"]
    B --> D["Selected Pruning Config<br/>(1 or 2 separated intervals)"]
    C --> D
    D --> E["Adaptive Token-Type-Aware Closed-Form Recovery<br/>Special/patch ridge regression + ρ<20 fallback"]
    E --> F["Compressed Feed-Forward 3D Model<br/>-20.8% to -44.5% params, zero retraining"]
```

### Key Designs

**1. Two-Region Redundancy Probing & Additive Search: cutting two-interval search from $O(L^4)$ to $O(L^2)$**

To measure functional redundancy directly on camera pose (APE, ARE, $\mathrm{RPE}_t$, $\mathrm{RPE}_r$) and dense reconstruction (Acc., Comp., CD) rather than relying on heuristic proxies, the authors evaluate all $\binom{L+1}{2}$ single-interval deletions $F_{-I}$ on the calibration split. Because the seven metrics span different scales, each metric's error increase relative to the intact model is normalized by its largest single-interval degradation $\alpha_m$ and averaged into a unified scalar score:

$$D_{\mathcal{M}}(I) = |\mathcal{M}|^{-1} \sum_{m \in \mathcal{M}} \frac{P_m(F_{-I}) - P_m(F)}{\alpha_m}$$

Across 3,018 configurations spanning all three backbones, four datasets, and seven metrics, a remarkably consistent landscape emerges: low-degradation deletions cluster in two separated zones—a **broad early region** right after the image encoder and a **narrower late region** near the output—whereas intervals spanning the intervening middle blocks are consistently disruptive. This structure restricts the search space to configurations of at most two separated contiguous intervals.

Even within this restricted space, exhaustive search for $L=48$ requires $\binom{L+1}{2}+\binom{L+1}{4}=213,052$ candidates (roughly 5,920 GPU hours on 100 scenes). Crucially, the authors observe approximate additivity: removing an interval $A$ inside the early redundancy region leaves the marginal degradation landscape $D_{\mathcal{M}}(B \mid A)$ closely aligned with the intact landscape $D_{\mathcal{M}}(B)$ (MAE 0.02–0.05, Pearson and Spearman correlations $\ge 0.97$). Scoring two-interval candidates via $\widetilde{D}_{\mathcal{M}}(A \cup B) = D_{\mathcal{M}}(A) + D_{\mathcal{M}}(B)$ requires only single-interval evaluations, reducing search complexity from $O(L^4)$ to $O(L^2)$ (1,176 evaluations for $L=48$, or 6–17 hours on an RTX 6000 Ada). Moreover, allowing a second interval lets larger budgets offload removals to the late region instead of pushing into the early-region boundary, where additivity degrades (MAE rising to 0.12–0.17 in Appendix B).

**2. One-Forward-Pass CKA Proxy: replacing geometric evaluations with cached representation similarity**

When even $O(L^2)$ geometric evaluations are too costly, the authors construct a degradation proxy $\widetilde{D}_q([i,j]) = 1 - s_q(i,j)$ by running just **one intact-model forward pass** per calibration scene to cache layer activations $H_0, \dots, H_L$ and measuring similarity between interval boundaries $(H_{i-1}, H_j)$, retaining the additive two-interval score $\widetilde{D}_q(A \cup B) = 2 - s_q(i,j) - s_q(k,l)$. Among linear CKA, cosine similarity, SVCCA-style CCA, and inverse MSE on VGGT-$\Omega$, cosine and CCA attain slightly higher correlations ($>0.90$) but suffer higher numerical error (MAE $\approx 0.25$, inverse MSE $0.22$), whereas CKA achieves the lowest MAE ($0.12$). Because additive two-interval scoring depends on numerical agreement across intervals rather than rank correlation alone, CKA performs best overall and closely tracks measured-degradation selection on VGGT-$\Omega$ and $\pi^3$.

For VGGT and VGGT-$\Omega$, which contain both special (camera/register) and patch tokens, using either token type alone degrades pruning quality, while neither the all-token similarity matrix $\mathbf{S}_q^{\mathrm{all}}$ nor the equally weighted special–patch average $\mathbf{S}_q^{\mathrm{s-p}} = \frac{1}{2}(\mathbf{S}_q^{\mathrm{special}} + \mathbf{S}_q^{\mathrm{patch}})$ uniformly dominates. Because similarity matrices are already cached, the pipeline simply derives one candidate from each matrix and evaluates both on the calibration split to pick the lower-degradation configuration ($\pi^3$ has only patch tokens and skips this step), reducing total 100-scene calibration time to under one hour.

**3. Adaptive Token-Type-Aware Closed-Form Recovery: resolving heterogeneous token conflicts and ill-conditioning**

Bypassing an interval $[i,j]$ introduces a representation mismatch at its output boundary. Existing training-free linear recovery methods (e.g., Ghost, ReplaceMe) apply a single shared linear map to all tokens. In VGGT and VGGT-$\Omega$, however, global camera/register tokens (only 5 or 17 per frame) are vastly outnumbered by dense patch tokens and may require a distinct optimal linear map $T_s \neq T_p$. Via quadratic least-squares decomposition with $Q_r = \pi_r \Sigma_r$ ($\Sigma_r = \mathbb{E}[x_r^\top x_r] \succ 0$) and $\Delta_T = T_s - T_p$, the authors prove that the excess reconstruction loss of the optimal shared map over separate maps is strictly:

$$\min_{W} \sum_{r \in \{s,p\}} \pi_r L_r(W) - \sum_{r \in \{s,p\}} \pi_r L_r(T_r) = \operatorname{tr}\!\left[\Delta_T^\top (Q_s^{-1} + Q_p^{-1})^{-1} \Delta_T\right]$$

This penalty is strictly positive whenever $T_s \neq T_p$, even under balanced weights ($\pi_s = \pi_p = 1/2$), demonstrating that reweighting alone cannot eliminate the shared-mapping compromise.

Following Ghost's identity-centered ridge formulation, the method fits closed-form maps $W_g = \mathbf{I} + \Delta_g$ for $g \in \{\mathrm{all}, s, p\}$ by solving:

$$(X_g^\top X_g + \lambda \mathbf{I}) \Delta_g = X_g^\top (Y_g - X_g), \qquad \lambda = 10^{-6}$$

Intervals are fitted sequentially from shallow to deep: inputs $X_g$ are collected from the model with all preceding pruning and recovery maps installed, while targets $Y_g$ come from the intact model so cumulative drift is absorbed. Because special tokens are scarce, their Gram matrix $X_s^\top X_s$ can exhibit condition numbers around $10^{16}$, risking ill-conditioned overfitting. The authors introduce a relative-deviation safeguard $\rho = \|W_s - W_{\mathrm{all}}\|_F / \|W_{\mathrm{all}} - \mathbf{I}\|_F$: type-specific mappings $(W_s, W_p)$ are applied only when $\rho < 20$, falling back to the shared map $W_{\mathrm{all}}$ otherwise ($\pi^3$ uses a single map). Closed-form fitting takes only seconds and adds a negligible single matrix multiplication per pruned boundary at inference.

### Loss & Training
No end-to-end retraining or gradient optimization is used. All calibration and evaluation runs are performed on a single NVIDIA RTX 6000 Ada (48 GB). Generalization benchmarks calibrate on 100 30-frame scenes (50 ScanNet + 50 nuScenes), while final deployment models use the calibration splits of all four datasets. Normal-equation statistics are accumulated in FP64, fitted operators are stored and applied in FP32, and outputs are cast back to the residual-stream dtype; the only fixed hyperparameters are $\lambda = 10^{-6}$ and the fallback threshold $\rho < 20$.

## Key Experimental Results

### Main Results
Table 1 reports 30-frame accuracy and system efficiency averaged across the held-out splits of ScanNet, 7Scenes, nuScenes, and Waymo. Parameter counts cover the aggregator only; latency and peak GPU memory measure the full forward pass. At these deployment budgets, measured-degradation and CKA-based selectors choose identical pruning configurations.

| Model & Method | Layers | APE ↓ (m) | ARE ↓ (°) | $\mathrm{RPE}_t$ ↓ (m) | $\mathrm{RPE}_r$ ↓ (°) | Acc. ↓ (m) | Comp. ↓ (m) | CD ↓ (m) | Params ↓ (M) | Latency ↓ (s) | Memory ↓ (GiB) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **VGGT-$\Omega$ (Intact)** | 48 | 0.31 | 9.99 | 0.18 | 0.93 | 1.15 | 1.08 | 1.11 | 605 | 1.98 | 8.2 |
| + FastVGGT | 48 | 0.57 | 11.44 | 0.33 | 1.04 | 1.15 | 1.10 | 1.13 | 605 | 1.70 (-14.0%) | 8.2 |
| + ReplaceMe | 30 | 0.96 | 23.46 | 0.53 | 4.59 | 1.38 | 1.30 | 1.34 | 378 (-37.5%) | 1.57 (-20.9%) | 6.9 (-15.9%) |
| **+ Ours** | 30 | **0.33** | **9.07** | **0.19** | **1.00** | **1.13** | **1.09** | **1.11** | 378 (-37.5%) | 1.58 (-20.4%) | 6.9 (-15.9%) |
| + Ours + FastVGGT | 30 | 0.64 | 11.24 | 0.38 | 1.15 | 1.14 | 1.09 | 1.12 | 378 (-37.5%) | 1.39 (-29.5%) | 6.9 (-15.9%) |
| **$\pi^3$ (Intact)** | 36 | 0.36 | 10.59 | 0.21 | 0.96 | 1.25 | 1.12 | 1.18 | 454 | 1.16 | 6.5 |
| + FastVGGT | 36 | 0.51 | 12.58 | 0.35 | 1.05 | 1.30 | 1.14 | 1.22 | 454 | 0.95 (-18.4%) | 6.5 |
| + ReplaceMe | 20 | 0.73 | 12.99 | 0.35 | 1.32 | 1.27 | 1.17 | 1.22 | 252 (-44.5%) | 0.79 (-32.3%) | 5.3 (-18.5%) |
| **+ Ours** | 20 | **0.37** | **10.92** | **0.22** | **1.13** | **1.27** | **1.14** | **1.20** | 252 (-44.5%) | 0.80 (-30.9%) | 5.3 (-18.5%) |
| + Ours + FastVGGT | 20 | 0.66 | 12.05 | 0.46 | 1.20 | 1.33 | 1.15 | 1.24 | 252 (-44.5%) | 0.69 (-40.9%) | 5.3 (-18.5%) |
| **VGGT (Intact)** | 48 | 0.90 | 9.90 | 0.52 | 1.24 | 1.13 | 1.12 | 1.12 | 605 | 1.78 | 8.8 |
| + FastVGGT | 48 | 1.14 | 12.06 | 0.56 | 1.46 | 1.13 | 1.12 | 1.12 | 605 | 1.40 (-18.8%) | 8.8 |
| + QuantVGGT | 48 | 1.12 | 14.25 | 0.79 | 1.56 | 1.16 | 1.12 | 1.14 | 605 | – | – |
| + ReplaceMe | 38 | 1.23 | 12.27 | 0.51 | **1.27** | **1.12** | 1.14 | 1.13 | 479 (-20.8%) | 1.44 (-19.2%) | 8.2 (-6.8%) |
| **+ Ours** | 38 | 1.12 | **12.05** | **0.48** | 1.38 | **1.12** | 1.15 | 1.13 | 479 (-20.8%) | 1.49 (-14.2%) | 8.2 (-6.8%) |
| + Ours + FastVGGT | 38 | **1.06** | 13.75 | 0.58 | 1.58 | 1.14 | **1.12** | 1.13 | 479 (-20.8%) | 1.23 (-28.9%) | 8.2 (-6.8%) |
| + Ours + QuantVGGT | 38 | 1.34 | 16.04 | 0.68 | 1.57 | 1.15 | 1.17 | 1.16 | 479 (-20.8%) | – | – |

### Ablation Study
Table 2 tests long-sequence generalization by applying the exact models calibrated on 30-frame inputs unchanged to 100- and 200-frame held-out scenes. Accuracy remains stable while relative latency reductions grow with sequence length.

| Model | Frames | Layers | APE ↓ (m) | ARE ↓ (°) | $\mathrm{RPE}_t$ ↓ (m) | CD ↓ (m) | Latency ↓ (s) | Memory ↓ (GiB) |
|---|---|---|---|---|---|---|---|---|
| VGGT-$\Omega$ / Ours | 30 | 48 / 30 | 0.31 / 0.33 | 9.99 / 9.07 | 0.18 / 0.19 | 1.11 / 1.11 | 1.98 / 1.58 (-20.4%) | 8.2 / 6.9 (-15.9%) |
| VGGT-$\Omega$ / Ours | 100 | 48 / 30 | 0.31 / 0.32 | 9.97 / 8.51 | 0.14 / 0.14 | 1.10 / 1.10 | 6.58 / 4.87 (-26.1%) | 11.3 / 10.0 (-11.3%) |
| VGGT-$\Omega$ / Ours | 200 | 48 / 30 | 0.31 / 0.32 | 10.02 / 8.54 | 0.14 / 0.14 | 1.10 / 1.10 | 12.16 / 8.67 (-28.7%) | 13.2 / 11.9 (-9.6%) |
| $\pi^3$ / Ours | 30 | 36 / 20 | 0.36 / 0.37 | 10.59 / 10.92 | 0.21 / 0.22 | 1.18 / 1.20 | 1.16 / 0.80 (-30.9%) | 6.5 / 5.3 (-18.5%) |
| $\pi^3$ / Ours | 100 | 36 / 20 | 0.35 / 0.35 | 9.99 / 10.93 | 0.16 / 0.15 | 1.17 / 1.19 | 4.70 / 2.99 (-36.4%) | 8.0 / 6.9 (-14.1%) |
| $\pi^3$ / Ours | 200 | 36 / 20 | 0.34 / 0.35 | 10.01 / 10.95 | 0.16 / 0.15 | 1.17 / 1.19 | 9.40 / 5.78 (-38.5%) | 9.1 / 7.9 (-12.5%) |
| VGGT / Ours | 30 | 48 / 38 | 0.90 / 1.12 | 9.90 / 12.05 | 0.52 / 0.48 | 1.12 / 1.13 | 1.78 / 1.48 (-14.2%) | 8.8 / 8.2 (-6.8%) |
| VGGT / Ours | 100 | 48 / 38 | 0.86 / 1.08 | 10.03 / 12.25 | 0.40 / 0.36 | 1.11 / 1.13 | 6.68 / 5.62 (-15.8%) | 10.9 / 10.2 (-6.4%) |
| VGGT / Ours | 200 | 48 / 38 | 0.86 / 1.08 | 10.04 / 12.26 | 0.40 / 0.36 | 1.11 / 1.13 | 13.21 / 10.85 (-17.8%) | 12.5 / 11.9 (-5.5%) |

Key component and proxy ablations are summarized below:

| Ablation Axis | Config Compared | Key Metric / Finding | Note |
|---|---|---|---|
| Additivity scope (App. B) | Short early deletion vs boundary-reaching deletion | MAE 0.02–0.05 ($r \ge 0.97$) vs 0.12–0.17 ($r$ down to 0.87–0.90) | Over-pruning the early region weakens late redundancy; justifies two-interval allocation |
| Representation proxies (§4.2, VGGT-$\Omega$) | CKA vs Cosine / CCA vs Inverse MSE | MAE: **0.12** vs ~0.25 vs 0.22 | Cosine/CCA have $>0.90$ correlation, but CKA's low MAE fits additive scoring best |
| Calibration size (App. H) | 10 vs 100 vs >100 scenes | 10 scenes already help; 10→100 improves all 7 metrics; >100 plateaus | 100 scenes strike the best cost–generalization trade-off |
| Token-region handling (App. H) | Special-only / patch-only vs all-token / special–patch mean | Single token type performs poorly; latter two trade wins | Testing just 2 candidates on calibration balances accuracy and $<1$ hr cost |

### Key Findings
- **Strong accuracy–efficiency frontier**: Pruning 18/48, 16/36, and 10/48 aggregator blocks on VGGT-$\Omega$, $\pi^3$, and VGGT reduces aggregator parameters by 20.8–44.5%, 30-frame latency by 14.2–30.9%, and peak memory by 6.8–18.5%. Averaged across backbones, translation error rises by ~0.04 m, rotation error by 0.32°, and CD by 0.01 m; our method beats FastVGGT and QuantVGGT in 18 of 21 backbone–metric pairs and even lowers VGGT-$\Omega$ ARE from 9.99° to 9.07°.
- **Compressibility tracks the redundancy landscape**: VGGT-$\Omega$ and $\pi^3$ possess broad early redundancy regions and tolerate ~38–45% depth reduction, whereas VGGT has a narrower early zone and incurs noticeable trajectory degradation even at 10 removed blocks.
- **Orthogonal composability with token reduction**: Stacking our layer pruning on top of FastVGGT cuts 30-frame latency by 28.9–40.9% while maintaining accuracy broadly comparable to FastVGGT alone, confirming complementarity between depth reduction and token merging.
- **Robust cross-dataset and long-sequence generalization**: Calibration on 100 30-frame scenes from ScanNet + nuScenes transfers cleanly to unseen 7Scenes/Waymo scenes and up to 200-frame sequences, where $\pi^3$ achieves a 38.5% latency reduction.

## Highlights & Insights
- **Counter-intuitive early-dominant two-region redundancy**: Unlike the middle-to-late redundancy commonly reported in LLMs or deep-layer stabilization in ViTs, the VGGT family's earliest aggregator layers are the most removable across DINOv2/DINOv3 encoders, with or without special tokens, and across indoor/outdoor scenes.
- **End-to-end algorithmic progression from empirical discovery**: Rather than stopping at descriptive heatmaps, the authors turn the two-region geometry into a tight search constraint, exploit approximate additivity to drop complexity from $O(L^4)$ to $O(L^2)$, and validate a low-MAE CKA proxy that cuts calibration under one hour with explicit validity bounds.
- **Principled yet guarded token-type-aware closed-form recovery**: The quadratic decomposition cleanly proves that a shared linear map suffers unavoidable excess loss across heterogeneous tokens even under balanced weighting, while the relative-deviation gate ($\rho < 20$) elegantly prevents $10^{16}$-conditioned overfitting on scarce special tokens—a trick directly transferable to any multimodal or vision transformer with `[CLS]`, register, or query tokens.

## Limitations & Future Work
- **Root cause of the redundancy pattern remains open**: The authors note it is not yet clear whether the early-broad/late-narrow pattern arises from alternating frame/global attention design, strong pretrained visual encoders (DINOv2/v3) already supplying rich early representations, or multi-view geometric training dynamics; tracking redundancy throughout training is needed to guide shallower architectures from scratch.
- **Tighter ceiling on vanilla VGGT and quantization interactions**: Vanilla VGGT tolerates fewer removed blocks (10/48 already raises APE from 0.90 m to 1.12 m), CKA diverges from measured degradation beyond 16 removed layers on VGGT, and combining layer pruning with QuantVGGT degrades trajectory accuracy more noticeably (APE 1.34 m, ARE 16.04°).
- **Heuristic fallback threshold and linear boundary form**: The $\rho < 20$ safeguard is empirically chosen and each recovery map is strictly linear; adaptive conditioning-based regularization and fusing boundary matrices into adjacent linear projections to remove runtime hooks remain natural next steps.

## Related Work & Insights
- **vs ReplaceMe (NeurIPS 2025)**: ReplaceMe also pairs interval pruning with linear boundary recovery fused into the preceding FFN, but relies on greedy angular-distance selection and a shared token map, leading to severe geometric drift on 3D tasks (e.g., VGGT-$\Omega$ ARE jumps to 23.46° at 30 layers); our additive two-interval search and token-aware recovery outperform it across nearly all metrics.
- **vs Ghost (2026) / LinearPatch / LLM-Streamline**: Ghost fits identity-centered ridge maps independently per layer using intact activations and a shared token mapping; this paper theoretically proves the shared-map penalty on heterogeneous tokens and improves recovery via sequential shallow-to-deep fitting plus adaptive special/patch separation.
- **vs FastVGGT / QuantVGGT**: Token merging and post-training quantization accelerate compute or reduce precision without shrinking parameter counts; layer pruning directly reduces aggregator parameters and memory and stacks cleanly with FastVGGT.
- **vs ShortGPT / SIMPLER / Gardener**: Single-layer cosine importance, suffix cutoff, and weight-entropy criteria built for LLMs or ViTs fail to exploit the VGGT family's separated early-broad/late-narrow structure and consistently incur higher geometric degradation.

## Rating
- Novelty: ⭐⭐⭐⭐☆ First systematic discovery of the early-broad/late-narrow redundancy structure in feed-forward 3D geometry transformers, paired with theoretically grounded token-aware closed-form recovery.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 3 backbones, 4 indoor/outdoor datasets, 7 pose/geometry metrics, 3,018 probing configs, long-sequence transfer, and orthogonal acceleration baselines.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear narrative progression from empirical probing to fast search, proxy validation, closed-form recovery, and honest discussion of failure regimes.
- Value: ⭐⭐⭐⭐⭐ Practical, training-free compression removing up to 44.5% of aggregator parameters in under an hour of calibration while offering clear insights for future 3D geometry backbone design.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Do Vision Transformers Need All-to-All Attention? Global Communication Through Elastic Learned Cores](do_vision_transformers_need_all-to-all_attention_global_communication_through_el.md)
- [\[NeurIPS 2025\] Uni-LoRA: One Vector is All You Need](../../NeurIPS2025/model_compression/uni-lora_one_vector_is_all_you_need.md)
- [\[ICLR 2027\] Do We Really Need KL Divergence for On-Policy Distillation of Large Language Models?](do_we_really_need_kl_divergence_for_on-policy_distillation_of_large_language_mod.md)
- [\[NeurIPS 2025\] All You Need is One: Capsule Prompt Tuning with a Single Vector](../../NeurIPS2025/model_compression/all_you_need_is_one_capsule_prompt_tuning_with_a_single_vector.md)
- [\[ECCV 2024\] Is Retain Set All You Need in Machine Unlearning? Restoring Performance of Unlearned Models with Out-Of-Distribution Images](../../ECCV2024/model_compression/is_retain_set_all_you_need_in_machine_unlearning_restoring_performance_of_unlear.md)

</div>

<!-- RELATED:END -->
