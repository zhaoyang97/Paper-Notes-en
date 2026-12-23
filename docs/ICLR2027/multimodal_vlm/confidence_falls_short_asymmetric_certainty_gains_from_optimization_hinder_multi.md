---
title: >-
  [Paper Note] Confidence Falls Short: Asymmetric Certainty Gains from Optimization Hinder Multimodal Classification
description: >-
  [ICLR 2027][Multimodal VLM][Modality Imbalance] Identifies optimization-certainty decoupling behind modality imbalance and introduces MaxCR to calibrate strong and weak modality confidence via sparsity monitoring and peak regularization.
tags:
  - ICLR 2027
  - Multimodal VLM
  - Modality Imbalance
  - Confidence Calibration
  - Multimodal Classification
date: 2026-12-19
content_hash: 942d39aa3ae3026f
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/multimodal_vlm/confidence_falls_short_asymmetric_certainty_gains_from_optimization_hinder_multi/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/multimodal_vlm/confidence_falls_short_asymmetric_certainty_gains_from_optimization_hinder_multi/) for clean math rendering, diagrams, and cross-venue search.

# Confidence Falls Short: Asymmetric Certainty Gains from Optimization Hinder Multimodal Classification

**Conference**: ICLR 2027  
**arXiv**: [2609.28165](https://arxiv.org/abs/2609.28165)  
**OpenReview**: [https://openreview.net/forum?id=8k3HVSKemN](https://openreview.net/forum?id=8k3HVSKemN)  
**Area**: Multimodal VLM  
**Keywords**: multimodal classification, modality imbalance, confidence calibration, predictive certainty, peak regularization  
**Web**: [https://en.papernotes.org/ICLR2027/multimodal_vlm/confidence_falls_short_asymmetric_certainty_gains_from_optimization_hinder_multi/](https://en.papernotes.org/ICLR2027/multimodal_vlm/confidence_falls_short_asymmetric_certainty_gains_from_optimization_hinder_multi/)  

## TL;DR
This paper traces modality imbalance in multimodal classification to an intrinsic unimodal optimization-certainty decoupling and proposes Max Confidence Regularization (MaxCR), which monitors modality confidence via nonlinear sparsity and applies asymmetric top-1 peak suppression and excitation to achieve state-of-the-art accuracy and calibration across six benchmarks.

## Background & Motivation
Multimodal learning aims to combine complementary signals across heterogeneous sensors, yet in practice multimodal classifiers frequently suffer from modality imbalance and can even underperform the best unimodal model. Prior remedies largely target optimization dynamics: gradient-modulation methods such as G-Blend, OGM, AGM, and PMR rescale per-modality gradients or learning rates to equalize convergence speeds, while decoupled frameworks like MLA, DI-MML, and ReconBoost separate unimodal updates and inject cross-modal optimization signals. Despite these advances, existing approaches overlook intrinsic unimodal certainty dynamics. Even after gradient rebalancing with OGM on CREMA-D, the strong audio modality retains overly sharp top-1 confidence (0.9232) concentrated on roughly one candidate class, whereas the weak video modality remains underconfident (0.6972) with probability mass spread across multiple classes—a gap that persists on both correctly and incorrectly classified samples.

The underlying tension is that gradient rescaling alone cannot fix asymmetric gains in predictive certainty. Through theoretical analysis (the optimization-certainty decoupling theorem) and directional gradient experiments, the authors show that this discrepancy originates in unimodal label ambiguity rather than multimodal training itself. As a weak modality approaches its Bayes-optimal cross-entropy solution under irreducible conditional label entropy, its population gradient vanishes while stochastic mini-batch variance stays strictly bounded away from zero; as a result, its task gradient becomes nearly orthogonal to the entropy-reduction direction, preventing optimization steps from sharpening predictions. Conversely, the strong modality's task gradient stays positively aligned with entropy reduction, driving overconfidence in both unimodal and multimodal settings and skewing decision-level fusion.

Rather than reshaping gradient norms directly, this paper intervenes at the predictive distribution level using cross-modal supervision so that every modality produces confident yet well-calibrated outputs. **Core idea: track each modality's semantic confidence online with a nonlinear sparsity metric, and whenever the cross-modal gap exceeds a fault-tolerance dead zone, apply Max Suppression to penalize the strong modality's top-1 peak and Max Excitation to sharpen the weak modality's top-1 peak.**

## Method

### Overall Architecture
MaxCR adopts a decoupled unimodal architecture to avoid feature-level gradient conflicts: each modality uses an independent backbone encoder and classifier trained with standard cross-entropy loss. At every training step, the framework computes a smoothed nonlinear sparsity score from each modality's predicted probabilities to measure the confidence gap; whenever the gap reaches the dead-zone threshold, Max Suppression regularizes the overconfident strong modality while Max Excitation sharpens the underconfident weak modality. At inference time, final predictions are obtained by averaging the probability vectors across all modalities.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multimodal Mini-Batch<br/>Decoupled Unimodal Encoders & Classifiers"] --> B["Nonlinear Sparsity Confidence Monitoring<br/>Compute Smoothed Scores & Discrepancy λ"]
    B -->|"gap ≥ dead zone σ"| C["Max Suppression<br/>Penalize Strong Modality Top-1 Peak"]
    B -->|"gap ≥ dead zone σ"| D["Max Excitation<br/>Sharpen Weak Modality Top-1 Peak"]
    B -->|"gap < σ"| E["Standard Cross-Entropy Only"]
    C --> F["Joint CE Update<br/>Average Decision-Level Fusion at Inference"]
    D --> F
    E --> F
```

### Key Designs

**1. Nonlinear Sparsity Confidence Monitoring: sensitive tracking of cross-modal certainty gaps**

Because the confidence disparity between modalities shifts throughout training, MaxCR needs an online indicator that reacts reliably in low-confidence regimes. Standard Shannon entropy is sensitive when probability mass is already concentrated on a few classes, but relatively flat when a weak modality produces near-uniform distributions. To address this, the authors define a sample-level nonlinear sparsity score over all tail classes whose predicted probabilities fall below the uniform threshold $\epsilon = 1/C$ (denoting their count by $L$):

$$s_i^r = \frac{1}{L}\sum_{\boldsymbol{p}_{ij}^r \le \epsilon} \exp\left(-\frac{\boldsymbol{p}_{ij}^r}{\tau}\right)$$

where $\tau \in (0,1]$ scales sensitivity (defaulting to $1/C$). Larger values indicate sharper, more confident predictions with suppressed tail classes. To damp early-stage mini-batch noise while prioritizing the current training state, the batch mean is smoothed with decaying historical weight as $S_t^r = \frac{t-1}{t}\frac{1}{N}\sum_{i \in \boldsymbol{B}_t} s_i^r + \frac{1}{t} S_{t-1}^r$. The adaptive discrepancy ratio is $\lambda = |S_t^a - S_t^v|$ for two modalities, and generalizes to $\lambda = |S_t^r - \bar{S}_t|$ against the cross-modality mean for more than two modalities. Intervention activates only when the gap meets or exceeds a dead zone $\sigma$, avoiding unnecessary perturbation once modalities are balanced.

**2. Max Suppression: curbing strong-modality overconfidence without uniform smoothing**

Driven by strong alignment between cross-entropy and entropy-reduction gradients, the strong modality tends to emit overconfident predictions even on misclassified examples, dominating fusion and hurting generalization. Rather than applying label smoothing—which uniformly dampens the ground-truth target and can induce representation collapse—MaxCR penalizes only the deviation of the top-1 predicted probability from the uniform baseline $1/C$:

$$\mathcal{L}_{sup}(\boldsymbol{x}^r, \boldsymbol{y}) = \frac{1}{N}\sum_{i=1}^N \lambda\left(\max_j \boldsymbol{p}_{ij}^r - \frac{1}{C}\right)$$

Weighted dynamically by $\lambda$ and added to the strong modality's cross-entropy loss, Max Suppression softens excessive prediction peaks while leaving non-peak class structure intact, improving both strong-modality calibration and cross-modal cooperation.

**3. Max Excitation: conservative peak sharpening for underconfident weak modalities**

When a weak modality suffers from optimization-certainty decoupling, cross-entropy updates fail to pull its predictions away from high-ambiguity distributions. MaxCR introduces a symmetric excitation term that pushes the weak modality's top-1 probability above the uniform mean:

$$\mathcal{L}_{exc}(\boldsymbol{x}^r, \boldsymbol{y}) = \frac{1}{N}\sum_{i=1}^N \lambda\left(\frac{1}{C} - \max_j \boldsymbol{p}_{ij}^r\right)$$

Theoretical analysis in Appendix B highlights two properties that separate Max Excitation from standard entropy minimization. First, near uniform predictions, entropy minimization yields only a second-order certainty gain $O(\|\boldsymbol{a}\|^2)$, whereas Max Excitation delivers a first-order certainty gain that accelerates escape from ambiguity. Second, because $\lambda \le 1$, Max Excitation is provably conservative: even when the current top-1 prediction $m \neq y$ is incorrect, the combined gradient of cross-entropy and Max Excitation still strictly increases the ground-truth probability and contracts the wrong-to-true odds ratio at a rate bounded away from zero ($\le -1/C$), preventing the regularizer from overriding cross-entropy correction.

### Loss & Training
During each mini-batch update, if one modality's sparsity score exceeds the other by at least $\sigma = 0.1$, the stronger modality minimizes $\mathcal{L}_s = \mathcal{L}_{CE} + \mathcal{L}_{sup}$ while the weaker modality minimizes $\mathcal{L}_w = \mathcal{L}_{CE} + \mathcal{L}_{exc}$; otherwise both optimize standard $\mathcal{L}_{CE}$. The scaling factor $\tau$ defaults to $1/C$ (tuned over $\{1/C, \dots, 1/(5C)\}$ on validation). Audio-visual benchmarks (CREMA-D, KSounds, VGGSound) use randomly initialized ResNet18 backbones trained with SGD (initial LR $10^{-2}$, momentum 0.9, weight decay $10^{-4}$); trimodal NVGesture uses ImageNet-pretrained I3D encoders with SGD; image-text benchmarks (Twitter, Sarcasm) use BERT and ResNet50 trained with Adam (LR $2\times 10^{-5}$). All results are averaged across three random seeds.

## Key Experimental Results

### Main Results
Evaluated across six audio-visual, image-text, and trimodal (RGB / optical flow / depth) classification benchmarks against 16 fusion and rebalancing baselines (selected representative methods from Table 1; bold marks the best):

| Method | CREMA-D (Acc / MAP) | KSounds (Acc / MAP) | VGGSound (Acc / MAP) | Twitter (Acc / F1) | Sarcasm (Acc / F1) | NVGesture (Acc / F1) |
|------|------|------|------|------|------|------|
| Best Unimodal | 0.6317 / 0.6861 | 0.5562 / 0.5837 | 0.4655 / 0.4701 | 0.7367 / 0.6849 | 0.8136 / 0.8056 | 0.8154 / 0.8183 |
| Concat | 0.6361 / 0.6841 | 0.6455 / 0.7130 | 0.5116 / 0.5352 | 0.7011 / 0.6386 | 0.8286 / 0.8240 | 0.8237 / 0.8270 |
| OGM | 0.6612 / 0.7372 | 0.6582 / 0.7159 | 0.4829 / 0.4978 | 0.7058 / 0.6435 | 0.8360 / 0.8293 | - |
| MMPareto | 0.7487 / 0.8535 | 0.7000 / 0.7850 | 0.5125 / 0.5473 | 0.7358 / 0.6729 | 0.8348 / 0.8284 | 0.8382 / 0.8424 |
| MLA | 0.7943 / 0.8572 | 0.7004 / 0.7945 | 0.5165 / 0.5473 | 0.7352 / 0.6713 | 0.8426 / 0.8348 | 0.8340 / 0.8372 |
| LFM | 0.8362 / 0.9006 | 0.7253 / 0.7897 | 0.5274 / 0.5694 | 0.7501 / **0.7057** | 0.8497 / 0.8457 | 0.8436 / 0.8468 |
| AMSS+ | 0.7030 / 0.7641 | 0.7255 / 0.7913 | - | **0.7558** / 0.6981 | 0.8435 / 0.8377 | 0.8464 / 0.8494 |
| AUG | 0.8515 / 0.9103 | 0.7263 / 0.7901 | 0.5301 / **0.5826** | 0.7512 / 0.6962 | 0.8510 / 0.8458 | 0.8501 / 0.8533 |
| **MaxCR (Ours)** | **0.8531** / **0.9216** | **0.7522** / **0.8102** | **0.5416** / 0.5794 | 0.7517 / 0.6934 | **0.8518** / **0.8459** | **0.8651** / **0.8680** |

### Ablation Study
Controlled comparisons on KSounds covering monitoring metrics, Label Smoothing (LS) vs. Max Suppression, and Entropy Minimization (EM) vs. Max Excitation (from Tables 3–5):

| Dimension | Config | Audio Acc | Video Acc | Multimodal Acc | Note |
|------|------|------|------|------|------|
| Monitor | Confidence | 0.5322 | 0.5354 | 0.7317 | Mean label confidence is least effective |
| Monitor | Entropy | 0.5385 | 0.5443 | 0.7352 | Better than confidence, lags behind sparsity |
| Suppression | w/ LS | 0.5466 | 0.5226 | 0.7286 | Uniform smoothing hurts video collaboration |
| Suppression | w/ Sup | 0.5543 | 0.5520 | 0.7410 | Peak suppression alone beats LS by +1.24% |
| Excitation | w/ EM | 0.5474 | 0.5280 | 0.7248 | Entropy minimization underperforms Max Excitation |
| Excitation | w/ Exc | 0.5481 | 0.5597 | 0.7445 | Strongly boosts weak video modality |
| Full model | **MaxCR (Sparsity + Sup + Exc)** | **0.5570** | **0.5605** | **0.7522** | Both terms synergize for peak accuracy |

On KSounds calibration metrics (Table 2), MaxCR cuts Expected Calibration Error (ECE) from 0.1607 (Naive) and 0.1498 (OGM) down to **0.0384**, reduces NLL from 1.5206 to **0.9195**, and lowers Brier Score from 0.5167 to **0.3466**.

### Key Findings
- Complementary roles of suppression and excitation: removing $\mathcal{L}_{sup}$ degrades the strong audio modality, whereas removing $\mathcal{L}_{exc}$ causes a clear drop in the weak video modality; combining both adds another +0.77% to +1.12% multimodal accuracy on KSounds.
- Bidirectional confidence calibration in practice: on CREMA-D (Table IV), MaxCR tempers average audio top-1 confidence from 0.9234 (Naive) to 0.8768 while lifting video top-1 confidence from 0.6643 to 0.7783 (reducing candidate classes $>1/C$ from 1.6640 to 1.4892), raising fused accuracy from 0.6361 to 0.8531.
- Orthogonal to gradient modulation and computationally light: pairing MaxCR with OGM on KSounds (Table III) raises accuracy slightly further to 0.7530 (audio improves from 0.5570 to 0.5651), while MaxCR shows strong robustness across $\tau \in [1/(5C), 1/C]$ and incurs markedly lower training time than ReconBoost and LFM.
- Generalizes beyond severe imbalance: even on NVGesture, where the three visual modalities are relatively homogeneous and decoupling appears mainly in early epochs, MaxCR reaches 0.8651 Acc / 0.8680 F1, outperforming runner-up AUG by ~1.5 points.

## Highlights & Insights
- Reframing modality imbalance through optimization-certainty decoupling: the paper proves that weak-modality underconfidence stems from intrinsic conditional label entropy driving the certainty-transfer ratio $r_N(\theta) \to 0$, and backs this cleanly with cosine-similarity curves between task and entropy gradients.
- Simple, provably conservative peak regularization: $\mathcal{L}_{sup}$ and $\mathcal{L}_{exc}$ add negligible overhead and no auxiliary networks, yet guarantee via $\lambda \le 1$ that misclassified top-1 peaks cannot reverse cross-entropy correction—a recipe directly transferable to multi-view ensembles and noisy-sensor fusion.
- Purpose-built confidence monitoring: measuring nonlinear sparsity over tail entries ($\le 1/C$) targets the exact near-uniform regime where Shannon entropy loses sensitivity, consistently outperforming entropy and raw confidence on both CREMA-D and KSounds.

## Limitations & Future Work
- Restricted to closed-set classification: both the $1/C$ sparsity threshold and top-1 peak terms rely on a fixed class count $C$; extending MaxCR to open-vocabulary generation, retrieval, or regression requires task-specific certainty measures.
- Simple decision-level fusion: averaging unimodal probabilities at inference leaves out fine-grained cross-modal feature interaction, which may explain why MaxCR slightly trails LFM and AMSS+ on Twitter F1 where text-image semantics interact closely.
- Idealized theoretical scope: Theorem 1 relies on well-conditioned NTK regularity and asymptotic excess risk $\mathcal{E}(\theta) \to 0$, leaving non-asymptotic certainty dynamics across full deep network training for future work.

## Related Work & Insights
- **vs OGM / AGM / PMR (gradient modulation)**: These methods rescale modality gradients or learning rates to match optimization pace, but leave the orthogonality between weak-modality task gradients and entropy reduction untouched; MaxCR calibrates predictive certainty directly, outperforming OGM by +9.4% on KSounds and remaining compatible when combined.
- **vs LFM / MLA / ReconBoost (decoupled & label-intervention methods)**: MLA and ReconBoost resolve modality conflict via alternating or boosting schedules and LFM adds contrastive label-fitting supervision at higher training cost; MaxCR achieves stronger accuracy across most benchmarks with a lightweight scalar regularizer and shorter training time.
- **vs Label Smoothing / Entropy Minimization (generic confidence regularizers)**: Label smoothing uniformly dampens ground-truth probabilities and entropy minimization suffers from weak gradients near uniform predictions and error amplification; MaxCR's cross-modal $\lambda \le 1$ weighting and peak-only design avoid both failure modes empirically and theoretically.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Offers a fresh theoretical and empirical diagnosis of modality imbalance through asymmetric certainty gains, paired with a clean peak-regularization mechanism.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Covers six bimodal and trimodal benchmarks, 16 baselines, calibration metrics (ECE/NLL/Brier), monitoring ablations, LS/EM comparisons, and OGM compatibility.
- Writing Quality: ⭐⭐⭐⭐☆ Clear narrative linking problem observation, theory, empirical validation, and method design, with only minor figure/table cross-reference typos in the main text.
- Value: ⭐⭐⭐⭐☆ Lightweight, plug-and-play, and effective for both classification accuracy and probability calibration in decision-level multimodal systems.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Self-correction Optimization for Interleaved Multimodal Generation](self-correction_optimization_for_interleaved_multimodal_generation.md)
- [\[ICML 2025\] CoCoA-Mix: Confusion-and-Confidence-Aware Mixture Model for Context Optimization](../../ICML2025/multimodal_vlm/cocoa-mix_confusion-and-confidence-aware_mixture_model_for_context_optimization.md)
- [\[ICLR 2027\] Region-Level Policy Optimization for Fine-grained MLLM Perception](region-level_policy_optimization_for_fine-grained_mllm_perception.md)
- [\[NeurIPS 2025\] Rethinking Multimodal Learning from the Perspective of Mitigating Classification Ability Disproportion](../../NeurIPS2025/multimodal_vlm/rethinking_multimodal_learning_from_the_perspective_of_mitig.md)
- [\[CVPR 2026\] Linking Perception, Confidence and Accuracy in MLLMs](../../CVPR2026/multimodal_vlm/linking_perception_confidence_and_accuracy_in_mllms.md)

</div>

<!-- RELATED:END -->
