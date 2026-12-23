---
title: >-
  [Paper Note] From Representation to Readout: Mechanistic Analysis of Membership Signals in Language Models
description: >-
  [ICLR 2027][Interpretability][Membership Inference] Proposes the layer-wise DUG decomposition with difference-in-differences and activation patching, showing SFT shifts both representation and readout whereas RL-based MIAs mainly selectively exempt members from readout suppression, and RLVR contamination dissociates behavioral and likelihood signals.
tags:
  - ICLR 2027
  - Interpretability
  - Membership Inference
  - Mechanistic Interpretability
  - Activation Patching
  - RLVR Contamination
date: 2026-12-19
content_hash: 9049c4bbe44a9b5e
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/interpretability/from_representation_to_readout_mechanistic_analysis_of_membership_signals_in_lan/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/interpretability/from_representation_to_readout_mechanistic_analysis_of_membership_signals_in_lan/) for clean math rendering, diagrams, and cross-venue search.

# From Representation to Readout: Mechanistic Analysis of Membership Signals in Language Models

**Conference**: ICLR 2027  
**arXiv**: [2610.41445](https://arxiv.org/abs/2610.41445)  
**OpenReview**: [https://openreview.net/forum?id=urcLHSoYdD](https://openreview.net/forum?id=urcLHSoYdD)  
**Area**: Interpretability  
**Keywords**: Membership Inference Attack, Mechanistic Interpretability, Representation-Readout Decomposition, Activation Patching, RLVR Data Contamination  
**Web**: [https://en.papernotes.org/ICLR2027/interpretability/from_representation_to_readout_mechanistic_analysis_of_membership_signals_in_lan/](https://en.papernotes.org/ICLR2027/interpretability/from_representation_to_readout_mechanistic_analysis_of_membership_signals_in_lan/)  

## TL;DR
This paper introduces DUG—a layer-wise decomposition into Decodable Information Score, Used Information Score, and Readout Accessibility Gap—paired with difference-in-differences and activation patching, showing that SFT shifts both internal representation and readout for members whereas RL-based MIAs primarily amplify membership signals by selectively exempting members from readout suppression, and that RLVR contamination dissociates behavioral membership effects from likelihood-based MIA signals.

## Background & Motivation
Membership inference attacks (MIAs) determine whether a given example appeared in a large language model's (LLM) training corpus and serve as a primary tool for privacy auditing and benchmark contamination detection. Early approaches relied on output statistics such as loss or perplexity, while recent active methods modify the target model's weights via supervised fine-tuning (SFT) or reinforcement learning (RL, such as ADRA and ADRA+) to elicit latent membership signals. In parallel, white-box interpretability studies of memorization have shown that memorized content corresponds to identifiable, steerable internal representations, yet most of this work studies verbatim reproducibility rather than directly comparing members against non-members or explaining what training interventions actually change inside the model.

The core tension is that an observed membership signal can arise either because training writes additional member-specific information into internal representations, or because it exposes pre-existing information more strongly through the model's unembedding readout. Binary linear probes on the residual stream show that membership is linearly decodable—peaking at 0.78 AUROC on WikiMIA-2024-Hard and exceeding chance on Tulu3 post-training subsets—but binary probing cannot separate representation encoding from readout exposure and loses resolution under light contamination (yielding only 0.30–0.55 AUROC on Olympia Math with no clear SFT gain). Moreover, practical post-training contamination often occurs under reinforcement learning with verifiable rewards (RLVR), where the reward depends only on the final answer rather than a reference solution, leaving open whether its internal mechanism resembles active RL reconstruction attacks.

To resolve this, the authors shift from sequence-level binary classification to token-level target-predictive information, measuring how much information about each next target token a linear probe can decode from the residual stream versus how much the model's own frozen unembedding reads out. **Core idea: formulate the layer-wise DUG triad (Decodable Information $D$, Used Information $U$, and Readout Accessibility Gap $G=D-U$), pair it with member-versus-non-member difference-in-differences (DiD) to strip out shared training drift, and use activation steering and bidirectional activation patching to causally localize how different training paradigms shape membership signals.**

## Method

### Overall Architecture
The mechanistic analysis pipeline takes a base model $\theta_0$ and a trained model $\theta_a$ (obtained via SFT, ADRA/ADRA+, or RLVR) and teacher-forces both on contexts and target suffixes across a shared partition of members $\mathcal{M}$ and non-members $\mathcal{N}$, pairing each target token with the preceding residual-stream vector at every layer. The workflow proceeds through four stages: cross-fitted layer-wise DUG scoring on a shared restricted vocabulary, difference-in-differences isolation of member-specific shifts, boundary testing via RLVR contamination and inference-time activation steering, and bidirectional activation patching to causally localize the intermediate layers where the membership-specific readout effect forms.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Base & Trained Models<br/>Teacher-Forcing on Member/Non-Member Suffixes"] --> B["DUG Layer-Wise Decomposition<br/>Linear Probe D / Logit Lens U / Gap G"]
    B --> C["Difference-in-Differences Isolation<br/>Member Shift Minus Non-Member Shift (DiD)"]
    C -->|Supervision Dependence| D["RLVR Contamination & Steering Tests<br/>Behavior-Likelihood Split & Linear Stability"]
    C -->|Causal Localization| E["Bidirectional Activation Patching<br/>Forward/Reverse Suffix Residual Swaps"]
    D --> F["Mechanistic Diagnosis: Representation vs. Readout"]
    E --> F
```

### Key Designs

**1. DUG Layer-Wise Decomposition: Separating Encoded Information from Model Readout**

To overcome the conflation and low sensitivity of binary probing under light contamination, each question's target suffix is decomposed into token-level pairs of preceding residual-stream activation and ground-truth next token, cross-fitted via 5-fold GroupKFold grouped by question. Within each fold, an intercept-only null baseline estimates the marginal target-token distribution with cross-entropy $\mathcal{L}_{\mathrm{null}}$. At each layer $\ell$, a linear probe $q_\phi(y \mid h)$ measures the **Decodable Information Score** $D(\ell)$, while projecting the residual stream through the model's frozen final layer norm $\mathrm{LN}_f$ and unembedding matrix $W_U$ (the logit lens) measures the **Used Information Score** $U(\ell)$; their difference defines the **Readout Accessibility Gap** $G(\ell)$:

$$D(\ell) = \frac{1}{|\mathcal{S}_{\mathrm{ev}}|}\sum_{i\in\mathcal{S}_{\mathrm{ev}}}\!\big[\mathcal{L}_{\mathrm{null}}(y_i^\star)-\mathcal{L}_\phi^{(\ell)}(y_i^\star)\big], \quad U(\ell) = \frac{1}{|\mathcal{S}_{\mathrm{ev}}|}\sum_{i\in\mathcal{S}_{\mathrm{ev}}}\!\big[\mathcal{L}_{\mathrm{null}}(y_i^\star)-\mathcal{L}_{\mathrm{lens}}^{(\ell)}(y_i^\star)\big], \quad G(\ell) = D(\ell) - U(\ell)$$

The authors deliberately choose the parameter-free logit lens over a tuned lens for two empirically validated reasons: a tuned lens learns per-layer affine translators to match the final-layer distribution, thereby absorbing downstream computation so that $U_{\mathrm{tuned}}$ exceeds $D$ at every layer ($G < 0$ everywhere); and its trainable bias captures fold-level final-layer confidence differences between members and non-members, injecting a spurious 0.196-nat member/non-member gap even at layer 0 (falling to 0.005 nats at the final layer). To prevent massive over-parameterization over full vocabularies (such as Qwen2-7B's 152,064 tokens), the probe, logit lens, and null baseline are all restricted to the dataset's observed suffix vocabulary plus a single UNK class, keeping $D$, $U$, and $G$ directly comparable.

**2. Difference-in-Differences Isolation: Separating Member-Specific Effects from General Drift**

Because post-training alters representations and output calibration globally—for instance, RL methods broadly suppress logit-lens scores on reference suffixes—raw post-training scores on members conflate general distribution shifts with membership effects. For any metric $X \in \{D, U, G\}$, the authors compute each question's training-induced change $\Delta X_p(\ell) = X(\ell,p;\theta_a) - X(\ell,p;\theta_0)$ and take the difference between member and non-member averages as the Difference-in-Differences (DiD):

$$\mathrm{DiD}[X](\ell) = \frac{1}{|\mathcal{M}|}\sum_{p\in\mathcal{M}}\Delta X_p(\ell) - \frac{1}{|\mathcal{N}|}\sum_{p\in\mathcal{N}}\Delta X_p(\ell)$$

Linearity guarantees $\mathrm{DiD}[G] = \mathrm{DiD}[D] - \mathrm{DiD}[U]$ and allows isolating the pure RL effect when RL attacks are initialized from an SFT (1 epoch) checkpoint simply by subtracting the SFT curve. This decomposition exposes a sharp divergence: SFT raises both $\mathrm{DiD}[D]$ and $\mathrm{DiD}[U]$ with more epochs, whereas ADRA and ADRA+ suppress readout overall ($\Delta U$ down to $-0.83$ nats) yet suppress members far less than non-members, producing a strong positive $\mathrm{DiD}[U]$ with negligible $\mathrm{DiD}[D]$.

**3. RLVR Contamination & Steering Tests: Bounding Likelihood Signals and Linear Control**

To test whether RL readout amplification depends on rewards explicitly referencing the target text $y^\star$, the authors construct an exposure-matched RLVR contamination study on MATH-500 by mixing 64 member prompts into 640 GRPO prompts (10%) and rewarding only symbolic final-answer correctness plus a `\boxed{}` format bonus. Although RLVR opens a clear behavioral accuracy gap between members and non-members, cross-entropy on $y^\star$ increases equally for both groups (gap below 0.01 nats), neutralizing likelihood-based MIAs. In parallel, the authors test whether inference-time activation steering can replicate weight-level readout amplification: for SFT, the layer-24 member-minus-non-member mean activation direction is highly stable (0.96 bootstrap cosine consistency), yet single-layer injection decays to 5% residual magnitude by the final layer (versus 75% for random directions), requiring sustained injection across layers 24–27 to achieve a modest 0.60 AUROC; for RL-based MIAs, direction consistency drops to 0.44–0.54 across the full residual stream, LoRA subspace, and leading $\Delta h$ principal component because the dominant rank-one shift (78–95% of variance) is shared by members and non-members.

**4. Bidirectional Activation Patching: Causal Localization to Intermediate Layers**

Because DUG and DiD are observational, the authors run bidirectional activation patching to causally locate where RL-based MIA forms its member-specific readout effect. Running $\theta_0$ and $\theta_a$ in parallel on the same input, they swap the residual stream solely at suffix token positions at layer $\ell$ to obtain a forward-patched model $\theta_{\mathrm{fwd},\ell}$ ($\theta_0$ receiving $\theta_a$'s activations) and a reverse-patched model $\theta_{\mathrm{rev},\ell}$ ($\theta_a$ receiving $\theta_0$'s activations). Using the full-vocabulary negative cross-entropy $-L_{\mathrm{out}}$, they define forward and reverse patching ratios:

$$R_{\mathrm{fwd}}(\ell) = \frac{\mathrm{DiD}[-L_{\mathrm{out}}](\theta_{\mathrm{fwd},\ell})}{\mathrm{DiD}[-L_{\mathrm{out}}]}, \qquad R_{\mathrm{rev}}(\ell) = \frac{\mathrm{DiD}[-L_{\mathrm{out}}](\theta_{\mathrm{rev},\ell})}{\mathrm{DiD}[-L_{\mathrm{out}}]}$$

A significantly negative $R_{\mathrm{fwd}}(\ell) - R_{\mathrm{rev}}(\ell)$ indicates that the membership-specific effect has not yet formed by layer $\ell$, whereas a significantly positive value indicates it is already established before layer $\ell$, pinpointing the causal formation window to intermediate layers.

### Loss & Training
Probes are trained with 5-fold GroupKFold cross-validation grouped by problem, using full-rank linear probes on AIME (1,328 classes) and Olympia Math (2,630 classes) and rank $r=256$ on WikiMIA-2024-Hard (6,005 classes). Per-layer weight decay is selected from $\{10^{-4}, 10^{-3}, 10^{-2}, 10^{-1}\}$ as the smallest value keeping the shuffled-label control within $|D_{\mathrm{shuffle}}| \le 0.05 H_{\mathrm{pool}}$ (0.270, 0.295, and 0.338 nats across the three datasets), with 95% confidence intervals computed from 1,000 independent problem-level bootstrap resamples. In the RLVR study, GRPO samples $G=32$ rollouts per prompt with verifiable reward $r^{(i)} = \mathbf{1}[\mathrm{verify}(\hat{y}^{(i)}, a^\star)] + 0.05\,\mathbf{1}[\hat{y}^{(i)}\text{ contains }\texttt{\textbackslash boxed\{\}}]$, using 64 prompts per optimizer step so steps 10 and 20 match 1 and 2 SFT epochs in member exposure until policy entropy drops below half its step-1 value.

## Key Experimental Results

### Main Results
Experiments span controlled post-training contamination (Tulu2-7B on AIME and Olympia Math), pre-training temporal splits (Qwen2-7B on WikiMIA-2024-Hard), and general RLVR contamination (Qwen2-7B on MATH-500). The table below summarizes MATH-500 likelihood MIA results (Table 1 in the paper) alongside cross-setting DUG DiD measurements:

| Setting / Model | Loss AUROC ($\Delta$) | Min-k% AUROC ($\Delta$) | Deep $\mathrm{DiD}[D]$ | Deep $\mathrm{DiD}[U]$ | Core Observation |
|-----------------|-----------------------|-------------------------|------------------------|------------------------|------------------|
| MATH-500 Base ($\theta_0$) | 0.491 (–) | 0.492 (–) | 0.000 | 0.000 | Members and non-members indistinguishable |
| MATH-500 SFT 1ep | 0.661 (+0.170) | 0.683 (+0.191) | – | – | Direct text fitting rapidly boosts MIA |
| MATH-500 SFT 2ep | 0.908 (+0.417) | 0.916 (+0.424) | +0.042 | +0.182 | Clear member shift in both representation and readout |
| MATH-500 RLVR (mid, step 10) | 0.493 (+0.002) | 0.490 (-0.002) | – | – | Likelihood MIA remains at chance |
| MATH-500 RLVR (later, step 20) | 0.494 (+0.003) | 0.500 (+0.008) | +0.002 | +0.028 | Behavioral accuracy gap widens to +0.082 without likelihood signal |
| AIME ADRA+ (Tulu2-7B) | – | – | ≈0 | +0.18 (+0.185) | Broad readout suppression with selective member exemption |
| Olympia Math ADRA+ (Tulu2-7B) | – | – | ≈0 | +0.20 | Persists at +0.20 nats even relative to SFT 1ep |

### Ablation Study
The table below consolidates the key diagnostic experiments: layer-wise RLVR shifts (Table 2), causal patching and sub-window $\mathrm{DiD}[D]$ (Table 3), activation steering, and the tuned-lens control:

| Diagnostic / Config | Key Metric Values | Mechanistic Interpretation |
|---------------------|-------------------|----------------------------|
| RLVR Layer-Wise Shift (L8 → L16 → L28) | $\Delta D$: $-0.010 \to -0.014 \to -0.083$; $\Delta U$: $+0.079 \to +0.217 \to -0.525$ | RLVR strongly reshapes readout (final layer $-0.53$ vs. SFT $-0.13$) uniformly across members and non-members |
| Activation Patching $R_{\mathrm{fwd}}-R_{\mathrm{rev}}$ (L8) | AIME $[-1.410, -0.481]$; Olympia Math $[-1.201, -0.627]$ | Significantly negative at L8: member-specific readout effect has not yet formed |
| Activation Patching $R_{\mathrm{fwd}}-R_{\mathrm{rev}}$ (L20) | Olympia Math $[+0.307, +0.931]$; AIME $[-3.036, +0.594]$ (near-zero denom.) | Effect forms between L8 and L20 on Olympia Math, and after L8 on AIME |
| Sub-Window $\mathrm{DiD}[D]$ (L4 / L8) | AIME L4 $-0.0013$ (0 in CI), L8 $+0.0218$; Olympia L4 $+0.0005$, L8 $-0.0045$ (0 in CI) | 3 of 4 cells cross zero, confirming readout amplification of existing signals (with minor storage on AIME L8) |
| Activation Steering (SFT vs. RL-based MIA) | SFT consistency 0.96 (L24–27 AUROC 0.60); RL consistency 0.44–0.54 | RL's member-specific readout effect is not a stable linear direction; dominant $\Delta h$ (78–95% var.) is shared |
| Tuned Lens vs. Logit Lens Control | Tuned Lens L0 spurious member gap 0.196 nats (final 0.005 vs. Logit Lens 0.004) | Trainable readout heads inject non-representational membership bias, justifying frozen Logit Lens |

### Key Findings
- **Mechanistic split between SFT and RL-based MIAs**: Across training regimes, overall decodable information moves little ($\Delta D \in [-0.10, +0.05]$ nats) compared with readout ($\Delta U \in [-0.75, +0.25]$ nats, dropping to $-0.83$ nats under RL). Under DiD, SFT increases both $\mathrm{DiD}[D]$ and $\mathrm{DiD}[U]$ with training epochs, whereas ADRA/ADRA+ suppresses readout broadly while selectively sparing members, driving positive $\mathrm{DiD}[U]$ without a corresponding $\mathrm{DiD}[D]$ shift.
- **Behavior-likelihood dissociation under RLVR contamination**: RLVR trains effectively—pool accuracy climbs from 54.9% to 71.8% and 59 of 64 members receive nonzero-advantage updates—and creates a clear behavioral gap: across 32 completions per question, member accuracy rises from 0.141 to 0.170 while non-member accuracy drops from 0.132 to 0.088, expanding the gap from 0.009 to 0.082 (95% CI $[+0.008, +0.159]$). Yet because the reward never touches the reference solution $y^\star$, loss on $y^\star$ increases identically for members and non-members (+0.24 nats at step 10, +0.56 at step 20; gap below 0.01 nats vs. $-0.16$ nats under SFT), leaving Loss and Min-k% attacks near chance.
- **Weaker RL amplification in pre-training settings**: On WikiMIA-2024-Hard, SFT reproduces the post-training pattern while ADRA+ yields much weaker readout amplification. This tracks both the difficulty of amplifying pre-training exposure and the chance-level Min-K%++ prior gating ADRA+ (50.6 AUROC on WikiMIA vs. 78.3 on AIME and 60.2 on Olympia Math).

## Highlights & Insights
- **Decomposing "memorization" into representation encoding versus readout exposure via token-level DUG + DiD**: Rather than treating membership as a monolithic binary label, DUG compares a cross-fitted linear probe against the frozen logit lens over an identical restricted vocabulary and null baseline, then applies DiD to cancel global drift—revealing that active RL MIAs work through selective exemption from readout suppression rather than writing new member representations.
- **A concrete methodological warning against tuned lenses in comparative auditing**: Appendix B demonstrates that tuned lenses not only invert the readout gap by absorbing downstream computation, but also leak final-layer confidence differences back into layer 0 through their learned bias (creating a 0.196-nat artifact). Any white-box privacy or contamination audit comparing two groups should avoid trainable readout translators.
- **Clarifying the supervision boundary of likelihood-based MIAs**: The RLVR study proves that likelihood-based MIAs fail not because RL lacks membership traces, but because likelihood metrics only detect training signals that directly depend on the evaluated reference text $y^\star$. This directly motivates shifting RLVR contamination audits toward non-likelihood behavioral or reasoning-structure detectors.

## Limitations & Future Work
- **Small sample sizes and older 7B backbones**: To ensure clean contamination control without undisclosed pre-training overlap, evaluations rely on older 7B models (Tulu2-7B, Qwen2-7B) and small light-contamination splits (32 examples per seed on AIME; 64 members and 64 non-members on Olympia Math and MATH-500), leaving scaling to larger frontier models and heavier contamination untested.
- **Coarse causal granularity and noisy patching ratios on AIME**: Activation patching intervenes on the full suffix residual stream at selected layers (chiefly L8 and L20) without isolating specific attention heads or MLP sub-blocks, and the near-zero $\mathrm{DiD}[-L_{\mathrm{out}}]$ denominator on AIME leaves the L20 patching interval inconclusive ($[-3.036, +0.594]$).
- **Likelihood-only scope in the RLVR case study**: Only Loss and Min-k% attacks are evaluated under RLVR contamination; extending the mechanistic framework to non-likelihood RLVR detectors (such as policy-collapse or structural-convergence audits) remains open for future work.

## Related Work & Insights
- **vs ADRA / ADRA+ (Yin et al., 2026)**: ADRA and ADRA+ introduced RL-based active reconstruction to elicit latent membership signals; this paper opens the black box to show that they leave decodable information $D$ largely unchanged and instead operate via selective exemption from readout suppression localized to intermediate layers (L8–L20), modulated by Min-K%++ prior quality.
- **vs Tuned Lens (Belrose et al., 2025)**: While tuned lenses provide smoother layer-wise predictions than logit lenses, this paper proves that their trainable affine parameters introduce spurious member/non-member gaps in early layers, making the frozen logit lens cleaner for comparative mechanistic studies.
- **vs RLVR Contamination Auditing (Tao et al., 2025; Zhang et al., 2026; Liu et al., 2026)**: Recent work shows RLVR leaves behavioral traces via policy collapse and reasoning convergence; this paper complements those findings mechanistically by demonstrating that when rewards exclude reference solutions, behavioral gaps emerge while reference-text likelihood and deep $\mathrm{DiD}[D/U]$ remain uninformative for likelihood-based MIAs.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Introduces a clean token-level representation-vs-readout decomposition (DUG + DiD) that resolves an important blind spot in membership inference interpretability.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers SFT, active RL MIAs, pre-training splits, and general RLVR contamination alongside steering, patching, and tuned-lens controls, though limited to 7B models and small light-contamination sets.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear narrative progression from binary-probe limitations to DUG, RLVR dissociation, steering failure, and causal localization with rigorous bootstrap CIs.
- Value: ⭐⭐⭐⭐☆ Supplies a reusable diagnostic toolkit and sharp methodological lessons for LLM privacy auditing, contamination detection, and mechanistic interpretability.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ACL 2025\] Mechanistic Interpretability of Emotion Inference in Large Language Models](../../ACL2025/interpretability/mechanistic_interpretability_of_emotion_inference_in_large_language_models.md)
- [\[ACL 2025\] Reasoning Circuits in Language Models: A Mechanistic Interpretation of Syllogistic Inference](../../ACL2025/interpretability/reasoning_circuits_in_language_models_a_mechanistic_interpretation_of_syllogisti.md)
- [\[ACL 2026\] Fine-Grained Analysis of Shared Syntactic Mechanisms in Language Models](../../ACL2026/interpretability/fine-grained_analysis_of_shared_syntactic_mechanisms_in_language_models.md)
- [\[ICLR 2027\] A Theory of Platonic Representations in Language Models](a_theory_of_platonic_representations_in_language_models.md)
- [\[ICLR 2026\] On the Predictive Power of Representation Dispersion in Language Models](../../ICLR2026/interpretability/on_the_predictive_power_of_representation_dispersion_in_language_models.md)

</div>

<!-- RELATED:END -->
