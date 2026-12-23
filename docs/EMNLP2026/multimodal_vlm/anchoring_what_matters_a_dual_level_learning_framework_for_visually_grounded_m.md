---
title: >-
  [Paper Note] Anchoring What Matters: A Dual-Level Learning Framework for Visually-Grounded Multimodal Reasoning
description: >-
  [EMNLP 2026][Multimodal VLM][RLVR] PIVOT introduces a dual-level reinforcement learning framework for large vision-language models, preserving valuable trajectories via self-calibrated experience replay and reinforcing perception and reasoning pivots via vision-guided advantage allocation.
tags:
  - EMNLP 2026
  - Multimodal VLM
  - RLVR
  - Multimodal Reasoning
  - Experience Replay
  - Advantage Allocation
date: 2026-11-10
content_hash: 7f927b877abc8ad2
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/multimodal_vlm/anchoring_what_matters_a_dual_level_learning_framework_for_visually_grounded_m/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/multimodal_vlm/anchoring_what_matters_a_dual_level_learning_framework_for_visually_grounded_m/) for clean math rendering, diagrams, and cross-venue search.

# Anchoring What Matters: A Dual-Level Learning Framework for Visually-Grounded Multimodal Reasoning

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.1051/)  
**Code**: [https://github.com/simon-sxx/PIVOT](https://github.com/simon-sxx/PIVOT)  
**Area**: Multimodal VLM  
**Keywords**: Multimodal Reasoning, Reinforcement Learning, RLVR, Experience Replay, Advantage Allocation  
**Web**: [https://en.papernotes.org/EMNLP2026/multimodal_vlm/anchoring_what_matters_a_dual_level_learning_framework_for_visually_grounded_m/](https://en.papernotes.org/EMNLP2026/multimodal_vlm/anchoring_what_matters_a_dual_level_learning_framework_for_visually_grounded_m/)  

## TL;DR
Addressing the dual-level optimization bottleneck in multimodal RLVR—where valuable visually-grounded trajectories are discarded and uniform token advantage allocation dilutes critical perceptual and logical steps—PIVOT introduces self-calibrated experience replay as retrospective anchors alongside vision-guided advantage allocation based on counterfactual support and entropy-gated future impact, delivering strong empirical gains on multimodal reasoning benchmarks.

## Background & Motivation
Reinforcement learning with verifiable rewards (RLVR) has emerged as a cornerstone post-training paradigm for enhancing complex reasoning in large language models and large vision-language models (LVLMs). However, transferring standard text-based RLVR algorithms directly into the multimodal realm exposes severe optimization bottlenecks: due to the exponentially expanded search space across visual and linguistic modalities, sampling a high-quality reasoning trajectory that genuinely grounds visual evidence into coherent multi-step logical deductions is rare and computationally expensive. Yet, under the prevailing RLVR training mechanics, these sparse but exceptionally informative learning signals are neither adequately preserved nor effectively exploited.

This inefficiency manifests across two interconnected structural levels. At the trajectory level, standard on-policy RL algorithms discard all generated rollouts immediately after a single policy update. High-value trajectories that explicitly demonstrate how to tether visual observations to rigorous deductive steps contain far richer information than a sparse binary outcome reward, making indiscriminate rollout abandonment a profound waste of optimization signals. At the token level, outcome-based RLVR broadcasts an identical scalar advantage to every token across an entire response. Because multimodal reasoning chains are intrinsically heterogeneous—with certain tokens serving as critical perceptual anchors or branch decision points while others are mere syntactic filler—uniform credit assignment dilutes optimization strength, preventing the model from reinforcing pivotal visual perception or logical transition tokens.

Resolving these compounding dilemmas requires an optimization architecture that anchors policy updates to both reliable past experiences and fine-grained visual reasoning steps. **Core idea: propose PIVOT, a dual-level learning framework that introduces variance-driven, self-calibrated experience replay to preserve high-quality rollouts as non-invasive retrospective anchors, while dynamically modulating token advantages via local counterfactual visual residuals and entropy-gated future influence to concentrate gradients on pivotal reasoning steps.**

## Method

### Overall Architecture
The PIVOT architecture augments the standard multimodal RLVR training loop with two synergistic mechanisms: trajectory-level Self-Calibrated Experience Replay (SER) and token-level Vision-Guided Advantage Allocation (VAA). During policy exploration on multimodal prompts (query and image), candidate responses are collected into an experience pool. SER selects frontier prompts via empirical variance and filters out the lowest-entropy and highest visual dependency trajectories as retrospective anchors, guiding policy exploration through a self-calibration contrastive margin loss. Concurrently, VAA computes local counterfactual visual support using random patch masking and integrates it with an entropy-gated, detrended future support score to construct a refined visual utility score. This score modulates scalar token advantages under strict sign protection, ensuring that policy gradients selectively amplify critical perception and reasoning tokens.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multimodal Input<br/>Image I + Query q"] --> B["Self-Calibrated Experience Replay<br/>Variance sampling + entropy/visual filtering"]
    B --> C["Experience Calibration Loss<br/>Stop-gradient anchor + dynamic margin comparison"]
    A --> D["Local Counterfactual Visual Support<br/>Image perturbation residual ct = 1 - p(yt|corrupt)/p(yt|orig)"]
    D --> E["Entropy-Gated Future Visual Influence<br/>Discounted accumulation Ft + entropy gate ut + OLS detrending"]
    E --> F["Sign-Protected Advantage Modulation<br/>Modulate uniform advantage to A_final preserving outcome sign"]
    C --> G["Joint Policy Gradient Optimization<br/>L_final = L_RLVR(A_final) + lambda * L_exp"]
    F --> G
```

### Key Designs

**1. Self-Calibrated Experience Replay: Variance-driven curriculum sampling and dual-metric anchor selection**
To prevent discarding high-value trajectories that are non-trivial to generate in the expanded multimodal space, SER establishes an experience buffer $\mathcal{B}: x^* \mapsto \{\hat{p}(x^*), Y^+\}$ tracking the empirical success probability and successful responses. To prioritize frontier problems where learning potential is highest, prompts are sampled according to their reward variance $\hat{p}(x^*)(1-\hat{p}(x^*))$, naturally creating a curriculum focused on partially solved tasks. For a selected prompt, the optimal historical anchor $y_{\text{exp}}$ is identified via a two-stage filter: candidate responses in $Y^+$ are first ranked by trajectory entropy $H(y) = \frac{1}{T}\sum_{t=1}^T H(\pi_\theta(\cdot|q, I, y_{<t}))$ to retain the lowest-entropy top $\alpha=50\%$ for deductive stability, and then the response maximizing visual dependency $V(y) = \frac{1}{T}\sum_{t=1}^T D_{KL}(\pi_\theta(\cdot|q, I, y_{<t}) \parallel \pi_\theta(\cdot|q, \tilde{I}, y_{<t}))$ is selected as the unguided retrospective anchor $y_{\text{exp}}$.

**2. Experience Calibration Loss: Soft-constrained contrastive margin against retrospective anchors**
Rather than directly applying off-policy gradient updates or supervised fine-tuning—which risk policy drift and stifling exploratory freedom—the replayed trajectory serves as an anchor in a self-calibration objective. Given a newly generated trajectory $y_i^{\text{cur}}$ and the historical anchor $y_{\text{exp}}$, the log-confidence gap is computed as $\Delta \ell_i = \log \pi_\theta(y_i^{\text{cur}} | q, I) - \text{sg}[\log \pi_\theta(y_{\text{exp}} | q, I)]$, where the stop-gradient operator $\text{sg}[\cdot]$ prevents backpropagating through the anchor. The calibration loss is formulated as:

$$L_{\text{exp}} = |A_i| \cdot \text{softplus}(-s \cdot \Delta \ell_i)$$

where $s \in \{+1, -1\}$ indicates whether $y_i^{\text{cur}}$ achieved a correct verified outcome, and $|A_i|$ denotes the group advantage magnitude. When current exploration succeeds ($s=+1$), the objective smoothly rewards superior confidence with decaying gradients via softplus; when current exploration fails ($s=-1$), the proven historical anchor acts as a performance floor, penalizing the flawed response until its confidence falls safely below the anchor.

**3. Local Counterfactual Visual Support: Zero-mean signed probability residual for direct perceptual grounding**
To measure whether a token relies genuinely on visual input without introducing positive length bias, the method avoids non-negative log-likelihood gaps and instead defines the counterfactual visual support as $c_t = 1 - \frac{q_t(y_t)}{p_t(y_t)}$, where $p_t(y_t) = \pi_\theta(y_t | q, I, y_{<t})$ and $q_t(y_t) = \pi_\theta(y_t | q, \tilde{I}, y_{<t})$ represent predictive probabilities conditioned on the original image and a randomly patch-masked corrupted image $\tilde{I}$. Crucially, the expectation under the original policy distribution is zero: $\mathbb{E}_{y \sim p_t}[c_t(y)] = 0$. Consequently, the correction induces an unbiased policy gradient modification:

$$\mathbb{E}_{y \sim p_t}[c_t(y)\nabla_{z_t} \log p_t(y)] = p_t - q_t$$

Tokens with $c_t > 0$ correspond to genuine visual perception, $c_t \approx 0$ marks language priors and routine connectors, and $c_t < 0$ suppresses visual hallucinations where the corrupted condition was erroneously favored.

**4. Entropy-Gated Future Visual Influence: Downstream credit assignment with position detrending**
Evaluating only immediate perceptual grounding overlooks reasoning tokens that are not visual descriptors themselves but act as vital logical gateways enabling subsequent visual deductions. To capture this delayed utility, the module computes a discounted future visual score $F_t = \frac{\sum_{k>t} \gamma^{k-t-1}c_k}{\sum_{k>t} \gamma^{k-t-1}}$ over a localized window $W=32$ with discount factor $\gamma=0.8$. It gates this score using a nonlinear entropy gate $u_t = 1 - \exp(-H_t / \bar{H})$, placing higher credit on high-entropy decision points. To prevent systematic positional bias across varying sequence lengths, an ordinary least squares (OLS) linear trend over relative token position is subtracted: $\text{Detrending}(u_t F_t) = u_t F_t - (\alpha_i + \beta_i r_{i,t})$, yielding the final composite token visual utility $U_t = c_t + \lambda \cdot \text{Detrending}(u_t F_t)$.

**5. Sign-Protected Advantage Modulation: Non-reversing token credit reallocation**
To ensure that modulating token advantages according to visual utility does not invert the macro-level reinforcement signal of positive and negative rollouts, the uniform group advantage $\hat{A}_{i,t}$ is updated to $\hat{A}'_{i,t} = \hat{A}_{i,t} + \beta |\hat{A}_{i,t}| U_t$ with scaling factor $\beta$, followed by strict sign protection:

$$\hat{A}^{\text{final}}_{i,t} = \begin{cases} \max(\hat{A}'_{i,t}, 0), & \text{if } R_i = 1 \\ \min(\hat{A}'_{i,t}, 0), & \text{if } R_i = 0 \end{cases}$$

This ensures positive rollouts are never penalized and failed responses never rewarded on any token. All advantage modulation operations are detached from the autograd graph, feeding directly as fixed weights into the surrogate policy gradient loss.

### Loss & Training
The final optimization objective unifies the RLVR loss under modulated token advantages with the self-calibration experience loss: $L_{\text{final}}(\theta) = L_{\text{RLVR}}(\theta; \hat{A}^{\text{final}}_{i,t}) + \lambda_{\text{exp}} L_{\text{exp}}(\theta)$ with balancing weight $\lambda_{\text{exp}} = 0.1$. Built upon the DAPO framework, the model uses a learning rate of $1\times 10^{-6}$, a rollout batch size of 384, and a maximum sequence length of 2048. Warmup activates the experience buffer once task solved ratio exceeds 0.45 or after predefined warmup steps, after which 50% of prompts per batch are sampled from the buffer. An entropy regularization penalty of 0.06 is applied across training to maintain exploration stability across 4 NVIDIA A100-80GB GPUs.

## Key Experimental Results

### Main Results
Evaluated on Qwen2.5-VL-3B and Qwen2.5-VL-7B trained on Geometry3K across eight benchmarks spanning mathematical, geometric, and vision-dependent reasoning under exact-match accuracy@8 (temperature 1.0):

| Model & Method | Geo3K | MathVerse | MathVista | WeMath | MMK12 | LogicVista | Counting | MathVerse-V | Avg. Acc |
|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-VL-3B (Base) | 18.95 | 33.33 | 46.49 | 30.10 | 36.47 | 29.42 | 37.25 | 30.55 | 32.82 |
| + GRPO | 35.88 | 42.92 | 52.43 | 47.25 | 40.57 | 36.66 | 47.25 | 39.28 | 42.78 |
| + DAPO | 41.60 | 46.88 | 55.19 | 53.00 | 40.53 | 37.11 | 50.75 | 43.38 | 46.06 |
| + PAPO | 43.68 | 50.46 | 55.54 | 54.87 | 40.92 | 38.17 | 56.31 | 47.59 | 48.44 |
| + VPPO | 43.16 | 51.89 | 54.28 | 58.05 | 42.14 | 37.78 | 55.31 | 46.78 | 48.67 |
| **+ PIVOT (Ours)** | **43.07** | **53.90** | **56.25** | **60.07** | **43.05** | **38.20** | **65.63** | **49.83** | **51.25** |
| Qwen2.5-VL-7B (Base) | 35.73 | 39.02 | 63.50 | 45.80 | 43.11 | 42.84 | 66.75 | 34.58 | 46.42 |
| + GRPO | 47.40 | 47.84 | 66.46 | 56.61 | 45.52 | 43.82 | 72.69 | 43.56 | 52.99 |
| + DAPO | 51.73 | 43.77 | 65.56 | 49.73 | 43.74 | 46.09 | 80.50 | 37.41 | 52.32 |
| + PAPO | 51.66 | 48.70 | 65.96 | 54.27 | 44.73 | 45.69 | 84.56 | 43.14 | 54.84 |
| + VPPO | 52.06 | 51.03 | 68.94 | 55.78 | 47.11 | 44.97 | 80.13 | 44.24 | 55.53 |
| **+ PIVOT (Ours)** | **53.14** | **54.44** | **68.38** | **60.88** | **49.64** | **46.28** | **82.50** | **47.52** | **57.85** |

When scaling training to the 38.8K-instance VIRL39K dataset with Qwen2.5-VL-3B, PIVOT maintains its consistent lead, reaching an average score of 55.68% (compared to DAPO's 53.99% and PAPO's 55.23%), and securing top marks on MMMU-Pro (28.98%) and MathVerse-V (59.67%).

### Ablation Study
Ablation across core components on Qwen2.5-VL-3B trained on Geometry3K:

| Configuration Variant | Geo3K | MathVerse | MathVista | WeMath | MMK12 | LogicVista | Counting | MathVerse-V | Avg. | Relative Gain |
|---|---|---|---|---|---|---|---|---|---|---|
| DAPO (Baseline) | 41.60 | 46.88 | 55.19 | 53.00 | 40.53 | 37.11 | 50.75 | 43.38 | 46.06 | – |
| + SER only | 42.37 | 51.19 | 55.23 | 57.67 | 42.51 | 38.62 | 55.38 | 48.05 | 48.88 | +6.12% |
| + VAA only | 44.09 | 48.56 | 57.08 | 57.51 | 41.74 | 38.93 | 65.94 | 45.39 | 49.91 | +8.36% |
| Off-PG + VAA | 44.20 | 51.06 | 56.89 | 54.31 | 42.18 | 39.23 | 67.75 | 46.99 | 50.33 | +9.17% |
| Off-SFT + VAA | 44.03 | 51.26 | 55.88 | 55.94 | 41.91 | 38.95 | 61.50 | 46.78 | 49.53 | +7.10% |
| SER + VAA_local | 44.57 | 49.76 | 55.68 | 57.52 | 42.43 | 38.42 | 59.38 | 45.60 | 49.17 | +6.75% |
| CalibRL (External Expert) | 41.43 | 44.75 | 52.85 | 50.79 | 38.70 | 36.52 | 56.81 | 40.75 | 45.33 | -1.58% |
| CalibRL + VAA | 44.05 | 49.59 | 54.86 | 54.56 | 41.06 | 37.98 | 60.00 | 45.75 | 48.48 | +5.25% |
| **PIVOT (Full Framework)** | **43.07** | **53.90** | **56.25** | **60.07** | **43.05** | **38.20** | **65.63** | **49.83** | **51.25** | **+11.27%** |

### Key Findings
- **Synergistic dual-level integration**: SER and VAA individually improve performance by +6.12% and +8.36%, respectively, while their combined dual-level execution produces an 11.27% relative gain over baseline (46.06% → 51.25%), confirming that trajectory anchoring and token advantage redistribution are mutually reinforcing.
- **Superiority of self-generated anchors**: PIVOT (51.25%) substantially surpasses CalibRL+VAA (48.48%) and CalibRL alone (45.33%), demonstrating that self-generated low-entropy trajectories are in distribution with the evolving policy and provide cleaner calibration benchmarks than external static expert paths.
- **Crucial role of future visual reasoning guidance**: Removing the entropy-gated future visual utility (`SER + VAA_local`) results in a 2.08 percentage point performance drop (51.25% → 49.17%), proving that crediting non-visual tokens that branch into critical future perception is vital for multi-step reasoning chains.
- **Generalization across base RL algorithms**: Incorporating PIVOT into standard GRPO lifts average accuracy from 42.78% to 45.16% (+37.60% relative gain over base model vs +30.35% for vanilla GRPO), demonstrating that the framework operates orthogonally to the specific RLVR optimizer.

## Highlights & Insights
- **Theoretically grounded zero-mean counterfactual score**: Utilizing the ratio residual $1 - q_t/p_t$ ensures a strict zero-expectation property under the generation distribution, removing intrinsic length penalties or non-negative log-likelihood biases and isolating pure visual dependence.
- **Decoupling historical trajectories as anchors rather than targets**: Treating past successes as non-differentiable reference points via margin loss prevents policy collapse and overfitting, retaining the exploratory flexibility necessary for on-policy RL.
- **Negligible memory and manageable compute footprint**: The dynamic experience buffer consumes only 21.1 MB of RAM on Geometry3K, while runtime overhead is 23.2% over DAPO (860.8s vs 698.8s per step), competitive with existing visual perturbation methods like VPPO (830.4s).

## Limitations & Future Work
- **Forward-pass overhead from visual perturbation**: Computing counterfactual visual utilities requires an additional forward pass over perturbed images, adding moderate computational latency per training step.
- **Proxy metrics for trajectory quality**: Relying on average token entropy and visual dependency captures stability and visual reliance but may not guarantee the deep semantic correctness of nuanced reasoning steps; incorporating structured rubric-based verifiers could offer more granular trajectory filtering.
- **Scale constraints**: Empirical verification has thus far focused on 3B and 7B parameter models; validating scalability on larger 32B+ and mixture-of-experts LVLMs remains an open direction.

## Related Work & Insights
- **vs VPPO / PAPO**: While VPPO and PAPO use visual masking or KL regularizers to reward perceptual grounding, they operate strictly at the token level without trajectory replay and ignore future downstream reasoning impact; PIVOT couples trajectory-level anchoring with entropy-gated future credit propagation and linear detrending.
- **vs ExGRPO / RLEP / CalibRL**: ExGRPO and RLEP explore experience replay for text LLMs, and CalibRL relies on external expert demonstrations; PIVOT tailors experience replay to multimodal tasks using visual grounding criteria and internalizes self-generated paths as soft calibration thresholds.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant dual-level formulation addressing both trajectory loss and token credit dilution in multimodal RLVR with solid theoretical derivation.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous evaluations across model sizes, training scales, diverse benchmarks, detailed ablations, attention analysis, and training dynamics.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear mathematical derivations, coherent motivation, and informative visualization of token utilities and attention mass.
- Value: ⭐⭐⭐⭐⭐ Highly practical and plug-and-play framework providing an effective blueprint for training visual-reasoning-centric multimodal models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[EMNLP 2026\] IterCAD: An Iterative Multimodal Agent for Visually-Grounded CAD Generation and Editing](itercad_an_iterative_multimodal_agent_for_visually_grounded_1466.md)
- [\[CVPR 2026\] ADSeeker: A Knowledge-Grounded Reasoning Framework for Industry Anomaly Detection and Reasoning](../../CVPR2026/multimodal_vlm/adseeker_a_knowledge-grounded_reasoning_framework_for_industry_anomaly_detection.md)
- [\[CVPR 2026\] Label What Matters: Modality-Balanced and Difficulty-Aware Multimodal Active Learning](../../CVPR2026/multimodal_vlm/label_what_matters_modality-balanced_and_difficulty-aware_multimodal_active_lear.md)

</div>

<!-- RELATED:END -->
