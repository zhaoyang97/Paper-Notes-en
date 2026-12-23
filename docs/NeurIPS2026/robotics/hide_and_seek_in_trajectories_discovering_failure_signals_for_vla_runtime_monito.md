---
title: >-
  [Paper Note] Hide-and-Seek in Trajectories: Discovering Failure Signals for VLA Runtime Monitoring
description: >-
  [NeurIPS 2026][Multimodal VLM][Runtime Failure Detection] Hide-and-Seek formulates VLA failure detection as coarsely supervised learning, discovering failure-indicative steps from trajectory-level labels via inter- and intra-trajectory contrastive objectives, enabling ultra-fast, calibrated runtime monitoring and policy steering.
tags:
  - NeurIPS 2026
  - Multimodal VLM
  - Vision-Language-Action
  - Runtime Failure Detection
  - Conformal Prediction
date: 2026-10-30
content_hash: f3935d2e73d61960
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/robotics/hide_and_seek_in_trajectories_discovering_failure_signals_for_vla_runtime_monito/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/robotics/hide_and_seek_in_trajectories_discovering_failure_signals_for_vla_runtime_monito/) for clean math rendering, diagrams, and cross-venue search.

# Hide-and-Seek in Trajectories: Discovering Failure Signals for VLA Runtime Monitoring

**Conference**: NeurIPS 2026  
**arXiv**: [2605.30834](https://arxiv.org/abs/2605.30834)  
**Code**: [https://github.com/wisc-sharonli-lab/hide-and-seek](https://github.com/wisc-sharonli-lab/hide-and-seek)  
**Area**: Robotics  
**Keywords**: Vision-Language-Action (VLA), Runtime Failure Detection, Coarsely Supervised Learning, Contrastive Learning, Conformal Prediction  
**Web**: [https://en.papernotes.org/NeurIPS2026/robotics/hide_and_seek_in_trajectories_discovering_failure_signals_for_vla_runtime_monito/](https://en.papernotes.org/NeurIPS2026/robotics/hide_and_seek_in_trajectories_discovering_failure_signals_for_vla_runtime_monito/)  

## TL;DR
Hide-and-Seek formulates VLA failure detection as a coarsely supervised learning problem, utilizing dual-granularity inter- and intra-trajectory contrastive losses to isolate failure-indicative actions from trajectory-level supervision alone, delivering accurate, millisecond-level runtime monitoring and test-time policy steering via functional conformal prediction.

## Background & Motivation
Vision-Language-Action (VLA) foundation models directly map multimodal sensory inputs (RGB frames, text instructions, and proprioceptive states) to robotic actions, unlocking versatile generalization across diverse tasks and physical environments. However, when deployed in long-horizon manipulation settings, VLAs remain inherently prone to catastrophic execution failures—such as subtle grasp slips, collisions, or stalled end-effectors. If unnoticed, minor execution deviations rapidly compound into severe, irreversible task breakdowns. Consequently, building a reliable, low-overhead runtime monitor that flags impending failures on-the-fly is essential for the trustworthy deployment of autonomous embodied systems.

Existing failure detection paradigms suffer from two foundational limitations. The first is supervision cost: obtaining step-level failure timestamps requires expensive manual inspection across long, stochastic rollouts. Recent classifier-based methods (such as SAFE) bypass manual temporal annotations by assigning the terminal trajectory-level failure label uniformly to every step in a failed rollout. This uniform assignment severely mislabels normal initial actions as failures, introducing overwhelming label noise that degrades the decision boundary. The second limitation is computational practicality: alternative strategies either rely on test-time action resampling (e.g., ACE, STAC) to compute ensemble uncertainty or query external Vision-Language Models (VLMs) for post-hoc visual critique (e.g., AHA, Qwen-VL monitors). Both alternatives incur massive computational latency—often requiring hundreds of milliseconds to several seconds per frame—which completely prohibits integration into high-frequency (10–50 Hz) robotic control loops.

To reconcile the mismatch between coarse trajectory-level labels and per-step runtime detection, this paper introduces Hide-and-Seek. The intuition is that the true failure signal hides among predominantly normal behavior within a trajectory, and the detector must uncover it using only the final outcome as a clue. **Core idea: formulate VLA failure detection as a coarsely supervised contrastive learning problem that pairs an inter-trajectory contrastive loss (distinguishing the peak failure step in a failed trajectory from the hardest false-positive step in a success) with an intra-trajectory contrastive loss (anchored at the sharpest score-jump proxy onset to enforce pre- vs. post-failure score separation), achieving accurate, calibrated step-level failure detection without any step-level annotation.**

## Method

### Overall Architecture
Hide-and-Seek monitors VLA executions in real time by mapping a rolling prefix of internal action embeddings $\tau_{\leq t} = (h_1, h_2, \dots, h_t)$ to a scalar failure score $s_t = f_\phi(\tau_{\leq t}) \in [0, 1]$. The overall pipeline encompasses feature extraction and windowing, lightweight sequential scoring, dual contrastive training, and functional conformal calibration: First, latent representations are extracted from the VLA policy (e.g., OpenVLA, $\pi_0$, $\pi_{0.5}$) and smoothed using non-overlapping sliding window temporal aggregation. Second, a single-layer LSTM sequence model processes the aggregated tokens to yield per-step failure probabilities. Third, the model is trained with combined inter-trajectory and intra-trajectory contrastive objectives. Finally, at runtime, a time-varying threshold $\zeta_t$ calibrated via functional conformal prediction declares a failure at the earliest moment $s_t \geq \zeta_t$, enabling safety stops, human-in-the-loop takeover, or inference-time action steering.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    Obs["Observation Prefix (Image / Text / State)"] --> VLA["VLA Policy Backbone<br/>(OpenVLA / π0 / π0.5)"]
    VLA --> Feat["Latent Action Embeddings<br/>Extraction & Temporal Windowing (w)"]
    Feat --> Det["Sequential Detector (LSTM f_ϕ)<br/>Per-step Score s_t ∈ [0, 1]"]
    Det --> Inter["Inter-Trajectory Contrastive Loss (L_inter)<br/>Max Failure Step vs. Hardest Success Step"]
    Det --> Intra["Intra-Trajectory Contrastive Loss (L_intra)<br/>Post-Onset vs. Pre-Onset Separation"]
    Inter --> Train["Coarsely Supervised Optimization"]
    Intra --> Train
    Det --> CP["Functional Conformal Threshold (ζ_t = μ_t + b_t)<br/>Dynamic Safety Band from Success Rollouts"]
    CP --> Check{"Failure Declared?<br/>s_t ≥ ζ_t"}
    Check -->|Yes| Alarm["Trigger Safety Alert / Policy Steering"]
    Check -->|No| Normal["Continue Policy Execution"]
```

### Key Designs

**1. Inter-Trajectory Contrastive Loss: Seeking Salient Failure Signals Across Trajectories**
To eliminate the severe label noise caused by naive uniform label propagation, the inter-trajectory objective focuses exclusively on distinguishing the most informative failure moment. In any failed trajectory $\tau_f \in \mathcal{D}_f$, at least one critical step exhibits an elevated failure signature. This peak score should stand out against the most failure-resembling action in a successful rollout $\tau_s \in \mathcal{D}_s$ (the hardest false-positive, such as an awkward intermediate arm posture or transient hesitation before successful correction). We enforce this separation with a margin-based contrastive loss:
$$\mathcal{L}_{\mathrm{inter}} = \frac{1}{|\mathcal{D}_f||\mathcal{D}_s|} \sum_{\tau_f \in \mathcal{D}_f} \sum_{\tau_s \in \mathcal{D}_s} \Big[ \max \Big( 0,\; m_r - \max_{1 \le t \le N_{\tau_f}} s_t + \max_{1 \le t \le N_{\tau_s}} s_t \Big) \Big]$$
where $m_r > 0$ denotes the margin hyperparameter. By shifting supervision from rigid per-step classification to global extreme-value ranking, the loss adaptively homes in on the decisive failure event while naturally ignoring the pre-onset normal actions that corrupt standard cross-entropy baselines.

**2. Intra-Trajectory Contrastive Loss: Structuring Temporal Dynamics Around Proxy Onsets**
While $\mathcal{L}_{\mathrm{inter}}$ successfully elevates the peak failure step, it leaves the surrounding trajectory dynamics unconstrained. Recognizing that task completion becomes statistically irreversible once a physical failure initiates, we define a proxy failure onset timestamp $t_{\mathrm{onset}} = \arg\max_t (s_t - s_{t-1})$, capturing the location of the steepest upward score transition. We then contrast the post-onset failure phase against the pre-onset normal phase within each failed rollout:
$$\mathcal{L}_{\mathrm{intra}} = \frac{1}{|\mathcal{D}_f|} \sum_{\tau_f \in \mathcal{D}_f} \left[ \max \left( 0,\; m_o - \frac{1}{N_{\tau_f} - t_{\mathrm{onset}} + 1} \sum_{t \ge t_{\mathrm{onset}}} s_t + \frac{1}{t_{\mathrm{onset}} - 1} \sum_{t < t_{\mathrm{onset}}} s_t \right) \right]$$
where $m_o > 0$ is the intra-trajectory margin. In practice, a stop-gradient operator is applied to $t_{\mathrm{onset}}$ so that gradients optimize only the magnitude of scores rather than the index selection. This loss forces the detector to maintain a flat, low score profile during regular execution and a persistently elevated state after failure onset, shaping a clean step-like response without human timestamps.

**3. Functional Conformal Prediction: Calibrated Time-Varying Safety Bands**
Fixed static thresholds (e.g., $0.5$) cannot accommodate temporal variations in action representations, leading to high false alarm rates during early coordination or complex contact phases. Hide-and-Seek adopts functional conformal prediction (CP) on a held-out set of calibration successful trajectories $\mathcal{D}_{\mathrm{cal}}$. By computing the mean profile $\mu_t$ and the modulated variance envelope $\sigma(t)$, we construct a time-dependent threshold $\zeta_t = \mu_t + h \cdot \sigma(t)$, where the scalar bandwidth multiplier $h$ is calibrated to guarantee that the trajectory-level false alarm rate on new successful executions is bounded by a user-specified significance level $\alpha \in (0, 1)$ (evaluated across $\alpha \in \{0.15, 0.20, 0.25\}$).

### Loss & Training
The complete training objective combines both contrastive losses:
$$\mathcal{L} = \mathcal{L}_{\mathrm{inter}} + \lambda \, \mathcal{L}_{\mathrm{intra}}$$
where $\lambda$ balances the two terms. Training uses an initial warmup phase ($N_{\mathrm{warm}}$ epochs) optimizing $\mathcal{L}_{\mathrm{inter}}$ alone until score gradients stabilize and $t_{\mathrm{onset}}$ becomes a faithful proxy, after which $\mathcal{L}_{\mathrm{intra}}$ is activated. Action embeddings are temporally pooled with window size $w$ ($w=4$ for OpenVLA, $w=8$ for $\pi_0$ matching its action-chunk horizon). The detector is trained using AdamW with learning rate $5 \times 10^{-4}$ and $L_2$ weight decay $0.1$, converging within ~5 minutes on a single NVIDIA A6000 GPU.

## Key Experimental Results

### Main Results
Hide-and-Seek is benchmarked across two simulation suites (LIBERO-10 and VLABench) and an execution platform with a UFactory xArm 6 robot, evaluating three foundation policies: OpenVLA, $\pi_0$, and $\pi_{0.5}$. The evaluation reports Balanced Accuracy (bACC), Weighted Accuracy (wACC), and Time-weighted Accuracy (TWA) across seen and unseen task splits.

| Dataset / Policy | Evaluation Split | Metric | Ours (Hide-and-Seek) | Best Classifier Baseline (SAFE-MLP) | Gain |
|---|---|---|---|---|---|
| LIBERO-10 (OpenVLA) | Seen Tasks | bACC ↑ | **0.852 ± 0.051** | 0.823 ± 0.036 | +2.9% |
| LIBERO-10 (OpenVLA) | Seen Tasks | TWA ↑ | **0.660 ± 0.035** | 0.630 ± 0.056 | +3.0% |
| LIBERO-10 (OpenVLA) | Unseen Tasks | bACC ↑ | **0.834 ± 0.036** | 0.775 ± 0.062 | +5.9% |
| LIBERO-10 (OpenVLA) | Unseen Tasks | TWA ↑ | **0.663 ± 0.010** | 0.590 ± 0.039 | +7.3% |
| LIBERO-10 ($\pi_0$) | Unseen Tasks | bACC ↑ | **0.892 ± 0.011** | 0.801 ± 0.083 | +9.1% |
| LIBERO-10 ($\pi_0$) | Unseen Tasks | TWA ↑ | **0.705 ± 0.043** | 0.648 ± 0.088 | +5.7% |
| VLABench ($\pi_{0.5}$) | Unseen Tasks | bACC ↑ | **0.713 ± 0.035** | 0.641 ± 0.029 | +7.2% |
| VLABench ($\pi_{0.5}$) | Unseen Tasks | TWA ↑ | **0.608 ± 0.017** | 0.500 ± 0.038 | +10.8% |
| Real-World (xArm 6 CUBE) | Unseen Tasks | bACC ↑ | **0.914** | 0.797 | +11.7% |
| Real-World (xArm 6 CUBE) | Unseen Tasks | TWA ↑ | **0.800** | 0.650 | +15.0% |
| Real-World (xArm 6 KITCHEN) | Unseen Tasks | bACC ↑ | **0.972** | 0.878 | +9.4% |
| Real-World (xArm 6 KITCHEN) | Unseen Tasks | TWA ↑ | **0.876** | 0.768 | +10.8% |

### Ablation Study
We ablate core components including loss objectives, sequence architectures, and compare latency against an external VLM monitor:

| Configuration / Aspect | Evaluated Policy / Setup | Key Metric (bACC ↑) | Latency / Operational Note |
|---|---|---|---|
| Only $\mathcal{L}_{\mathrm{inter}}$ | OpenVLA / $\pi_0$ | 0.825 / 0.856 | Competent peak discovery; delayed temporal alarm |
| Only $\mathcal{L}_{\mathrm{intra}}$ | OpenVLA / $\pi_0$ | 0.579 / 0.601 | Proxy onset fails to stabilize without inter-contrast |
| Full Model ($\mathcal{L}_{\mathrm{inter}} + \mathcal{L}_{\mathrm{intra}}$) | OpenVLA / $\pi_0$ | **0.843 / 0.888** | Dual contrast achieves optimal accuracy & timeliness |
| Backbone: Per-step MLP | OpenVLA / $\pi_0$ | 0.765 / 0.743 | Lacks sequential context, sensitive to transient noise |
| Backbone: 1-layer Transformer | OpenVLA / $\pi_0$ | 0.804 / 0.824 | Weaker inductive bias on limited demonstration data |
| Backbone: 1-layer LSTM | OpenVLA / $\pi_0$ | **0.843 / 0.888** | Best sequential inductive bias and stability |
| VLM Monitor (Qwen3-VL-8B) | OpenVLA (LIBERO) | 0.712 (-13.1%) | 2.343s latency per frame (unusable for online control) |
| Hide-and-Seek Detector | OpenVLA (LIBERO) | **0.843** | **0.001s latency per step (over 2,300× faster)** |

### Key Findings
- **Coarse Supervision Outperforms Uniform Labeling**: Uniform trajectory label propagation degrades bACC by 19.4% on OpenVLA (from 84.3% down to 64.9%), proving that forcing correct actions prior to failure onset to carry a failure label severely poisons the decision boundary.
- **Unsupervised Proxy Aligns with Physical Failure**: The inferred onset $t_{\mathrm{onset}}$ (normalized timestamp $0.417$) closely matches the human and GPT-5.2 annotated oracle onset ($0.401$). It yields a positive detection lag ($\Delta t = +0.042$), raising alarms slightly before physical breakdown occurs.
- **Enables Closed-Loop Test-Time Policy Steering**: Beyond passive monitoring, Hide-and-Seek serves as an active test-time verifier. By sampling candidate action chunks from $\pi_0$ and executing the candidate with the lowest failure score, task success rate on unseen LIBERO-10 tasks increases from 83.4% to 87.4% (+4.0%) without policy fine-tuning.

## Highlights & Insights
- **Multiple Instance Learning Meets Embodied Safety**: Formulates robotic failure detection as a weakly supervised problem, extracting step-level temporal signals strictly from coarse trajectory-level binary outcomes.
- **Extremely Lightweight and Fast**: The single-layer LSTM processes aggregated action latents in just 1 ms (over 2,000× faster than VLM-based visual judges), seamlessly supporting real-time deployment at standard robot control frequencies.
- **Strong Generalization Beyond Demonstrations**: Learns structural failure dynamics that transfer smoothly to unseen tasks and real-world robotic setups without performance collapse.

## Limitations & Future Work
- **Reliance on Policy Internal Latent Quality**: The detector monitors the latent action embeddings produced by the VLA. If the base policy suffers from severe perceptual hallucinations and fails to represent the anomaly in its internal state, the detector cannot flag the issue.
- **Absence of Semantic Explanation**: While the detector precisely flags *when* a failure begins, it does not output natural language causal explanations (e.g., "gripper missed handle by 2 cm"), requiring future work to pair it with lightweight explanatory heads.
- **Future Directions**: Exploring closed-loop integration with recovery planners, applying learned failure scores as reward signals for online RL fine-tuning, and evaluating on bimanual or humanoid platforms.

## Related Work & Insights
- **vs. SAFE (Gu et al., NeurIPS 2025)**: SAFE trains a classifier using uniform trajectory-level labels (or heuristic linear weighting), treating normal actions before failure as anomalies. Hide-and-Seek eliminates this label noise via inter- and intra-trajectory contrastive objectives, boosting bACC by up to +11.7% in real-world manipulation.
- **vs. VLM-based Monitors (AHA / Qwen3-VL)**: External VLM monitors suffer from multi-second latency and visual reasoning bottlenecks. Hide-and-Seek reuses latent action features directly, achieving 13.1% higher accuracy at 2,000× lower latency.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulating VLA failure detection as coarse contrastive supervision is highly original and elegant.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluated across three foundation VLAs (OpenVLA, $\pi_0$, $\pi_{0.5}$), two simulation benchmarks, and real-world hardware against 12 baselines.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear exposition, intuitive metaphors, rigorous mathematical formulations, and thorough ablations.
- Value: ⭐⭐⭐⭐⭐ Delivers an ultra-practical, theoretically grounded safety monitor for embodied foundation models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] MolmoMotion: Forecasting Point Trajectories in 3D with Language Instruction](molmomotion_forecasting_point_trajectories_in_3d_with_language_instruction.md)
- [\[NeurIPS 2026\] Failing Forward: Adaptive Failure-Informed Learning for Vision-Language-Action Models](https://en.papernotes.org/NeurIPS2026/robotics/failing_forward_adaptive_failure_informed_learning_for_vision_language_action_mo/)
- [\[NeurIPS 2026\] Realtime-VLA FLASH: Speculative Inference Framework for Diffusion-based VLAs](realtime-vla_flash_speculative_inference_framework_for_diffusion-based_vlas.md)
- [\[NeurIPS 2026\] Beyond Appearance Shifts: Task-Semantic Action Calibration for VLA Models](https://en.papernotes.org/NeurIPS2026/robotics/beyond_appearance_shifts_task_semantic_action_calibration_for_vla_models/)
- [\[NeurIPS 2026\] ActionUNet: Improving Robustness of VLA Models with Efficient Multi-scale Fine-tuning](https://en.papernotes.org/NeurIPS2026/robotics/actionunet_improving_robustness_of_vla_models_with_efficient_multi-scale_fine-tu/)

</div>

<!-- RELATED:END -->
