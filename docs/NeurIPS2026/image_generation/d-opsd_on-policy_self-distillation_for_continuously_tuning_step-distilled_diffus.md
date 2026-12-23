---
title: >-
  [Paper Note] D-OPSD: On-Policy Self-Distillation for Continuously Tuning Step-Distilled Diffusion Models
description: >-
  [NeurIPS 2026][Image Generation][Step-Distilled Diffusion Models] This paper discovers that modern diffusion models equipped with large language model (LLM) or vision-language model (VLM) encoders naturally inherit in-context learning capabilities, and proposes D-OPSD, an on-policy self-distillation framework where the same model acts as both a text-conditioned student and a multimodal-conditioned teacher to align velocity predictions along the student's own few-step rollout…
tags:
  - "NeurIPS 2026"
  - "Image Generation"
  - "Step-Distilled Diffusion Models"
  - "On-Policy Self-Distillation"
  - "Continual Fine-Tuning"
  - "Flow Matching"
date: 2026-10-27
content_hash: 6e0a289e95c9e379
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/image_generation/d-opsd_on-policy_self-distillation_for_continuously_tuning_step-distilled_diffus/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/image_generation/d-opsd_on-policy_self-distillation_for_continuously_tuning_step-distilled_diffus/) for clean math rendering, diagrams, and cross-venue search.

# D-OPSD: On-Policy Self-Distillation for Continuously Tuning Step-Distilled Diffusion Models

**Conference**: NeurIPS 2026  
**arXiv**: [2605.05204](https://arxiv.org/abs/2605.05204)  
**Paper**: [https://openreview.net/forum?id=HM5bMcRfJ3](https://openreview.net/forum?id=HM5bMcRfJ3)  
**Area**: Image Generation  
**Keywords**: Step-Distilled Diffusion Models, On-Policy Self-Distillation, Continual Fine-Tuning, Flow Matching, Image Generation  
**Web**: [https://en.papernotes.org/NeurIPS2026/image_generation/d-opsd_on-policy_self-distillation_for_continuously_tuning_step-distilled_diffus/](https://en.papernotes.org/NeurIPS2026/image_generation/d-opsd_on-policy_self-distillation_for_continuously_tuning_step-distilled_diffus/)  

## TL;DR
This paper discovers that modern diffusion models equipped with large language model (LLM) or vision-language model (VLM) encoders naturally inherit in-context learning capabilities, and proposes D-OPSD, an on-policy self-distillation framework where the same model acts as both a text-conditioned student and a multimodal-conditioned teacher to align velocity predictions along the student's own few-step rollout trajectories without external reward models.

## Background & Motivation
Recent advances in text-to-image (T2I) synthesis have driven a rapid shift from slow multi-step diffusion models to efficient step-distilled counterparts (such as Z-Image-Turbo and FLUX.2-klein), which reduce the number of function evaluations (NFEs) to 4–8 steps while matching or even surpassing multi-step models in visual quality. However, continuously fine-tuning these step-distilled models on downstream image-text pairs—whether for small-scale LoRA concept customization or large-scale domain adaptation—remains a major challenge. Applying standard supervised fine-tuning (Vanilla SFT, which adds noise to ground-truth images and regresses the target flow-matching velocity) defines the training signal on offline states induced by external target images rather than on states actually visited by the model's few-step sampler. Because step-distilled generators rely on a small number of finely calibrated denoising updates, this train-inference state mismatch perturbs the learned few-step dynamics and severely degrades few-step generation quality into blurry outputs. Meanwhile, offline pairwise preference methods tailored for distilled models (such as PSO) restrict training to few-step sampling timesteps, yet their input states and ground-truth velocity supervision are still anchored to offline target images, causing severe overfitting on small datasets and poor generalization to novel prompts.

In contrast, online reinforcement learning (RL) methods (such as ReFL and Flow-GRPO) preserve few-step generation capability because they optimize the model directly on its own sampled trajectories, maintaining strict consistency between training and inference states. Yet online RL requires carefully engineered reward functions or human preference models, which are unavailable to most community developers who only possess a handful of paired image-text examples for concept customization. Consequently, an ideal continual tuning paradigm for step-distilled models should combine both worlds: updating the model on its own on-policy rollouts while deriving supervision directly from paired target images without external rewards. In autoregressive LLMs, on-policy self-distillation (OPSD) achieves this by appending reference answers to the input prompt to form a stronger teacher context; however, in diffusion models, directly inserting the target image into the denoising trajectory alters the trajectory itself and collapses back into off-policy SFT.

This paper's angle builds on a key empirical observation: modern state-of-the-art diffusion models increasingly adopt LLM or VLM backbones (e.g., Qwen3) as condition encoders, and the subsequent diffusion transformer naturally inherits the encoder's in-context capability without any additional training—replacing text-only features with multimodal features extracted from both the text prompt and the target image immediately allows the model to generate variations that preserve the target concept or style. **Core Idea: Leverage the emergent multimodal in-context capability inherited from LLM/VLM encoders to inject the target image as privileged conditioning context rather than a noised denoising target, assigning the same model to generate on-policy few-step trajectories as a text-conditioned student while supervising its velocity field on those exact visited states using a multimodal-conditioned teacher.**

## Method

### Overall Architecture
D-OPSD is a single-stage, reward-free on-policy self-distillation framework for continuously tuning step-distilled diffusion models. Given a training image-text pair $(x_0, y)$, the framework first passes the text prompt alone and the prompt paired with the target image through the encoder to obtain the student condition $c_s$ and the multimodal teacher condition $c_t$, respectively. Next, starting from random Gaussian noise, the student branch conditioned solely on $c_s$ executes forward denoising using the exact same few-step solver as at test time to produce an on-policy trajectory of latent states. Both the student branch and an exponential moving average (EMA) teacher branch then evaluate their conditional velocity fields on every visited state along this student rollout, and the student parameters are updated by minimizing the mean-squared error between the two velocity predictions. After training, the teacher branch is discarded, leaving the inference pipeline identical to the original few-step text-to-image model.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Training Pair (x0, y)<br/>& Initial Gaussian Noise"] --> B["Multimodal In-Context Conditioning<br/>Text-Only Student vs. Multimodal Teacher"]
    B --> C["Student On-Policy Few-Step Rollout<br/>Unroll Few-Step ODE under Text Condition"]
    C --> D["On-Trajectory Velocity Self-Distillation<br/>Same-State Velocity MSE & EMA Teacher"]
    D --> E["Output: Tuned Few-Step Diffusion Model<br/>Inference Keeps Only Text Student Branch"]
```

### Key Designs

**1. Multimodal In-Context Conditioning: Injecting target-image supervision via emergent encoder capabilities without perturbing latent trajectories**

The primary obstacle in adapting on-policy self-distillation to diffusion models is introducing supervision from the target image $x_0$ without corrupting the student's latent denoising trajectory. The authors observe that modern diffusion models using LLM backbones (such as Qwen3-4B in Z-Image-Turbo and FLUX.2-klein) inherit strong contextual adaptability in their conditioning space. D-OPSD exploits this by constructing asymmetric dual conditions at the encoder level: the student receives pure text features $c_s = f_{\mathrm{text}}(y)$ so that its generation pathway matches standard text-to-image inference, whereas the teacher receives multimodal features $c_t = f_{\mathrm{mm}}(y, x_0)$ extracted from both the prompt and the target image via a counterpart VLM (e.g., Qwen3-VL-4B). Because naively swapping Qwen3-4B for Qwen3-VL-4B introduces high-frequency artifacts and over-sharpening due to feature distribution drift from continual VLM training, the authors retain the ViT and Connector weights of Qwen3-VL-4B but replace its internal LLM weights with those of the original Qwen3-4B text encoder. This weight-reversion trick preserves multimodal in-context perception while keeping the teacher's feature distribution aligned with the diffusion backbone's pretraining distribution.

**2. Student On-Policy Few-Step Rollout: Updating on states actually visited at inference time to eliminate train-test mismatch**

Vanilla SFT degrades step-distilled models because multi-step samplers can correct minor per-step errors over dozens of iterations, whereas few-step samplers (operating in just 4 or 8 steps) are highly sensitive to off-manifold perturbations caused by regressing velocities on externally noised target images. To preserve few-step dynamics, D-OPSD strictly adheres to on-policy sampling during each training step: given the inference schedule $1 = t_K > t_{K-1} > \cdots > t_0 = 0$, the student starts from Gaussian noise $x_{t_K}^s \sim \mathcal{N}(0, I)$ and unrolls a few-step trajectory conditioned only on $c_s$ using the test-time ODE solver $\Phi$:

$$x_{t_{k-1}}^s = \mathrm{sg}\!\left(\Phi\!\left(x_{t_k}^s, t_k, t_{k-1}, v_\theta(\cdot, \cdot, c_s)\right)\right), \quad k = K, \ldots, 1$$

where $\mathrm{sg}(\cdot)$ denotes the stop-gradient operator, meaning the rollout only collects visited states without back-propagating gradients across solver steps. Consequently, the latent states $\{x_{t_k}^s\}_{k=1}^K$ on which the model is optimized are drawn entirely from the student's current few-step inference distribution, completely avoiding off-policy distribution shift.

**3. On-Trajectory Velocity Self-Distillation: Aligning dual-branch velocity fields on identical visited states with an EMA teacher**

Once the student's on-policy trajectory $\{x_{t_k}^s\}_{k=1}^K$ is collected, knowledge from the multimodal teacher must be distilled into the student. Unlike autoregressive LLMs that output discrete token distributions amenable to KL divergence minimization, flow-matching diffusion models parameterize generation dynamics through continuous conditional velocity fields. D-OPSD therefore evaluates both the student network $v_\theta$ and the teacher network $v_{\bar{\theta}}$ on the exact same visited state $x_{t_k}^s$ and timestep $t_k$ under their respective conditions—producing $u_k^s = v_\theta(x_{t_k}^s, t_k, c_s)$ and $u_k^t = v_{\bar{\theta}}(x_{t_k}^s, t_k, c_t)$—and minimizes the mean-squared error across all $K$ steps:

$$\mathcal{L}_{\mathrm{D\text{-}OPSD}} = \mathbb{E}_{(x_0, y)}\left[\frac{1}{K}\sum_{k=1}^{K}\left\|u_k^s - \mathrm{sg}(u_k^t)\right\|_2^2\right]$$

By defining both the optimization states and the teacher's velocity supervision along the same few-step trajectory, this objective pulls the student's text-conditioned generation dynamics toward the teacher's target-aware dynamics without disrupting few-step sampling behavior. Furthermore, because directly copying the student weights as the teacher causes training collapse due to high-variance self-referential targets, the teacher parameters $\bar{\theta}$ are updated via exponential moving average (EMA) with a large momentum coefficient of 0.9999, stabilizing optimization while gradually tracking the student's improvements.

### Loss & Training
- **Overall Training Objective**: Training relies solely on the single-stage velocity alignment loss $\mathcal{L}_{\mathrm{D\text{-}OPSD}}$ in Equation (6), requiring no external reward models, adversarial discriminators, or two-stage multi-step SFT followed by re-distillation (e.g., DMD).
- **Teacher Construction & Memory Efficiency**: Both student $\theta$ and teacher $\bar{\theta}$ are initialized from the base step-distilled model $\phi$, with $\bar{\theta}$ updated via EMA ($\mu = 0.9999$). In LoRA customization settings (rank 64, alpha 128), the frozen base backbone is shared and EMA is applied exclusively to the lightweight LoRA weights, saving substantial GPU memory.
- **Hyperparameters**: For small-scale LoRA customization (averaged over 30 object concept classes from DreamBooth and 10 style classes, ~4 pairs each), models are trained for 1K iterations on a single H800 GPU with batch size 4 and learning rates of $4\times 10^{-5}$ (Z-Image-Turbo, 6B, 8 steps) and $1\times 10^{-5}$ (FLUX.2-klein, 4B, 4 steps). For large-scale full fine-tuning (25K in-house high-quality anime images), all diffusion transformer parameters are unlocked and trained for 10K iterations on 32 H800 GPUs with batch size 256 and learning rates of $3\times 10^{-5}$ and $8\times 10^{-6}$, respectively.

## Key Experimental Results

### Main Results

**Table 1: System-level comparison in small-scale LoRA customization settings (averaged over 30 concept classes and 10 style classes)**

| Base Model & Method | DINO-D $\downarrow$ | LPIPS-D $\downarrow$ | VLM-J $\uparrow$ | CLIP-S $\uparrow$ | Quality-S $\uparrow$ | Aesthetic-S $\uparrow$ |
|--------|------|------|------|------|------|------|
| **Z-Image-Turbo (8 NFEs)** | | | | | | |
| Base-Model | 0.2373 | 0.7520 | 1.0000 | 0.3043 | 3.5088 | 2.9667 |
| Vanilla SFT | 0.2212 | 0.6501 | 1.3293 | 0.3095 | 2.4236 | 2.3582 |
| SFT + LoRA on distilled | 0.1588 | 0.7243 | 1.8525 | 0.3201 | 3.6081 | 3.0027 |
| DreamBooth | 0.0902 | 0.6424 | 3.0625 | 0.3328 | 2.5582 | 2.3755 |
| PSO | **0.0570** | **0.4974** | **3.3333** | 0.2893 | 3.3422 | 3.0820 |
| **D-OPSD (Ours)** | 0.0823 | 0.5803 | **3.3333** | **0.3664** | **3.7965** | **3.1710** |
| **FLUX.2-klein (4 NFEs)** | | | | | | |
| Base-Model | 0.2386 | 0.7518 | 1.0000 | 0.3020 | 3.5076 | 2.9665 |
| Vanilla SFT | 0.2212 | 0.6500 | 1.2083 | 0.3002 | 2.4119 | 2.3595 |
| SFT + LoRA on distilled | 0.1564 | 0.7288 | 1.0000 | 0.3151 | 3.6079 | 3.0021 |
| DreamBooth | 0.1053 | 0.6824 | 3.0283 | 0.3266 | 2.5492 | 2.3683 |
| PSO | **0.0593** | **0.5120** | **3.3015** | 0.2801 | 3.3258 | 3.0566 |
| **D-OPSD (Ours)** | 0.0822 | 0.5648 | 3.1255 | **0.3689** | **3.7957** | **3.1521** |

**Table 2: System-level comparison in large-scale full fine-tuning settings (25K anime domain dataset)**

| Base Model & Method | FID $\downarrow$ | DINO-D $\downarrow$ | LPIPS-D $\downarrow$ | Quality-S $\uparrow$ | Aesthetic-S $\uparrow$ | GenEval $\uparrow$ | DPG $\uparrow$ |
|--------|------|------|------|------|------|------|------|
| **Z-Image-Turbo (8 NFEs)** | | | | | | | |
| Base-Model | 48.6858 | 0.1274 | 0.7036 | 3.7624 | 3.5218 | **0.7543** | **84.7645** |
| Vanilla SFT | 82.2036 | 0.1896 | 0.6787 | 2.6121 | 2.4852 | 0.1588 | 69.9746 |
| PSO | 88.4343 | 0.1716 | 0.6530 | 2.8653 | 2.6424 | 0.2475 | 72.7363 |
| **D-OPSD (Ours)** | **40.4938** | **0.1088** | **0.6419** | **3.8438** | **3.6195** | 0.7170 | 84.1116 |
| **FLUX.2-klein (4 NFEs)** | | | | | | | |
| Base-Model | 45.2335 | 0.1210 | 0.6894 | 3.7626 | 3.4465 | **0.8155** | **85.5624** |
| Vanilla SFT | 98.7893 | 0.2565 | 0.6567 | 2.5038 | 2.4121 | 0.1113 | 56.2138 |
| PSO | 82.1438 | 0.2185 | 0.6511 | 2.8066 | 2.5952 | 0.2406 | 63.4174 |
| **D-OPSD (Ours)** | **38.2932** | **0.0902** | **0.6476** | **3.8328** | **3.5511** | 0.7298 | 83.8927 |

### Ablation Study

**Table 3: Comparison against two-stage fine-tuning + re-distillation pipelines (SFT on Multi-step + DMD) on Z-Image / Z-Image-Turbo**

| Setting & Pipeline | DINO-D $\downarrow$ | Quality-S $\uparrow$ | GenEval $\uparrow$ | Inference NFE $\downarrow$ | Training GPU Hours (H800) $\downarrow$ |
|--------|------|------|------|------|------|
| **LoRA Customization Setting** | | | | | |
| SFT on Z-Image-Turbo (Direct few-step SFT) | 0.2212 | 2.4236 | - | 8 | 5 |
| SFT on Z-Image (Multi-step SFT) | **0.0547** | 3.3488 | - | 100 | 5 |
| SFT on Z-Image + DMD (Two-stage SFT + Distill) | 0.1024 | 3.3372 | - | 8 | 5 + 882 (887 total) |
| **D-OPSD (Ours, single-stage few-step tuning)** | 0.0823 | **3.7965** | - | **8** | **9** |
| **Full Fine-Tuning Setting** | | | | | |
| SFT on Z-Image-Turbo (Direct few-step SFT) | 0.2565 | 2.5038 | 0.1588 | 8 | 1066 |
| SFT on Z-Image (Multi-step SFT) | **0.0843** | 3.3801 | 0.6578 | 100 | 1066 |
| SFT on Z-Image + DMD (Two-stage SFT + Distill) | 0.1094 | 3.3652 | 0.6084 | 8 | 1066 + 2054 (3120 total) |
| **D-OPSD (Ours, single-stage few-step tuning)** | 0.1088 | **3.8438** | **0.7170** | **8** | **1918** |

### Key Findings
- **Resolving the trade-off between concept acquisition, generalization, and few-step quality**: In Table 1, Vanilla SFT and DreamBooth severely damage few-step image quality, dropping Quality-S from 3.5088 to 2.4236 and 2.5582 on Z-Image-Turbo. While PSO achieves the lowest DINO-D (0.0570) on paraphrased training captions, its CLIP-S on novel compositions drops to 0.2893 (below the base model's 0.3043), indicating severe overfitting to training backgrounds. D-OPSD achieves the highest subject consistency (VLM-J 3.3333), boosts novel-prompt CLIP-S to 0.3664, and improves Quality-S to 3.7965.
- **Continual domain adaptation without catastrophic forgetting**: In Table 2's full fine-tuning on 25K anime images, Vanilla SFT and PSO suffer catastrophic forgetting on general text-to-image benchmarks, with GenEval plunging from 0.7543/0.8155 to 0.1588/0.1113 and 0.2475/0.2406. D-OPSD achieves the best target-domain FID (40.4938 on Z-Image-Turbo and 38.2932 on FLUX.2-klein) while preserving strong prior knowledge (GenEval 0.7170 and 0.7298).
- **Ablations on training paradigms and teacher construction**: As shown in Figure 6, Vanilla SFT progressively degrades Quality-S over training steps, while offline SFT on teacher-generated samples and off-policy distillation converge significantly slower. On-policy self-distillation achieves the fastest DINO similarity growth while maintaining top generation quality. For teacher construction, using a direct copy of the student causes training collapse, whereas a frozen base teacher or high-momentum EMA teacher ($\mu = 0.9999$) stabilizes training, with EMA 0.9999 performing best by tracking student progress.
- **Superior efficiency and quality over two-stage re-distillation pipelines**: Table 3 shows that although D-OPSD takes ~1.8x–2x wall-clock time per stage compared to naive SFT (9 vs. 5 GPU hours for LoRA), naive SFT breaks few-step generation. Compared to fine-tuning the 100-step Z-Image model and re-distilling with open-source DMD, D-OPSD reduces total GPU hours from 887 to 9 in LoRA customization (~98x faster) and from 3120 to 1918 in full fine-tuning, while achieving substantially higher Quality-S (3.7965 vs. 3.3372) and GenEval (0.7170 vs. 0.6084).

## Highlights & Insights
- **Exploiting emergent zero-shot in-context capabilities of LLM/VLM diffusion encoders**: The paper's core "aha" moment is discovering that modern diffusion models with LLM/VLM encoders can synthesize concept-preserving variations zero-shot when fed multimodal (text + image) features. Turning this emergent property into a privileged teacher signal elegantly bypasses the fundamental obstacle that target images cannot be directly inserted into a diffusion denoising trajectory without breaking on-policy learning.
- **LLM weight reversion trick for VLM feature alignment**: Directly swapping a diffusion model's text encoder (Qwen3-4B) with its VLM counterpart (Qwen3-VL-4B) causes high-frequency visual artifacts due to feature drift during VLM post-training. Retaining the VLM's ViT and Connector while reverting its internal LLM weights back to the exact Qwen3-4B weights used during diffusion training is a zero-cost, highly reusable engineering trick for multimodal conditioning.
- **Unifying online RL trajectory consistency with supervised simplicity**: D-OPSD uniquely satisfies four key properties for post-training step-distilled models: on-policy state visitation, no external reward model, train-inference trajectory consistency, and direct supervision from paired data. This establishes a general template extendable to consistency models and few-step video generators.

## Limitations & Future Work
- **Higher per-iteration computational cost**: Because each training step requires an on-policy few-step student rollout and a teacher forward pass across visited states, D-OPSD incurs roughly $4\times$ FLOPs and $2\times$ wall-clock training time per iteration compared to vanilla SFT (though it remains orders of magnitude cheaper than re-running step distillation).
- **Dependence on the encoder's multimodal in-context capacity**: D-OPSD relies on the teacher branch generating meaningful concept-preserving velocity signals under multimodal conditioning. As shown in Figure 7, when the teacher fails to capture fine-grained subject identity under multimodal context, self-distillation fails to learn the concept; furthermore, the method is not directly applicable to older diffusion architectures using CLIP or T5 encoders that lack a compatible multimodal VLM counterpart.
- **Future directions**: Promising extensions include incorporating stronger multimodal context from image editing models (e.g., FLUX.1 Kontext) or video models, combining D-OPSD with internal representation alignment regularizers (e.g., SRA), and exploring multi-expert on-policy distillation to merge multiple domain-tuned experts back into a single few-step foundation model.

## Related Work & Insights
- **vs Vanilla SFT / DreamBooth**: Standard SFT regresses ground-truth velocities on offline noisy states induced by target images, which perturbs the delicate few-step ODE dynamics and causes severe blurring; D-OPSD optimizes exclusively on the student's own few-step rollout states under multimodal teacher supervision, preserving native few-step fidelity.
- **vs PSO (Pairwise Sample Optimization)**: PSO adapts Diffusion-DPO to few-step timesteps, but its input states and velocity targets remain derived from offline target images, leading to severe overfitting on small customization sets and quality degradation in full fine-tuning; D-OPSD is genuinely on-policy in both visited states and supervision signals.
- **vs Online RL Fine-Tuning (Flow-GRPO / ReFL / DMD-RL)**: Online RL preserves few-step dynamics via on-policy rollouts but requires bespoke reward models that cannot easily specify a novel visual concept from 4 example images; D-OPSD replaces external rewards with multimodal self-distillation, enabling direct learning from raw image-text pairs.
- **vs LLM On-Policy Self-Distillation (e.g., Self-Distilled Reasoner)**: While LLM OPSD appends reference answers to input token sequences and minimizes vocabulary KL divergence, D-OPSD adapts this paradigm to continuous flow-matching diffusion models by injecting target images through the multimodal encoder and aligning continuous velocity fields via MSE on visited latent states.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First to identify and harness the emergent multimodal in-context capability of LLM/VLM encoders in diffusion models to enable reward-free on-policy self-distillation.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Thoroughly validated across two SOTA few-step backbones (Z-Image-Turbo and FLUX.2-klein), covering small-scale LoRA customization, 25K full fine-tuning, two-stage DMD cost comparisons, and user studies.
- Writing Quality: ⭐⭐⭐⭐⭐ Crystal-clear motivation linking off-policy state mismatch to few-step degradation, clean mathematical formulation from LLM OPSD to flow matching, and transparent engineering details in the appendices.
- Value: ⭐⭐⭐⭐⭐ Solves a pressing practical bottleneck for the open-source diffusion community, enabling fast, single-stage customization of step-distilled models on a single GPU without sacrificing few-step generation quality.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Enabling Preference-driven Unlearning in Few-step Distilled Text-to-Image Diffusion Models](https://en.papernotes.org/NeurIPS2026/image_generation/enabling_preference_driven_unlearning_in_few_step_distilled_text_to_imag/)
- [\[NeurIPS 2025\] Distilled Decoding 2: One-step Sampling of Image Auto-regressive Models with Conditional Score Distillation](../../NeurIPS2025/image_generation/distilled_decoding_2_onestep_sampling_of_image_autoregressiv.md)
- [\[NeurIPS 2026\] Diffusion Guidance Is a Controllable Policy Improvement Operator](diffusion_guidance_is_a_controllable_policy_improvement_operator.md)
- [\[NeurIPS 2026\] Contextual Flow Matching: Adaptive Step Selection in Flow Models for Efficient Visual Generation](https://en.papernotes.org/NeurIPS2026/image_generation/contextual_flow_matching_adaptive_step_selection_in_flow_models_for_efficient_vi/)
- [\[ICLR 2026\] TwinFlow: Realizing One-step Generation on Large Models with Self-adversarial Flows](../../ICLR2026/image_generation/twinflow_realizing_one-step_generation_on_large_models_with_self-adversarial_flo.md)

</div>

<!-- RELATED:END -->
