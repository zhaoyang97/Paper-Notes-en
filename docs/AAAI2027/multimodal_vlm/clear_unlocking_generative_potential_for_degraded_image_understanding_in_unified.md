---
title: >-
  [Paper Note] CLEAR: Unlocking Generative Potential for Degraded Image Understanding in Unified Multimodal Models
description: >-
  CLEAR lets a unified multimodal model generate intermediate visual latents when needed and train both text and denoising with answer-level feedback, raising Bagel's MMD-Bench Hard average from 59.57 to 64.97.
tags:
  - Multimodal VLM
  - Unified Multimodal Models
  - Visual Question Answering
  - Reinforcement Learning
content_hash: 41b7ff5cc2708420
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/multimodal_vlm/clear_unlocking_generative_potential_for_degraded_image_understanding_in_unified/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/multimodal_vlm/clear_unlocking_generative_potential_for_degraded_image_understanding_in_unified/) for clean math rendering, diagrams, and cross-venue search.

# CLEAR: Unlocking Generative Potential for Degraded Image Understanding in Unified Multimodal Models

**Conference**: AAAI 2027 (acceptance reported by the authors; not independently verified)  
**arXiv**: [2604.04780](https://arxiv.org/abs/2604.04780)  
**Area**: Multimodal VLM  
**Keywords**: unified multimodal models, degraded-image understanding, visual question answering, latent representations, reinforcement learning  
**Web**: [https://en.papernotes.org/AAAI2027/multimodal_vlm/clear_unlocking_generative_potential_for_degraded_image_understanding_in_unified/](https://en.papernotes.org/AAAI2027/multimodal_vlm/clear_unlocking_generative_potential_for_degraded_image_understanding_in_unified/)  

## TL;DR

CLEAR lets a unified multimodal model generate visual latents when the degraded input lacks sufficient evidence and uses the final answer to train both text and visual actions, improving Bagel's macro average on MMD-Bench Hard from 59.57 to 64.97.

## Background & Motivation

Unified multimodal models (UMMs) such as Bagel can both interpret and generate images, but sharing a backbone does not mean they call on generation while answering questions. After compression artifacts, blur, or poor lighting obscure local details, visual features may still capture the gist of a scene without resolving object identity or spatial relations. A restoration prompt can activate the same model's generative pathway, but a normal question typically goes straight through the understanding pathway. Longer textual reasoning alone does not provide additional visual evidence.

Running an external restorer first can improve some answers, but its objective may not match the evidence that a question needs, and it adds generation and encoding costs to every image. CLEAR instead trains the model to decide when generation is useful and what kind of intermediate state helps answer the question. **Core Idea**: make the generated latent representation part of the answering context and give text decisions and visual denoising the same relative advantage from the outcome of the full trajectory.

## Method

### Overall Architecture

The input is an image and a question, and the final output is a text answer. Degradation-Aware Behavioral Initialization first teaches the model when to answer directly and when to generate. If the model emits the trigger token, it denoises a visual latent, and the Latent Representation Bridge passes that state into the answering context without removing the input image features. Interleaved GRPO updates both action types during training using answer, format, and generation-decision rewards from the full trajectory; it is not a final inference step.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Image and question"] --> B["Degradation-Aware<br/>Behavioral Initialization<br/>Training: demonstrate both paths"]
    B -.-> P["Inference: read the image<br/>and decide whether to generate"]
    P -->|Answer directly| Y["Text answer"]
    P -->|Emit trigger token| C["Generate latent by denoising"]
    C --> D["Latent Representation Bridge<br/>Keep original features in context"]
    D --> Y
    Y -.->|Training only: trajectory reward| E["Interleaved GRPO"]
```

### Key Designs

**1. Degradation-Aware Behavioral Initialization: teach both answering paths first**

The authors draw image–question pairs from LLaVA-OneVision and apply one randomly chosen corruption and severity to each image. If base Bagel answers the corrupted example correctly, the example goes to the direct-answer demonstrations; otherwise, it goes to the generate-then-answer demonstrations. GPT-4.1 drafts structured trajectories using the corrupted image, its clean counterpart, the question, and the reference answer. Traces with incorrect answers are regenerated and discarded if they still fail. A direct trajectory contains an assessment and an answer; a generation trajectory inserts `<image_restore>` and another assessment between them.

This routing supplies initial labels for supervised fine-tuning (SFT); it is not an inference threshold or evidence that generation can fix every base-model error. Demonstrating both behaviors makes both available to the policy so the next stage can compare different paths on the same input using answer rewards. Reinforcement learning (RL) uses a disjoint data split and samples generation decisions from the policy itself.

**2. Latent Representation Bridge: add the generated state without discarding input evidence**

Bagel ordinarily reads images through a SigLIP vision encoder and generates images in a continuous variational autoencoder (VAE) latent space. When generation is triggered, the bridge divides the denoised VAE latent into spatial patches, maps them into the language model's embedding space with Bagel's linear projection, and adds a clean-timestep embedding and a two-dimensional position embedding. The bridge inserts the projected sequence after the trigger token so subsequent answering can use both the original image features and the generated state. It neither replaces the input image with the generated result nor decodes and re-encodes the generated latent through a vision encoder.

Direct access does not mean the language backbone can already interpret this representation. In addition to next-token prediction, SFT uses a clean-image VAE latent as a denoising target. The bridge also receives tokenwise, layerwise forward KL distillation from clean-image vision transformer (ViT) teacher hidden states, with gradients stopped on the teacher. Section 3.2 separately mentions auxiliary ViT features from decoding and re-encoding generated images during training, while Appendix G.1 describes the clean-image teacher. Neither description implies that inference still requires re-encoding. From RL onward, the generated state returns only through the bridge; visual encoding of the original input remains in use.

**3. Interleaved GRPO: optimize text and denoising actions by how the answer turns out**

Group relative policy optimization (GRPO) samples a group of complete trajectories for the same input. Correctness dominates the trajectory reward, with a separate term for valid formatting. Generating and answering correctly brings an extra reward; skipping generation and answering incorrectly brings a penalty. The other two cases have no extra decision reward or penalty. Let $R_i$ be the weighted reward for trajectory $i$, $R$ be the rewards in that group, $\rho_{i,k}^{\mathrm{img}}$ be the new-to-old policy density ratio for visual transition $k$, and $\ell$ be the clipped policy loss. The shared advantage and single-transition replay are related as follows (Eq. 4 and Appendix B.4):

$$
\hat A_i=\begin{cases}(R_i-\operatorname{mean}(R))/\operatorname{std}(R),&\operatorname{std}(R)>0,\\0,&\text{otherwise},\end{cases}
\qquad
\mathbb E_{k_i}[\ell(\rho_{i,k_i}^{\mathrm{img}},\hat A_i)]
=\frac{1}{N}\sum_{k=0}^{N-1}\ell(\rho_{i,k}^{\mathrm{img}},\hat A_i).
$$

The text objective applies GRPO to the full output, including the trigger token. On the image side, Flow-GRPO converts deterministic flow-matching denoising into a stochastic process and computes the policy ratio from the transition density between consecutive latent states. Only trajectories that generate incur the image-side objective. Both sides use the same trajectory advantage, rather than assigning answer credit only to the last few text tokens; image appearance is not scored directly at this stage.

Rollout still executes every denoising step, but records states without retaining a gradient graph. At update time, the method samples one recorded transition uniformly per generating trajectory and recomputes the velocity prediction at its original timestep; the same forward pass supplies the text logits. Since the image objective averages over $N$ steps, the expected single-step loss equals the step average for the same sampled trajectory without rescaling by $N$. An individual update is not equivalent to computing all steps, and the sampling procedure does not reduce the steps needed to generate that trajectory.

### A Worked Example

Figures 1–2 illustrate the flow with a blurry image and a question about what someone is holding. Directly reading the corrupted image can lead to the answer “an orange.” If the model emits the trigger, it inserts the denoised latent into the context and makes another judgment with both sources of information; the illustrated final answer is a basketball. Figure 4 shows another case: noise need not trigger generation if the relative position and orientation of the dogs are already visible. These examples illustrate the behavior without establishing that the model reconstructed the true scene.

### Loss & Training

SFT uses 24,886 examples for 3 epochs: 12,267 direct-answer examples and 12,619 generate-then-answer examples. The learning rate is $2\times10^{-5}$, and the weights for clean-latent mean squared error and KL distillation are 0.5 and 0.1. Bagel's shared language backbone is updated, while SigLIP and the VAE encoder and decoder remain frozen.

RL uses another 24,480 examples with 4 trajectories per group, a learning rate of $10^{-6}$, a clipping range of 0.2, and an image objective weight of 0.3. The answer, format, and generation-decision reward weights are 0.75, 0.10, and 0.15, respectively. The experiment uses 30 denoising steps and trains on 8 NVIDIA A100 80GB GPUs. An additional KL regularizer constrains the text policy's departure from the SFT reference policy.

## Key Experimental Results

### Main Results

MMD-Bench applies 16 types of corruption spanning capture, transmission, environmental conditions, and post-processing to MMBench, MM-Vet, MMVP, CV-Bench, MMStar, and RealWorldQA. Each image receives one corruption per severity condition, with global intensity settings of 0.23, 0.45, and 0.90. There are 8,394 items per severity. AVG weights the six benchmark scores equally rather than pooling all question outcomes into one accuracy. The independent R-Bench is scored separately. The table draws on Table 1 and Appendix Table 13; in the external restoration comparison, Qwen-Image-2.0 hands its output to the same Bagel answering backbone.

| Method | MMD-Bench Hard AVG | R-Bench |
|---|---:|---:|
| Bagel | 59.57 | 61.64 |
| Text-only SFT+RL | 59.56 | 62.82 |
| Qwen-Image-2.0 + Bagel | 61.91 | 65.05 |
| Qwen2.5-VL-7B | 62.38 | 65.05 |
| DiffBIR + Qwen2.5-VL | 63.29 | 66.26 |
| CLEAR-RL | 64.97 | 67.07 |

On MMD-Bench Hard, CLEAR-RL raises Bagel's six-benchmark macro average from 59.57 to 64.97, while text-only SFT+RL scores 59.56. CLEAR-RL leads the open models and external restoration pipelines compared here, but Appendix Table 12 reports higher closed-source scores, so the result is not an unrestricted best.

### Ablation Study

| Config | Clean AVG | Hard AVG |
|---|---:|---:|
| CLEAR-SFT | 69.34 | 63.04 |
| CLEAR-SFT + text-side GRPO | 69.85 | 63.52 |
| CLEAR-SFT + decode-and-reencode + Interleaved GRPO | 70.14 | 63.72 |
| CLEAR-SFT + Latent Representation Bridge + Interleaved GRPO | 70.27 | 64.97 |
| Full model: replace the generated latent with the degraded-input latent | Not reported | 62.06 |

The first four rows come from Appendix Table 16; the last is an inference intervention from Appendix Table 17, not another training configuration. It holds latent-token count, position, and trajectory structure fixed. The drop supports the claim that the generated state contributes useful information beyond merely adding tokens, not that every generated detail is faithful to the input.

### Key Findings

- Text-side GRPO adds 0.48 points to CLEAR-SFT on Hard, and moving to Interleaved GRPO with the bridge adds another 1.45 points. With the generator, conditioning, trigger, and RL objective held fixed, the bridge beats decode-and-reencode by 1.25 points. These are different comparisons, so the gains should not be added together.
- The unseen compound condition applies three distinct Mid-intensity operators in sequence to the same inputs for both models. The macro average rises from 63.16 to 65.84, but RealWorldQA drops from 61.31 to 59.12 (Table 2 and Appendix Table 8). Mean triggering rates across the three single-corruption severities are 5.2%, 12.2%, and 36.4% (Figure 5).
- SenseNova-U1.5-8B-MoT uses pixel decode-and-reencode and improves from 62.69 to 67.18 on Hard. Section 4.5 names MMBench DEV and CV-Bench 2D, while Appendix H.4 calls the score a six-benchmark macro average; the reported scope is inconsistent. This is preliminary evidence for transfer across backbones, not validation of bridge transfer.
- On GenEval, the comparison uses 2,212 generated images under identical settings and seeds. CLEAR-RL scores 85.93 against Bagel's 86.78, with paired-test $p=0.08$ (Appendix H.5). Failure to detect a significant drop is not proof of equivalence.

## Highlights & Insights

- The generator is judged by downstream performance rather than image appearance. A clean latent is a useful starting target, but Interleaved GRPO directs updates toward denoising behavior that changes answer outcomes. This is better matched to the task than a generic request to make the image clearer.
- The Latent Representation Bridge is not just an inference shortcut. Comparing two interfaces with the same generator, then swapping the generated state for its degraded-input counterpart, helps separate the benefits of conveying visual information from those of simply extending the trajectory.
- Single-transition replay relies on a step-averaged objective, not on all denoising steps being equally important. The idea may transfer to other tasks that mix continuous generated intermediates and discrete answers, but sampling variance and compute budgets need separate evaluation.

## Limitations & Future Work

- Selective generation does not make the method as fast as direct answering: the author's reported Hard evaluation takes 3 hours 35 minutes for CLEAR-RL versus 1 hour 47 minutes for Bagel (Appendix Table 22). An explicit compute cost could be tested to see whether it discourages unnecessary triggering on directly answerable questions.
- More accurate answers do not make generated lettering, color, or spatial relationships independent evidence. Improvements on no-reference perceptual metrics do not establish pixel fidelity either. Cases where the original input does not support a unique answer would help test evidence consistency, uncertainty reporting, and abstention.
- Training on one corruption per example and evaluating synthetic three-operator compositions do not cover unknown imaging processes. The second backbone uses a pixel interface, so direct bridge portability and the cost across different tasks remain open.

## Related Work & Insights

- **vs Bagel**: Bagel provides understanding and generation pathways on a shared language backbone. CLEAR changes how those pathways work together within one visual question answering trajectory rather than pretraining a new unified model.
- **vs Flow-GRPO / UnifiedGRPO**: CLEAR uses policy optimization for continuous denoising, but generation is an intermediate state. The final text answer provides the main reward instead of treating the generated image as the scored deliverable.
- **vs MVoT**: MVoT supervises visual intermediates in spatial reasoning. CLEAR uses clean-image latents to initialize SFT, while subsequent RL judges optional generation by how the model ultimately answers.

## Rating

- Novelty: 4/5. The key contribution is connecting an existing generative pathway to answering and sharing answer credit between discrete tokens and continuous denoising.
- Experimental Thoroughness: 4/5. Matched baselines, pathway ablations, and latent replacement are useful, but cross-backbone scope and the fidelity of generated states remain unresolved.
- Writing Quality: 4/5. The method maps clearly to the main ablations, although the cross-backbone evaluation scope is inconsistent.
- Value: 4/5. The work provides a testable way to train selective internal generation, subject to latency and evidence-reliability costs in practice.
