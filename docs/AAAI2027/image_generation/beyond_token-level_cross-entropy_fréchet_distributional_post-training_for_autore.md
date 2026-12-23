---
title: >-
  [Paper Note] Beyond Token-Level Cross-Entropy: Fréchet Distributional Post-Training for Autoregressive Image Generation
description: >-
  [AAAI2027][Image Generation][Distribution Matching] Post-training discrete generators on their own decoded rollouts reduces FID by 41.4% on average across eight paired ImageNet configurations.
tags:
  - AAAI2027
  - Image Generation
  - Autoregressive Image Generation
  - Distribution Matching
  - Post-Training
content_hash: a41d1d05491ce54d
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/image_generation/beyond_token-level_cross-entropy_fréchet_distributional_post-training_for_autore/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/image_generation/beyond_token-level_cross-entropy_fréchet_distributional_post-training_for_autore/) for clean math rendering, diagrams, and cross-venue search.

# Beyond Token-Level Cross-Entropy: Fréchet Distributional Post-Training for Autoregressive Image Generation

**Conference**: AAAI2027 (acceptance reported by the authors)  
**arXiv**: [2608.00562](https://arxiv.org/abs/2608.00562)  
**Code**: [https://github.com/CVL-UESTC/FDPT-AR](https://github.com/CVL-UESTC/FDPT-AR)  
**Area**: Image Generation  
**Keywords**: autoregressive image generation, distribution matching, Fréchet distance, straight-through estimator, post-training  
**Web**: [https://en.papernotes.org/AAAI2027/image_generation/beyond_token-level_cross-entropy_fréchet_distributional_post-training_for_autore/](https://en.papernotes.org/AAAI2027/image_generation/beyond_token-level_cross-entropy_fréchet_distributional_post-training_for_autore/)  

## TL;DR

The paper uses Fréchet distance to match the feature distributions of sampled and real images during post-training, reducing FID by 41.4% on average across eight paired ImageNet-1K configurations without adding parameters or inference rounds.

## Background & Motivation

LlamaGen predicts image tokens one at a time, whereas VAR predicts entire groups from coarse to fine. Despite their different generation orders, both can learn to predict target codewords given ground-truth histories. Cross-entropy measures the probability assigned to the correct codeword, not whether decoding another codeword would slightly alter a texture or visibly disrupt an object's structure. Evaluation instead considers distributions of complete images, which per-position classification does not directly measure.

Switching to an image-level loss introduces two obstacles. Discrete sampling blocks gradients, and tokens chosen under ground-truth prefixes do not trace the path the model would take in free-running generation, even if they can be assembled into a full image. Decoding a continuous mixture of codewords preserves gradients but exposes the decoder to inputs absent at inference time. The paper therefore retains cross-entropy pretraining and starts from existing checkpoints, applying post-training supervision to images the model has already generated itself.

**Core Idea: sample without gradients using the native inference policy, then replay those contexts, decode the same hard tokens, and use gradients through soft probabilities to optimize image feature distributions.**

## Method

### Overall Architecture

Post-training starts from a pretrained checkpoint and class labels. Gradient-free native sampling produces a discrete record, generated-context replay recomputes logits, and hard-forward soft-backward decoding preserves the sample itself. EMA feature distribution matching then updates the generator. Inference uses only the updated checkpoint and the original generation procedure, without replay or a distributional loss.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Current generator<br/>and class labels"] --> B["Gradient-free native sampling"]
    B -->|Detached record| C["Generated-context replay"]
    C -->|Recomputed logits| D["Hard-forward<br/>soft-backward decoding"]
    B -->|Sampled tokens| D
    D -->|Decoded images| E["EMA feature<br/>distribution matching"]
    R["Real-image reference statistics"] --> E
    E -->|Post-training updates generator only| F["Updated checkpoint"]
    F -->|Inference uses native policy| G["Class-conditional images"]
```

### Key Designs

**1. Gradient-free native sampling: use the histories the current model actually encounters**

At each iteration, the current generator produces discrete tokens using the checkpoint's native class conditioning, generation order, sampling rule, and classifier-free guidance (CFG) settings. The inference configuration is fixed, not the sampling weights: updated parameters generate fresh trajectories in subsequent iterations. Sampling runs without gradient tracking and saves the selected indices and states needed to reconstruct the prediction contexts, rather than a computation graph for the entire trajectory.

Post-training therefore sees contexts the current model actually visits rather than ideal prefixes from real images. The trade-off is that it learns to adjust predictions in contexts already sampled, but cannot back-propagate a later loss through the discrete choice that produced the next round's input.

**2. Generated-context replay: match each token to the state in which it was selected**

Replay recomputes logits using saved generated contexts and the original class conditioning and guidance, without sampling again. LlamaGen and GigaTok right-shift the sampled sequence so a single causal forward pass reconstructs the prefix for each position. VAR uses sampled indices from all preceding scales to reconstruct the quantized input to the current scale. The contexts and indices sent to the decoder thus come from the same rollout, but the contexts are fixed inputs rather than differentiable variables.

TiTok's iterative masked generation need not have a strict causal factorization, and the final sequence alone does not identify each position's history. The rollout also saves each round's masked state and acceptance mask. The masks identify the round that accepted each token, and the replayed state for that round supplies its logits. This aligns the probabilities used in back-propagation with the right prediction states even when positions are finalized in different rounds.

**3. Hard-forward soft-backward decoding: preserve the sampled image while giving logits a gradient**

A hard index is not differentiable, while a soft embedding mixture is differentiable but generally does not correspond to a single valid codebook entry. The paper uses a probability-level straight-through estimator (STE). Let $z_t$ be the replay logits at position $t$, $\hat y_t$ the saved sampled index, and $\operatorname{sg}$ the stop-gradient operator:

$$
p_t^{\mathrm{soft}}=\operatorname{softmax}(z_t/\tau),\qquad
p_t^{\mathrm{hard}}=\operatorname{onehot}(\hat y_t),\qquad
p_t^{\mathrm{st}}=p_t^{\mathrm{soft}}+\operatorname{sg}(p_t^{\mathrm{hard}}-p_t^{\mathrm{soft}}).
$$

In the forward pass, the probability vector is exactly the one-hot encoding of the sampled index. Multiplication by the codebook selects a single embedding, so the resulting image matches the sampled image when alignment and decoding are identical. In the backward pass, the estimator uses the derivative of the temperature-scaled softmax. The codebook, decoder, and feature extractors are frozen but still pass gradients with respect to their inputs. The temperature $\tau$ affects only the replay gradient path; it is not the Gumbel randomization temperature of TiTok's native sampling policy.

**4. EMA feature distribution matching: stabilize small-batch objectives with historical statistics**

The method compares the means and covariances of generated and real images in frozen Inception-v3, MAE, and SigLIP feature spaces. The Fréchet distance combines squared Euclidean distance between means with a term measuring covariance differences. Estimating covariance from each small batch in isolation loses between-batch information, so the method initializes its statistics with pretrained model samples and uses an exponential moving average (EMA) of the mean and raw second moment. Subtracting the outer product of the mixed mean from the mixed second moment, rather than averaging batch covariances, retains variation attributable to changes in batch means.

Real-image statistics are precomputed, the historical generated statistics receive no gradients, and current-batch image features remain differentiable. After the generator update, the new mixed statistics are detached and saved. Class labels condition sampling and replay, but FD pools features across classes. Matching pooled moments does not verify that each image depicts its requested class.

### Loss & Training

The method averages the raw FD terms from the three feature spaces with equal coefficients, then applies global normalization with a detached denominator. The positive $\epsilon>0$ prevents division by zero.

$$
\mathcal L_{\mathrm{FD}}=\tfrac13\sum_{m\in\{\mathrm{Inception},\mathrm{MAE},\mathrm{SigLIP}\}}\mathrm{FD}_m,
\qquad \mathcal L_{\mathrm{post}}=\frac{\mathcal L_{\mathrm{FD}}}{\operatorname{sg}(\mathcal L_{\mathrm{FD}})+\epsilon}.
$$

The denominator rescales the aggregate gradient without changing its direction or balancing gradients across individual spaces. Post-training uses this loss alone, without cross-entropy: labeling a sampled prefix with its own sampled token, when no paired target continuation is available, would only train the model on its own choices. The main experiments use a global batch size of 16 for 100,000 updates with AdamW, a learning rate of $10^{-6}$, 1,000 warm-up steps followed by cosine decay, the default EMA decay $\beta=0.999$, and replay temperature $\tau=1.0$.

## Key Experimental Results

### Main Results

Evaluation uses ImageNet-1K at $256\times256$, with 50,000 generated images per checkpoint (50 per class). In the selected columns from Table 1, arrows show the change from pretrained to post-trained under the same architecture and inference settings. FID uses Inception-v3, whereas FDr6 averages six normalized FD ratios: each divides the FD from the generated set to the training reference by the FD from the validation set to the same training reference. The six spaces include the three used for training and the held-out ConvNeXt-v2, DINOv2, and CLIP spaces.

| Config | Prediction rounds | FID ↓ | FDr6 ↓ |
|---|---:|---:|---:|
| LlamaGen-B | 256 | 5.30 → 2.58 | 16.76 → 6.46 |
| LlamaGen-L | 256 | 4.41 → 1.45 | 10.21 → 4.07 |
| TiTok-L-32 | 8 | 2.76 → 2.22 | 15.31 → 10.77 |
| TiTok-B-64 | 8 | 2.42 → 1.43 | 14.56 → 9.32 |
| GigaTok-S-S | 256 | 4.46 → 2.56 | 12.51 → 5.41 |
| VAR-d16 | 10 | 3.32 → 1.88 | 11.16 → 3.64 |
| VAR-d20 | 10 | 2.57 → 1.63 | 8.42 → 4.77 |
| VAR-d24 | 10 | 2.15 → 1.51 | 6.80 → 2.65 |

On class-conditional ImageNet, TiTok-B-64's FID drops from 2.42 to 1.43, while VAR-d24 achieves the lowest post-training FDr6 of the eight at 2.65. Both metrics improve in every pair, with mean per-pair relative reductions of 41.4% and 52.0%, respectively. These are averages of per-pair reductions, not reductions in pooled scores, and do not imply that the models beat all diffusion references in the paper.

### Ablation Study

The replay-context ablation below comes from Table 2. Post-training uses 3,000 updates and a global batch size of 32. Both variants are evaluated through free-running generation, and only the source of training contexts differs. Teacher forcing predicts from ground-truth prefixes or earlier ground-truth scales, while generated-context replay decodes the saved trajectory.

| Config | Post-training context | FID ↓ | FDr6 ↓ | Recall ↑ |
|---|---|---:|---:|---:|
| LlamaGen-B | No post-training | 5.30 | 16.76 | 0.45 |
| LlamaGen-B | Teacher-forced | 14.31 | 17.07 | 0.23 |
| LlamaGen-B | Model-generated | 4.09 | 12.30 | 0.45 |
| VAR-d16 | No post-training | 3.32 | 11.16 | 0.51 |
| VAR-d16 | Teacher-forced | 43.07 | 48.77 | 0.52 |
| VAR-d16 | Model-generated | 3.14 | 6.08 | 0.53 |

### Key Findings

- For both generation orders, teacher-forced replay yields a worse FID than no post-training. Holding the replay protocol fixed and changing only the decoder readout also favors reusing sampled tokens: sampled, argmax, and soft codebook readouts yield FIDs of 4.09, 12.16, and 6.75 on LlamaGen-B and 3.14, 4.46, and 6.94 on VAR-d16 (Table S3). Both context and readout benefit from matching actual inference.
- In the short-budget LlamaGen ablation, using only Inception yields a lower FID of 3.06 but changes FDr6 from the pretrained 16.76 to 16.97. The three-space objective yields an FID of 4.09 and an FDr6 of 12.30 (Table 4). Optimizing one metric and improving across spaces are not the same result.
- Raw FD decreases in all three held-out feature spaces across all eight configurations (Table S4), including a DINOv2 FD drop from 150.42 to 63.71 for VAR-d16. This supports gains beyond the training representations, but still on the same image task. In the main experiments, recall rises in six configurations and precision falls in six, so not every metric improves at once.

## Highlights & Insights

- The method separates what gets generated from how gradients are computed. Hard readout ensures the objective acts on images the deployed model can actually sample, while soft back-propagation preserves input gradients through frozen image modules.
- Replay reuses a context interface rather than enforcing one generation order. If discrete choices and their prediction states can be recorded, the same training procedure can cover causal sequences, scale-wise prediction, and iterative masked generation.
- Reporting raw FD in held-out spaces distinguishes metric overlap from gains across representations better than FDr6 alone. Other image-generation tasks can likewise separate the features used for training from those used for evaluation.

## Limitations & Future Work

- The STE is a biased surrogate and ignores how changes to sampling decisions would alter later contexts. The short ablations are single runs and cannot establish that the same temperature or decay settings would rank best across models and training budgets.
- The evidence is limited to public checkpoints on low-resolution, class-conditional ImageNet. Pooled FD does not directly test per-image condition alignment. Future tests could use class-stratified statistics or independent condition accuracy and assess prompt following in text-to-image generation.
- No extra inference cost does not mean no post-training cost: the method requires free-running sampling, replay, and statistics in three feature spaces. Both MMD alternatives in Table S2 use less time and memory per update but yield worse FID than FD on both generators. A comparison at matched training compute would be useful.

## Related Work & Insights

- **vs Representation Fréchet Loss (Yang et al.)**: The method reuses frozen features and EMA statistics to extend distribution matching from continuous generation to discrete codewords. Its contribution is generated-context replay and the gradient bridge for hard readout, not a new Fréchet metric.
- **vs Scheduled Sampling / Self Forcing**: The former mixes ground-truth and predicted histories, while the latter uses generated histories for autoregressive video diffusion. This work uses only model trajectories in discrete image post-training and supervises them with an unpaired image distribution.

## Rating

- Novelty: 4/5. The contribution combines an existing distributional loss, replay, and discrete straight-through gradients into a coherent training procedure.
- Experimental Thoroughness: 4/5. Four families, context ablations spanning two generation orders, and held-out feature evaluations are persuasive; broader tasks and repeat runs are still missing.
- Writing Quality: 4/5. The paper clearly explains the two-pass procedure, readout ablation, and overlap between training and evaluation features.
- Value: 4/5. It provides a reusable way to post-train image generators without changing the existing inference stack.
