---
title: >-
  [Paper Note] Enhancing Visually Grounded Reasoning Through Counterfactual Cross-View Policy Optimization
description: >-
  [AAAI 2027][Vision-Language Reasoning][Visual Evidence] CXPO combines verified image pairs with token-level divergence, gaining an average of 27.3 percentage points on the counterfactual views of FCIP-Bench over three base models.
tags:
  - AAAI 2027
  - Vision-Language Reasoning
  - Visual Evidence
  - Counterfactual Image Pairs
  - Verifiable Rewards
content_hash: dd583a088bfdc54d
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/vlm_reasoning/enhancing_visually_grounded_reasoning_through_counterfactual_cross-view_policy_o/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/vlm_reasoning/enhancing_visually_grounded_reasoning_through_counterfactual_cross-view_policy_o/) for clean math rendering, diagrams, and cross-venue search.

# Enhancing Visually Grounded Reasoning Through Counterfactual Cross-View Policy Optimization

**Conference**: AAAI 2027 (acceptance reported by the authors; not independently verified)  
**arXiv**: [2612.10549](https://arxiv.org/abs/2612.10549)  
**Area**: VLM Reasoning  
**Keywords**: visual evidence, counterfactual image pairs, language priors, verifiable rewards, cross-view perceptual divergence  
**Web**: [https://en.papernotes.org/AAAI2027/vlm_reasoning/enhancing_visually_grounded_reasoning_through_counterfactual_cross-view_policy_o/](https://en.papernotes.org/AAAI2027/vlm_reasoning/enhancing_visually_grounded_reasoning_through_counterfactual_cross-view_policy_o/)  

## TL;DR

CXPO trains vision-language models on image pairs with the same question but different answers, then uses token-level divergence to encourage sensitivity to image changes, gaining an average of 27.3 percentage points on FCIP-Bench counterfactual views over three base models.

## Background & Motivation

In reinforcement learning with verifiable rewards (RLVR) for vision-language models (VLMs), a correct answer earns credit. But the same correct answer can come from reading the image or guessing from the question and commonsense expectations. If each training question has only one label, even memorizing the mapping from question to answer earns full outcome credit. A larger model or a request for a chain-of-thought does not, by itself, let the reward distinguish the two routes.

The paper tests this with factual and counterfactual images that share a question. Figure 1 and Appendix D.1 group pairs by the model's text-only probability of the factual answer. From the weakest to the strongest prior-support quartile, Qwen2.5-VL-7B's factual accuracy rises from 50.6% to 98.1%, while counterfactual accuracy falls from 68.2% to 41.5%. These are deterministic option-likelihood probe results, not the generation accuracies in the main experiments. The factual answer reflects the conventional state in the dataset, but it need not be every model's text-only top choice, so the probe uses each model's own prior probability.

Even when the data makes guessing suboptimal under the training objective, the learning signal can be sparse: a group of all correct or all incorrect answers has zero group-relative advantages. **Core Idea**: give the same question different correct answers on two independently answerable images, then use an answer-agnostic token-level divergence when the group outcome rewards no longer distinguish the samples.

## Method

### Overall Architecture

FCIP-Bench first uses **Counterfactual Pairing** to give a four-option question two images and two verified answers. CXPO then uses **Mixed-View Outcome Supervision** and **Cross-View Perceptual Divergence** in parallel: the former checks whether the answer fits the presented image, and the latter compares predictions before and after swapping images under the same generated prefix. Both signals update one policy; at inference time, the policy takes a single image and question and produces a text response and a parseable final option, with no paired image required.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Object and commonsense rule"] --> B["Counterfactual Pairing"]
    B --> C["Sample response on presented view"]
    C --> D["Mixed-View<br/>Outcome Supervision"]
    C --> E["Cross-View<br/>Perceptual Divergence"]
    D --> F["Training: update policy"]
    E --> F
    F -->|Inference uses one image and question| G["Text response and final option"]
```

### Key Designs

**1. Counterfactual Pairing: change only the attribute that determines the answer**

Random noise or masking can make a question unanswerable without supplying a different, verifiable answer. FCIP-Bench starts with a deduplicated object pool. A language model proposes local changes that violate a convention without requiring specialist knowledge to recognize; a text critic rejects rules that describe plausible rare variants or are difficult to depict. An image model synthesizes the conventional factual image and edits it locally into a counterfactual image. A multimodal verifier checks that the edit is visible, the original is conventional, and the change does not alter the object class or overall scene.

The question targets the edited attribute without hinting at the anomaly. Its four options include the conventional value, the edited value, and two distractors of the same type. The question and option order stay fixed within the pair, but the correct option changes. The automatic edit-fidelity gate supports the factual label, while the answer-uniqueness gate checks the counterfactual option. Appendix A.4 adds that released pairs also underwent human review to confirm that each image has one unique correct option. The 6,468 pairs cover 3,008 distinct objects, with 5,175 training pairs and 1,293 test pairs across detection, shape, position, OCR, and counting.

**2. Mixed-View Outcome Supervision: a policy that ignores the image cannot earn full credit**

Training retains both the factual and counterfactual images of each pair, but does not put responses to the two images in one advantage group. Mixed-View Outcome Supervision keeps the two images with different answers for the same question in the data, while sampling, scoring against the verified answer, and computing group-relative advantages within one view at a time. The clipped Group Relative Policy Optimization (GRPO) objective need not change; what changes is which input–label combinations appear during training.

Let $w$ be the counterfactual view weight and $D_w$ the mixed training distribution. Proposition 1 assumes that both views come from one pair distribution, that each question belongs to one pair, that distinguishable images have different answers, and that a policy can answer both correctly. The paper defines the identifiability gap $\Gamma$ as the optimal expected outcome reward with unrestricted visual input minus the optimal reward of a policy that ignores the image:

$$
\Gamma(D_w)=1-\max(w,1-w)=\min(w,1-w).
$$

Without the image, the two views share an answer distribution. The total probability on two different correct options is at most 1, so the best strategy is to choose the answer for the more heavily weighted view. An optimal policy that distinguishes the two images can earn 1, making the gap largest at $w=0.5$. With only one view, memorizing the sole label for each question is enough; changing the image without changing that label does not restore the gap. This result concerns optimal outcome reward on the training distribution, not finite-step convergence or held-out accuracy.

**3. Cross-View Perceptual Divergence: fix the generated prefix and swap only the image**

When a group of responses receives identical rewards, GRPO's reward-derived advantages no longer distinguish them. CXPO takes a response $o$ sampled under the presented view $v$ and conditions both image-specific predictions on the same prefix $o_{<t}$ at each step. Let $\pi_t^v$ and $\pi_t^{\bar v}$ denote the next-token distributions for the presented and paired views under that prefix. The divergence is defined as:

$$
\delta(o;x_v,x_{\bar v})=\frac{1}{|o|}\sum_{t=1}^{|o|}D_{\mathrm{KL}}(\pi_t^v\,\|\,\pi_t^{\bar v}).
$$

The comparison is at the same decision point, not between two independently generated responses that may already differ in content. The divergence direction follows the sampling view, so balanced training covers both directions. The implementation estimates divergence on sampled tokens: the old policy runs one extra batched forward pass on the paired view, caches the log probabilities, and stops gradients there. It recomputes the presented-view probabilities during the update. Where predictions exhibit separable variation, the term can still supply a learning signal when group rewards are identical. It does not read the verified answer, however, so making outputs differ can leave answers wrong or even break the output format. Outcome rewards supply the direction.

### A Worked Example

The lion cub pair in Figure 5 of Appendix A changes the number of tails from 1 to 2 while keeping the rest of the scene as similar as possible. The shared option list assigns 1 to B and 2 to D. A policy that always picks B based on commonsense earns correctness credit only on the factual image; the same B must be scored as incorrect on the counterfactual image. Regardless of which image produced the response, the divergence can use its existing prefixes to recompute token predictions on the other image. It encourages the predictions to change with the image, but the reward for the counterfactual view, not the divergence, tells the model to pick D.

### Loss & Training

CXPO maximizes the objective below. The expectation averages over the mixed training distribution and responses sampled by the old policy; the GRPO term retains its KL constraint against the reference policy:

$$
J_{\mathrm{CXPO}}(\theta)=J_{\mathrm{GRPO}}(\theta;D_w)+\lambda\,\mathbb{E}_{D_w,\pi_{\mathrm{old}}}[\delta].
$$

The proposition uses a binary correctness reward. The implementation in Appendix D.2 uses $0.9r_{\mathrm{acc}}+0.1r_{\mathrm{fmt}}$, where the latter checks the reasoning and boxed-answer fields. Once the format reward becomes constant, the combined reward is a positive affine transformation of the correctness score that leaves group-normalized advantages unchanged. This equivalence does not extend to the period when the format score still varies. Appendix C.2 also clamps the log ratio in the divergence estimator and caps the contribution per token at 10; the cap does not replace tuning $\lambda$.

All three trained backbones share one setting: 5 responses per prompt, 256 prompts per rollout batch, learning rate $10^{-6}$, and up to 2,048 tokens per response. The paper reports the final checkpoint at 200 steps. The defaults are $w=0.5$ and $\lambda=0.02$. Local evaluation samples each query 8 times at temperature 1.0 and averages exact-match accuracy on boxed answers (avg@8), without voting or a model judge.

## Key Experimental Results

### Main Results

FCIP-Bench test results (Table 2 of the paper). Each cell gives factual / counterfactual accuracy (%). The three trained methods share the mixed training data, outcome rewards, and rollout budget; this does not imply equal wall-clock time.

| Backbone | Base model | GRPO | PAPO | CXPO |
|---|---:|---:|---:|---:|
| Qwen2.5-VL-3B | 54.83 / 39.74 | 76.13 / 67.95 | 76.21 / 69.46 | 77.78 / 70.00 |
| Qwen2.5-VL-7B | 74.64 / 45.36 | 79.92 / 72.36 | 80.81 / 73.00 | 81.25 / 74.75 |
| Qwen3-VL-8B | 80.19 / 48.77 | 84.03 / 68.99 | 83.95 / 69.38 | 85.70 / 71.07 |

CXPO outperforms GRPO and PAPO trained on matched data under both views for all three backbones, improving counterfactual accuracy by an average of 27.3 percentage points over the base models. This gain includes the contribution of paired data; it is not the effect of divergence in isolation. On 14 external benchmarks, Qwen2.5-VL-7B's unweighted mean accuracy is 63.48% with CXPO versus 60.68% with GRPO. The margin is 4.32 percentage points on the vision-dependent group and 0.77 percentage points on the general group (Table 3).

### Ablation Study

Ablation of data mixing and divergence on Qwen2.5-VL-7B (Table 4 of the paper; accuracy in %). Single-view refers only to sampling and outcome supervision; when divergence is enabled, the auxiliary term still uses the paired image.

| Config | Factual | Counterfactual | Mean |
|---|---:|---:|---:|
| Base model | 74.64 | 45.36 | 60.00 |
| Single-view GRPO | 86.19 | 50.12 | 68.16 |
| Single view + divergence | 86.79 | 51.62 | 69.21 |
| Mixed views only | 79.92 | 72.36 | 76.14 |
| Mixed views + divergence (CXPO) | 81.25 | 74.75 | 78.00 |

### Key Findings

- Mixing views raises counterfactual accuracy from 50.12% for single-view GRPO to 72.36%. Adding divergence to mixed-view training further raises it to 74.75%. Single-view training with divergence leads on the factual view (86.79%), but its two-view mean trails the full method.
- In Table 5, mean accuracy is 78.00% at $\lambda=0.02$ and drops to 67.13% at $\lambda=0.04$. In Table 6, masking the paired image on the 7B model yields higher counterfactual accuracy (76.10% versus 74.75%), but factual accuracy falls to 76.87%, so the intact paired image yields the higher two-view mean in this comparison.
- In Figure 3, the methods follow similar training-reward trajectories, but 7B CXPO reaches its best counterfactual accuracy at the final step, while GRPO and PAPO peak earlier and decline. This is consistent with the auxiliary signal remaining available after reward saturation; it does not establish that the same trajectory repeats across random seeds.

## Highlights & Insights

- The method separates whether looking at the image helps earn reward from whether the update still has a useful gradient. Redistributing token credit for outcome rewards alone cannot fix the problem of each question having only one rewardable answer.
- The counterfactual image remains answerable, unlike a masked comparison with incomplete evidence. A chart analogue could hold the question and options fixed, change only the bar height that determines the answer, and independently verify both labels.
- The paired probe in Appendix D.1 shows that changing the image can raise the correct option's probability without making it the top choice. Measuring whether visual evidence changes the decision is closer to the training goal than checking only whether the distribution shifts.

## Limitations & Future Work

- Local object edits are easiest to construct; faithful structural edits to charts, documents, and mathematical diagrams are harder. In Appendix A.4, human review retained only 5,153 of the 7,797 candidates admitted by the automatic gates in the main round (66.1%), so passing the automatic gates does not establish label reliability.
- The image-blind ceiling applies to a given distribution and reward definition. Exceeding it does not establish faithful reasoning in the text or rule out reliance on editing artifacts. Cross-source tests using different editors or natural image pairs, and splits that separately control object or edit-rule overlap, would probe these alternatives.
- If a backbone's representation cannot distinguish the images, the divergence has little useful information to act on. Training was tested only up to 8B parameters. Table 15 reports total training time increases over GRPO of 22.0% for Qwen2.5-VL-7B and 18.2% for Qwen3-VL-8B, even though no second image is needed at inference time.

## Related Work & Insights

- **vs PAPO**: PAPO compares token predictions on an image and a masked copy; CXPO uses an intact paired image with a different verified answer. Table 6 isolates which image should serve as the divergence target under the same mixed training data.
- **vs CounterCurate / CF-VLM**: These methods already use generated or locally edited data for contrastive or generative fine-tuning. CXPO puts different verified answers to the same question into the distribution for verifiable policy optimization, changing the best reward attainable without the image.
- **vs DeFacto**: Training for abstention after evidence removal tests whether the model should answer at all. CXPO instead makes both images answerable and asks the selected option to track the evidence.

## Rating

- Novelty: 4/5. The main contribution connects same-question, different-answer pairs with reward identifiability and a token-level auxiliary signal.
- Experimental Thoroughness: 4/5. Three backbones, external transfer, and matched-budget comparisons complement each other; real-image counterfactuals need further validation.
- Writing Quality: 4/5. The division between the data and optimization signals is clear, though the complete training reward definition requires the appendix.
- Value: 4/5. The paired design is reusable for testing whether visual question answering depends on the presented image.
