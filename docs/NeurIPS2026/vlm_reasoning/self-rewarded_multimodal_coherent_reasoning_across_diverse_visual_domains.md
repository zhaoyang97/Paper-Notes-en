---
title: >-
  [Paper Note] Self-Rewarded Multimodal Coherent Reasoning Across Diverse Visual Domains
distinctions: [Spotlight]
description: >-
  [NeurIPS 2026][VLM Reasoning][Process-level Self-Reward] Addressing multimodal hallucination and step-level reasoning drift caused by outcome-centric supervision, SR-MCR introduces a label-free framework integrating five process-level intrinsic rewards—semantic consistency, lexical fidelity, non-redundancy, visual grounding, and step-wise coherence—optimized via critic-free GRPO with a confidence-aware cooling mechanism.
tags:
  - "NeurIPS 2026"
  - "VLM Reasoning"
  - "process-level self-reward"
  - "visual grounding"
  - "step-wise coherence"
  - "GRPO"
  - "confidence cooling"
date: 2026-10-30
content_hash: eb4192b0fae77c8e
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/self-rewarded_multimodal_coherent_reasoning_across_diverse_visual_domains/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/self-rewarded_multimodal_coherent_reasoning_across_diverse_visual_domains/) for clean math rendering, diagrams, and cross-venue search.

# Self-Rewarded Multimodal Coherent Reasoning Across Diverse Visual Domains

**Conference**: NeurIPS 2026  
**arXiv**: [2512.22545](https://arxiv.org/abs/2512.22545)  
**Paper**: [https://arxiv.org/abs/2512.22545](https://arxiv.org/abs/2512.22545) [https://openreview.net/forum?id=tMbUp1FMia](https://openreview.net/forum?id=tMbUp1FMia)  
**Area**: VLM Reasoning  
**Keywords**: process-level self-reward, visual grounding, step-wise coherence, GRPO, confidence-aware cooling  
**Web**: [https://en.papernotes.org/NeurIPS2026/vlm_reasoning/self-rewarded_multimodal_coherent_reasoning_across_diverse_visual_domains/](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/self-rewarded_multimodal_coherent_reasoning_across_diverse_visual_domains/)  

## TL;DR

SR-MCR aligns multimodal reasoning with five process proxies and critic-free GRPO with confidence-aware cooling, without human preference labels. Its 7B model scores 81.4 on average across the six reported general benchmarks, versus 74.8 for the base model.

## Background & Motivation

A correct visual answer does not mean the reasoning was reliable. A model might cite an object absent from the image or contradict itself between two steps and still pick the right option. An answer-only reward does not directly penalize those errors; a single proxy such as lexical overlap can instead underrate valid reasoning expressed with symbols or synonyms.

**The core idea is to use frozen tools to check the generated reasoning against its answer, against image evidence, and across neighboring steps, then combine these imperfect but complementary signals into a self-reward for updating the policy.**

## Method

### Overall Architecture

Given an image and a question, the current policy samples several responses, each containing a reasoning trace and a final answer. In training, reliability weighting combines five process scores into a single reward per candidate, and cooled SR-GRPO updates a LoRA adapter; the frozen base is the reference policy in the objective, not the rollout policy. At inference, the updated policy answers the question; §3.3 also describes reranking multiple candidates with the uncooled aggregate reward.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Image and question"] --> B["Current policy samples<br/>reasoning and answers"]
    B --> C["Five process scores<br/>Frozen tools score candidates"]
    C --> D["Reliability weighting<br/>Combine into a candidate reward"]
    D --> E["Cooled SR-GRPO<br/>Reference base, update LoRA"]
    E --> F["Inference: updated policy answers<br/>Optional candidate reranking"]
```

### Key Designs

**1. Five process scores: Check answer consistency and image evidence separately**

Semantic consistency averages the cosine similarity of each reasoning sentence to the generated answer using a frozen Sentence-BERT encoder. Lexical fidelity uses ROUGE-L to measure surface overlap between the full trace and the generated answer. Both compare against the model's own answer, not a gold answer, so they can measure self-consistency but cannot establish correctness. Non-redundancy is $1$ minus the fraction of repeated bigrams among all bigrams, so repeating text does not stand in for reasoning quality.

Visual grounding extracts entity mentions from the trace (e.g., with spaCy) and proposes image regions using a frozen detector (e.g., DETR). Each mention takes its highest CLIP cosine similarity to any region crop, and the results are averaged over mentions. This checks for matching evidence, not whether relations between objects are correct. Step-wise coherence uses a frozen natural language inference model (e.g., DeBERTa-v3-large) to estimate entailment $e_i$ and contradiction $c_i$ for each consecutive pair of steps, then averages $\min(e_i,1-c_i)$ over those pairs. This is a proxy for local textual consistency, not a proof of the whole argument.

**2. Reliability weighting: Keep any one proxy from dominating every task**

Raw scores are clipped at the 1st and 99th percentiles, then min–max normalized. The five scores are summed with weights $\lambda_k=\operatorname{softmax}(\alpha\,\mathrm{Relia})_k$ to give a candidate reward $R$ in $[0,1]$; larger $\alpha>0$ concentrates the weights. With a small labeled validation set, reliability can use Pearson correlation between the score and correctness. Without labels, the paper proposes inverse variance or exponential moving-average stability, and allows uniform weights. A stable signal need not distinguish right from wrong; optional validation labels are separate from the main optimization loop, which does not use gold answers.

**3. Cooled SR-GRPO: Adjust candidate scores by reward and generation confidence**

Equation (8) in §3.3 raises the optionally renormalized reward $\tilde R$ to a power and gates it with the current policy's mean token negative log-likelihood (NLL):

$$
R_{\mathrm{adj}}=\tilde R^\gamma\,\sigma\!\bigl(\kappa(\bar\ell_\theta-c)\bigr).
$$

For positive $\gamma$ and $\kappa$, the power term keeps low rewards small. At a fixed reward, the gate shrinks for lower NLL (higher model confidence), not higher NLL. Supplementary §§11.2–11.3 instead use the opposite sign, $\sigma(\kappa(c-\ell_\theta))$. Their exponential damping argument assumes noisy proxy rewards, spuriously high rewards in the high-NLL region, and a policy gradient that differs only by multiplication by that gate. This conditional argument does not apply to Eq. (8)'s gate direction or guarantee prevention of reward hacking or mode collapse. The cooling ablation reports score differences with and without cooling; it does not resolve which sign was used.

### Loss & Training

The main text's Eq. (9) minimizes the negative log probability ratio of current to frozen reference policy, weighted by $R_{\mathrm{adj}}$, plus $\beta_{\mathrm{KL}}\,\mathrm{KL}(\pi_\theta\|\pi_0)$ to limit drift. Eq. (9) does not explicitly subtract the group mean. The supplement's approximate gradient in Eq. (11) separately uses the relative advantage $R_{\mathrm{adj}}(y_i)-\bar R$: an above-average candidate can contribute a positive signal without being the best in its group, while a below-average one contributes a negative signal. These should not be presented as the same estimator. No separate value network is trained.

The main experiments train LoRA adapters on Qwen2.5-VL; §6 lists ScienceQA-IMG without hints and Visual7W. Table 9 reports 4 candidates per group, AdamW with a $10^{-6}$ learning rate, and a $10^{-2}$ KL weight. Eq. (8) gives example cooling settings ($\gamma=1.0$, $\kappa=5.0$, $c=0.1$). Section 3.3 also describes retaining visual grounding, non-redundancy, and step-wise coherence when no reference answer is available. That is distinct from Table 3's two-term ablation, which keeps only grounding and coherence. Direct generation with the adapted model does not call the scorers; candidate reranking is not covered by the zero-extra-inference-cost claim.

## Key Experimental Results

### Main Results

Selected rows from Table 1. Section 4.1 labels the general benchmark metric ACC; scores below retain the paper's 0–100 scale. Parentheses give the average gain over the same-size base in percentage points. MME ACC+ requires both yes/no answers for an image to be correct and is not the same as per-question ACC (Fig. 3, §10). Section 9 describes yes/no prompts for MME and multiple-choice prompts for V\*Bench.

| Model | MMMU (val) | MMBench (v1.1) | MME | ChartQA (test) | AI2D | HallBench | Average |
|---|---|---|---|---|---|---|---|
| Gemini-2.0-Pro | 72.6 | 83.0 | 86.1 | 91.2 | 84.8 | 49.8 | 77.9 |
| GPT-4o-latest | 70.7 | 84.3 | 84.2 | 91.5 | 86.3 | 57.0 | 79.0 |
| Qwen2.5-VL-3B | 48.1 | 82.4 | 77.5 | 87.0 | 80.7 | 48.3 | 70.7 |
| Qwen2.5-VL-7B | 50.3 | 86.7 | 82.2 | 89.5 | 84.0 | 56.0 | 74.8 |
| Keye-VL-8B-Thinking | 63.4 | 81.7 | 83.5 | 88.0 | 86.4 | 62.7 | 77.6 |
| SAIL-VL2-8B-Thinking | 66.1 | 90.4 | 86.0 | 93.6 | 87.4 | 61.5 | 80.8 |
| **SR-MCR-3B** | 52.8 | 86.9 | 80.8 | 90.9 | 84.3 | 51.9 | **74.6** (+3.9) |
| **SR-MCR-7B** | 67.6 | 91.2 | 87.3 | 94.5 | 88.2 | 59.4 | **81.4** (+6.6) |

SR-MCR-7B has the highest reported average among models in Table 1, but trails Keye-VL-8B-Thinking on HallBench (59.4 vs. 62.7). Table 2 reports V\*Bench separately: the 7B model improves on the same-size base by 2.10 percentage points (78.53 to 80.63) and exceeds 79.58 for WeThink-7B, the strongest open-source comparator in that table.

| Model | Attribute | Spatial | Overall |
|---|---|---|---|
| GPT-4o | 62.03 | 72.00 | 66.00 |
| WeThink-7B | 82.61 | 75.00 | 79.58 |
| Qwen2.5-VL-3B | 78.26 | 60.53 | 71.20 |
| Qwen2.5-VL-7B | 80.87 | 75.00 | 78.53 |
| **SR-MCR-3B** | 81.16 | 61.60 | 73.12 |
| **SR-MCR-7B** | 83.48 | 76.32 | 80.63 |

### Ablation Study

Table 3 and Fig. 4 report general benchmark averages. A dash means the value is not given in the main-text discussion and is not listed here.

| Configuration | 3B | 7B |
|---|---|---|
| Full SR-MCR | 74.6 | 81.4 |
| No semantic consistency | 73.9 | 80.5 |
| No lexical fidelity | 74.1 | 80.9 |
| No non-redundancy | 73.5 | 80.2 |
| No visual grounding | 72.0 | 78.5 |
| No step-wise coherence | 71.8 | 78.1 |
| Visual grounding and step-wise coherence only | 74.0 | 80.7 |
| No confidence-aware cooling | 72.8 | 79.6 |
| SR-PPO (with critic) | — | 79.1 |
| Qwen2.5-VL base | 70.7 | 74.8 |

### Key Findings

- On 7B, removing step-wise coherence costs 3.3 percentage points; removing visual grounding costs 2.9 points; removing cooling costs 1.8 points. Keeping only the first two signals still falls 0.7 points short of the full model. The 7B SR-PPO variant is 2.3 points below the full method. These are comparisons under the tested settings, not tests of component interactions or independent measurements of the gradient-variance mechanism.
- In §4.6, a randomized blind A/B study used 100 cases. GPT-4o (2024-11-20) judged reasoning coherence, logical soundness, and completeness. The reported preferences are 90.82% for SR-MCR-7B and 9.18% for the base. These are model-judge preferences, not human preferences or answer accuracy; the fractional percentages should not be read as integer counts out of 100 cases.
- In §7.1, offline RFT selects the highest-self-reward response from 4 frozen-base candidates for SFT. Table 4 reports 78.7 average for RFT and 81.4 for online SR-MCR. Its MME entries for the base and SR-MCR, 89.5 and 94.5, match Table 1's ChartQA column rather than Table 1's MME values (82.2 and 87.3). Its Avg. is also not the simple mean of the four displayed columns. The reported gap is retained without construing it as the isolated causal effect of online sampling.
- Table 5 (§7.2), on 8 H800s with global batch size 128, reports 5.2 s/step and 56 GB peak GPU memory for 7B SR-MCR, against 8.4 s/step and 78 GB for SR-PPO and 2.5 s/step and 42 GB for SFT. That efficiency setup differs from the training global batch size of 4 in Table 9. In §8.2, the self-reflection variant's 77.8 in Table 7 is its V\*Bench overall score, not a six-benchmark average. Table 7's HallBench base is 48.3, inconsistent with Table 1's 7B base of 56.0, so gains should not be computed across those tables.

## Highlights & Insights

- Frozen external tools need no reward-model training for this run and need not share the generator's blind spots. In Table 7, tool-based rewards score 59.4 on HallBench versus 46.1 with internal self-reflection. That supports the tool choice in this setup; it does not make detector outputs ground truth.
- The process signals are aggregated per response. Adjacent steps contribute to the score, but there is no independent gold label per step. In Fig. 6, the length and overall rewards rise together, which by itself does not establish that the reasoning became more faithful.

## Limitations & Future Work

- Missed detections and incorrect CLIP matches can distort the reward, and local coherence can preserve a false starting premise. Section 12 shows failures such as calling a red toothbrush blue and reversing left and right under an ambiguous viewpoint.
- Experiments mostly cover static images. The authors propose extensions to video reasoning, uncertainty modeling, and pretraining; these capabilities were not established here.

## Related Work & Insights

- RLHF and DPO can use human preferences on a whole response. SR-MCR differs by constructing its reward directly from the generated text and image, not because earlier methods can only examine the final answer.
- RLVR often checks an objective result with rules or a verifier. SR-MCR instead scores fallible process proxies on open-domain visual tasks where each step is hard to verify.

## Rating

- Novelty: ⭐⭐⭐⭐⭐ [Combines complementary process signals with cooled critic-free optimization]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Six general benchmarks, V\*Bench, ablations, and efficiency comparisons]
- Writing Quality: ⭐⭐⭐⭐⭐ [Clear method components, with different cooling signs in the main text and supplement]
- Value: ⭐⭐⭐⭐⭐ [Offers a multimodal post-training approach without human preference labels]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] VideoAnchor: Reinforcing Subspace-Structured Visual Cues for Coherent Visual-Spatial Reasoning](../../ICLR2026/vlm_reasoning/videoanchor_reinforcing_subspace-structured_visual_cues_for_coherent_visual-spat.md)
- [\[NeurIPS 2026\] Reinforcing Multimodal Reasoning Against Visual Degradation](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/reinforcing_multimodal_reasoning_against_visual_degradation/)
- [\[ECCV 2026\] OmniMapBench: Benchmarking Visual-Centric Reasoning on Diverse Map Documents](https://en.papernotes.org/ECCV2026/vlm_reasoning/omnimapbench_benchmarking_visual-centric_reasoning_on_diverse_map_documents/)
- [\[ICML 2026\] Breaking Dual Bottlenecks: Evolving Unified Multimodal Models into Self-Adaptive Interleaved Visual Reasoners](../../ICML2026/vlm_reasoning/breaking_dual_bottlenecks_evolving_unified_multimodal_models_into_self-adaptive_.md)
- [\[NeurIPS 2026\] VISD: Enhancing Video Reasoning via Structured Self-Distillation](visd_enhancing_video_reasoning_via_structured_self-distillation.md)

</div>

<!-- RELATED:END -->
