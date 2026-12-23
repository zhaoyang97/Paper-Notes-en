---
title: >-
  [Paper Note] SPARK: Adaptive Parametric Knowledge Participation for Faithful Retrieval-Augmented Generation
description: >-
  [ICLR 2027][Information Retrieval & RAG][Knowledge Conflict] SPARK freezes the backbone LLM and learns a lightweight (<0.01% params) input-dependent FFN participation policy via GRPO to dynamically attenuate or amplify parametric knowledge under RAG knowledge conflicts.
tags:
  - ICLR 2027
  - Information Retrieval & RAG
  - Retrieval-Augmented Generation
  - Knowledge Conflict
  - Reinforcement Learning
date: 2026-12-19
content_hash: e1178c228a937f6c
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/information_retrieval/spark_adaptive_parametric_knowledge_participation_for_faithful_retrieval-augment/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/information_retrieval/spark_adaptive_parametric_knowledge_participation_for_faithful_retrieval-augment/) for clean math rendering, diagrams, and cross-venue search.

# SPARK: Adaptive Parametric Knowledge Participation for Faithful Retrieval-Augmented Generation

**Conference**: ICLR 2027  
**arXiv**: [2606.27786](https://arxiv.org/abs/2606.27786)  
**OpenReview**: [https://openreview.net/forum?id=NDlFU2MnU9](https://openreview.net/forum?id=NDlFU2MnU9)  
**Code**: [https://github.com/OpenBMB/SPARK](https://github.com/OpenBMB/SPARK)  
**Area**: Information Retrieval & RAG  
**Keywords**: Retrieval-Augmented Generation, Knowledge Conflict, Parametric Knowledge Control, Reinforcement Learning, Faithful Generation  
**Web**: [https://en.papernotes.org/ICLR2027/information_retrieval/spark_adaptive_parametric_knowledge_participation_for_faithful_retrieval-augment/](https://en.papernotes.org/ICLR2027/information_retrieval/spark_adaptive_parametric_knowledge_participation_for_faithful_retrieval-augment/)  

## TL;DR
SPARK freezes the backbone LLM and introduces fewer than 0.01% additional trainable parameters as layer-wise feed-forward network (FFN) participation gates trained with faithfulness-oriented GRPO, dynamically attenuating or amplifying parametric knowledge to outperform strong baselines by up to 3.49% F1 on MRQA while preserving general capabilities on MMLU.

## Background & Motivation
Retrieval-augmented generation (RAG) improves the factual reliability of large language models (LLMs) by grounding generation in external retrieved passages, yet conflicts frequently arise when retrieved evidence contradicts the parametric knowledge encoded during pretraining. Under such knowledge conflicts, LLMs may ignore retrieved context, cling to outdated internal memory, or inconsistently blend the two sources. Prior efforts largely fall into two camps: input- and decoding-level methods (such as context-faithful prompting, contrastive decoding like AdaCAD, CoCoA, and CK-PLUG, or full-parameter supervised fine-tuning) treat internal parametric memory as a fixed black box, whereas internal intervention methods follow a "localize-then-intervene" paradigm—identifying knowledge-bearing neurons (e.g., ROME, IRCAN) or specific FFN sublayers (e.g., WISE, ParamMute, CoRect) and applying predefined edits, routing, or suppression rules.

That localize-then-intervene paradigm suffers from two fundamental bottlenecks. First, knowledge localization is notoriously brittle: attribution results shift across queries and criteria, and where a fact is stored does not necessarily indicate where intervention is most effective. Second, applying fixed suppression rules to a predefined subset of sublayers cannot adapt to the evolving generation state; when retrieved context is noisy or misleading, suppressing parametric memory actually harms accuracy, while full-parameter fine-tuning risks catastrophic forgetting of general capabilities.

This paper reframes the problem from deciding *where* to intervene to learning *when and to what extent* parametric knowledge should participate during generation. Because FFN sublayers serve as structured interfaces for storing and expressing parametric knowledge, the authors model each FFN's residual contribution as a continuous, input-dependent latent policy; since optimal layer- and token-level participation coefficients cannot be annotated directly, reinforcement learning from response-level faithfulness rewards provides a natural learning signal. **Core idea: keep the backbone LLM completely frozen, attach ultra-lightweight input-dependent bidirectional gates to every FFN residual branch as a latent participation policy, and optimize only those gates with faithfulness-guided GRPO on bidirectional conflict data so the model adaptively attenuates or amplifies parametric knowledge.**

## Method

### Overall Architecture
SPARK (Selective Participation of pARametric Knowledge) casts knowledge-conflict mitigation in RAG as latent policy learning. Given a query and retrieved context, the augmented model produces faithful responses while keeping all backbone LLM parameters $\pi_\theta$ frozen and training only lightweight layer-wise FFN participation modules $\rho_\psi$ (fewer than 0.01% additional parameters). The pipeline consists of three tightly linked stages: constructing balanced bidirectional conflict training data via self-consistency, parameterizing adaptive per-layer FFN participation gates capable of both attenuation and amplification, and optimizing the latent participation policy via GRPO with rule-based format and faithfulness rewards plus KL and $L_2$ regularization.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Query + Retrieved Context"] --> B["Bidirectional Conflict Data Construction<br/>Self-consistency → Context-Following / Resisting"]
    B --> C["Adaptive FFN Participation Gating<br/>Frozen Backbone + Per-Layer Scaling α ∈ (0, 2)"]
    C --> D["Faithfulness-Guided GRPO Optimization<br/>Sample G Responses → Composite Reward + KL/L2"]
    D --> E["Optimized Participation Policy ψ*<br/>Dynamic Inference-Time Knowledge Arbitration"]
```

### Key Designs

**1. Bidirectional Conflict Data Construction: Preventing One-Sided Blind Context Following**

Training participation gates solely on standard query-plus-gold-context pairs encourages a degenerate policy that indiscriminately suppresses FFN outputs and blindly copies whatever passage is retrieved, failing whenever retrieval is noisy or counterfactual. To teach genuine bidirectional arbitration, SPARK constructs a contrastive training set from MRQA. For each question, the frozen backbone is first prompted five times without context; using self-consistency filtering, only questions whose majority answer appears at least three times are retained, establishing a reliable estimate of the model's dominant parametric belief.

Candidate passages are then retrieved via FlashRAG and paired according to whether the dominant parametric belief matches the gold answer. If the parametric belief is correct, the question is paired with a topically similar retrieved passage that omits the correct answer (counterfactual context), setting the target to the parametric answer to create a "Parametric" (context-resisting) example. If the parametric belief is wrong, the question is paired with the original supporting passage and the dataset gold answer to create a "Contextual" (context-following) example. The resulting training set balances both directions roughly 1:1 (53.38% vs. 46.62% for Qwen3-1.7B; 50.59% vs. 49.41% for Qwen3-8B), forcing the learned gates to arbitrate dynamically rather than defaulting to one knowledge source.

**2. Adaptive FFN Participation Gating: Continuous Attenuation and Amplification Across All Layers**

Rather than committing to a manually localized subset of FFN layers with fixed suppression rules, SPARK exposes all $L$ FFN sublayers as controllable interfaces by attaching a single linear vector and scalar bias $\psi_\ell = (\mathbf{w}_\ell, b_\ell)$ per layer. At decoding step $t$, each gate observes the residual-stream hidden state $\mathbf{h}_{i,t}^{\ell}$ entering FFN layer $\ell$ and emits a continuous participation coefficient $\alpha_{i,t}^{\ell}$ that scales the FFN residual update:

$$\alpha_{i,t}^{\ell} = \lambda_{\alpha}\,\sigma\!\left(\mathbf{w}_{\ell}^{\top}\mathbf{h}_{i,t}^{\ell} + b_{\ell}\right), \qquad \mathbf{h}_{i,t}^{\ell+1} = \mathbf{h}_{i,t}^{\ell} + \alpha_{i,t}^{\ell}\operatorname{FFN}^{\ell}\!\left(\operatorname{Norm}(\mathbf{h}_{i,t}^{\ell})\right)$$

Introducing the scaling factor $\lambda_\alpha$ (set to 2 in all experiments) is a crucial departure from standard $(0, 1)$ gating: it maps $\alpha_{i,t}^{\ell}$ into $(0, 2)$, allowing the policy both to attenuate FFN contributions ($\alpha_{i,t}^{\ell} < 1$) when contextual evidence should override flawed memory and to amplify them ($\alpha_{i,t}^{\ell} > 1$) when retrieved passages are unreliable or incomplete. Before optimization, every gate is identity-initialized with $\mathbf{w}_\ell = \mathbf{0}$ and $b_\ell = \operatorname{logit}(1/\lambda_\alpha)$ (equaling $0$ for $\lambda_\alpha=2$), guaranteeing $\alpha_{i,t}^{\ell} = 1$ everywhere at step zero so the augmented model starts out identical to the vanilla backbone.

**3. Faithfulness-Guided GRPO Optimization: Learning Latent Participation Without Token-Level Supervision**

Optimal layer- and token-level participation coefficients are latent variables with no direct ground-truth labels. Training the gates via supervised fine-tuning (SFT) suffers from an objective mismatch between teacher-forced next-token likelihood and response-level faithfulness, as well as sensitivity to surface-form variation in reference answers. SPARK instead treats the gate-augmented frozen backbone $\pi_{\theta,\psi}$ as a policy and optimizes only $\psi$ using Group Relative Policy Optimization (GRPO), sampling a group of $G$ candidate responses per input and updating $\psi$ via group-relative advantages.

Each sampled response receives a rule-based composite reward $R = R_{\mathrm{format}} + R_{\mathrm{faithful}}$. The format reward uses a three-tier scheme (1.0 for valid format with an extracted answer, 0.5 for valid format without an answer, and 0.0 otherwise) to provide denser shaping than a binary check. The faithfulness reward normalizes both the extracted answer and the scenario-appropriate reference (contextual gold answer when context is reliable, parametric answer when context is misleading) by lowercasing and stripping punctuation, articles, and extra whitespace, assigning 1 for Exact Match and 0 otherwise. The full training objective combines the GRPO objective with token-level KL regularization toward the frozen backbone $\pi_\theta$ and $L_2$ regularization on the gate parameters:

$$\mathcal{L} = -\mathcal{J}_{\mathrm{GRPO}} + \beta_{\mathrm{ref}}\mathcal{L}_{\mathrm{ref}} + \lambda_{\mathrm{regular}}\mathcal{R}_{\mathrm{regular}}$$

Here $\mathcal{L}_{\mathrm{ref}}$ anchors the output distribution to preserve general capabilities, while $\mathcal{R}_{\mathrm{regular}} = \frac{1}{L}\sum_{\ell=1}^{L}(\|\mathbf{w}_\ell\|^2 + b_\ell^2)$ discourages overly aggressive modulation so faithful arbitration is achieved with minimal perturbation.

### Loss & Training
All experiments use a unified training recipe across Qwen-3 (0.6B, 1.7B, and 8B in non-thinking mode) and instruction-tuned Llama-3 (3.2-1B, 3.2-3B, and 3.1-8B) backbones: only the FFN gate parameters are updated with AdamW at learning rate $1\times 10^{-4}$ for 150 iterations, 64 episodes per iteration, and per-device batch size 4. GRPO samples $G=4$ completions per prompt (temperature 0.6, top-$p$ 0.95, top-$k$ 20), with scaling factor $\lambda_\alpha=2$, KL coefficient $\beta_{\mathrm{ref}}=0.001$, and gate $L_2$ regularization coefficient $\lambda_{\mathrm{regular}}=0.01$.

## Key Experimental Results

### Main Results
Across six in-domain open-domain QA datasets in MRQA (token-level F1) and the out-of-domain ConfiQA benchmark (Exact Match), SPARK achieves the strongest overall performance on both Qwen-3-1.7B and Qwen-3-8B. On Qwen-3-1.7B, SPARK outperforms the strongest baseline (SFT) by up to 3.49% on HotpotQA and leads overall at 66.96% average F1; on Qwen-3-8B, it reaches 75.94% average F1 across all six datasets.

| Backbone & Method | HotpotQA | SearchQA | NewsQA | NQ | TriviaQA | SQuAD | MRQA Avg. (F1) |
|---|---|---|---|---|---|---|---|
| **Qwen-3-1.7B** / No-RAG | 8.82 | 14.77 | 3.09 | 9.22 | 18.33 | 10.40 | 10.77 |
| Vanilla-RAG | 63.41 | 53.89 | 33.08 | 55.07 | 62.53 | 68.15 | 56.02 |
| CtrlA | 24.39 | 30.12 | 12.92 | 22.49 | 34.54 | 23.78 | 24.71 |
| IRCAN | 52.62 | 49.76 | 23.19 | 40.42 | 50.91 | 53.64 | 45.09 |
| CoRect | 65.01 | 54.54 | 45.93 | 59.45 | 67.14 | 72.96 | 60.84 |
| Knowledgeable-R1 | 59.75 | 61.86 | 41.90 | 59.11 | 73.05 | **77.08** | 62.13 |
| CK-PLUG | 57.14 | 58.67 | 51.31 | 58.44 | **76.71** | 76.42 | 63.12 |
| SFT | 65.81 | **67.62** | 47.68 | 63.83 | 71.75 | 76.52 | 65.53 |
| **SPARK (Ours)** | **69.30** | 63.86 | **52.91** | **65.55** | 74.17 | 75.99 | **66.96** |
| **Qwen-3-8B** / No-RAG | 21.53 | 49.76 | 6.22 | 28.07 | 56.52 | 23.70 | 30.97 |
| Vanilla-RAG | 78.81 | 75.05 | 60.22 | 70.99 | 81.07 | 84.32 | 75.08 |
| CoRect | 57.19 | 49.15 | 56.25 | 58.52 | 68.45 | 76.49 | 61.01 |
| CK-PLUG | 67.90 | 69.26 | 55.59 | 65.56 | 78.09 | 80.39 | 69.47 |
| IRCAN | 78.71 | 74.35 | 58.34 | 68.73 | 81.19 | 83.52 | 74.14 |
| SFT | 73.10 | **76.39** | 59.10 | 69.43 | 78.19 | **85.93** | 75.23 |
| Knowledgeable-R1 | 78.84 | 75.71 | 60.46 | 70.66 | 81.78 | 84.77 | 75.37 |
| **SPARK (Ours)** | **79.08** | 76.27 | **60.93** | **71.57** | **82.28** | 85.50 | **75.94** |

On the out-of-domain ConfiQA benchmark (EM), SPARK consistently outperforms all baselines across every conflict subset, whereas full-parameter SFT degrades sharply on Qwen-3-8B:

| Backbone | Method | MC (Multi-Conflicts) | MR (Multi-hop Reasoning) | QA (Single-hop Conflict) |
|---|---|---|---|---|
| Qwen-3-1.7B | Vanilla-RAG | 7.82 | 11.10 | 5.70 |
| Qwen-3-1.7B | SFT | 7.37 | 8.85 | 9.92 |
| Qwen-3-1.7B | Knowledgeable-R1 | 8.17 | 11.72 | 6.70 |
| Qwen-3-1.7B | **SPARK (Ours)** | **10.00** | **14.20** | **10.80** |
| Qwen-3-8B | Vanilla-RAG | 18.45 | 21.34 | 27.17 |
| Qwen-3-8B | SFT | 7.80 | 11.70 | 12.60 |
| Qwen-3-8B | Knowledgeable-R1 | 14.72 | 20.83 | 19.42 |
| Qwen-3-8B | **SPARK (Ours)** | **21.10** | **30.30** | **28.60** |

### Ablation Study
Ablations on HotpotQA, SearchQA, and TriviaQA demonstrate that input-dependent gating, GRPO optimization, both reward components, and $L_2$ regularization play complementary roles:

| Config | Qwen-3-1.7B Avg. (F1) | Qwen-3-8B Avg. (F1) | Note |
|---|---|---|---|
| **SPARK (full model)** | **69.11** | **79.21** | Dynamic gates + GRPO + dual rewards + reg. |
| Gate-SFT | 65.16 | 78.95 | Same gates trained with SFT (-3.95 on 1.7B) |
| Static-Gate GRPO | 60.16 | 78.34 | Input-independent bias (-8.95 on 1.7B) |
| w/o $L_2$ Regularization | 67.62 | 78.35 | Removes gate $L_2$ penalty (-0.86 on 8B) |
| w/o Faithful Reward | 65.20 | 78.40 | Format reward only (-3.91 on 1.7B) |
| w/o Format Reward | 66.96 | 78.37 | Faithfulness reward only (-2.15 on 1.7B) |

### Key Findings
- **Instance-conditioned gating and RL optimization drive the largest gains**: Replacing input-dependent gates with a static scalar bias (Static-Gate GRPO) causes an 8.95 F1 drop on Qwen-3-1.7B, and swapping GRPO for SFT on the same gates (Gate-SFT) drops 3.95 F1, confirming that participation must adapt per instance and benefits substantially from response-level RL.
- **Cross-family scalability with virtually zero forgetting**: Extended results on NQ, TriviaQA, and SQuAD show consistent gains across Qwen-3-0.6B (28.7K params, 0.0048%; avg F1 55.66 → 67.62), Llama-3.2-1B (32.8K, 0.0027%; 22.53 → 54.25), Llama-3.2-3B (86.0K, 0.0027%; 73.96 → 79.04), and Llama-3.1-8B (131.1K, 0.0016%; 74.84 → 77.68). On 5-shot MMLU, SPARK preserves general capabilities nearly intact (Qwen-3-1.7B: 60.24 → 59.04, vs. up to -5.1 for full SFT; Qwen-3-8B: 74.79 → 74.66; Llama-3.1-8B: 68.20 → 68.21).
- **Strongest gains under misleading context (TN) backed by mechanistic alignment**: In scenario-specific evaluation on Qwen-3-8B, SPARK boosts F1 by roughly 8–14 points across all six MRQA datasets when parametric knowledge is right and context is wrong (e.g., TriviaQA 48.48 → 62.79, HotpotQA 39.81 → 52.11), while matching or exceeding baselines on TP and FP. Mechanistic analysis via Bonferroni-corrected Welch's $t$-tests reveals that conflict-sensitive neurons concentrate heavily in late FFN layers (61.7% late vs. 0.8% early on 1.7B; 57.6% vs. 0.1% on 8B), and SPARK's learned per-layer deviation $|\alpha^{(l)}-1|$ correlates strongly with this density ($r=0.677$ on 1.7B, $r=0.768$ on 8B; both $p<0.001$).

## Highlights & Insights
- **Reframing knowledge control from localization to latent participation**: Instead of relying on brittle attribution heuristics to pick target neurons or layers ahead of time, SPARK lets end-to-end faithfulness rewards discover per-layer participation profiles automatically—and post-hoc neuron analysis confirms that the learned policy spontaneously focuses on deep conflict-sensitive FFN layers.
- **Clean synergy of bidirectional scaling ($\alpha \in (0, 2)$) and identity initialization**: Standard $(0, 1)$ gates assume parametric memory should only be suppressed during conflict; allowing $\alpha > 1$ enables amplification when retrieved context is misleading, while identity initialization ($\alpha \equiv 1$ at step zero) with <0.01% parameters enables plug-and-play training without destabilizing the frozen backbone.
- **Broadly transferable lightweight control recipe**: Freezing the backbone while optimizing ultra-lightweight residual-branch gates with rule-based GRPO can transfer directly to other internal-vs-external arbitration problems, such as visual-language prior conflicts (hallucination) in multimodal VLMs, long-context memory routing, or tool-use verification.

## Limitations & Future Work
- **Evaluation concentrated on short-span open-domain QA**: As the authors note, comprehensive conflict-resolution comparisons remain centered on MRQA and ConfiQA; evaluating SPARK under noisier real-world multi-document retrieval pipelines, long-form generation, partial evidence, and multi-hop inconsistencies remains open work.
- **FFN-only modulation without joint attention regulation**: The current formulation scales only FFN residual outputs and does not regulate attention heads responsible for aggregating contextual evidence, leaving joint FFN-and-attention participation control as a promising extension.
- **Reliance on EM-based rewards and offline self-consistency curation**: Extending the exact-match faithfulness reward to open-ended tasks (e.g., summarization or free-form reasoning) will require semantic verifiers or fine-grained factuality judges, and the 5-sample self-consistency filtering adds preprocessing overhead for very large corpora.

## Related Work & Insights
- **vs ParamMute / CoRect (Layer-level FFN Intervention)**: ParamMute suppresses a statically localized subset of knowledge-critical FFNs, while CoRect rectifies FFN hidden states at inference via context-aware logit contrast; both depend on localization heuristics and struggle to scale reliably (CoRect drops to 61.01 average F1 on Qwen-3-8B). SPARK replaces fixed localization with learned continuous participation across all layers, supporting both attenuation and amplification.
- **vs CK-PLUG / IRCAN (Decoding & Neuron-level Intervention)**: IRCAN reweights attribution-localized context-aware neurons and CK-PLUG adjusts output token distributions at decoding time, yielding inconsistent gains across backbones and datasets. SPARK operates directly at the structured FFN residual interface with learned instance-conditioned policies.
- **vs Full-Parameter SFT / Knowledgeable-R1 (Fine-Tuning Baselines)**: Full SFT improves in-domain MRQA but suffers up to a 5.1-point MMLU drop and severe out-of-domain degradation on ConfiQA (7.80 MC on Qwen-3-8B), while LoRA-based Knowledgeable-R1 still trails SPARK on multi-conflict scenarios. By freezing the entire backbone and training <0.01% parameters, SPARK achieves stronger generalization with virtually zero forgetting.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Recasting RAG knowledge conflict from localize-then-intervene to latent FFN participation policy learning with bidirectional gating and GRPO is clean and well-motivated.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers six in-domain datasets, out-of-domain ConfiQA, MMLU preservation, Qwen/Llama scaling, and rigorous neuron-level mechanistic analysis, though long-form generation and noisy real-world RAG pipelines are not yet tested.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear narrative progression, restrained and well-chosen equations, tight alignment between ablations and mechanistic visualizations, and thorough reproducibility details in the appendix.
- Value: ⭐⭐⭐⭐⭐ Achieving faithful RAG arbitration with <0.01% trainable parameters and negligible forgetting makes SPARK highly practical for off-the-shelf LLM deployment and easy to adapt to adjacent conflict-resolution tasks.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ACL 2025\] SeaKR: Self-aware Knowledge Retrieval for Adaptive Retrieval Augmented Generation](../../ACL2025/information_retrieval/seakr_self-aware_knowledge_retrieval_for_adaptive_retrieval_augmented_generation.md)
- [\[ACL 2025\] FaithfulRAG: Fact-Level Conflict Modeling for Context-Faithful Retrieval-Augmented Generation](../../ACL2025/information_retrieval/faithfulrag_fact_level_conflict.md)
- [\[ACL 2026\] Beyond Black-Box Interventions: Latent Probing for Faithful Retrieval-Augmented Generation](../../ACL2026/information_retrieval/beyond_black-box_interventions_latent_probing_for_faithful_retrieval-augmented_g.md)
- [\[NeurIPS 2025\] HyperGraphRAG: Retrieval-Augmented Generation via Hypergraph-Structured Knowledge Representation](../../NeurIPS2025/information_retrieval/hypergraphrag_retrieval-augmented_generation_via_hypergraph-structured_knowledge.md)
- [\[ACL 2025\] Accelerating Adaptive Retrieval Augmented Generation via Instruction-Driven Representation Reduction of Retrieval Overlaps](../../ACL2025/information_retrieval/accelerating_adaptive_retrieval_augmented_generation_via_instruction-driven_repr.md)

</div>

<!-- RELATED:END -->
