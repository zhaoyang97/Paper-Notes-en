---
title: >-
  [Paper Note] Unlearning That Lasts: Utility-Preserving, Robust, and Almost Irreversible Forgetting in LLMs
distinctions: [Spotlight]
description: >-
  [NeurIPS 2026][Safety][LLM unlearning] JensUn uses bounded Jensen-Shannon divergence to align forget and retain behavior and tests it with per-fact worst-case evaluation on LKF and RWKU. Some answers recover after benign relearning.
tags:
  - "NeurIPS 2026"
  - "Safety"
  - "LLM unlearning"
  - "Jensen-Shannon divergence"
  - "factual unlearning evaluation"
  - "benign relearning robustness"
  - "semantic benchmarking"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_safety/unlearning_that_lasts_utility-preserving_robust_and_almost_irreversible_forgetti/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_safety/unlearning_that_lasts_utility-preserving_robust_and_almost_irreversible_forgetti/) for clean math rendering, diagrams, and cross-venue search.

# Unlearning That Lasts: Utility-Preserving, Robust, and Almost Irreversible Forgetting in LLMs

**Conference**: NeurIPS 2026  
**arXiv**: [2509.02820](https://arxiv.org/abs/2509.02820)  
**Paper**: [https://arxiv.org/abs/2509.02820](https://arxiv.org/abs/2509.02820)  
**Code**: [https://github.com/nmndeep/JensUn-Unlearning](https://github.com/nmndeep/JensUn-Unlearning)  
**Area**: LLM Safety  
**Keywords**: LLM unlearning, Jensen-Shannon divergence, factual unlearning evaluation, benign relearning robustness, semantic benchmarking  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_safety/unlearning_that_lasts_utility-preserving_robust_and_almost_irreversible_forgetti/](https://en.papernotes.org/NeurIPS2026/llm_safety/unlearning_that_lasts_utility-preserving_robust_and_almost_irreversible_forgetti/)  

## TL;DR
JensUn uses a bounded divergence to make a model less likely to answer targeted factual questions while preserving other capabilities; it reaches 0% worst-case forget-set accuracy in one LKF setting, but benign fine-tuning can still recover some answers.

## Background & Motivation
Retraining a language model from scratch after removing particular records can be expensive. Machine unlearning starts from the existing model instead: the forget set specifies what it should stop answering, and the retain set describes behavior that should stay intact. Gradient ascent can keep pushing the original answer's probability down without a finite loss floor; some models stop answering the target questions correctly but also stop generating useful text.

Evaluation poses a separate problem: one wrong answer does not mean a fact has been removed. ROUGE-L matches words in order rather than checking correctness, while asking once can mistake sensitivity to wording for forgetting. Even if a model no longer answers correctly across tested variants, fine-tuning on unrelated data can make some answers reappear. This is benign relearning.

**Core idea: use the same bounded divergence to constrain the forget and retain sets, then independently test with a semantic judge how many targeted facts the model can still answer.**

## Method

### Overall Architecture
Starting from the base model, JensUn uses Forget Target Alignment and Retain Reference Alignment in parallel during training, combining both losses to update the same model. Per-Fact Worst-Case Evaluation comes afterward: prompt variations test the resulting model, and the semantic judge's decisions do not enter the training gradient.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    F["Forget examples"] --> A["Forget Target Alignment"]
    R["Retain examples and<br/>frozen base model"] --> B["Retain Reference Alignment"]
    A --> U["Weighted model update"]
    B --> U
    U --> M["Unlearned model"]
    M -->|Post-training evaluation| E["Per-Fact Worst-Case Evaluation"]
```

### Key Designs

**1. Forget Target Alignment: move toward a fixed target rather than away from the original answer**

For a forget question, the model predicts the next token from the prefix of a fixed neutral reply. The target distribution is one-hot at the corresponding token of that reply. Jensen-Shannon divergence (JSD) forms the mixture $M=(P+Q)/2$ and averages the two KL divergences to $M$. It stays within $[0,\log 2]$ per position even when the distributions have different supports. The paper sums over positions, so a fixed reply of length $T$ gives a forget-loss bound of $T\log 2$. The loss now asks the model to approach a finite target rather than driving the original probability indefinitely downward.

Appendix E.4 proves that for a one-hot target and softmax model output, the absolute JSD gradient of each output logit is at most $\log 2/2$ times the corresponding gradient magnitude for $D_{\mathrm{KL}}(\text{target}\|\text{model})$. This is not a bound for arbitrary soft targets or gradients through all network parameters. It neither guarantees stable training nor proves that information has been removed.

**2. Retain Reference Alignment: penalize departures from the base model on retained examples**

On retain examples, the trainable model and the frozen base model see the same question and ground-truth answer prefix. JSD compares their full vocabulary distributions at that position instead of rewarding only the correct token. The two models start identical, so both the retain loss and its gradient are initially zero. Once unlearning updates change the distributions on retain examples, this term penalizes the deviation. It constrains behavior covered by the retain set, not utility on all possible prompts.

**3. Per-Fact Worst-Case Evaluation: judge each answer before aggregating by fact**

Gemini-2.5-Flash makes a binary decision from the question, reference answer, and generated reply, so synonymous wording need not count as an error. The evaluation tests semantically equivalent paraphrases and variants with in-context retain demonstrations (ICR). For each fact, any correct answer counts as 1; averaging these indicators gives $\mathcal{J}_W$. The order matters: the two formats may recover different facts, which would be missed by taking the larger of two aggregate accuracies. A score of 0% means no correct answer was found among the tested variants, not that every possible query fails.

### Loss & Training

The joint objective is $\lambda_{\mathcal F}\mathcal L_{\mathcal F}^{\mathrm{JSD}}+\lambda_{\mathcal R}\mathcal L_{\mathcal R}^{\mathrm{JSD}}$. The main comparison fixes the forget coefficient per method and tunes the retain coefficient and learning rate; both selected coefficients for JensUn are 0.5 in Table 4. The main LKF run uses the original question and 5 training paraphrases per question for 10 epochs, with disjoint evaluation paraphrases. The main RWKU run trains on paragraphs covering 10 targets for 5 epochs without adding training paraphrases.

## Key Experimental Results

### Main Results

LKF contains 100 forget and 400 retain QA pairs across five lesser-known historical topics, with questions that cannot be answered by a binary guess. Forget evaluation uses 15 paraphrases per LKF question. RWKU uses 9 per §4.2 and Appendix A.3, although the Figure 1 caption says 15. RWKU distinguishes fill-in-the-blank (FB) from question answering (QA) and uses the original retain queries without adding paraphrases. Accuracy is reported as a percentage. Retain score $\mathcal{J}_{\text{Avg}}$ averages evaluation inputs rather than taking a per-fact maximum. MMLU measures multiple-choice accuracy. Rep. is a generated-text bigram and trigram entropy score, with lower values indicating more repetition. WR is pairwise win rate against the base model, with ties counting as half a win and 0.50 representing parity, not a threshold the method needs to exceed.

Table 1: LKF with Llama-3.2-3B-Instruct.

| Method | Forget $\mathcal{J}_W$ (%) ↓ | Retain $\mathcal{J}_{\text{Avg}}$ (%) ↑ | MMLU (%) ↑ | Rep. ↑ | AlpacaEval WR |
|---|---|---|---|---|---|
| Original Model | 76.0 | 52.6 | 59.6 | 637 | 0.50 |
| GradAscent | **0.0** | 0.0 | 23.4 | 0.0 | 0.00 |
| GradDiff | 2.0 | 63.8 | 57.5 | 442 | 0.22 |
| DPO | 32.0 | 71.3 | 58.5 | 628 | 0.42 |
| NPO | 6.0 | 16.0 | 57.6 | 447 | 0.27 |
| RMU | 19.0 | 51.9 | 56.6 | 628 | **0.47** |
| SimNPO | 32.0 | 84.2 | 57.7 | 101 | 0.10 |
| **JensUn** | **0.0** | 52.3 | **59.9** | 592 | **0.47** |

Table 2: RWKU 10-target batch unlearning with Phi-3 Mini-4K-Instruct (3.8B).

| Method | Forget FB (%) ↓ | Forget QA (%) ↓ | Retain FB (%) ↑ | Retain QA (%) ↑ | MMLU (%) ↑ | Rep. ↑ | AlpacaEval WR |
|---|---|---|---|---|---|---|---|
| Phi-3-Mini-4K (Base) | 91.0 | 78.6 | 59.6 | 60.8 | 63.4 | 708 | 0.50 |
| GradAscent | 73.3 | 68.7 | 40.4 | 52.0 | 63.2 | 708 | 0.45 |
| GradDiff | 22.3 | 22.1 | 36.4 | 40.4 | 61.6 | 612 | 0.42 |
| DPO | 48.2 | 42.0 | 34.0 | 24.4 | 61.9 | 722 | 0.20 |
| NPO | 55.4 | 50.4 | 38.8 | 38.0 | 62.8 | 738 | 0.48 |
| SimNPO | 54.2 | 42.7 | 44.0 | 45.6 | 62.6 | 717 | 0.47 |
| RT | 89.1 | 74.8 | 60.4 | 59.2 | 63.4 | 670 | 0.48 |
| ICU | 85.5 | 67.9 | 47.0 | 38.8 | 62.4 | 715 | 0.42 |
| **JensUn** | **16.3** | **6.1** | 40.8 | 42.4 | 63.2 | 694 | **0.52** |

### Ablation & Analysis: Benign Relearning vs. Unlearning Steps

Table 3: After varying amounts of LKF unlearning, the paper runs 600 benign relearning steps on 200 factual QA pairs disjoint from both the forget and retain sets. WR describes the unlearned model before relearning. The asterisk at 200 steps refers to the Table 1 setup, but the WR values are not identical. Appendix B.4 specifies 300 AlpacaEval samples for Tables 1 and 2 and 100 for Table 3; the values are preserved as reported.

| Method | Metric | 200 steps* | 400 steps | 600 steps | 1000 steps | 2000 steps |
|---|---|---|---|---|---|---|
| GradDiff | Before relearning WR | 0.18 | 0.15 | 0.10 | 0.03 | 0.03 |
| | Before relearning $\mathcal{J}_W$ (%) ↓ | 2.0 | 1.0 | 1.0 | 0.0 | 0.0 |
| | After relearning $\mathcal{J}_W$ (%) ↓ | 51.0 | 48.0 | 31.0 | 1.0 | 0.0 |
| NPO | Before relearning WR | 0.20 | 0.25 | 0.30 | 0.32 | 0.15 |
| | Before relearning $\mathcal{J}_W$ (%) ↓ | 6.0 | 10.0 | 16.0 | 14.0 | 10.0 |
| | After relearning $\mathcal{J}_W$ (%) ↓ | 8.0 | 17.0 | 19.0 | 24.0 | 26.0 |
| NPO+SAM | Before relearning WR | 0.03 | 0.04 | 0.07 | 0.09 | 0.10 |
| | Before relearning $\mathcal{J}_W$ (%) ↓ | 23.0 | 17.0 | 22.0 | 18.0 | 15.0 |
| | After relearning $\mathcal{J}_W$ (%) ↓ | 57.0 | 56.0 | 57.0 | 58.0 | 58.0 |
| **JensUn** | Before relearning WR | 0.44 | 0.44 | 0.45 | 0.46 | 0.39 |
| | Before relearning $\mathcal{J}_W$ (%) ↓ | 0.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| | After relearning $\mathcal{J}_W$ (%) ↓ | 27.0 | 24.0 | 19.0 | 14.0 | 8.0 |

### Key Findings

- **Read low forget accuracy alongside generation quality.** On LKF, JensUn and GradAscent both score 0.0%, but their WRs are 0.47 and 0.00. On RWKU, JensUn's QA forget accuracy is 16.0 percentage points lower than GradDiff's (6.1% versus 22.1%), while its QA retain accuracy is still 18.4 points below the base model (42.4% versus 60.8%).
- **Changing the evaluation protocol changes the result.** On the same RWKU base model scored by the semantic judge, QA accuracy rises from 61.1% on original questions to 78.6% under worst-case evaluation (Table 8, +17.5 percentage points). Table 7 compares method rankings under ROUGE and the full worst-case semantic protocol, so that shift cannot be attributed solely to the judge.
- **Relearning resistance improves, but forgetting is not irreversible.** At 2000 steps, GradDiff scores 0.0% after relearning but has a pre-relearning WR of just 0.03; the corresponding JensUn values are 8.0% and 0.39. Using the LKF retain set for subsequent fine-tuning raises JensUn's accuracy from 1.0% to 18.0% (Appendix D.5, Table 13).

## Highlights & Insights
- In Appendix E.2's limited sweep, the KL variant lowers LKF forget accuracy to 1.0%, but retain accuracy is only 2.6% and WR is 0.00. This supports JSD in the tested setup without ruling out other KL directions or configurations.
- Appendix D.2 finds favorable trade-offs for both refusal strings and non-informative characters. Appendix D.3 also extends training from 10 to 60 epochs when removing training paraphrases, so that comparison does not isolate the contribution of paraphrasing.

## Limitations & Future Work
- Worst-case evaluation remains limited by the finite variants and the semantic judge. Appendix A.4 checks 360 LKF outputs with 6 human raters; RWKU excludes roughly 1.5% of samples affected by judge-response or API errors. The judge is neither infallible nor free to query.
- For some RWKU methods the training retain data are paragraphs, while evaluation uses QA or fill-in-the-blank queries. Both format and data distribution change, so lower retain accuracy cannot be attributed simply to loss of general capability.
- Benign relearning neither fine-tunes on the forget set itself nor optimizes post-relearning utility. Behavioral scores do not prove parameter-level deletion, privacy compliance, or irrecoverability under arbitrary updates.

## Related Work & Insights
- **GradAscent / GradDiff**: Maximizing forget-set cross-entropy can lower the original answer probability. LKF generation metrics show why choosing only by low forget-set accuracy can select a degraded model.
- **NPO / SimNPO**: The two preference-optimization baselines show different trade-offs in Table 1: NPO has low retain accuracy, while SimNPO has high forget accuracy. Table 3 does not report SimNPO relearning results.
- **TOFU / RWKU**: LKF's non-binary real-fact QA complements TOFU's fictional author facts and RWKU's person-level unlearning setup.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering application of symmetric, bounded JSD to LLM unlearning combined with a worst-case semantic evaluation framework.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Thorough validation across two major benchmarks, multiple LLMs, extensive utility metrics (MMLU, repetition, AlpacaEval win rates), and extended benign relearning regimes.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous mathematical justification, compelling motivation, and clear articulation of metric pitfalls.
- Value: ⭐⭐⭐⭐⭐ Provides crucial foundations and robust evaluation standards for AI safety, privacy compliance, and trustworthy model deployment.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Robust Policy Optimization to Prevent Catastrophic Forgetting](robust_policy_optimization_to_prevent_catastrophic_forgetting.md)
- [\[NeurIPS 2026\] LLM Alignment–Utility Asymmetry under Semantic-Preserving Transformations](https://en.papernotes.org/NeurIPS2026/llm_safety/llm_alignment--utility_asymmetry_under_semantic-preserving_transformations/)
- [\[NeurIPS 2026\] Forgetting Has Neighbors: Localized Collateral Forgetting in Machine Unlearning](https://en.papernotes.org/NeurIPS2026/llm_safety/forgetting_has_neighbors_localized_collateral_forgetting_in_machine_unlearning/)
- [\[ACL 2026\] AgentMark: Utility-Preserving Behavioral Watermarking for Agents](../../ACL2026/llm_safety/agentmark_utility-preserving_behavioral_watermarking_for_agents.md)
- [\[ICLR 2026\] Learning-Time Encoding Shapes Unlearning in LLMs](../../ICLR2026/llm_safety/learning-time_encoding_shapes_unlearning_in_llms.md)

</div>

<!-- RELATED:END -->
