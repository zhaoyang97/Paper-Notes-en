---
title: >-
  [Paper Note] Listening to the Wise Few: Query-Key Alignment Unlocks Latent Correct Answers in Large Language Models
description: >-
  [NeurIPS2026 (task-list placement; this note uses arXiv v2)][Interpretability][query–key alignment] After freezing an LLM, the method calibrates an attention head and selects answers using pre-RoPE dot products between the final prompt query and option-ending keys, exposing a gap between internal selection and final output; particular zero-shot configurations gain 27.4 and 49.8 percentage points on HellaSwag and HaluDialogue, respectively, but not every model benefits.
tags:
  - "NeurIPS2026 (task-list placement; this note uses arXiv v2)"
  - "Interpretability"
  - "query–key alignment"
  - "select-and-copy heads"
  - "latent correct answers"
  - "multiple-choice question answering"
  - "attention-head calibration"
content_hash: 51e5b581c465ab11
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/interpretability/listening_to_the_wise_few_query-key_alignment_unlocks_latent_correct_answers_in_/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/interpretability/listening_to_the_wise_few_query-key_alignment_unlocks_latent_correct_answers_in_/) for clean math rendering, diagrams, and cross-venue search.

# Listening to the Wise Few: Query-Key Alignment Unlocks Latent Correct Answers in Large Language Models

**Conference**: NeurIPS2026 (task-list placement; this note uses arXiv v2)  
**arXiv**: [2410.02343v2](https://arxiv.org/abs/2410.02343v2)  
**Area**: Interpretability  
**Keywords**: query–key alignment, select-and-copy heads, latent correct answers, multiple-choice question answering, attention-head calibration  
**Web**: [https://en.papernotes.org/NeurIPS2026/interpretability/listening_to_the_wise_few_query-key_alignment_unlocks_latent_correct_answers_in_/](https://en.papernotes.org/NeurIPS2026/interpretability/listening_to_the_wise_few_query-key_alignment_unlocks_latent_correct_answers_in_/)  

## TL;DR

After freezing an LLM, the method calibrates an attention head and selects answers using pre-RoPE dot products between the final prompt query and option-ending keys, exposing a gap between internal selection and final output; particular zero-shot configurations gain 27.4 and 49.8 percentage points on HellaSwag and HaluDialogue, respectively, but not every model benefits.

## Background & Motivation

Multiple-choice question answering (MCQA) usually presents the question, all options, and their labels together, then compares the output probabilities of answer letters. This score reflects more than knowledge or comprehension: the model must understand the examination format, map option content to a letter, and avoid favoring a fixed position. For tasks with long answers, cloze prompting evaluates each candidate continuation directly but introduces effects from length, surface form, and continuation probability. A wrong final choice therefore does not necessarily mean that the model never formed a correct internal judgment.

Earlier linear-probe studies show that intermediate representations can contain information absent from the final output, but this paper seeks a readout closer to Transformer computation. Attention heads use query–key matching to decide which positions contribute value vectors. If a head aligns the question's semantics with those of the correct option, its selection may be more reliable than the final layer's letter probabilities. The challenge is not simply to visualize an attention map: it is to find heads that work across examples, locate tokens representing complete options, and distinguish semantic matching from positional bias.

The paper accordingly investigates select-and-copy heads. Under causal attention, a newline following an option can aggregate its preceding content, while the final prompt position has seen the question and all candidates. **Core Idea: use query–key semantic alignment between these positions within one head as an option score independent of final decoding, removing the direct influence of rotary positional embedding at readout.**

## Method

### Overall Architecture

The method separates offline attention-head calibration from online semantic query–key readout. Offline, it freezes the model, normally evaluates all heads on the labeled 5% validation subset of each dataset, and retains the most accurate head. Online, it runs a new question through a single forward pass, reads the designated query and keys from that head, and returns the highest-scoring option without requiring answer generation or an explanation.

Attention-head calibration has two alternatives: identifying transferable heads using a labeled synthetic task, or ranking heads using HeadScore without correct-answer labels. These are not the same unsupervised procedure: the synthetic route uses answer labels, and its few-shot filtering also uses demonstration answers. Only the HeadScore route does not rank heads by correct answers.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    V["Calibration samples + frozen model"] --> C["Attention-head calibration"]
    L["Validation or synthetic labels"] -.->|Supervised selection| C
    U["Unlabeled option attention"] -.->|HeadScore alternative| C
    C -.->|Selected head index only| R["Semantic query–key readout"]
    X["New question + candidate options"] --> F["Single frozen-model forward pass"]
    F --> R
    R --> O["Highest-scoring option"]
```

Dashed arrows denote calibration information, not online inference data flow or parameter training. Reading one head still depends on the model producing representations at the relevant layer. It does not mean executing one isolated attention head or eliminating the computation of the full Transformer.

### Key Designs

**1. Attention-head calibration: turn an occasionally correct internal signal into a reusable selector**

High attention on one example does not identify a head that reliably answers questions. The default route uses each layer's heads to predict options with QK-score on a fixed validation set, then chooses the head with the highest answer accuracy. Ties favor a lower layer. Each of the four real datasets contributes 10,000 questions, with 5% used for calibration and the remainder for evaluation. Head selection uses supervision, but model weights remain frozen: there is no back-propagation or newly trained classifier.

Some intermediate-layer heads recur across tasks. For example, the main analysis identifies (16,19), (17,26), (17,29), and (18,9) in LLaMA3.1-8B as a stable set. This supports searching for transferable internal selection mechanisms, but it does not imply that every task has the same optimal head or that head indices transfer directly between architectures.

The synthetic alternative uses the Simple Synthetic Dataset (SSD), where questions ask the model to find a specified word among the correct answer and randomly ordered distractor words. It first retains the top 5% of heads by synthetic-task QK prediction accuracy. In few-shot settings, it then removes heads that answer every in-context demonstration incorrectly and averages QK scores over the remaining heads. This reduces dependence on target-task validation labels without eliminating labels: SSD has known answers, and demonstration filtering also requires known answers. Word matching does not necessarily cover long options, dialogue coherence, or more complex semantic judgments, so transfer to real tasks is uneven.

A separate route uses HeadScore, the product of two statistics. The first is the mean total attention assigned to option-representative positions over unlabeled examples. The second is the frequency with which a head assigns its maximum option attention to something other than its most frequently selected option. The first rewards attention to candidates; the second penalizes a head that always watches one fixed position. This is not attention variance: although the main text summarizes it as variance, Appendix K explains a nonmodal-argmax frequency. The appendix also specifies that these attention scores are computed without RoPE.

The cached HeadScore equation lacks an explicit sample summation in its second factor, preventing faithful reproduction from the damaged expression alone. This note follows the appendix's prose explanation rather than supplying a repaired equation as the authors' exact formula. Concrete Appendix K evidence concerns three models—LLaMA-3-8B, LLaMA-3.1-8B, and Qwen-2.5-1.5B—not the abstract's claim of recovering supervised top-k heads across all 24 models. High-scoring heads can also perform poorly, so HeadScore is a candidate-discovery heuristic, not a correctness guarantee.

**2. Semantic query–key readout: compare content matching rather than reuse actual attention weights**

For a complete prompt, the method takes the query vector at the final token as the answering-position query. For each option, it takes the key vector at the newline token following its content. With prompt length $N$, option $i$ represented by position $t_i$, and layer–head index $(l,h)$, the core score is:

$$
S^{(l,h)}_{QK}(d_i)=\left(\mathbf{q}^{(l,h)}_N\right)^{\top}\mathbf{k}^{(l,h)}_{t_i}.
$$

These vectors are obtained before rotary positional embedding (RoPE). The method computes the dot product for every candidate and selects the highest-scoring option. It does not use output-letter probabilities to decide the answer or require answer-text generation. Unlike a letter position, the option-ending position can incorporate option content through causal attention; a preceding label token normally cannot see the complete candidate in a zero-shot prompt.

This readout must be distinguished from the attention actually executed by the model. Internal computation retains the original positional encoding and causal mask; the authors additionally read content matching from unrotated vectors. QK-score is therefore not the pre-softmax score of the actual attention matrix. The highest-QK option need not have the highest actual attention, and removing RoPE at readout does not make the entire model position-insensitive. The Attention-score comparator instead reads the actual attention weight from the final prompt position to an option-representative position.

Copying describes the attention-weighted value-vector mechanism: when attention concentrates on one position, the output approximately retrieves that position's value representation. The answer-selection interface itself requires only query–key scores; it does not explicitly copy values or modify the model's internal output. Lexical-matching SSD and label-substitution experiments suggest that some heads do more than follow fixed labels, but ordinary SSD contains a repeated word. The abstract additionally claims a zero-surface-overlap synthetic task, yet this cached main text and its appendices provide no concrete construction or numerical results that can verify it. That claim cannot justify a stronger mechanistic conclusion here.

### A Worked Example

The Appendix A SSD example asks which option corresponds to optimal, with A. ion, B. optimal, C. coins, and D. jackie, plus two always-incorrect extra options. The prompt ends at `Answer:` without generating a letter first. The calibrated head reads the query at this final position and takes its unrotated dot product with each option-ending key. If B has the highest score, the method returns B. The paper supplies no numerical dot products for this example, so none are invented.

This example illustrates the scoring interface, not factual expertise in a head. Real tasks replace candidates with factual answers, text endings, or dialogue responses while retaining the same procedure. Accuracy depends on whether the head correctly aligns question and candidate semantics. With special labels, the position index can still be mapped back to a candidate; however, Appendix H finds substantial degradation in some LLaMA2 heads. Semantic readout does not imply strict label invariance for every head.

### Loss & Training

The main method introduces no new loss and does not update the pretrained model. Calibration labels select heads, while few-shot demonstrations enter the prompt without gradient training. Appendix O's LoRA fine-tuning is an additional analysis: the gap between QK and the baseline can shrink or reverse afterward. That training should not be conflated with the main method.

The option-permutation experiment randomly rearranges A–D content while retaining label positions; the extra E/F options are not shuffled. The authors repeat calibration after permutation, allowing different heads in the original and permuted settings. Permutation Accuracy (PA) measures the fraction of questions answered correctly in both settings, not simply the fraction with identical predictions:

$$
\mathrm{PA}=\frac{1}{N}\sum_{i=1}^{N}\mathrm{I}_i\mathrm{I}^{p}_i.
$$

The indicators denote correctness before and after permutation. Higher PA therefore supports robustness of the calibration–readout procedure, but it alone does not establish strict invariance of one fixed head under arbitrary permutations.

## Key Experimental Results

### Main Results

The following selections come from main-text Table 2 in the zero-shot setting. Acc and PA are percentages. The principal protocol uses six options without chain-of-thought (CoT), rather than the original four-option leaderboard protocol. The baseline uses output probabilities of answer labels under the current prompt.

| Model | Dataset | Baseline Acc | QK Acc | Gain (percentage points) | Baseline PA | QK PA |
|---|---|---|---|---|---|---|
| LLaMA3-8B base | HellaSwag | 33.5 | 60.9 | +27.4 | 15.8 | 50.8 |
| LLaMA3.1-70B base | HaluDialogue | 18.9 | 68.7 | +49.8 | 11.8 | 56.3 |
| LLaMA3.1-8B base | MMLU | 59.1 | 62.5 | +3.4 | 48.6 | 50.7 |
| LLaMA3.1-8B base | CosmosQA | 80.7 | 84.2 | +3.5 | 73.1 | 78.6 |
| LLaMA3-70B base | HellaSwag | 82.5 | 82.1 | -0.4 | 76.1 | 75.2 |
| LLaMA3-70B instruct | HellaSwag | 86.8 | 86.3 | -0.5 | 71.2 | 72.8 |

The final two rows directly limit claims of improvement for every model. The 82.5→82.1 result belongs to the LLaMA3-70B base column of main-text Table 2 and should not be attributed to LLaMA2-13B.

### Ablation Study

The following zero-shot method comparison comes from Appendix E, Table 5, for LLaMA3.1-8B base. Cells contain Acc / PA (%). These values are kept separate rather than spliced into main-text Table 2.

| Dataset | Baseline | PriDe | Attention-score | QK-score | Synthetic |
|---|---|---|---|---|---|
| MMLU | 59.0 / 48.4 | 62.4 / 52.9 | 62.7 / 51.0 | 63.4 / 52.8 | 61.7 / 53.6 |
| CosmosQA | 80.6 / 73.0 | 84.7 / 79.2 | 84.2 / 76.6 | 84.0 / 78.3 | 83.1 / 77.6 |
| HellaSwag | 38.8 / 22.2 | 63.0 / 50.9 | 59.5 / 47.9 | 63.4 / 53.6 | 49.1 / 37.7 |
| HaluDialogue | 51.2 / 37.0 | 58.3 / 47.4 | 56.6 / 44.8 | 57.0 / 42.6 | 51.3 / 37.5 |

Removing RoPE at QK readout does not outperform Attention-score or PriDe on every task. For example, PriDe has higher Acc and PA on HaluDialogue. Synthetic is substantially weaker than task-validation head selection on HellaSwag, showing that simple synthetic selection does not fully cover real candidate comparison.

The causal ablation appears in main-text Figure 7 and Appendix G. A group of heads with above-random QK accuracy is zeroed and compared with zeroing an equal number of randomly selected heads; the random control uses 5 runs and reports mean and standard deviation. The cache contains captions but no precisely recoverable curve values, so numerical ablation results are not invented. Ablating the selected group in LLaMA3.1-8B reduces performance toward random, but some cases in the instruction-tuned and DeepSeek distilled models are comparable to random ablation. This supports task participation by a head group, not proof that one unique head constitutes a complete causal circuit.

Runtime figures below follow Appendix R, retaining its dataset order.

| Scope | MMLU | CosmosQA | HellaSwag | HaluDialogue |
|---|---|---|---|---|
| 500-sample calibration, 0-shot to 5-shot, minutes | 1.9–2.8 | 4.4–6.0 | 4.5–6.1 | 4.6–6.5 |
| LLaMA3.1-8B complete main experiments, hours | 3.8 | 5.7 | 6.6 | 7.1 |
| LLaMA3.1-70B complete main experiments, hours | 13 | 21 | 23 | 23 |

These are not single-query latencies. The reported approximately twofold speed difference per example compares selected-head evaluation with all-head calibration, not with ordinary model inference as a universal acceleration guarantee. Complete large-model experiments still include multiple shot settings, calibration, and evaluation.

### Key Findings

- Main-text and appendix values drift: for zero-shot MMLU on LLaMA3.1-8B, the main text reports 59.1 / 62.5, whereas the appendix reports 59.0 / 63.4 (baseline / QK Acc). Sources remain separately identified rather than reconciled into one result.
- Although E/F are described as uncertainty sinks, neither is ever correct. They help screen fixed-position heads but do not validate abstention calibration. The main text and appendices also interchange the letter assignments of the two extra options, so the actual prompt must be checked.
- Appendix S's conditional-error table contains both QK-correct/baseline-wrong and the reverse cases: later layers can repair head-level errors. Appendix T's layer trajectories emphasize a failure to consolidate late-layer consensus, so not every failure should be described as a correct answer simply being overwritten.

## Highlights & Insights

- The readout uses the model's existing queries and keys without training an additional probe. It separates internal preference for the correct candidate from correct final-label output, enabling comparisons between representation and decoding.
- An option-ending position is not merely formatting: under causality, it can contain candidate information. Reading from this position is more informative than assuming that an answer letter alone represents the option.
- HeadScore checks both attention to candidates and repeated selection of a fixed position, suggesting an unlabeled route to candidate-head discovery. Its false positives show that attention patterns still require independent task-performance validation.

## Limitations & Future Work

- The method requires white-box access to designated queries and keys and cannot directly serve text-only APIs. Architecture, tokenizer behavior, and newline localization also affect implementation and transfer.
- The default method needs labeled validation data, and permutation evaluation permits recalibration. Stricter generalization tests should fix one head before testing across tasks, languages, prompts, and permutations.
- Abstract claims about all-model top-k recovery, a zero-surface-overlap synthetic task, and reproducibility scripts exceed the evidence individually verifiable in this cache. No confirmable code URL appears in the cache, so no code link is supplied.
- Six-option tasks with always-wrong E/F cannot establish a deployable abstention mechanism. Future evaluation should include questions with no correct candidate and measure abstention accuracy and coverage.
- QK has no universal advantage over cloze prompting. Appendix P's four-option comparison reports zero-shot HellaSwag as 0.52 / 0.38 (cloze / QK), showing that a better internal MCQA readout is not necessarily a better continuation scorer.

## Related Work & Insights

- **vs PriDe**: PriDe corrects output probabilities with label priors, whereas QK reads intermediate-layer content matching. They address bias at different interfaces and could be complementary, but the paper does not comprehensively validate their combined gains.
- **vs linear probes and representation engineering**: Earlier approaches seek latent knowledge using additional readouts or interventions; this method uses the model's own bilinear interaction. It adds no trainable parameters but requires access to internal representations and head calibration.
- **vs induction heads**: Induction heads typically continue repeated patterns, while this paper seeks content selection based on option semantics. Label-change experiments support some distinction, but SSD's repeated-word structure and the missing zero-overlap construction leave strict mechanistic separation for further verification.
- **Research direction**: Combine head-level correctness, late-layer consensus, and final-output bias to study internally correct but externally wrong examples. Reverse cases where later layers repair errors must also be counted to avoid selecting only favorable examples. This is a direction proposed by this note, not a method completed in the paper.

## Rating

- Novelty: 4/5. Unrotated query–key alignment offers a clear mechanistic interface for latent-answer readout.
- Experimental Thoroughness: 4/5. Multiple models, tasks, and head-group ablations are covered, but evidence for unsupervised coverage and fixed-head robustness is limited.
- Writing Quality: 3/5. The method is understandable, but strong abstract claims, numerical drift, and the incomplete HeadScore equation hinder verification.
- Value: 4/5. A readout tool with low additional parameter overhead for MCQA interpretability, not a universal correctness or free-inference guarantee.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Listening to the Wise Few: Query–Key Alignment Unlocks Latent Correct Answers in Large Language Models](listening_to_the_wise_few_querykey_alignment_unlocks_latent_correct_answers_in_l.md)
- [\[NeurIPS 2026\] Can Large Language Models Develop Gambling Addiction?](https://en.papernotes.org/NeurIPS2026/interpretability/can_large_language_models_develop_gambling_addiction/)
- [\[NeurIPS 2026\] Sparse Reward Subsystem in Large Language Models](https://en.papernotes.org/NeurIPS2026/interpretability/sparse_reward_subsystem_in_large_language_models/)
- [\[NeurIPS 2026\] Geometric Alignment without Functional Equivalence: A Layer-wise Analysis of the Speech–Text Modality Gap](geometric_alignment_without_functional_equivalence_a_layer_wise_analysis_of_the.md)
- [\[NeurIPS 2026\] Large Language Models Develop Belief State Geometry In-Context](https://en.papernotes.org/NeurIPS2026/interpretability/large_language_models_develop_belief_state_geometry_in_context/)

</div>

<!-- RELATED:END -->
