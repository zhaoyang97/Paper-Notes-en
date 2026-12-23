---
title: >-
  [Paper Note] LongReward: Improving Long-context Large Language Models with AI Feedback
description: >-
  [ACL 2025][LLM Efficiency][AI Feedback] Academic paper note for LongReward: Improving Long-context Large Language Models with AI Feedback.
tags:
  - ACL 2025
  - LLM Efficiency
  - AI Feedback
  - DPO
date: 2026-05-08
content_hash: 0048404fffa0b795
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ACL2025/llm_efficiency/longreward_improving_long-context_large_language_models_with_ai_feedback/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ACL2025/llm_efficiency/longreward_improving_long-context_large_language_models_with_ai_feedback/) for clean math rendering, diagrams, and cross-venue search.

# LongReward: Improving Long-context Large Language Models with AI Feedback

**Conference**: ACL2025  
**arXiv**: [2410.21252](https://arxiv.org/abs/2410.21252)  
**Code**: [THUDM/LongReward](https://github.com/THUDM/LongReward)  
**Area**: LLM Efficiency  
**Keywords**: Long-context Alignment, AI Feedback, DPO, Hallucination Mitigation, Long-document QA  
**Web**: [https://en.papernotes.org/ACL2025/llm_efficiency/longreward_improving_long-context_large_language_models_with_ai_feedback/](https://en.papernotes.org/ACL2025/llm_efficiency/longreward_improving_long-context_large_language_models_with_ai_feedback/)  

## TL;DR

LongReward uses an off-the-shelf language model to score long-context answers for helpfulness, logicality, faithfulness, and completeness, then pairs the highest- and lowest-scoring answers for DPO, outperforming supervised fine-tuning alone on long-context evaluations for both base models.

## Background & Motivation

A context window can extend to 128k tokens without guaranteeing that an answer uses the right evidence. Long-document QA and summarization expose flaws that are hard to filter from synthetic training data: a response can sound fluent while missing the question, contradicting itself, introducing unsupported claims, or overlooking facts spread across sections.

Human preference annotation is expensive because a reviewer must read the source and compare multiple answers. A short-context reward model, meanwhile, may not even see the evidence it needs. Instead of training a new long-context judge, LongReward separates four questions: Does the answer address the request? Is its reasoning consistent? Is it supported by the source? Does it cover the information the question calls for? The first two can be judged from the question and answer; the last two require organizing evidence first.

## Method

### Overall Architecture

Given a long document and a question, LongReward samples several answers from a supervised fine-tuned (SFT) model. An off-the-shelf language model scores them along four dimensions. Helpfulness and logicality check the answer directly; faithfulness retrieves evidence for each factual claim; completeness starts from the source to identify points an answer should cover. The four scores are each on a 0–10 scale and are averaged equally. For a given question, the highest- and lowest-scoring answers form the positive and negative examples for preference training.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Long document and question"] --> B["Sample 10 SFT answers"]
    B --> C["Direct scoring<br/>Helpfulness and logicality"]
    B --> D["Evidence verification<br/>Faithfulness"]
    B --> E["Chunked coverage assessment<br/>Completeness"]
    C --> F["Average scores and form pairs"]
    D --> F
    E --> F
    F --> G["DPO + cross-entropy on winners"]
```

### Key Designs

**1. Direct scoring: check whether the answer is useful and internally consistent**

Helpfulness and logicality rely mainly on the question and answer, so the judge need not reread the entire document. Each rubric uses scoring criteria, few-shot examples, and prompts to analyze before assigning a score. Helpfulness asks whether the answer meets the user's needs and supplies enough detail; logicality first looks for conflicting conclusions, gaps in reasoning, or calculation errors. Checking claims against the document is left to faithfulness, so fluent wording does not substitute for evidence.

**2. Evidence verification: trace each factual statement to its source**

This component adapts FactScore's break-and-check approach. It splits the answer into sentence-level factual statements and filters out transitions such as “Here are several reasons,” which make no factual claim. For each statement it retrieves the five most relevant 128-token passages and asks the judge to assign full, partial, or no support, worth 1, 0.5, or 0 respectively. For $n$ statements with support scores $a_i$, faithfulness is $10 \cdot \sum_i a_i / n$. Sentence-level units give retrieval more context and require fewer checks than verifying individual atomic facts.

**3. Chunked coverage assessment: look to the document for what is missing**

An answer can be faithful and still omit half of what matters. The completeness judge first extracts question-relevant evidence from each 4,096-token chunk of the source. It then uses the aggregated evidence to check whether the candidate covers the key points. Explicitly visiting each chunk reduces the risk of overlooking relevant details in the middle when judging a long document in one pass.

**4. Average scores and form pairs: compare answers to the same question**

For each input, the SFT model samples 10 answers at temperature 1.0. The arithmetic mean of the four scores determines the winner and loser, which form one preference pair. Equal weighting avoids hand-tuning the reward for specific tasks, while allowing an answer that excels on one dimension to lose overall.

### Loss & Training

Training uses $\mathcal{L}_{merge} = \mathcal{L}_{DPO} + \lambda \mathcal{L}_{CE}$, with $\beta=0.15$ and $\lambda=0.1$ in the experimental setup. DPO learns the relative preference. Cross-entropy is applied only to the winning answer, keeping the model directly supervised on positive text as it learns to widen the relative gap.

## Key Experimental Results

The experimental base models include Llama-3.1-8B and GLM-4-9B, both of which support 128k context windows and undergo long-context SFT before DPO.
The long-context SFT data consists of a mixture of 10k long-text QA pairs and 76k ShareGPT general instructions. The long context lengths span 8k to 64k tokens, covering 9 domains.
LongReward scoring is executed using GLM-4, and the faithfulness retriever utilizes Zhipu-Embedding-2, retrieving the top-5 segments for each factual statement.
In terms of training, SFT is conducted for 1800 steps, while DPO runs for approximately 400 to 800 steps, indicating that the performance gains in this work are not driven by excessively prolonged training, but rather by superior preference construction strategies.

| Experimental Setting | Configuration |
|----------|------|
| Base Models | Llama-3.1-8B, GLM-4-9B |
| Context Length | Supports 128k, trained up to 64k |
| Long-text SFT Data | 10k long-text QA + 76k ShareGPT |
| Candidate Counts | 10 samples per prompt |
| Faithfulness Retrieval | Zhipu-Embedding-2, top-5 segments |
| DPO Hyperparameters | $\beta=0.15$, $\lambda=0.1$, lr=$1e-6$ |
| Training Resources | 4 nodes, each with 8 H800 GPUs |

Notably, in the main results, LongReward significantly outperforms SFT, short-context reward models, and the "Contrast" baseline (which treats LLM-generated responses as positive samples) on both base models.
For Llama-3.1-8B, LongReward DPO achieves an average score of 59.9, representing a 4.9-point improvement over SFT (55.0).
For GLM-4-9B, the average score increases from 56.6 to 62.1, a gain of 5.5 points.
Particularly on Multi-Doc QA, the Llama version rises directly from 44.5 to 55.8, demonstrating that the proposed method is exceptionally adept at mitigating omissions and mismatches during multi-document information aggregation.

| Model | Method | LongBench-Chat | S-Doc QA | M-Doc QA | Summ | Avg |
|------|------|----------------|----------|----------|------|-----|
| Llama-3.1-8B | SFT | 69.8 | 66.1 | 44.5 | 39.6 | 55.0 |
| Llama-3.1-8B | DPO w/ SRM | 67.4 | 65.0 | 49.6 | 42.7 | 56.2 |
| Llama-3.1-8B | DPO w/ Contrast | 70.6 | 67.8 | 46.2 | 40.3 | 56.2 |
| Llama-3.1-8B | **DPO w/ LongReward** | **72.6** | **67.8** | **55.8** | **43.2** | **59.9** |
| GLM-4-9B | SFT | 64.8 | 68.4 | 50.9 | 42.1 | 56.6 |
| GLM-4-9B | DPO w/ SRM | 66.6 | 67.5 | 57.4 | 48.2 | 59.9 |
| GLM-4-9B | DPO w/ Contrast | 68.2 | 67.8 | 58.0 | 47.8 | 60.5 |
| GLM-4-9B | **DPO w/ LongReward** | **69.2** | **71.9** | **58.8** | **48.5** | **62.1** |

Additionally, the paper conducts two crucial supplementary experiments.
The first is a FactScore analysis.
LongReward DPO does not merely make responses "look better"; it actually increases the proportion of context-supported facts in the output while incorporating more atomic facts.
The FactScore of the Llama version increases from 91.94 to 92.85, and the average number of atomic facts grows from 21.76 to 32.86.
This indicates that the model does not avoid mistakes by shortening its answers; rather, it provides more detail while maintaining higher truthfulness.

The second is human evaluation.
On LongBench-Chat, the overall win rate of LongReward DPO against SFT is 54%, with a loss rate of only 8%.
Among the four dimensions, faithfulness and completeness see the most substantial improvements, which perfectly aligns with the methodological design, as these two dimensions are precisely where LongReward places significant modeling effort.

| Analysis Metric | SFT | DPO w/ LongReward | Conclusion |
|--------|-----|-------------------|------|
| Llama #Facts | 21.76 | 32.86 | More detailed responses |
| Llama FactScore | 91.94 | 92.85 | More detail without sacrificing truthfulness |
| GLM #Facts | 18.41 | 28.05 | Covers more information |
| GLM FactScore | 91.43 | 93.62 | Further reduction in hallucinations |
| Human Overall Win/Loss | - | 54% / 8% | Significantly higher human subjective preference |

Another easily overlooked yet important finding is that long-context DPO driven by LongReward also enhances short instruction-following capabilities.
For instance, on AlpacaEval2, the Llama version improves from 12.4 to 14.2, and GLM rises from 12.5 to 15.4.
This indicates that the preference patterns learned in this work are not "localized tricks specialized for long-text QA," but are instead a more general set of output values, such as maximizing truthfulness, completeness, and logical consistency.

The authors also compare the alignment of different reward strategies with human preferences.
LongReward achieves a prediction accuracy of 66.2%, which is superior to the 58.3% of the short-context reward model and the 57.1% of direct pairwise comparison.
More importantly, removing any single dimension leads to a drop in performance; specifically, omitting faithfulness or completeness drops accuracy to 57.8%.
This experimentally proves that the four-dimensional design is not cosmetic but is an essential component.

## Highlights & Insights

The most compelling highlight is the decomposition of the vague problem "difficulty in acquiring long-context rewards" into four actionable subnets/sub-tasks, each implemented with an independent scoring mechanism, rather than relying on a single all-encompassing prompt template.
The break-and-check combined with retrieval verification for faithfulness is highly pragmatic, essentially converting open-ended long-text verification into localized evidence-support judgments, which offers great reusability in engineering.
The chunk-wise extraction followed by coverage evaluation for completeness is also highly inspiring. This represents a design paradigm that "first compresses long text into query-aware memory, and then conducts judging."
Furthermore, this paper demonstrates that long-context alignment does not need to conflict with short-context alignment; the two can even be co-trained using a mixture of preference data.
From a research perspective, LongReward represents a lighter trajectory than training a new reward model: first establishing a reliable annotation pipeline with a strong judge, and subsequently distilling or training more affordable models.
From an engineering standpoint, this solution is well-suited for rapid iteration, as the four-dimensional prompts, retrievers, and chunk granularities can all be modularly replaced.
It is argued that the most vital insight of this paper is not that "DPO is effective," but rather that "the quality of long-context responses must be strictly structurally defined, otherwise the reward signals themselves will be drowned out by long-context noise."

## Limitations & Future Work

First, the operational cost remains high.
Extracting each QA sample requires multiple candidate samplings, multi-dimensional scoring, faithfulness retrieval-verification, and chunk-wise completeness analysis, resulting in a substantial volume of API calls.
Second, the experimental scale is limited to models around the 10B parameter range and a maximum training sequence length of 64k, leaving the performance gains on even larger models and longer sequences yet to be fully validated.
Third, the evaluation tasks are mainly concentrated on long-document QA and summarization, leaving scenarios like multi-turn long historical dialogue, long-term agent memory, and repository-level code reasoning unaddressed.
Fourth, although equal weighting across the four dimensions is straightforward, real-world preference weights may vary drastically across different tasks. For instance, legal retrieval and creative summarization focus differently on completeness versus helpfulness.
There are three feasible directions for future work.
The first is to leverage the vast volume of preference pairs generated by LongReward to train specialized long-context reward models, thereby reducing inference overhead.
The second is to further refine completeness and faithfulness into citation-level supervision, such as requiring responses to append specific evidence spans or paragraph citations.
The third is to port the framework to agent trajectory evaluation, incorporating "plan completeness" and "execution faithfulness" into the reward design.

## Related Work & Insights

Compared with traditional RLHF, the primary distinction of this work lies in deeply structuring the AI judge rather than directly performing pairwise preference judgment.
Compared with short-context reward models, LongReward explicitly acknowledges that short RMs cannot observe evidence within long contexts, and thus cannot be directly repurposed.
Compared with fact-checking frameworks like FactScore, this paper does not perform assessment in isolation; instead, it embeds fact-checking directly into the training data construction pipeline, turning it into training signals that can tangibly improve the model.
Compared with the Contrastive approach of "treating LLM outputs directly as high-quality responses," this paper does not treat the LLM as the sole teacher. Rather, it breaks the teacher's judgment into multi-dimensional rewards, making it more interpretable and less dependent on any single output template.
This work offers two primary inspirations.
First, for alignment issues involving long context, long trajectories, or long documents, one should prioritize decomposing the reward into several locally verifiable attributes rather than pursuing a single holistic score.
Second, completeness is often more challenging than helpfulness because it requires knowing "what should have been said but was omitted." Such errors of omission are well-suited for a chunk-wise summarization then coverage evaluation strategy.
For future work on long-context agents or repository-level code reviews, the core idea of LongReward can be adapted into a four-dimensional evaluation framework assessing "correctness, evidentiality, completeness, and executability."

## Rating

- **Novelty**: ⭐⭐⭐⭐☆  Decomposes long-context reward design into four systematic dimensions with independent operational pipelines.
- **Experimental Thoroughness**: ⭐⭐⭐⭐⭐  Extensively validated with two base models, automatic evaluation, human evaluation, FactScore, short-context capability, and mixed DPO training.
- **Writing Quality**: ⭐⭐⭐⭐☆  The core methodology and experimental logic are coherent, especially the transition from multi-dimensional scoring to DPO.
- **Value**: ⭐⭐⭐⭐⭐  A pragmatically constructive contribution to long-context alignment that benefits reward modeling, RLAIF, and future agent evaluation.
- **Overall Evaluation**: 9.0/10. Instead of relying on a flashy architecture, it successfully transforms a long-vacant training signal problem into a reusable, scalable, and reliably beneficial solution.

---
title: >-
  [Paper Review] LongReward: Improving Long-context Large Language Models with AI Feedback
description: >-
  [ACL2025][LLM Efficiency][Long-context LLM] Introduces LongReward, leveraging off-the-shelf LLMs to score long-context responses across helpfulness, logicality, faithfulness, and completeness, paired with DPO to significantly enhance long-context SFT model capabilities.
tags:
  - ACL2025
  - LLM Efficiency
  - Long-context LLM
  - RL
  - DPO
  - AI Feedback
  - Reward Model
---

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ACL 2025\] LongSafety: Evaluating Long-Context Safety of Large Language Models](longsafety_evaluating_long-context_safety_of_large_language_models.md)
- [\[ACL 2025\] CNNSum: Exploring Long-Context Summarization with Large Language Models in Chinese Novels](cnnsum_exploring_long-context_summarization_with_large_language_models_in_chines.md)
- [\[ACL 2025\] Dynamic Chunking and Selection for Reading Comprehension of Ultra-Long Context in Large Language Models](dynamic_chunking_and_selection_for_reading_comprehension_of_ultra-long_context_i.md)
- [\[ACL 2025\] Ref-Long: Benchmarking the Long-Context Referencing Capability of Long-Context Language Models](ref-long_benchmarking_the_long-context_referencing_capability_of_long-context_la.md)
- [\[ACL 2025\] How to Train Long-Context Language Models (Effectively)](train_long_context_effectively.md)

</div>

<!-- RELATED:END -->
