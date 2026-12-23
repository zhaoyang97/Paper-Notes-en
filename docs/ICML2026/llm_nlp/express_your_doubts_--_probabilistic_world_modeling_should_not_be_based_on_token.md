---
title: >-
  [Paper Note] Express Your Doubts: Probabilistic World Modeling Should Not Be Based on Token logprobs
description: >-
  [ICML 2026 (Position Paper)][LLM (Other)][token logprob] This is a position paper arguing that **treating the token softmax probabilities (logprobs) of an LLM as "world event probabilities" is theoretically flawed**. This is because distribution estimation, response prediction, and target distribution estimation are three distinct tasks, each corresponding to a different ideal output distribution. The correct approach to obtaining world probabilities is **second-order predict…
tags:
  - "ICML 2026 (Position Paper)"
  - "LLM (Other)"
  - "token logprob"
  - "world modeling"
  - "second-order prediction"
  - "calibration"
  - "surface-form competition"
date: 2026-05-08
content_hash: 5472411b92b5f5a5
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICML2026/llm_nlp/express_your_doubts_--_probabilistic_world_modeling_should_not_be_based_on_token/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICML2026/llm_nlp/express_your_doubts_--_probabilistic_world_modeling_should_not_be_based_on_token/) for clean math rendering, diagrams, and cross-venue search.

# Express Your Doubts: Probabilistic World Modeling Should Not Be Based on Token logprobs

**Conference**: ICML 2026 (Position Paper)  
**arXiv**: [2505.02072](https://arxiv.org/abs/2505.02072)  
**Code**: None (position paper)  
**Area**: NLP / LLM Probabilistic Semantics / Calibration  
**Keywords**: token logprob, world modeling, second-order prediction, calibration, surface-form competition  
**Web**: [https://en.papernotes.org/ICML2026/llm_nlp/express_your_doubts_--_probabilistic_world_modeling_should_not_be_based_on_token/](https://en.papernotes.org/ICML2026/llm_nlp/express_your_doubts_--_probabilistic_world_modeling_should_not_be_based_on_token/)  

## TL;DR
This is a position paper arguing that **treating the token softmax probabilities (logprobs) of an LLM as "world event probabilities" is theoretically flawed**. This is because distribution estimation, response prediction, and target distribution estimation are three distinct tasks, each corresponding to a different ideal output distribution. The correct approach to obtaining world probabilities is **second-order prediction**—tasking the LLM to **explicitly output** its probability for an event (using numerical values or verbal qualifiers) rather than calculating "the probability of it generating X."

## Background & Motivation

**Background**: The early definition of language models (Shannon, Bahl) was a "distribution over strings," and logprobs were exactly that distribution. However, modern LLMs have undergone two fundamental shifts: (1) **The task has shifted from distribution estimation to response prediction** (outputting a "correct answer" rather than "mimicking the data distribution"); (2) **The learning target has shifted from words to the world** (facts/events rather than linguistic patterns). Despite this, many subsequent works still treat token softmax as "model confidence" or "event probability."

**Limitations of Prior Work**: Treating softmax logprobs as event probabilities leads to systematically erroneous conclusions. For instance, Yona et al. 2024 measured whether LLMs "honestly express uncertainty" by treating the "probability of generating an answer" as "confidence"—finding a massive gap and blaming LLM "dishonesty." Hu & Levy 2023 compared next-word probabilities between prompt (a) "The keys to the cabinet" and prompt (b) "What word is most likely to follow?", arguing that an ideal LLM should yield the same distribution. In reality, one is completion (distribution estimation) and the other is instruction-following (prediction), and their target distributions should naturally differ. Many such "calibration failures" are **category errors**, not model deficiencies.

**Key Challenge**: The traditional definition of language modeling (data distribution) and prediction (maximizing accuracy) produce **conflicting optimal distributions**. In an extreme example of a biased coin $p(H)>0.5$, a traditional LM should output H/T proportionally to the data; however, as a predictor, it should always output H (maximizing accuracy, causing the distribution to collapse to the mode). To obtain the event probability $p(H)$, neither is correct—the former contains reporting bias, while the latter retains only the mode.

**Goal**: (1) Formalize the distinction between the three tasks; (2) Map LLM training (pretrain / SFT / RLHF) and inference (naïve completion / zero-shot / few-shot / second-order prediction) to these three tasks; (3) Use a Bayesian agent framework to explain why different prompt formats should yield different ideal output distributions; (4) Systematically review conceptual confusions in literature and provide actionable improvement directions.

**Key Insight**: The authors utilize a belief-desire-intention (BDI) agent framework—text is generated by an agent possessing a "belief $b$ and a desire $d$ (a function from belief to strings)." The prompt $\mathbf{w^x}$ sets the ground, determining the agent's belief and desire distribution. Changing the prompt is equivalent to changing the agent's state, which in turn changes the ideal output distribution.

**Core Idea**: **Second-order prediction**—if the event probability $p(y|x)$ is required, the LLM should be prompted to explicitly write out the probability as part of its output (e.g., "I am 70% sure of X"), rather than calculating the softmax for token "X." By combining an unbiased belief with "truthful reporting," the output distribution can align with the world distribution.

## Method

### Overall Architecture
This position paper does not propose an algorithm but constructs a four-layer mapping of **Task—Training—Inference—Use Case** to clarify the nature of "LLM logprobs." The task layer decomposes language modeling into three distinct activities: source distribution estimation (estimating the true string distribution in the data), response prediction (providing a single optimal answer), and target distribution estimation (estimating a target distribution distinct from the data distribution, such as world event probabilities). The training layer maps pretraining to distribution estimation (learning $p_{LM}$), SFT to the target response distribution $p_{\text{res}}$, and RLHF to mode-seeking reward maximization. The inference layer categorizes standard softmax usage as I1 and "explicit probability reporting" as I2 (second-order prediction). The core argument uses a Bayesian agent framework to derive three cases, showing that the same LLM performs different tasks under different prompts.

### Key Designs

**1. Formal distinction of three tasks: Separating "estimation" from "prediction" to resolve conceptual conflation.**

Many calibration papers conclude that "LLMs are dishonest/uncalibrated" because they conflate two mathematical objects. This paper distinguishes them using unified notation: a distribution estimator $p_\theta:\mathcal{X}\to\Delta^{|\mathcal{Y}|-1}$ learns the source distribution $p_S(y|x)$, a predictor $f_\theta:\mathcal{X}\to\mathcal{Y}$ learns the single best response, and target distribution estimation estimates $p_T\ne p_S$. A crucial insight is that when the target output space is the probability simplex $\Delta^{|\mathcal{Y}|-1}$ (i.e., the goal is to output "a distribution"), target estimation reduces to making a prediction in the "distribution space"—which the authors name **second-order prediction**. This distinction clarifies that reading token logprobs from an LLM after SFT is an incorrect application—the model has been trained as a mode-seeking predictor $f_\theta$, and its logprobs no longer correspond to any data distribution.

**2. BDI Case Analysis: Explaining distribution shifts via the belief-desire framework.**

To explain why the ideal LM probability for the same event $y$ differs across prompts, the authors view text as generated by an agent with belief $b$ and desire $d$ (a mapping from belief to strings). Under this framework:
- **Case 1**: "Multiple ways to phrase the same result." The prompt lacks instructions, and the agent chooses phrasing freely. The output probability reflects **linguistic frequency**, which is separated from the event distribution by reporting bias.
- **Case 2**: "The agent has observed the result." The prompt contains instructions and the agent has seen the event. Ideally, $p_{LM}(\mathbf{w^y}|\mathbf{w^x})=p_E(y|x)$, but this assumes the agent always reports truthfully (ignoring defaults like not mentioning "bananas are yellow").
- **Case 3**: "The agent predicts without observation." This is formulated as $p(\mathbf{w^y}|\mathbf{w^x})=\sum_{f\in D^y}p(f|\mathbf{w^x})\cdot p(f(b^y)=y)$. Matching the true $p(y|x)$ requires both "correct belief + truthful reporting." However, in a prediction task, the agent should place all probability mass on the mode—meaning "correct belief" and "optimal accuracy" are mathematically incompatible. This abstraction shows that pretraining (Case 1) and SFT/RLHF (Case 3) naturally produce different distributions for the same LLM.

**3. Second-order prediction as a solution: Moving "event probability" into the output to avoid softmax deadlock.**

Case 3 reveals a deadlock where the desire for correct probabilities is suppressed by the prediction task's push toward mode collapse. Second-order prediction breaks this. When a prompt explicitly requires the agent to **report the probability itself** (rather than selecting an option), the rational choice for the agent is to faithfully write the probability value from its belief—as this is both truthful and maximizes Brier-style scores. This makes alignment between the output distribution and the world distribution possible again. Implementation involves specifying output formats ("A: probability p, B: probability q...") or allowing verbal hedging ("likely a but maybe b"), which are then read by a parser. This is more robust than softmax logprobs because it avoids surface-form competition (where "heads" and "the coin landed on heads" compete for mass) and tokenizer artifacts.

### Loss & Training
As a position paper, **no new training objectives are proposed**, but directional suggestions are provided: (a) training corpora should include "events + explicit probability annotations"; (b) fine-tuning should use calibration-aware scores (Brier / log score) instead of token-level cross-entropy; (c) "what to say" should be separated from "how confident," potentially using a dual-head architecture.

## Key Experimental Results

The paper contains **no new experiments** and relies on conceptual analysis. However, the authors use counterexamples from the literature to support their arguments:

| Reference | Experimental Conclusion | Author's Interpretation |
|------|---------|-------------|
| Hu & Levy 2023 | Next-word probabilities of prompt (a) & (b) are inconsistent → LLMs fail meta-linguistic tasks | The two prompts trigger different tasks (estimation vs prediction); distributions *should* be inconsistent. |
| Yona et al. 2024 | Generation probability of "confident" answers does not reflect accuracy → unfaithful hedging | Generation probability ≠ confidence; this is a category error. |
| Liu et al. 2023 | Gap between internal probing and output probabilities | Expected; response prediction is naturally mode-seeking. |
| Gupta et al. 2025 | LLMs favor "heads" even when told the coin is fair | Reporting bias from Case 1 is real and persistent. |
| Paik et al. 2021 | LLM describes bananas as green more often than yellow | Another reporting bias (yellow bananas are the default and rarely mentioned). |

These findings, often viewed as LLM deficiencies, are mostly interpreted as researchers misusing probabilities within this framework.

### Key Findings
- **"Calibration" on instruction-tuned LMs is almost guaranteed to fail** because the target distribution is mode-seeking and mathematically incompatible with matching accuracy.
- **Second-order prediction works in simple settings** (e.g., explicitly stating 70% probability), but semantic parsing for large output spaces (thousands of classes, continuous) is difficult to automate.
- **Surface-form competition** is a significantly underestimated confound—researchers often only calculate the logprob of a single string, ignoring equivalent semantic formulations.

## Highlights & Insights
- The **formal distinction of three tasks** is the most valuable conceptual contribution: clarifying whether one seeks source frequency, a prediction mode, or event probability renders previous design choices transparent.
- The **BDI framework unifying prompt formats** is an elegant abstraction—explaining shifting distributions as changes in the agent's belief/desire grounded by the prompt.
- **Second-order prediction** is not a new concept, but placing it within the LLM context provides a theoretically sound path for how LLMs should output event probabilities.

## Limitations & Future Work
- The paper is almost purely conceptual with **no comparative experiments** to prove that second-order prediction actually outperforms softmax logprobs in practice.
- Implementation of second-order prediction is difficult: (a) It is unclear if LLMs possess well-calibrated internal beliefs; (b) there is no standardized scheme for parsing and evaluating output formats (numbers vs. natural language).
- The critique of RLHF is qualitative and lacks analysis on how the KL regularization term specifically affects distribution sharpness.
- While the paper argues against token logprobs, it overlooks scenarios where they remain useful (e.g., sentence-level likelihood for ranking or RAG document scoring).

## Related Work & Insights
- **vs Holtzman 2021 (surface-form competition)**: Holtzman identifies logprobs are affected by phrasing and proposes PMI; this paper places that within a larger "task mismatch" framework, suggesting PMI is only a local patch while second-order prediction is the root solution.
- **vs Kadavath 2022 (Language Models Mostly Know What They Know)**: Kadavath uses "P(True)" for self-evaluation—this is essentially a prototype of second-order prediction, which this paper gives a theoretical foundation.
- **vs Farquhar 2024 (semantic uncertainty)**: Farquhar attempts to aggregate probabilities across semantically equivalent surfaces; this paper argues that while helpful, the fundamental issue is the task type, necessitating direct probability queries.

## Rating
- Novelty: ⭐⭐⭐⭐ The task distinction and BDI framework are highly original.
- Experimental Thoroughness: ⭐⭐ Zero experiments; relies on the strength of the argument.
- Writing Quality: ⭐⭐⭐⭐ Clean formalization and clear derivation of cases.
- Value: ⭐⭐⭐⭐ Essential conceptual grounding for researchers in LLM calibration, probing, and hallucinations.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ACL 2025\] Can You Share Your Story? Modeling Clients' Metacognition and Openness for LLM Therapist Evaluation](../../ACL2025/llm_nlp/can_you_share_your_story_modeling_clients_metacognition_and_openness_for_llm_the.md)
- [\[ICML 2026\] Token-Efficient Change Detection in LLM APIs](token-efficient_change_detection_in_llm_apis.md)
- [\[ICML 2026\] SAC-Opt: Semantic Anchors for Iterative Correction in Optimization Modeling](sac-opt_semantic_anchors_for_iterative_correction_in_optimization_modeling.md)
- [\[ACL 2026\] C-World: A Computer Use Agent Environment Creator](../../ACL2026/llm_nlp/c-world_a_computer_use_agent_environment_creator.md)
- [\[ICML 2026\] Position: Adversarial ML for LLMs Is Not Making Any Progress](position_adversarial_ml_for_llms_is_not_making_any_progress.md)

</div>

<!-- RELATED:END -->
