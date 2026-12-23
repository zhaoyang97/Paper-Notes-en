---
title: >-
  [Paper Note] From Sufficiency to Reflection: Reinforcement-Guided Thinking Quality in Retrieval-Augmented Reasoning for LLMs
description: >-
  [EMNLP 2026][Information Retrieval & RAG][RAG] To tackle the limitations of outcome-only rewards in RL-trained retrieval-augmented reasoning—such as premature retrieval termination and answer-reasoning inconsistency—this paper proposes TIRESRAG-R1, a framework featuring multi-dimensional process supervision (sufficiency, thinking quality, and reflection rewards) coupled with difficulty-aware advantage reweighting and group filtering, achieving substantial accuracy gains and stabler reasoning on multi-hop QA benchmarks.
tags:
  - EMNLP 2026
  - Information Retrieval & RAG
  - Retrieval-Augmented Generation
  - Reinforcement Learning
  - Multi-Hop Reasoning
date: 2026-11-08
content_hash: e9fe0e397319d009
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/information_retrieval/from_sufficiency_to_reflection_reinforcement_guided_thinking_quality_in_retrieva/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/information_retrieval/from_sufficiency_to_reflection_reinforcement_guided_thinking_quality_in_retrieva/) for clean math rendering, diagrams, and cross-venue search.

# From Sufficiency to Reflection: Reinforcement-Guided Thinking Quality in Retrieval-Augmented Reasoning for LLMs

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.213/)  
**Code**: [https://github.com/probe2/TIRESRAG-R1](https://github.com/probe2/TIRESRAG-R1)  
**Area**: Information Retrieval & RAG  
**Keywords**: Retrieval-Augmented Generation, Reinforcement Learning, GRPO, Process Rewards, Reflection Mechanism  
**Web**: [https://en.papernotes.org/EMNLP2026/information_retrieval/from_sufficiency_to_reflection_reinforcement_guided_thinking_quality_in_retrieva/](https://en.papernotes.org/EMNLP2026/information_retrieval/from_sufficiency_to_reflection_reinforcement_guided_thinking_quality_in_retrieva/)  

## TL;DR

Addressing the failure patterns of outcome-only reinforcement learning in retrieval-augmented reasoning—specifically premature search termination, flawed intermediate logic, and answer-reasoning mismatches—this paper proposes TIRESRAG-R1, a unified framework combining a think-retrieve-reflect paradigm with multidimensional process rewards (sufficiency, thinking quality, and reflection), achieving consistent state-of-the-art gains on multi-hop benchmarks while preventing late-stage training collapse.

## Background & Motivation

In knowledge-intensive multi-step reasoning tasks, large language models (LLMs) relying solely on parametric knowledge often suffer from factual hallucinations and knowledge staleness. To bolster factual precision and multi-hop reasoning capability, recent work has increasingly embraced reinforcement learning (RL, such as GRPO) to teach models when and what to retrieve, and how to integrate retrieved documents into coherent reasoning chains. However, current RL-trained RAG systems predominantly rely on outcome-level rewards (such as final-answer F1 or exact match EM). This coarse-grained terminal feedback overlooks the logical validity of intermediate reasoning steps and fails to provide fine-grained supervision regarding the sufficiency of evidence accumulated throughout the multi-step trajectory.

The core tension is that outcome-only rewards incentivize flawed reasoning shortcuts. A model can guess a correct answer under insufficient context and receive full reward, or it can retrieve sufficient gold context yet make logical missteps or answer extraction errors and receive zero reward. Empirical error analysis on multi-hop reasoning datasets reveals that while undersearch (terminating retrieval prematurely before obtaining adequate evidence) is a prominent failure mode, nearly half of all errors occur even when retrieved information is fully sufficient—driven by reasoning that contradicts retrieved evidence, faulty multi-step deduction, or a valid reasoning chain concluding with a mismatched answer. When guided solely by terminal rewards, reinforcement learning cannot distinguish genuine evidence-grounded deduction from spurious correlations, compromising both stability and interpretability.

To address these bottlenecks, this work argues that reinforcement learning must supervise the entire reasoning-retrieval trajectory by evaluating context sufficiency and thinking quality while providing the model with a structured opportunity to reflect and revise. **Core idea: construct an interleaved think-search-think-reflect reasoning trajectory and jointly optimize it under GRPO with a multi-dimensional reward system—incorporating context sufficiency, thinking quality, and reflection rewards—stabilized by difficulty-aware advantage reweighting and extreme-rollout group filtering.**

## Method

### Overall Architecture

The goal of TIRESRAG-R1 is to guide the policy model to perform thorough retrieval, maintain rigorous and aligned intermediate thinking, and reflectively correct answers when uncertain. Built on a policy model $\pi_\theta$ and an external retriever $\pi_{\text{ret}}$ (BGE-large-en-v1.5 over Wikipedia), the system generates rollouts where thinking and retrieval operations are tightly interleaved.

During trajectory generation, the model begins with chain-of-thought reasoning wrapped in `<think> ... </think>`. When it encounters knowledge gaps or unfamiliar entities, it emits `<search> query </search>` to suspend generation. The environment calls the retriever to obtain top-$k$ documents, wraps them in `<information> ... </information>`, and appends them back to the context. The model then resumes thinking based on the updated evidence. Once it deems information adequate, it outputs an initial answer in `<answer> a_1 </answer>`. Subsequently, the model is granted one explicit reflection opportunity to scrutinize its reasoning chain or initiate verification search before producing a final answer in `<answer> a_2 </answer>`. For policy optimization, a locally deployed reward LLM and rule-based scorers compute four complementary rewards: answer reward $R_A$, context sufficiency reward $R_S$, thinking quality reward $R_T$, and reflection reward $R_R$. These signals are integrated via dynamic annealing scheduling, a consistency penalty, difficulty-aware advantage reweighting, and group filtering to update the policy via GRPO.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Multi-Hop Query"] --> B["Thinking & Adaptive Search Generation"]
    B --> C["Initial Answer Generation & Reflection Cycle"]
    C --> D["Multi-Dimensional Reward Evaluation"]
    D --> E["Dynamic Annealing & Consistency Penalty"]
    E --> F["Difficulty-Aware Advantage Reweighting"]
    F --> G["Group Filtering & GRPO Policy Optimization"]
```

### Key Designs

**1. Thinking & Adaptive Search Generation: Interleaved Multi-Turn Coordination**

To overcome static retrieve-then-generate limitations and prevent premature search termination (undersearch), the system prompts the policy model to autonomously control the tempo between deduction and retrieval. Within `<think>` blocks, the model decomposes multi-hop dependencies and isolates missing bridge entities. When external verification is required, it emits `<search> query </search>`, halting generation. The environment retrieves $k=5$ relevant passages, wrapping them in `<information>` tags before returning control to the model. This continuous interleaving ensures external facts are contextualized directly into intermediate reasoning steps, establishing an autonomous loop of hypothesis generation and factual verification.

**2. Initial Answer Generation & Reflection Cycle: Explicit Error Correction**

Error analysis revealed that a non-trivial portion of failures stems from "reasoning is correct but the extracted final answer is mismatched" or minor oversights in early reasoning steps. To resolve this, after producing an initial answer in `<answer> a_1 </answer>`, the model is instructed to reflect. The model can re-evaluate whether the deduced entity strictly satisfies the question constraints, verify facts with an additional search if needed, and confirm or revise its decision in a second `<answer> a_2 </answer>`. If no revision is deemed necessary, the model leaves the initial answer unchanged. This mechanism provides structured test-time compute for self-correction.

**3. Multi-Dimensional Reward Evaluation: Sufficiency, Thinking Quality, and Reflection Feedback**

To provide fine-grained supervision across the entire trajectory rather than just at the destination, TIRESRAG-R1 formulates a four-component reward suite:
- **Answer Reward ($R_A$)**: Measures token-level overlap using F1 score $R_A = \text{F1}(a, a^*)$ against the gold answer, avoiding the reward-hacking and brittleness inherent in Exact Match.
- **Sufficiency Reward ($R_S$)**: A locally deployed LLM evaluates the tuple $(q, RD, a^*)$ to determine whether the accumulated reasoning steps and retrieved documents provide sufficient factual evidence to deduce the gold answer. It returns $1.0$ for sufficient context and $0.0$ otherwise. Critically, incorporating the gold answer $a^*$ in the evaluation prompt eliminates false positives that previously plagued reference-free sufficiency metrics.
- **Thinking Quality Reward ($R_T$)**: The evaluator LLM assesses the reasoning text across four explicit criteria: Logical Soundness (structural coherence), Contextual Alignment (faithful utilization of retrieved evidence), Error Awareness (avoidance of unsupported hallucinations), and Clarity and Precision (conciseness without rambling). It outputs a continuous scalar $R_T \in [0, 1]$.
- **Reflection Reward ($R_R$)**: Specifically rewards positive self-correction and penalizes detrimental revisions, evaluated using Cover Exact Match (CEM):

$$
R_R = \begin{cases} +1.0, & \text{if } \text{CEM}(a_1, a^*) = 0 \land \text{CEM}(a_2, a^*) = 1 \\ -1.0, & \text{if } \text{CEM}(a_1, a^*) = 1 \land \text{CEM}(a_2, a^*) = 0 \\ 0.0, & \text{otherwise} \end{cases}
$$

**4. Dynamic Annealing & Consistency Penalty: Balancing Process Guidance and Task Accuracy**

Unconstrained process rewards risk model drift, where the agent maximizes intermediate scores (e.g., retrieving extensively to appear sufficient) at the expense of final task accuracy. TIRESRAG-R1 introduces a sigmoid-shaped annealing schedule $a_t$ for the auxiliary reward mixture:

$$
a_t = \frac{1}{1 + \exp\left(\frac{t - 0.9T}{10}\right)}
$$

where $t$ is the training step and $T$ is the total step budget. The auxiliary weights stay stable across early and mid training to guide trajectory exploration, and drop sharply in the final 10% of training to refocus optimization on answer precision. The total reward is $R_{\text{sum}} = R_A + a_t(w_t R_T + w_s R_S + w_r R_R)$. Furthermore, to mitigate sharp conflicts between process advantages and outcome advantages, an empirical consistency penalty $A_i^P = -\lambda_p A_i^S A_i^T A_i^A$ is deducted when the product of normalized component advantages $A_i^S, A_i^T, A_i^A$ is negative.

**5. Difficulty-Aware Advantage Reweighting: Focusing Optimization on Hard Queries**

Because group normalization in GRPO scales rollout advantages relative to intra-group variance, easy queries (where rewards hover around 0.9-1.0) and difficult queries (where rewards hover around 0.0-0.1) often yield identical normalized advantage magnitudes. Consequently, gradients on easy samples can overshadow challenging cases. TIRESRAG-R1 gauges query difficulty via the mean sufficiency score $R_S^{\text{avg}}$ across all rollouts and scales the advantage with a logistic reweighting function $W(R_S^{\text{avg}})$:

$$
W(R_S^{\text{avg}}) = A + \frac{B - A}{1 + \exp\left(k(R_S^{\text{avg}} - \rho_0)\right)}
$$

Assigning larger advantage weights to queries with lower sufficiency rates forces policy updates to prioritize complex multi-hop bottlenecks.

**6. Group Filtering & GRPO Policy Optimization: Preventing Late-Stage Collapse**

In later stages of GRPO training on RAG tasks, groups where all rollouts are simultaneously correct ($\min_i R_A^i > 0.9$) or simultaneously incorrect ($\max_i R_A^i < 0.1$) provide zero or noisy advantage signals, precipitating catastrophic policy collapse where training rewards drop to zero. TIRESRAG-R1 filters out these uninformative extreme groups, retaining only query groups satisfying $\max_i R_A^i \ge 0.1 \land \min_i R_A^i \le 0.9$ for the policy update buffer, ensuring monotonic and stable reinforcement learning dynamics.

### A Worked Example

Consider the multi-hop query: *"Who is Gaius Rubellius Blandus's father-in-law?"*
- **Initial Reasoning & Retrieval Step 1**: The model analyzes the relationship in `<think>`: *"First, I need to identify who Gaius Rubellius Blandus's wife was. Then I need to find out who her father was."* It issues `<search> who was Gaius Rubellius Blandus's wife </search>`.
- **Evidence Assimilation & Retrieval Step 2**: The retriever returns a Wikipedia document noting Blandus married Julia Livia, granddaughter of Emperor Tiberius, in AD 33. While baseline models frequently misattribute the grandfather (Tiberius) as the father-in-law, TIRESRAG-R1's thinking quality constraint forces logical rigor, identifying that the father remains unknown. It issues a second search: `<search> who was Julia Livia's father </search>`.
- **Context Sufficiency & Deduction**: The second document confirms Julia Livia was the daughter of Drusus Julius Caesar and Livilla. The evaluator LLM marks $(q, RD, a^*)$ as sufficient ($R_S = 1.0$).
- **Reflection & Final Output**: The model forms `<answer> Drusus Julius Caesar </answer>`, verifies in the reflection phase that the kinship chain is consistent, and outputs the exact gold answer.

### Loss & Training

The policy parameters $\theta$ are updated using the clipped GRPO objective:

$$
\mathcal{J}_{\text{GRPO}}(\theta) = \mathbb{E}_{q \sim \mathcal{Q}, \{o_i\}_{i=1}^G \sim \pi_{\theta_{\text{old}}}}\left[ \frac{1}{G} \sum_{i=1}^G \min\left( \frac{\pi_\theta(o_i|q)}{\pi_{\theta_{\text{old}}}(o_i|q)} {A'_i}, \text{clip}\left(\frac{\pi_\theta(o_i|q)}{\pi_{\theta_{\text{old}}}(o_i|q)}, 1-\epsilon, 1+\epsilon\right) {A'_i} \right) \right]
$$

where the reweighted advantage is ${A'_i} = (A_i - A_i^P) \cdot W(R_S^{\text{avg}})$. Training parameters: Qwen-2.5-3B (Base and Instruct) backbones; BGE-large-en-v1.5 retriever over 2019 KILT Wikipedia with top-$k=5$; batch size 108 with learning rate $2 \times 10^{-6}$; rollout size $G=5$ at temperature $1.0$; clipping parameter $\epsilon=0.2$ and $\beta=0$; difficulty reweighting parameters $A=0.4, B=1.5, \rho_0=0.75, k=10.0$; consistency penalty weight $\lambda_p=0.1$; reward weights $w_t=0.6, w_s=0.3, w_r=0.3$. Models are trained on 3 NVIDIA H200 GPUs (2 for policy optimization, 1 for vLLM rollout generation) within 28 hours.

## Key Experimental Results

### Main Results

Evaluated across two in-domain benchmarks (HotpotQA, 2WikiMultiHopQA) and two out-of-domain benchmarks (MuSiQue, Bamboogle), TIRESRAG-R1 demonstrates substantial improvements over prior prompt-based, SFT, and outcome-supervised RL baselines.

| Dataset | Metric | TIRESRAG-R1-Instruct | Search-R1-Instruct (Prev. SOTA) | Gain |
|---|---|---|---|---|
| HotpotQA | EM / F1 / Judge | **41.0** / **54.2** / **56.0** | 37.4 / 49.3 / 50.4 | +3.6 / +4.9 / +5.6 |
| 2WikiMultiHopQA | EM / F1 / Judge | **52.8** / **59.6** / **61.4** | 47.6 / 51.7 / 53.4 | +5.2 / +7.9 / +8.0 |
| MuSiQue | EM / F1 / Judge | **19.4** / **30.0** / **27.4** | 16.2 / 23.7 / 21.0 | +3.2 / +6.3 / +6.4 |
| Bamboogle | EM / F1 / Judge | **44.0** / **54.7** / **52.8** | 40.2 / 50.3 / 47.4 | +3.8 / +4.4 / +5.4 |

On the base model backbone (Qwen-2.5-3B-Base), TIRESRAG-R1 achieves similar dominant gains (e.g., 2Wiki EM improving from 44.0 to 52.4; HotpotQA EM from 35.4 to 41.0). Compared to LeTS-Instruct (which reported HotpotQA EM 37.1, 2Wiki EM 41.0, and MuSiQue EM 17.5), TIRESRAG-R1 maintains clear superior margins across all metrics.

### Ablation Study

Ablations on Qwen2.5-3B-Instruct isolate the contributions of individual rewards and optimization components, evaluated on EM and Cover Exact Match (CEM):

| Config | HotpotQA (EM/CEM) | 2Wiki (EM/CEM) | MuSiQue (EM/CEM) | Bamboogle (EM/CEM) | Note |
|---|---|---|---|---|---|
| Full Model (TIRESRAG-R1) | **41.0** / **46.0** | **52.8** / **60.8** | **19.4** / **23.2** | **44.0** / **47.2** | Full system |
| w/o Filter | 18.8 / 26.8 | 21.4 / 28.8 | 6.0 / 9.4 | 19.2 / 25.6 | Training collapses late; average EM drops by >17 points |
| w/o Difficulty | 38.2 / 43.6 | 49.2 / 55.4 | 17.0 / 21.4 | 35.2 / 38.4 | Easy queries dilute optimization signals on hard queries |
| w/o Penalty | 38.0 / 44.2 | 44.2 / 52.0 | 15.6 / 19.0 | 39.2 / 43.2 | Divergent process and outcome advantages harm policy |
| w/o Reflect ($R_R$) | 37.8 / 41.2 | 44.6 / 53.8 | 10.8 / 15.2 | 32.8 / 37.6 | Severe degradation on complex OOD datasets like MuSiQue |
| w/o Sufficient ($R_S$) | 37.4 / 44.6 | 41.4 / 46.4 | 14.0 / 16.4 | 32.6 / 35.8 | Largest single-reward drop (-11.4 EM on 2Wiki and Bamboogle) |
| w/o Thinking ($R_T$) | 39.8 / 47.6 | 44.8 / 53.8 | 14.8 / 19.2 | 37.6 / 39.2 | Decreased reasoning coherence and evidence alignment |
| w/o Suff. & Reflect | 36.4 / 40.6 | 40.8 / 46.0 | 9.8 / 14.4 | 33.2 / 36.4 | Retaining only $R_T$ fails without retrieval guidance |
| Naive GRPO Baseline | 36.4 / 41.6 | 46.4 / 54.0 | 16.2 / 19.6 | 36.0 / 40.8 | Standard outcome-only reward optimization |

### Key Findings

- **Group filtering is vital for policy stability**: Removing the training group filter (w/o Filter) causes an average EM collapse of more than 17 points. Training dynamic curves show that Naive GRPO experiences sharp late-stage reward degradation as uninformative extreme groups inflate advantage variance, whereas filtering guarantees smooth, monotonic policy improvement.
- **Sufficiency supervision is the primary single reward pillar**: Eliminating context sufficiency $R_S$ triggers the sharpest performance drop among individual reward signals (-11.4 EM on 2Wiki and Bamboogle). Retaining $R_S$ alone outperforms retaining $R_T$ alone across all datasets, confirming that securing adequate factual evidence is the prerequisite for sound multi-step deduction.
- **Direct reduction in verified reasoning failure modes**: In a targeted re-evaluation of 50 fixed 2WikiMultiHopQA failure cases from Naive GRPO, TIRESRAG-R1 reduces the total error count from 50 to 35. Specifically, incorrect retrieved knowledge drops from 16 to 10, evidence-mismatched thinking drops from 6 to 4, faulty thinking processes drop from 10 to 6, and answer-reasoning inconsistency drops from 3 to 2.
- **Improved reasoning quality without computational overhead**: Despite adding reflection and sufficiency constraints, TIRESRAG-R1 generates slightly fewer tokens during inference (average thinking length drops from 287.1 to 274.8 tokens compared to Search-R1), keeps retrieval steps steady at 2.35, and achieves faster average per-instance latency (0.759s vs. 0.807s), proving that reflection internalizes into efficient first-pass reasoning.

## Highlights & Insights

- **Systematic taxonomy of RAG reasoning failures**: Rather than treating reasoning errors as an undifferentiated failure, the paper formalizes oversearch, undersearch, and reasoning-answer divergence, proving that 48% of multi-hop errors stem from faulty deduction or extraction even when retrieved evidence is sufficient.
- **Gold-conditioned sufficiency scoring**: By including the ground-truth answer $a^*$ alongside $(q, RD)$ in the evaluator LLM prompt, the framework solves the rampant false-positive problem in prior context sufficiency estimators, achieving a high Pearson correlation of 0.702 with human annotations.
- **Internalization of test-time reflection into training convergence**: Tracking reflection dynamics shows that reflection rates approach zero near training completion. The model learns to produce verified, consistent answers directly in its forward chain, confirming that the reflection reward acts as an effective scaffolding tool rather than a permanent inference bottleneck.

## Limitations & Future Work

- **Exploration limited to small 3B models**: Experiments are restricted to Qwen2.5-3B due to the compute demands of multi-dimensional reward rollouts. While gains are pronounced on compact models, scaling properties to 7B+ backbones remain to be investigated.
- **Superficial preference in thinking quality evaluation**: The thinking quality reward model achieves a moderate Pearson correlation of 0.579 with human annotators, indicating that evaluator LLMs may occasionally favor superficially fluent or well-structured formatting over genuine causal faithfulness.
- **Sparsity of natural reflection events**: Positive reflection occurrences (where an initial error is corrected by revision) comprise only 5.7% of failure cases during random rollout, yielding sparse gradient feedback for $R_R$. Future research could incorporate synthetic reflection-rich warm-up data via supervised fine-tuning.

## Related Work & Insights

- **vs Search-R1 / R1-Searcher**: Prior RL RAG models rely on pure outcome rewards or rigid format penalties that hurt 3B exploration; TIRESRAG-R1 explicitly supervises intermediate sufficiency and reasoning quality, actively mitigating premature undersearch.
- **vs LeTS**: LeTS uses step-level rewards and manual step splitting; TIRESRAG-R1 operates at the trajectory level with holistic sufficiency scoring, dynamic annealing, and explicit reflection to resolve answer-reasoning divergence.
- **vs RQ-RAG / Iter-RetGEN**: Traditional adaptive RAG pipelines rely on multi-module cascading and heuristic rules; TIRESRAG-R1 unifies thinking, searching, and reflective error-correction within a single policy under end-to-end RL.

## Rating

- Novelty: ⭐⭐⭐⭐ [Well-motivated trajectory-level supervision addressing undersearch and reasoning-answer mismatch via multi-dimensional rewards and reflection]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Evaluated across four multi-hop and three single-hop benchmarks, accompanied by rigorous ablations, training dynamics, human correlation, and case-level error reduction studies]
- Writing Quality: ⭐⭐⭐⭐⭐ [Clear problem formulation, solid mathematical notation, clean experimental presentation, and well-designed case analyses]
- Value: ⭐⭐⭐⭐ [Provides an effective, open-source reinforcement learning blueprint for training compact LLMs to perform dependable multi-step retrieval-augmented reasoning]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ACL 2026\] ChatR1: Reinforcement Learning for Conversational Reasoning and Retrieval Augmented Question Answering](../../ACL2026/information_retrieval/chatr1_reinforcement_learning_for_conversational_reasoning_and_retrieval_augment.md)
- [\[ACL 2026\] Learning to Extract Rational Evidence via Reinforcement Learning for Retrieval-Augmented Generation](../../ACL2026/information_retrieval/learning_to_extract_rational_evidence_via_reinforcement_learning_for_retrieval-a.md)

</div>

<!-- RELATED:END -->
