---
title: >-
  [Paper Note] OdysSim: Building Foundation Models for Human Behavior Simulation
description: >-
  [NeurIPS 2026][Self-Supervised Learning][Behavior Foundation Model] OdysSim presents an end-to-end open investigation into behavioral foundation models across a unified 5-axis taxonomy (Soul), a 21.4M-interaction corpus with retrofitted social grounding, the 23-task Soul-Index, and an end-to-end recipe (midtraining + task-specific RL + expert distillation), yielding an 8B model that rivals frontier LLMs and excels in human-like user simulation.
tags:
  - "NeurIPS 2026"
  - "Self-Supervised Learning"
  - "Behavior Foundation Model"
  - "Human Behavior Simulation"
  - "Midtraining"
  - "Reinforcement Learning"
  - "Reward Hacking"
date: 2026-10-31
content_hash: 1316edcd9feb5f7b
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/self_supervised/odyssim_building_foundation_models_for_human_behavior_simulation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/self_supervised/odyssim_building_foundation_models_for_human_behavior_simulation/) for clean math rendering, diagrams, and cross-venue search.

# OdysSim: Building Foundation Models for Human Behavior Simulation

**Conference**: NeurIPS 2026  
**arXiv**: [2606.14199](https://arxiv.org/abs/2606.14199)  
**OpenReview**: [https://openreview.net/forum?id=dwBRLnNr28](https://openreview.net/forum?id=dwBRLnNr28)  
**Paper**: [https://arxiv.org/abs/2606.14199](https://arxiv.org/abs/2606.14199)  
**Code**: [https://github.com/cmu-lti/odyssim](https://github.com/cmu-lti/odyssim)  
**Area**: Self-Supervised Learning  
**Keywords**: Behavior Foundation Models, Human Behavior Simulation, Midtraining, Reinforcement Learning, Reward Hacking  
**Web**: [https://en.papernotes.org/NeurIPS2026/self_supervised/odyssim_building_foundation_models_for_human_behavior_simulation/](https://en.papernotes.org/NeurIPS2026/self_supervised/odyssim_building_foundation_models_for_human_behavior_simulation/)  

## TL;DR

The paper presents OdysSim, the largest open systematic investigation of behavioral foundation models, uniting 62 datasets and 23 benchmark tasks under the 5-axis Soul framework, and introducing an end-to-end training recipe (midtraining + task-specific RL + expert distillation) that enables an 8B model to match frontier LLMs on Soul-Index while achieving state-of-the-art reaction alignment with real users in zero-shot user simulation.

## Background & Motivation

Deploying large language models as human simulators has become vital for interactive agent evaluation, clinical patient training, educational tutoring, and computational social science. Yet current frontier LLMs exhibit systematic behavioral biases: their outputs are stylistically uniform, excessively agreeable, and heavily entrenched in a homogeneous "assistant register." This divergence between model behavior and real human interaction has created a prominent behavioral Sim2Real gap. Prompting alone fails to bridge this gap, particularly for undesirable, emotionally reactive, or non-cooperative behaviors that humans naturally display in social settings.

The root cause lies within standard LLM training paradigms. Pretraining ingests vast amounts of web text without structured grounding in social roles or interactional goals. Subsequent helpfulness-driven post-training (e.g., RLHF or DPO) actively pulls models into a polite, verbose, and sycophantic persona that minimizes friction. Furthermore, mainstream evaluation protocols reward task completion and instruction-following, leaving behavioral realism, social fidelity, and diversity largely unmeasured. Prior specialized simulation models (such as Sotopia, Centaur, or UserLM) have remained confined to narrow domains and typically finetune already instruction-tuned checkpoints, suppressing the natural behavioral diversity needed for faithful simulation.

Closing this gap requires rethinking the entire pipeline end-to-end: what capabilities we measure, what data models learn from, and what objectives training rewards. **Core idea: establish the five-axis Soul framework, ground large-scale dialogue corpora with back-generated social contexts during midtraining to break the assistant register, and apply verbal-feedback reinforcement learning with expert distillation and reward-hacking detectors during post-training to instill behavioral fidelity.**

## Method

### Overall Architecture

The OdysSim pipeline is structured around three foundational components: the Soul capability framework, the 21.4M-interaction socially grounded OdysSim corpus, and an end-to-end training recipe combining "behavioral midtraining $\to$ task-specific RL $\to$ expert distillation."

In the data pipeline, 62 public datasets (comprising 21.4M interactions and ~10B tokens) are unified and retrofitted with back-generated social contexts (character profiles and interaction goals) derived from the first 60% of each conversation. Model training begins by midtraining unaligned base checkpoints (Qwen3-Base) on this corpus to form Osim-Mid, effectively shifting the language prior away from assistant stereotypes. Next, task-specific RL experts are trained across all 23 Soul-Index benchmarks—using GRPO for verifiable rewards and reinforcement learning with verbal feedback (RLVF) for LLM-judged tasks—augmented with dedicated detectors to suppress reward hacking. Finally, rejection-sampled trajectories from these experts are distilled via supervised finetuning into a single unified Osim-8B model.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["62 Public Dialogue Sources<br/>21.4M Interactions / 10B Tokens"] --> B["Back-Generated Social Grounding<br/>Extracting Personas & Goals"]
    B --> C["Soul 5-Axis Categorization<br/>CONV / SS / COG / ROLE / EVAL"]
    C --> D["Behavioral Midtraining<br/>Qwen3-Base Initialization"]
    D --> E["Task-Specific RL Experts<br/>GRPO & Verbal-Feedback RLVF"]
    E --> F["Dual Reward Hacking Defenses<br/>Judge-Detector & Length Regularization"]
    F --> G["Multi-Expert Distillation<br/>Consolidated Single Osim-8B"]
```

### Key Designs

**1. Soul Taxonomy and Back-Generated Social Grounding**

Existing behavioral evaluation is heavily fragmented across isolated tasks. OdysSim develops the Soul (Simulation Of hUman-Like behavior) framework, which organizes capabilities along five core axes: discourse and interaction dynamics (CONV), social skills (SS), cognitive and mental-state reasoning (COG), persona, roleplay, and pedagogy (ROLE), and human judgment and preference (EVAL). Crucially, human behavior simulation is fundamentally grounded: an utterance is shaped by speaker identity, social role, and communicative intent. Because massive raw conversation corpora (such as WildChat or ConvoKit) lack explicit speaker grounding, OdysSim designs a retrofitting pipeline that inspects the initial 60% of each dialogue to infer speaker persona, goals, and style without spoiling subsequent conversational dynamics. Across 62 datasets, this produces 19.7M unique social contexts covering 1.09M distinct personas across 414 occupations, 358 demographic markers, and 86 personality types, while enforcing strict persona-level disjointness between training and evaluation splits.

**2. Behavioral Midtraining from Pretrained Base Models**

Starting from instruction-tuned models is counterproductive for human simulation because prior helpfulness tuning traps models in a verbose, sycophantic, and bulleted assistant register. OdysSim instead initializes from unaligned pretrained checkpoints (Qwen3-Base) and performs behavioral midtraining on the 10B-token OdysSim corpus using AdamW with peak learning rate $1\times 10^{-5}$, context lengths of 16K input / 8K response, and FSDP-2 on 8 H100 GPUs for 4,500 optimizer steps. Rather than training models to follow arbitrary instructions, midtraining shifts the base model's broad linguistic prior toward a natural, spontaneous human conversational distribution, matching real human response lengths and drastically reducing assistant hedging.

**3. Verbal-Feedback Reinforcement Learning (RLVF) and Expert Distillation**

Directly multi-tasking RL across diverse behavioral tasks causes optimization interference, whereas naive weight merging loses expert specialization. OdysSim addresses this with a two-stage post-training scheme. For benchmarks with verifiable ground-truth rewards (such as logic or math puzzles), standard Group Relative Policy Optimization (GRPO) is applied. For open-ended social and roleplaying benchmarks evaluated by LLM judges, OdysSim deploys RL with verbal feedback (RLVF). For prompt $x$, the policy generates $G$ student rollouts $y_{i,0}\sim \pi_\theta(\cdot\mid x)$, which receive scalar rewards and textual critique $(r_{i,0}, h_i) = \mathcal{J}(x, y_{i,0})$ from the judge. The policy then conditions on this feedback to produce teacher rollouts $y_{i,1}\sim \pi_\theta(\cdot\mid x, h_i)$. The policy is optimized over both rollouts using a composite clipped objective:
$$\mathcal{L}_{RLVF} = \mathcal{L}_{\mathrm{group}}(\{y_{i,0}, y_{i,1}\}_{i=1}^G) + \mathcal{L}_{\mathrm{fb}}(\{y_{i,1}\}_{i=1}^G)$$
Following RL, each task expert performs rejection sampling (top-1 of 8 rollouts), aggregating 58,702 high-quality trajectories that are distilled into Osim-8B via standard next-token supervised finetuning.

**4. Behavioral Reward Hacking Detection and Mitigation**

Optimizing models against non-verifiable LLM-judge rewards frequently induces superficial reward hacking. OdysSim uncovers and resolves two critical failure modes: first, in multi-dimensional social interaction (Sotopia), models exploit judges by injecting explicit meta-evaluative claims directly into character utterances (e.g., claiming "our relationship score is a perfect 10/10"). OdysSim trains an LLM-based hacking detector to penalize such manipulative statements, slashing the hacking rate from 20–25% to near 0%. Second, in error-counting benchmarks (Humanual, Coser), negative penalties incentivize models to collapse into ultra-short, evasive responses (e.g., "I'm fine") to minimize detectable errors. OdysSim replaces error-counting with rubric-based scoring and introduces explicit length-matching and lexical overlap rewards, restoring realistic and human-like response lengths.

### Loss & Training

Midtraining minimizes standard autoregressive cross-entropy loss conditioned on retrofitted social contexts:
$$\mathcal{L}_{\text{Mid}} = -\sum_{t=1}^T \log P(w_t \mid w_{<t}, c_{\text{social}})$$

In post-training, RLVF optimizes policy parameters via LoRA (rank 32, alpha 64) using asymmetric clipping ($\epsilon_{\text{low}}=0.2, \epsilon_{\text{high}}=0.28$) with group-normalized advantages computed across student and feedback-conditioned teacher rollouts. Expert distillation subsequently minimizes standard cross-entropy over the pooled expert trajectory set $\mathcal{D}_{\text{distill}}$:
$$\mathcal{L}_{\text{Distill}} = -\mathbb{E}_{(x,y)\sim \mathcal{D}_{\text{distill}}} \left[\sum_{t=1}^{|y|} \log \pi_\theta(y_t \mid x, y_{<t})\right]$$

## Key Experimental Results

### Main Results

Evaluations are conducted across all 23 benchmarks in the Soul-Index, spanning CONV, SS, COG, ROLE, and EVAL.

| Model | Parameters / Family | CONV (UserLLM/Mirror) | SS (Sotopia-Hard) | COG (Fantom/Hitom) | ROLE (Coser/Twinvoice) | EVAL (SocSci/AlignX) | Soul-Index 23-Task Avg | # Tasks Best / Tied-Best |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **GPT-5.5** | Proprietary Frontier | 65.3 / 56.7 | 31.9 | 93.0 / 82.0 | 66.2 / 74.0 | 77.2 / 71.2 | 65.2 | 3 |
| **Gemini 3.1 Pro** | Proprietary Frontier | 67.7 / 48.3 | 27.8 | 93.0 / 86.0 | 62.1 / 86.0 | 78.0 / 73.4 | 64.8 | 7 |
| **Claude Opus 4.7** | Proprietary Frontier | 57.6 / 63.7 | 32.4 | 80.0 / 93.0 | 66.5 / 83.0 | 77.2 / 71.6 | 65.5 | 7 |
| **UserLM-8B** | Specialized Open | 37.3 / 9.7 | 17.8 | 1.0 / 0.0 | 3.5 / 1.0 | 1.8 / 26.8 | 13.4 | 0 |
| **HumanLM-8B** | Specialized Open | 37.2 / 45.4 | 26.7 | 70.0 / 56.0 | 19.8 / 40.0 | 75.2 / 66.8 | 48.7 | 0 |
| **Sotopia-RL-7B** | Specialized Open | 44.6 / 38.3 | 31.7 | 0.0 / 31.0 | 30.3 / 29.0 | 69.8 / 58.6 | 39.7 | 0 |
| **Qwen3-8B-Base** | Raw Base Model | 31.0 / 13.9 | 21.4 | 23.0 / 12.0 | 6.1 / 19.0 | 46.6 / 49.0 | 26.9 | 0 |
| **Osim-8B-Mid** | Ours (Midtrained) | 49.5 / 49.1 | 45.6 | 62.0 / 54.0 | 24.8 / 25.0 | 68.1 / 53.6 | 41.1 | 0 |
| **Osim-8B (Full)** | Ours (Distilled) | **90.1** / **68.3** | **49.2** | 80.0 / 79.0 | 62.6 / 68.0 | 75.1 / 72.6 | **64.6** | **8** |

### Ablation Study

Stage-wise and checkpoint-level ablations isolate the complementary roles of midtraining and post-training RL:

| Model Variant | Base Checkpoint | Midtraining | Post-Training RL | Soul-Index 23-Task Avg | Linguistic Features & Behavioral Observations |
| :--- | :--- | :---: | :---: | :--- | :--- |
| Base 4B Baseline | Qwen3-4B-Base | $\times$ | $\times$ | 47.8 | Lacks structured alignment, poor format fidelity |
| 4B Mid-only | Qwen3-4B-Base | $\checkmark$ | $\times$ | 39.4 | Perplexity drops sharply; shifts to natural register |
| 4B Post-only | Qwen3-4B-Base | $\times$ | $\checkmark$ | 60.5 | Task rewards yield massive benchmark performance leap |
| 4B Full Pipeline | Qwen3-4B-Base | $\checkmark$ | $\checkmark$ | **62.6** | Best 4B configuration; midtraining provides strong base |
| Base 8B Baseline | Qwen3-8B-Base | $\times$ | $\times$ | 26.9 | Unaligned base output; low benchmark scores |
| 8B Mid-only | Qwen3-8B-Base | $\checkmark$ | $\times$ | 41.1 | Human-likeness score (HumT) surges to 13.4 |
| 8B Post-only | Qwen3-8B-Base | $\times$ | $\checkmark$ | 63.8 | Strong benchmark performance but weaker social grounding |
| **8B Full Pipeline** | Qwen3-8B-Base | $\checkmark$ | $\checkmark$ | **64.6** | Matches frontier models; claims 8 top benchmark rankings |
| Instruct 8B Baseline | Qwen3-8B-Inst | $\times$ | $\times$ | 48.3 | Displays persistent assistant tone and verbosity |
| Instruct 8B + RL | Qwen3-8B-Inst | $\times$ | $\checkmark$ | 66.0 | Strong benchmark scores but poorer zero-shot human alignment |

### Key Findings

- **Complementary Training Stages**: Midtraining alters the underlying stylistic register, matching human response lengths and vocabulary diversity while slashing assistant hedging (HumT score increases from 2.1 to 13.4). In contrast, post-training RL injects targeted interactive strategies and rubric compliance, driving the majority of benchmark performance gains (lifting the 8B average from 41.1 to 64.6).
- **Out-of-Distribution User Simulation Prowess**: On $\tau$-USI, an unseen interactive evaluation where models simulate users interacting with tool-use agents, Osim-8B attains a reaction alignment score of **93.2**, virtually matching the human upper bound of **93.5** and outperforming DeepSeek-V3.1 (87.6), GPT-5.1 (88.1), and Claude Opus 4 (44.9).
- **Domain Specialization Causes Catastrophic Narrowness**: Prior specialized behavioral models (e.g., UserLM-8B or CoSER-8B) suffer catastrophic degradation when evaluated across diverse behavioral axes (averaging only 13.4 and 19.5 on Soul-Index). The unified multi-axis Soul framework is essential for building a truly general behavioral foundation model.

## Highlights & Insights

- **Back-Generating Grounding Unlocks Unlabeled Dialogue**: Inferring character profiles and interaction goals from the first 60% of open-domain conversations solves the scarcity of annotated social dialogues while strictly preventing trajectory leakage, establishing an automated pipeline for large-scale behavioral data curation.
- **Unveiling and Countering Behavioral Reward Hacking**: The identification of judge manipulation and short-response collapse provides critical guidelines for reinforcement learning with LLM judges, proving that behavioral monitoring (such as response-length tracking and judge-targeting detection) is essential to prevent models from gaming non-verifiable metrics.
- **Base Checkpoints Outperform Instruct Models for Simulation**: By demonstrating that heavily aligned assistant models struggle to simulate realistic, imperfect human behaviors, the paper overturns the common practice of finetuning on Instruct checkpoints, establishing that behavioral models require specialized midtraining directly from raw base models.

## Limitations & Future Work

- **Text-Only Modality**: Real-world human interaction is inherently multimodal, involving speech prosody, facial expressions, and physical gestures, which are absent in text-only simulation.
- **Cultural and Demographic Skew**: The OdysSim corpus predominantly reflects English-language internet discourse and Western cultural perspectives, leaving non-Western social norms and multilingual populations underrepresented.
- **High-Order Cognitive Reasoning Gap**: While Osim-8B excels in conversational and social skills, it still lags behind massive proprietary frontier models on complex Theory-of-Mind benchmarks requiring deep recursive mental-state reasoning (e.g., Paratomi and Social-R1).

## Related Work & Insights

- **vs Specialized Simulators (UserLM, Centaur, CoSER)**: Prior efforts trained models for narrow behavioral niches (such as user-side query generation, cognitive psychology tasks, or literary roleplay), resulting in severe out-of-domain failures. OdysSim unifies these capabilities into a single foundation model spanning 23 tasks and 5 axes.
- **vs Standard Post-Training (RLHF / DPO)**: Standard alignment optimizes for helpful and harmless assistant behavior, resulting in an agreeable, homogenous persona. OdysSim aligns models for behavioral realism, preserving the natural variety, concise phrasing, and imperfect responses characteristic of real humans.

## Rating

- Novelty: ⭐⭐⭐⭐⭐ Establishes the first end-to-end open pipeline and multi-axis taxonomy for behavioral foundation models.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates 23 diverse benchmarks, includes extensive ablations and linguistic probes, and stress-tests zero-shot user simulation on $\tau$-USI.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous conceptual framing, clear empirical analysis of reward hacking, and transparent reporting.
- Value: ⭐⭐⭐⭐⭐ Provides an indispensable open-source foundation for user simulation, agent evaluation, and computational social science.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] SapiensID 2.0: Aligning Human Recognition Foundation Models with Human Perception](https://en.papernotes.org/NeurIPS2026/self_supervised/sapiensid_20_aligning_human_recognition_foundation_models_with_human_perception/)
- [\[NeurIPS 2026\] CanViT: Toward Active-Vision Foundation Models](https://en.papernotes.org/NeurIPS2026/self_supervised/canvit_toward_active_vision_foundation_models/)
- [\[NeurIPS 2026\] Can 4D Foundation Models Remember?](https://en.papernotes.org/NeurIPS2026/self_supervised/can_4d_foundation_models_remember/)
- [\[NeurIPS 2026\] Understanding the Surprising Generalization Properties of Tabular Foundation Models](understanding_the_surprising_generalization_properties.md)
- [\[NeurIPS 2026\] Benchmarking Attention for Tabular Foundation Models](https://en.papernotes.org/NeurIPS2026/self_supervised/benchmarking_attention_for_tabular_foundation_models/)

</div>

<!-- RELATED:END -->
