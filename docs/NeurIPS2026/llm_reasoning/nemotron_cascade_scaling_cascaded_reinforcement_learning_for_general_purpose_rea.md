---
title: >-
  [Paper Note] Nemotron-Cascade: Scaling Cascaded Reinforcement Learning for
  General-Purpose Reasoning Models
distinctions: [Best Paper, Oral]
description: >-
  [NeurIPS 2026][LLM Reasoning][Cascaded Reinforcement Learning] Introduces
  Cascade RL to sequentially optimize RLHF, instruction following, math, code,
  and SWE repair. The unified 8B model switches modes per turn, while the
  dedicated 14B thinking model beats its SFT teacher DeepSeek-R1-0528 on the
  tested LiveCodeBench v5, v6, and Pro splits.
tags:
  - NeurIPS 2026
  - LLM Reasoning
  - Cascaded Reinforcement Learning
  - General-Purpose Reasoning
  - Test-Time Scaling
date: 2026-12-19
content_hash: 3583992619eb5837
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_reasoning/nemotron_cascade_scaling_cascaded_reinforcement_learning_for_general_purpose_rea/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_reasoning/nemotron_cascade_scaling_cascaded_reinforcement_learning_for_general_purpose_rea/) for clean math rendering, diagrams, and cross-venue search.

# Nemotron-Cascade: Scaling Cascaded Reinforcement Learning for General-Purpose Reasoning Models

**Conference**: NeurIPS 2026  
**arXiv**: [2512.13607](https://arxiv.org/abs/2512.13607)  
**Code**: [https://huggingface.co/collections/nvidia/nemotron-cascade](https://huggingface.co/collections/nvidia/nemotron-cascade)  
**Area**: LLM Reasoning  
**Keywords**: Cascaded Reinforcement Learning, General-Purpose Reasoning Models, Thinking Mode Switching, Software Engineering Repair, Competitive Programming  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_reasoning/nemotron_cascade_scaling_cascaded_reinforcement_learning_for_general_purpose_rea/](https://en.papernotes.org/NeurIPS2026/llm_reasoning/nemotron_cascade_scaling_cascaded_reinforcement_learning_for_general_purpose_rea/)  

## TL;DR
Nemotron-Cascade trains an 8B model with switchable thinking modes and a dedicated 14B thinking model by sequencing reinforcement learning across preference alignment, instruction following, math, competitive programming, and software engineering. The 14B model outperforms its supervised fine-tuning teacher, DeepSeek-R1-0528, on LiveCodeBench v5, v6, and Pro.

## Background & Motivation
Building general-purpose large language models with deep reasoning capabilities has become the central frontier of post-training research. Mainstream approaches such as DeepSeek-R1 and Qwen3 predominantly rely on large-scale joint reinforcement learning across blended prompt distributions spanning math, competitive coding, tool calling, alignment, and software engineering. However, mixing these heterogeneous domains within a unified RL training loop introduces severe infrastructure and optimization bottlenecks: tasks exhibit drastic disparities in generation lengths (from short conversational responses to multi-tens-of-thousands reasoning tokens), verification latencies (instant rule-based math checks versus execution sandboxes and heavy Docker-based software test suites), and reward dynamics. This heterogeneity causes distributed GPU underutilization, complicates training curricula, and forces suboptimal compromise across hyperparameters.

Simultaneously, the research landscape remains fractured between dedicated thinking models that generate extensive chain-of-thought tokens (e.g., OpenAI o1/o3, DeepSeek-R1) and non-thinking instruct models designed for concise, latency-sensitive outputs. When researchers attempt to build unified reasoning models capable of serving both modes within a single set of weights, smaller models (such as 7B-14B scales) routinely suffer from severe performance gaps in thinking mode compared to dedicated reasoning counterparts. This tension between general multi-turn conversational utility and frontier reasoning depth has frequently forced teams to revert to distributing separate specialized checkpoints or employing external routing heuristics.

To address these core tensions, this work explores an alternative post-training paradigm: cross-domain reinforcement learning does not require simultaneous blending of all prompt distributions. The paper compares checkpoints across stages to test whether earlier skills persist and help later tasks. Some metrics improve through transfer, while others decline. **Core idea: train unified and dedicated reasoning models through sequential domain-wise Cascaded Reinforcement Learning (Cascade RL—spanning RLHF, IF-RL, Math RL, Code RL, and SWE RL), assigning each domain a suited reward and response budget while using paired dual-mode SFT and half-half RLHF batches to support both thinking and non-thinking modes within one set of weights.**

## Method

### Overall Architecture

Nemotron-Cascade starts from Qwen3-8B-Base or Qwen3-14B-Base. It applies two-stage supervised fine-tuning (SFT), followed by preference and instruction alignment, math and competitive code RL, and finally execution-free SWE RL. Each stage passes its model checkpoint to the next; prompts and verifiers from different domains do not share a training batch. Solid arrows show the training order; the dashed arrow shows how the resulting checkpoint is used at inference time. The unified 8B model can switch modes each turn without routing between models.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Qwen3 base model"] --> B["Two-Stage SFT<br/>16K → 32K"]
    B --> C["Preference and Instruction Alignment<br/>RLHF → IF-RL"]
    C --> D["Math and Competitive Code RL<br/>Symbolic checks → test-based rewards"]
    D --> E["Execution-Free SWE RL<br/>Patch similarity reward"]
    E --> F["Final checkpoint<br/>Unified 8B or dedicated thinking variant"]
    F -.->|Inference| G["Unified: mode set each turn<br/>Dedicated: always thinking mode"]
```

### Key Designs

**1. Two-Stage SFT: Pair two answers with the same general-domain prompt**

The unified model needs to learn to answer the same request in either mode, rather than infer the mode from the task category. At 16K, DeepSeek-R1-0528 and DeepSeek-V3-0324 provide paired thinking and non-thinking responses to general-domain prompts; math, science, and code use thinking data only. The 32K stage retains the general-domain data, substitutes longer reasoning examples, and adds tool use and Agentless software engineering data. The unified variant selects the mode with `/think` or `/no_think` on each user turn; the dedicated thinking variant does not train on non-thinking responses. Table 2 compares two 8B models that share the same thinking data, rather than comparing 8B with 14B to estimate the cost of supporting both modes.

**2. Preference and Instruction Alignment: Train for answer quality before enforcing strict constraints**

RLHF scores responses with a scalar preference model based on Qwen2.5-72B-Instruct. For thinking-mode responses, the reward model normally sees the final answer, not the full chain of thought. The unified variant splits the prompts in each batch evenly between modes, while the dedicated variant uses thinking mode only. Math and competitive programming prompts are held back for domain verifiers that can assess them more reliably. Even so, unified 8B improves from 59.2 to 70.2 on LiveCodeBench v5, while strict IFEval drops from 70.8 to 50.1 (Tables 2 and 4). Preference scores cannot replace hard constraint checks.

IF-RL then checks instruction compliance with rules. The unified variant trains only in non-thinking mode at this stage to limit interference with preference alignment. For dedicated thinking models, the rule acts as a gate: a failed check earns zero, and a passing answer earns 1 plus a sigmoid bonus computed from its standardized preference score within the group. Passing the rule does not make an answer the best one. Strict IFEval rebounds to 90.4 for unified 8B, while ArenaHard drops from 90.1 to 88.0 (Tables 4 and 5): stages can produce both transfer and trade-offs.

**3. Math and Competitive Code RL: Separate stages with different verification costs and length budgets**

Math RL checks final answers with symbolic rules. The 8B models start with a 24K response budget and skip candidates that hit the limit rather than immediately penalizing a large number of truncated responses. The 32K stage stops skipping overlong candidates, and the final 40K stage allows longer reasoning on hard problems. The 14B model instead moves directly from 28K to 40K. After each epoch, problems answered entirely correctly or incorrectly are temporarily filtered out based on that epoch’s verification results, then resampled with probabilities of 1% and 10%, respectively. Identical rewards for every response to a prompt leave no useful relative learning signal within the group.

Code RL starts from the Math RL checkpoint and rewards solutions only when all contest tests pass. It can use its own response budget and sampling settings; verification runs asynchronously, without sharing batches with faster symbolic math checks. The paper's evidence for cross-domain retention comes from stage-by-stage checkpoint comparisons; it does not imply that sequential training is immune to forgetting. SFT and RL prompts are strictly disjoint, whereas overlap across RL domains is minimized rather than ruled out in general.

**4. Execution-Free SWE RL: Score training candidates against a reference patch**

The final stage trains code repair without running software tests for every training candidate. An exact lexical match to the reference patch earns 1, leaving the original code unchanged earns 0, and a patch that cannot be parsed earns −1. Otherwise, Kimi-Dev-72B judges semantic similarity to the reference patch, and the probability it assigns to `YES` is the reward. This score is a proxy for functional correctness, not execution-based verification. To narrow the gap between training on reference files and evaluating on retrieved files, training also includes multi-file contexts with irrelevant files. Section 4.7.2 describes an input curriculum from 16K to 24K with a fixed 16K output budget; §7.3 separately reports final training-data prompt caps of 24K for 8B and 32K for 14B. Execution-free refers to the training reward only: the test-time patch selection in §7.4 still uses execution checks.

### Loss & Training

All RL stages use strictly on-policy Group Relative Policy Optimization (GRPO). The current policy samples a group of responses to the same prompt, standardizes each response's advantage using the group's reward mean and standard deviation, and applies that advantage to every token in the response. Each sampled batch is used for one policy update; the loss is aggregated over tokens rather than averaging each response first and weighting responses equally. There is no KL regularization. The stages share the update rule, not the prompts, rewards, or length budgets.

## Key Experimental Results

### Main Results
The results below come from Table 1 and §7.4. The dedicated 14B thinking model beats its SFT teacher DeepSeek-R1-0528 on all four listed LiveCodeBench splits, but trails it on both AIME years and on single-generation SWE-bench Verified solve rate.

Accuracy and solve rates are percentages. ArenaHard is an LLM-judged relative preference score without style control. `avg@k` averages single-generation success over $k$ samples per problem; it is not `pass@k`, which counts a problem if any sample succeeds. SWE `best@32` instead uses tests to select one of 32 candidates and measures the resulting solve rate; it does not use ground truth to pick a successful candidate.

See Appendix B for inference settings. Cascade uses a 64K output budget, temperature 0.6, and top-p 0.95 for knowledge reasoning, AIME, and LiveCodeBench, and a 32K output budget for SWE. For unified models, Table 1's caption takes the better mode for IFEval and IFBench, whereas Appendix B describes non-thinking and thinking mode, respectively. Baseline results are taken from official reports where available, so inference settings should not be assumed identical.

| Benchmark | Metric | Qwen3-8B | Qwen3-14B | DeepSeek-R1-0528 (671B) | Nemotron-Cascade-8B | Nemotron-Cascade-14B-Thinking |
|---|---|---|---|---|---|---|
| MMLU | pass@1 (EM) | 83.0 | 84.9 | 89.9 | 83.7 | 85.1 |
| MMLU-Pro | pass@1 (EM) | 75.1 | 77.6 | 85.0 | 75.7 | 77.0 |
| GPQA-Diamond | pass@1 (avg@8) | 62.0 | 64.0 | 81.0 | 66.5 | 69.6 |
| ArenaHard | Judge preference score | 85.8 | 91.7 | 95.1 | 87.9 | 89.5 |
| IFEval (prompt strict) | pass@1 (avg@8) | 85.0 | 85.4 | 84.1 | 90.2 | 81.9 |
| IFBench | pass@1 (avg@8) | 34.4 | 33.7 | 38.0 | 40.8 | 41.7 |
| AIME 2024 | pass@1 (avg@64) | 76.0 | 79.3 | 91.4 | 89.5 | 89.7 |
| AIME 2025 | pass@1 (avg@64) | 67.3 | 70.4 | 87.5 | 80.1 | 83.3 |
| LiveCodeBench v5 | pass@1 (avg@8) | 61.2 | 65.2 | 74.8 | 74.3 | 77.5 |
| LiveCodeBench v6 | pass@1 (avg@8) | 58.3 | 63.5 | 73.3 | 71.1 | 74.6 |
| LCB Pro 25Q2 (Easy) | pass@1 (avg@8) | 46.1 | 53.6 | 63.9 | 65.7 | 68.9 |
| LCB Pro 25Q2 (Med) | pass@1 (avg@8) | 2.2 | 2.6 | 7.0 | 6.4 | 10.5 |
| SWE-bench Verified | pass@1 (avg@4) | 20.5 | 27.4 | 57.6 | 37.2 | 43.1 |
| SWE-bench TTS | best@32 | - | - | - | 43.6 | 53.8 |

### Ablation Study: Comparing Cascade Checkpoints
The table collects the unified 8B checkpoints from Tables 2 and 4–8. IFEval uses non-thinking mode; the other columns use thinking mode. This tracks one training sequence, not a compute-matched comparison against mixed-domain training, and does not isolate the causal effect of removing or reordering stages.

| Training Stage | ArenaHard | IFEval (strict) | AIME 2024 | AIME 2025 | LCB v5 | LCB v6 | SWE-bench |
|---|---|---|---|---|---|---|---|
| SFT Base Model | 70.0 | 70.8 | 83.6 | 72.8 | 59.2 | 56.7 | 26.1 |
| + Stage 1: RLHF | 90.1 | 50.1 | 86.1 | 75.0 | 70.2 | 67.2 | 28.2 |
| + Stage 2: IF-RL | 88.0 | 90.4 | 86.2 | 75.2 | 70.2 | 66.7 | 28.3 |
| + Stage 3: Math RL | 87.0 | 92.1 | 90.2 | 81.9 | 70.6 | 67.4 | 30.6 |
| + Stage 4: Code RL | 87.8 | 90.7 | 89.1 | 80.5 | 75.3 | 71.5 | 31.6 |
| + Stage 5: SWE RL (Final) | 87.9 | 90.2 | 89.5 | 80.1 | 74.3 | 71.1 | 37.2 |

### Key Findings
- **Preference alignment transfers, but with a trade-off**: Without math or competitive programming prompts in RLHF, unified 8B still gains 2.5 percentage points on AIME 2024 and 11.0 on LCB v5, but loses 20.7 on IFEval. Figure 8 shows higher LCB v6 accuracy with fewer reasoning tokens after RLHF; it does not establish that shorter reasoning alone caused the gain.
- **Retention does not mean no regressions**: From Math RL to Code RL, LCB v5 rises from 70.6% to 75.3%, while AIME 2025 falls from 81.9% to 80.5%. The explanation in §4.1.1 relies on behaviors that remain useful across tasks and rewards that do not sharply conflict. It is a proposed mechanism, not a theorem against forgetting.
- **Execution-free rewards and test-time selection are separate results**: Table 12 uses an intermediate 14B model without math or code RL. With the top four retrieved files and no reward shaping, semantic similarity beats lexical similarity by 1.1 percentage points on avg@4 (42.3% vs. 41.2%). The final 14B's 43.1% is its average single-generation SWE-bench Verified solve rate; 53.8% is best@32 with execution-based selection, not a comparison at the same generation budget.

## Highlights & Insights
- **Two output modes can share one set of weights**: In §6.1, splitting batches evenly gives the strongest overall results among the tested 8B RLHF settings. The final unified and dedicated 8B models score 71.1% and 71.4% on LCB v6, respectively (Table 9). Close scores do not imply parity on every metric or show that the batch split alone closed the gap.
- **Training and inference can use different verification budgets**: SWE RL scores candidates against reference patches instead of executing tests for each training candidate, but still needs reference patches and a semantic scorer. Inference can spend more on execution-based selection.
- **IOI is a feedback-assisted contest evaluation**: The 14B thinking model scores 343.37 points on IOI 2025, a silver-medal-level result. The evaluation in §5.1 uses official judge feedback and up to 50 submissions per problem. This is not a single-generation score or an awarded medal.

## Limitations & Future Work
- **SWE results depend on the evaluation scaffold**: Agentless provides file localization and patch selection. The results do not establish that the model can plan long-horizon repository interactions on its own.
- **Longer training inputs do not always help**: In Table 13, raising the training prompt cap from 32K to 40K reduces avg@4 with the top four retrieved files from 42.7% to 41.5%. This is a training-data ablation on a specific intermediate 14B model. Noisier inputs and limited long-context capacity are proposed explanations, not demonstrated causes.
- **Future work**: The authors propose studying how to train SWE reward models and how to make preference rewards more reliable on strict instruction constraints.

## Related Work & Insights
- **vs DeepSeek-R1 / Qwen3**: These approaches mix prompts from different domains during reasoning RL. Cascade RL optimizes the domains in sequence, allowing different budgets and verifiers. The reported baselines do not isolate performance or efficiency differences caused by training order.
- **vs AceReason-Nemotron / DeepScaleR**: Prior open RLVR efforts focus primarily on math and algorithmic coding; Nemotron-Cascade extends this line of work into a unified open post-training recipe covering preference alignment, instruction constraints, math, competitive coding, and software repair.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Scales sequential cascaded RL from math/code across preference alignment, instruction following, math, competitive coding, and software engineering, demonstrating a viable domain-wise post-training paradigm for general-purpose reasoning models (though without a compute-matched mixed-domain baseline).
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Covers 8B and 14B models with stage-by-stage checkpoint comparisons across all five RL stages, targeted RLHF/code/SWE ablations, and broad evaluation including SWE-bench Verified and IOI 2025.
- Writing Quality: ⭐⭐⭐⭐⭐ Well-structured and transparent, detailing training recipes, hyperparameters, data curation, and empirical analyses.
- Value: ⭐⭐⭐⭐⭐ Releases model weights, training data, and full post-training recipes, offering a reproducible reference for building unified and dedicated thinking general-purpose reasoning models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] SARL: Label-Free Reinforcement Learning by Rewarding Reasoning Topology](https://en.papernotes.org/NeurIPS2026/llm_reasoning/sarl_label-free_reinforcement_learning_by_rewarding_reasoning_topology/)
- [\[NeurIPS 2026\] Test Time Scaling with Diffusion Language Models via Reward Guided Stitching](https://en.papernotes.org/NeurIPS2026/llm_reasoning/test_time_scaling_with_diffusion_language_models_via_reward_guided_stitching/)
- [\[NeurIPS 2026\] KV-PRM: Efficient Process Reward Modeling via KV-Cache Transfer for Multi-Agent Test-Time Scaling](https://en.papernotes.org/NeurIPS2026/llm_reasoning/kv_prm_efficient_process_reward_modeling_via_kv_cache_transfer_for_multi_agent_t/)
- [\[NeurIPS 2026\] Decoding the Critique Mechanism in Large Reasoning Models](https://en.papernotes.org/NeurIPS2026/llm_reasoning/decoding_the_critique_mechanism_in_large_reasoning_models/)
- [\[NeurIPS 2026\] Consilience for Verifier-Free Test-Time Scaling](https://en.papernotes.org/NeurIPS2026/llm_reasoning/consilience_for_verifier_free_test_time_scaling/)

</div>

<!-- RELATED:END -->
