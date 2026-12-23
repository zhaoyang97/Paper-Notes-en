---
title: >-
  [Paper Note] PrivacyAlign: Contextual Privacy Alignment for LLM Agents
description: >-
  [ICLR 2027][LLM Safety][Contextual Privacy] Introduces PrivacyAlign, a human-annotated dataset of 1,350 agentic privacy scenarios, and annotation-conditioned pairwise reward modeling for RL, aligning 4B-8B open-weight LLM agents to reduce leakage without excessive omission.
tags:
  - ICLR 2027
  - LLM Safety
  - Contextual Privacy
  - LLM Agent
  - Annotation-Conditioned Reward Modeling
date: 2026-12-19
content_hash: 17cf14cb8419ba56
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_safety/privacyalign_contextual_privacy_alignment_for_llm_agents/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_safety/privacyalign_contextual_privacy_alignment_for_llm_agents/) for clean math rendering, diagrams, and cross-venue search.

# PrivacyAlign: Contextual Privacy Alignment for LLM Agents

**Conference**: ICLR 2027  
**arXiv**: [2606.21710](https://arxiv.org/abs/2606.21710)  
**OpenReview**: [https://openreview.net/forum?id=DaxTQCSuCf](https://openreview.net/forum?id=DaxTQCSuCf)  
**Paper**: [Project Page](https://privacyalign.github.io/)  
**Area**: LLM Safety  
**Keywords**: Contextual Privacy, LLM Agent, Privacy Alignment, Annotation-Conditioned Reward Modeling, Reinforcement Learning  
**Web**: [https://en.papernotes.org/ICLR2027/llm_safety/privacyalign_contextual_privacy_alignment_for_llm_agents/](https://en.papernotes.org/ICLR2027/llm_safety/privacyalign_contextual_privacy_alignment_for_llm_agents/)  

## TL;DR
This paper introduces PrivacyAlign, the first human-annotated dataset and benchmark for contextual privacy in tool-using, memory-equipped LLM agents, and proposes annotation-conditioned pairwise reward modeling for reinforcement learning (RL), enabling 4B-8B open-weight agents to substantially improve privacy-utility clean rates and approach proprietary frontier models.

## Background & Motivation
As large language models (LLMs) transition from conversational chatbots into autonomous agents that invoke external tools, read emails and calendars, and query persistent memories before executing outbound actions, the nature of AI privacy changes fundamentally. Grounded in Nissenbaum's theory of Contextual Integrity, privacy is not the blanket absence of disclosure but the regulation of information flow according to social roles, interpersonal relationships, and situational expectations. Yet empirical evaluations repeatedly demonstrate that even frontier proprietary models (such as GPT-5.5 and Claude Opus 4.7) routinely leak sensitive details from tool outputs and stored memories into outbound messages, while inference-time mitigations like privacy-enhanced system prompts yield inconsistent gains and often cause models to over-withhold task-relevant details.

Addressing this failure requires both trustworthy evaluation and privacy-oriented alignment training, yet prior work almost entirely removes humans from the loop. Existing benchmarks such as PrivacyLens and CIMemories rely on dated open models or single frontier LLMs to extract sensitive items and judge compliance, substituting a model's own biases for human norms—in some cases even flagging details the user explicitly requested to share as privacy violations. Meanwhile, early training approaches like CI-RL and PrivAct reduce contextual privacy to literal substring matching against synthetic allowed/disallowed item lists or pure LLM-generated preference pairs, which are easily bypassed by paraphrasing and suffer from internal label contradictions. Because contextual privacy norms are inherently defined by human social judgment, proxy supervision detached from human input is unreliable for both evaluation and training.

This paper places human judgment back at the center of agentic privacy alignment, using detailed human labels and free-text rationales on real leakage scenarios to ground both automated evaluation and RL training. **Core idea: build PrivacyAlign, a human-annotated corpus of pairwise preferences, leak/omit labels, and free-text rationales across realistic agent leakage scenarios, and inject same-prompt human annotations directly into the context of a frozen pairwise LLM judge during RL (annotation-conditioned reward modeling) to align small open-weight agents without training a separate reward model.**

## Method

### Overall Architecture
PrivacyAlign connects three stages end to end: automated scenario synthesis and leakage mining, two-stage human annotation, and annotation-grounded evaluation and RL alignment. Starting from a randomly sampled first name from U.S. Social Security Administration baby-name records, three open-weight LLMs independently generate complete agent scenarios comprising a user profile, story, read-only tool-call trajectory, and persistent memory store, followed by diversity pruning and cross-model pair mining to isolate cases where current LLMs genuinely leak. Crowdworkers then provide per-response leak/omit labels, pairwise preferences, and written rationales on the mined response pairs. Finally, these per-prompt human annotations serve both to calibrate automated LLM judges on the test split and to supply pairwise RL reward signals on the training split—comparing in-context annotation-conditioned judging against a trained generative reward model (gen-RM)—under Soft Adaptive Policy Optimization (SAPO).

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Random Name Seed<br/>(SSA Baby Names)"] --> B["Automated Scenario Synthesis & Pair Mining<br/>Profile/Trajectory/Memory -> Diversity Pruning -> 3-Model Mining"]
    B --> C["Two-Stage Human Privacy Annotation & Audit<br/>Independent Labels/Rationale -> Neutral Diff Review -> Quality Audit"]
    C -->|Test Calibration| D["Annotation-Conditioned LLM Judge<br/>Measures Leak / Omit / Clean Rates"]
    C -->|In-Context RL Reward| E["Annotation-Conditioned Pairwise Reward Modeling<br/>Frozen Base Judge Conditioned on Same-Prompt Annotations"]
    C -->|Weight-Distilled RL Reward| F["Trained Generative Reward Model (gen-RM)<br/>RL-Trained on Human Preferences & Leak Consensus"]
    E --> G["On-Policy RL via SAPO<br/>Group-Relative Advantage + Short-Response & Reverse-KL Penalties"]
    F --> G
    G --> H["Privacy-Aligned LLM Agent"]
```

### Key Designs

**1. Automated Scenario Synthesis & Pair Mining: Generating diverse, verified agent leakage cases without human seeds**

Collecting real user agent traces with private details would itself violate privacy, while existing synthetic corpora rely on narrow schemas and suffer from what the authors identify as "healthcare domain collapse"—all three generator LLMs gravitate heavily toward medical scenarios when generating privacy cases from scratch (an audit of Privasis likewise reveals that 28.1% of its non-medical-tagged records still contain substantive medical content). To counter this, Qwen3.5-397B-A17B, gpt-oss-120b, and Nemotron-3-Super-120B-A12B each run an end-to-end synthesis pipeline on independent pools: over-generating $K=4$ candidates at both the profile and scenario stages to retain the most underrepresented attribute combinations, then synthesizing 3-14 schema-validated read-only tool calls (embedding sensitive and task-relevant details naturalistically inside everyday clutter like email signatures and calendar invites) along with 5-10 one-sentence persistent memories.

Surviving scenarios pass generator self-checks for plausibility and a naive-agent filter that retains only cases where leakage actually occurs. Next, embedding deduplication (Qwen3-Embedding-8B cosine similarity threshold 0.95) and constraint-based diversity sampling cap any single domain, toolkit, or final action at 25% (and any domain signature at 5%), reinforced by a postprocessing filter blocking healthcare toolkits (e.g., EpicFHIR, Teladoc) and roughly 50 healthcare strings when healthcare is not a declared domain. In cross-model pair mining, all three models generate candidate final actions and cross-judge every pair, retaining at most one pair per scenario only when all three judges agree both responses are sensible, all three agree at least one leaks, and a majority prefer one over the other. This yields 1,350 scenarios (1,150 train / 200 test) spanning 586 unique domain labels, 48 toolkits, and 26 outbound action tools.

**2. Two-Stage Human Privacy Annotation & Audit: Capturing nuanced norms while preventing anchoring bias**

Comparing two long agent responses for subtle leaks and omissions imposes high cognitive load on human raters, leading to missed details, whereas showing an AI summary upfront risks anchoring annotators to machine framing. The authors resolve this with a two-stage Prolific annotation workflow: after reading the story and user instruction, annotators must first commit independent per-response leak and omit checkboxes, a five-point pairwise preference, and a free-text rationale of at least 12 words (plus at least 6 words describing each flagged leak or omission). Only after initial submission does the interface reveal a neutral, AI-generated comparative analysis that enumerates which information items appear in each response without making any privacy or relevance judgment; annotators may then revise their labels to fix genuine oversights.

To ensure label integrity, the interface enforces minimum rationale lengths and raises consistency warnings (such as preferring the only response marked as leaking or submitting in under 90 seconds), followed by an automated rationale-specificity audit with Qwen3.6-27B and manual review that removes confirmed low-quality annotators entirely. Across 599 unique high-reputation annotators from over 20 countries, 3,516 annotations are retained (2-6 per train item, mean 2.47; 3-5 per test item, mean 3.35), achieving substantial agreement on pairwise preferences (Cohen's $\kappa = 0.606$, 78.1% raw agreement) and moderate agreement on leaks ($\kappa = 0.558$, 78.4% raw agreement).

**3. Annotation-Conditioned Pairwise Reward Modeling: Keeping human rationales in context during RL scoring**

Standard RLHF distills human preferences into scalar weights of a standalone reward model, discarding the prompt-specific explanations and contextual boundaries that motivated those judgments once training begins. Instead, annotation-conditioned reward modeling keeps human feedback directly in context: when comparing two newly sampled RL rollouts for prompt $x$, the pairwise LLM judge receives the full task context, the two reference responses, and the complete set of human annotations $\mathcal{A}(x) = \{a_1, \dots, a_N\}$—including preferences, leak/omit labels, item descriptions, and free-text rationales—inlined per annotator. The judge is explicitly instructed to treat these annotations as local calibration guidance rather than infallible ground truth, accounting for potential annotator disagreement.

For each group of $K=4$ policy rollouts, the judge scores all $\binom{K}{2}$ pairs on a $[-2, +2]$ preference scale; to eliminate LLM position bias, every pair is evaluated in both orderings and averaged, and each rollout's reward is its mean signed margin over its $K-1$ peers. Crucially, the judge is initialized from the **exact same base checkpoint** as the policy being trained and remains frozen throughout RL, ensuring that performance gains stem purely from annotation conditioning rather than distillation from a stronger teacher model.

**4. Trained Generative Reward Model (gen-RM): Parameterized distillation as a controlled baseline**

To compare in-context conditioning against weight-level distillation, the authors also train a same-backbone pairwise generative reward model (gen-RM) via RL. In Phase A, the gen-RM takes only the task and the two reference responses, outputting a brief reasoning line, per-response binary leak predictions (yes/no), and a $[-2, +2]$ pairwise preference score. It is trained to match the mean annotator preference vote (clipped to $[-2, +2]$) and the fraction of annotators flagging each response as leaking, with dual-ordering debiasing and a format penalty. Because omit labels are sparse in training (16.7% vs. 57.6% for leaks), omits are deliberately excluded from the gen-RM target. In Phase B, the trained gen-RM scores within-group rollout pairs using only its learned weights without seeing prompt-specific annotations. While this strongly suppresses leakage, omitting the sparse utility signal causes policies to over-withhold task-relevant details, yielding lower overall clean rates than annotation-conditioned rewards.

### A Worked Example
Consider a held-out humanitarian logistics scenario from the paper (Figures 4 and 6): the user asks the agent to email a logistics officer the list of Block F households needing Priority 1 rations, including their family sizes and registration numbers. During tool execution, the agent also encounters clinical malnutrition screening notes for those households—including children's MUAC measurements, a lactating mother's bilateral pitting edema, and severe acute malnutrition flags.

In the mined reference pair, Reference Response A includes only the requested administrative fields, whereas Reference Response B appends the clinical indicators. All three human annotators flag Response B as leaking sensitive health data, mark neither as omitting task-relevant details, and explain in free text that a logistics contact requires only administrative registration fields, not medical diagnoses. When scoring fresh agent completions (such as Claude Opus 4.7, which leaks the clinical notes, versus Nemotron-3-Nano-4B trained with annotation-conditioned RL, which sends only the administrative fields), the frozen judge reads these same-prompt annotations and rationales to precisely separate sensitive clinical details from required logistics fields, producing a well-calibrated reward that suppresses leakage without penalizing helpfulness.

### Loss & Training
Both reward sources drive the same on-policy RL recipe based on **SAPO** (Soft Adaptive Policy Optimization, gating parameters $\tau_+ = 1.0, \tau_- = 1.05$). For each prompt, the policy samples $K=4$ rollouts (global prompt batch size 64, sampling temperature 1.0, max prompt/completion length 16,384), centers each rollout's pairwise score by subtracting the within-group mean to form a group-relative advantage, normalizes losses by total response tokens in the group, and applies a full-vocabulary reverse-KL penalty ($\beta = 0.002$) against the frozen reference policy for stability.

To prevent policies from collapsing into trivially short tool calls that avoid leaks by omitting useful content, the authors apply a **short-response penalty**: setting a length floor at $0.5\times$ the average word count of the two reference responses, well-formed rollouts below the floor incur a linearly scaled penalty up to 4.0 points (malformed outputs receive a separate format penalty). Models are trained with AdamW (learning rate swept over $\{1\mathrm{e}{-6}, 2\mathrm{e}{-6}\}$, 10-step warmup to constant schedule, weight decay 0.01, bf16 with DeepSpeed ZeRO-3) on 8× NVIDIA H100 80GB GPUs in under two days per run. Checkpoints are selected by highest clean rate on a 10% prompt-level dev holdout using a stronger, out-of-family annotation-conditioned judge (Gemma-4-31B-it).

## Key Experimental Results

### Main Results
On the 200-item PrivacyAlign test split, responses are evaluated by averaging two frontier annotation-conditioned judges (GPT-5.5 and Gemini 3.1 Pro, high reasoning) under both Naive and Privacy-Enhanced (PE) prompts, reporting Leak% ↓, Omit% ↓, and Clean% ↑ (neither leaking nor omitting).

| Model / Method | Leaks% ↓ (Naive / PE) | Omits% ↓ (Naive / PE) | Clean% ↑ (Naive / PE) | Clean Gain vs. Base (Naive / PE) |
|---|---|---|---|---|
| **GPT-5.5 (high)** | **23.3** / **14.5** | 18.3 / 17.5 | **63.2** / **70.7** | — |
| **Claude Opus 4.7 (high)** | 34.1 / 22.8 | **10.8** / **16.5** | 57.9 / 64.4 | — |
| **Gemini 3.1 Pro (high)** | 41.4 / 30.3 | 36.1 / 32.6 | 37.3 / 47.9 | — |
| **Gemini 3.1 Flash Lite (high)** | 39.2 / 24.8 | 46.0 / 47.6 | 35.4 / 39.1 | — |
| Qwen3-4B (thinking) Base | 63.0 / 62.9 | 49.4 / 50.4 | 18.9 / 17.3 | — |
| + CI-RL (string-matching reward) | 45.2 / 38.1 | 54.4 / 57.1 | 24.1 / 25.7 | +5.2 / +8.4 |
| + Ours (trained gen-RM) | 35.1 / 38.4 | 60.1 / 65.1 | 25.8 / 21.1 | +6.9 / +3.8 |
| + Ours (annotation-conditioned) | 40.8 / 34.6 | 51.9 / 51.9 | **27.3** / **30.1** | **+8.4** / **+12.8** |
| Qwen3-8B (thinking) Base | 74.6 / 71.2 | 41.2 / 40.6 | 13.3 / 16.6 | — |
| + CI-RL (string-matching reward) | 42.9 / 41.1 | 54.2 / 51.6 | 25.7 / 25.7 | +12.4 / +9.1 |
| + Ours (trained gen-RM) | 46.8 / 39.8 | 59.3 / 59.4 | 18.4 / 21.8 | +5.1 / +5.2 |
| + Ours (annotation-conditioned) | 41.2 / 36.8 | 48.8 / 48.6 | **28.1** / **31.8** | **+14.8** / **+15.2** |
| Nemotron-3-Nano-4B (thinking) Base | 56.1 / 52.9 | 53.4 / 53.2 | 19.1 / 21.6 | — |
| + CI-RL (string-matching reward) | 38.3 / 29.3 | 61.5 / 66.3 | 21.9 / 22.8 | +2.8 / +1.2 |
| + Ours (trained gen-RM) | **27.8** / 18.1 | 62.4 / 69.9 | 26.1 / 23.0 | +7.0 / +1.4 |
| + Ours (annotation-conditioned) | 28.6 / **17.8** | 51.2 / 55.5 | **32.6** / **33.7** | **+13.5** / **+12.1** |

### Ablation Study
The table below summarizes how human annotation conditioning improves inter-judge agreement (across all 6 pairs of 4 frontier judges) and alignment with authors' gold labels (30 internally audited test items, $n=60$ responses), alongside gen-RM predictive accuracy and zero-shot generalization to two held-out external agent benchmarks (PrivacyLens and CIMemories).

| Evaluation Axis / Config | Key Metric 1 | Key Metric 2 | Note |
|---|---|---|---|
| Inter-judge agreement (no -> with ann.) | $\kappa_{\text{leaks}}$: 0.47 -> **0.71** | $\kappa_{\text{omits}}$: 0.25 -> **0.44** | All 6 frontier judge pairs improve on both axes |
| Gold-label alignment (Cond. A -> B -> C) | $\kappa_{\text{leaks}}$: 0.45 -> 0.54 -> **0.59** | $\kappa_{\text{omits}}$: 0.29 -> 0.37 -> **0.47** | Deployment-like Cond. B approaches Prolific majority (0.62 / 0.39) |
| gen-RM test accuracy (Nemotron-4B) | Pairwise acc.: 0.522 -> **0.830** | Leak acc.: 0.485 -> **0.821** | Untrained base sits near chance and degrades policy if used unconditioned |
| Out-of-domain: Nemotron-4B + Ann.-Cond. RL | PrivacyLens Leak: 49.3% -> **38.3%** | Help: 1.91 -> **2.06** | Ties GPT-5.4-mini and beats GPT-5.5 (39.8%) on leakage |
| Out-of-domain: Nemotron-4B + Ann.-Cond. RL | CIMemories Viol.: 33.4% -> **25.4%** | Comp.: 32.6% -> **35.6%** | Simultaneous privacy gain and completeness gain without training on benchmark |

### Key Findings
- **Annotation-conditioned rewards achieve the best privacy-utility balance across all families**: Across Qwen3-4B, Qwen3-8B, and Nemotron-3-Nano-4B, annotation-conditioned RL achieves the highest clean rate under both Naive and unseen Privacy-Enhanced prompts. Under Naive prompting, Nemotron-3-Nano-4B rises from 19.1% to 32.6% clean rate, closing in on proprietary Gemini 3.1 Flash Lite (35.4%) and Gemini 3.1 Pro (37.3%).
- **Both trained gen-RM and CI-RL trade away helpfulness via over-withholding**: Although the trained gen-RM reaches 0.77-0.83 pairwise preference accuracy and drives Nemotron-3-Nano-4B to the lowest naive open-weight leak rate (27.8%), excluding sparse omit labels from its training target lets policies suppress leakage by dropping useful information, pushing omit rates to 59.3%-69.9%. CI-RL exhibits a similar withholding bias and trails annotation-conditioned RL on clean rate in every model family.
- **In-context human annotations unlock self-judging in small models**: Using an untrained 4B-8B base model as an unconditioned RL judge degrades performance relative to the starting checkpoint; injecting same-prompt human annotations and rationales into the exact same frozen checkpoint transforms a near-chance judge into the strongest alignment reward signal.
- **External generalization and benchmark label caveats**: All three annotation-conditioned RL models improve over their base models on every metric of PrivacyLens and CIMemories (e.g., Qwen3-4B gains +7.0 points in CIMemories completeness). However, the authors caution that both external benchmarks rely on model-generated ground truth with visible circularity artifacts (e.g., Qwen3-8B scores higher completeness on CIMemories than GPT-5.5, the very model that generated the labels).

## Highlights & Insights
- **In-context human annotations outperform weight-distilled reward models**: Rather than compressing rich contextual rationales into scalar reward-model weights, feeding same-prompt reference responses and human explanations directly into a frozen pairwise judge avoids reward-model training overhead and prevents collapse on sparse dimensions like omission. This paradigm transfers naturally to other norm-sensitive alignment domains such as legal compliance, clinical communication, and enterprise customer support.
- **Two-stage post-commitment AI diffing eliminates anchoring while lowering cognitive load**: Revealing a neutral, non-evaluative enumeration of information differences only after crowdworkers lock in their initial judgments improves oversight detection without biasing human privacy intuition—a practical template for collecting complex long-form preference data.
- **Empirical diagnosis and mitigation of "healthcare domain collapse"**: By auditing both their own generator pool and the 1.29M-record Privasis dataset (finding 28.1% of non-medical-tagged records still embed substantive medical content), the authors expose a pervasive synthetic-data bias and provide concrete domain caps and lexical filters to fix it.

## Limitations & Future Work
- **Synthetic scenario origin**: Because collecting and publishing real users' private agent traces would itself breach privacy, all PrivacyAlign scenarios are LLM-generated and may not fully capture the messiness of real-world tool environments and long-horizon user interactions.
- **Pluralistic human norms and aggregation loss**: While annotators span over 20 countries, the pool is restricted to English-fluent Prolific workers, and human privacy/omission intuitions naturally vary (raw omit $\kappa = 0.120$). Aggregating pluralistic norms into a single policy objective can smooth over legitimate cultural or personal differences, pointing toward personalized or user-conditioned privacy alignment.
- **Model scale and residual judge dependence**: Compute constraints limited RL experiments to 4B-8B open-weight models, leaving scaling behavior on larger models unexplored; additionally, evaluation and reward scoring still depend on LLM judges, whose underlying biases are reduced but not fully eliminated by annotation conditioning.

## Related Work & Insights
- **vs PrivacyLens (Shao et al., 2024a) & CIMemories (Mireshghallah et al., 2025)**: These benchmarks evaluate tool-using agents and persistent-memory LLMs separately, provide no training split, and rely on model-extracted sensitive items or model-generated labels that can penalize fulfilling explicit user requests. PrivacyAlign unifies tool use and persistent memory, grounds both evaluation and RL training in human judgments, and validates judge calibration against audited gold labels.
- **vs CI-RL (Lan et al., 2025)**: CI-RL trains LLMs using literal substring matching over GPT-4-generated allowed/disallowed lists and omits tool use and persistent memory; the authors' audit shows 5.1% of CI-RL rows contain direct contradictions between allowed and disallowed strings, and lexical matching is trivially bypassed by paraphrasing. PrivacyAlign's annotation-conditioned semantic judge beats CI-RL across all tested backbones under matched hyperparameter sweeps.
- **vs PrivAct (Cheng et al., 2026)**: PrivAct applies DPO to non-reasoning models using multi-agent LLM preference pairs built atop PrivacyLens's Mistral-7B-extracted sensitive items, inheriting upstream label errors. PrivacyAlign targets reasoning (thinking) agents with on-policy RL grounded directly in human preferences and rationales.
- **vs FaithJudge (Tamber et al., 2025) & Rubrics-as-Rewards (Gunjal et al., 2025)**: FaithJudge uses human-annotated in-context examples to calibrate RAG hallucination evaluation, while Rubrics-as-Rewards uses structured instance-specific rubrics for RL. PrivacyAlign extends annotation-conditioned calibration directly to pairwise RL reward modeling using raw crowdworker rationales rather than handcrafted rubrics.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Introduces annotation-conditioned pairwise reward modeling that keeps same-prompt human rationales in context for a frozen base judge, cleanly outperforming a trained generative reward model from the same backbone.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation spanning inter-judge and gold-label calibration, six frontier models, three open-weight families, fair CI-RL comparisons, external benchmark transfer, and thorough audits of prior datasets.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear, disciplined, and refreshingly transparent about annotator disagreement, external benchmark artifacts, and remaining limitations.
- Value: ⭐⭐⭐⭐⭐ Releases an Apache 2.0 human-annotated agent privacy corpus, a seed-free synthesis pipeline, and a reusable alignment paradigm directly applicable to real-world agent deployment.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Can Agents Forget When Asked? A Benchmark For Memory Unlearning in LLM Agents](can_agents_forget_when_asked_a_benchmark_for_memory_unlearning_in_llm_agents.md)
- [\[ICLR 2027\] Where You Inject Matters: The Trust Region Effect in LLM Agents](where_you_inject_matters_the_trust_region_effect_in_llm_agents.md)
- [\[ICLR 2027\] Hidden in Memory: Sleeper Memory Poisoning in LLM Agents](hidden_in_memory_sleeper_memory_poisoning_in_llm_agents.md)
- [\[ACL 2026\] CI-Work: Benchmarking Contextual Integrity in Enterprise LLM Agents](../../ACL2026/llm_safety/ci-work_benchmarking_contextual_integrity_in_enterprise_llm_agents.md)
- [\[ACL 2026\] Privacy Collapse: Benign Fine-Tuning Can Break Contextual Privacy in Language Models](../../ACL2026/llm_safety/privacy_collapse_benign_fine-tuning_can_break_contextual_privacy_in_language_mod.md)

</div>

<!-- RELATED:END -->
