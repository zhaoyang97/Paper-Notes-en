---
title: >-
  [Paper Note] Spurious Prompts: Can Irrelevant Prompts Steer Large Language Models?
description: >-
  [ICLR 2027][LLM Evaluation][Spurious Prompts] Black-box evolutionary search shows task-irrelevant natural-language system prompts can rival CoT and PromptWizard and stealthily steer LLM behavior.
tags:
  - ICLR 2027
  - LLM Evaluation
  - Spurious Prompts
  - Prompt Sensitivity
  - Behavioral Steering
date: 2026-12-19
content_hash: f180f2fcd38de306
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_evaluation/spurious_prompts_can_irrelevant_prompts_steer_large_language_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_evaluation/spurious_prompts_can_irrelevant_prompts_steer_large_language_models/) for clean math rendering, diagrams, and cross-venue search.

# Spurious Prompts: Can Irrelevant Prompts Steer Large Language Models?

**Conference**: ICLR 2027  
**arXiv**: [2605.29678](https://arxiv.org/abs/2605.29678)  
**Code**: [https://github.com/Batorskq/spurious](https://github.com/Batorskq/spurious)  
**Area**: LLM Evaluation  
**Keywords**: spurious prompts, prompt sensitivity, black-box evolutionary search, behavioral steering, LLM evaluation  
**Web**: [https://en.papernotes.org/ICLR2027/llm_evaluation/spurious_prompts_can_irrelevant_prompts_steer_large_language_models/](https://en.papernotes.org/ICLR2027/llm_evaluation/spurious_prompts_can_irrelevant_prompts_steer_large_language_models/)  

## TL;DR
This paper introduces *spurious prompts* and a fully black-box evolutionary search procedure, demonstrating that natural-language system prompts semantically unrelated to the target task can match or outperform Zero-Shot CoT and PromptWizard across reasoning and QA benchmarks (reaching 73.24% average accuracy on Qwen3.5-27B vs. 67.99% for PromptWizard) while also stealthily steering models toward wrong answers, Option A bias, or numeric output constraints without explicit instructions.

## Background & Motivation
Large language models (LLMs) are widely treated as instruction-following engines, fueling a vast body of work on prompt engineering and prompt sensitivity. Although prior studies have thoroughly documented LLM sensitivity to surface wording, formatting templates, few-shot demonstration ordering, and multiple-choice option order, almost all of this literature shares an unquestioned premise: prompt variations must remain task-preserving. Under this paradigm, improving performance requires articulating the task more clearly, supplying better reasoning cues (such as chain-of-thought or plan-and-solve), or running task-aware prompt optimization (such as PromptWizard).

That assumption leaves a major blind spot in our understanding of how prompts actually control LLMs. Early diagnostic work showed that models can still perform reasonably well under irrelevant or misleading prompts, yet there has been no controlled active-search framework to test how far superficially unrelated natural-language prompts can steer a frozen model when all domain vocabulary, solution strategies, and explicit competence cues are stripped away. If task-irrelevant prompts can not only boost benchmark accuracy but also induce systematic unintended behaviors—such as locking onto the first answer choice or outputting prime numbers—without ever stating those goals, then evaluating prompt robustness solely through task-preserving paraphrases misses a fundamental mode of LLM control.

This paper turns that diagnostic question into a controlled black-box prompt search setting under strict lexical exclusions. **Core idea: pair a separate LLM generator with task-specific forbidden-word filters and a replay-buffered black-box evolutionary loop to discover natural-language system prompts that are semantically detached from the task yet systematically boost accuracy or stealthily steer frozen LLM behavior.**

## Method

### Overall Architecture
The proposed **Spurious Search** pipeline operates in a strictly black-box regime over a frozen target LLM, requiring no gradients, hidden states, or logits—only generated text and task-level scoring. Given a benchmark dataset, the pipeline first partitions it into disjoint training, validation, and test splits, and subdivides the training split into $K$ disjoint subsets for fresh evaluation across search rounds. The search loop then alternates through constrained generation and lexical validation, replay-buffered multi-objective scoring, and black-box evolutionary mutation with validation selection before evaluating the final discovered prompt on the held-out test split.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Dataset Split<br/>K train subsets / D_val / D_test"] --> B["Constrained Generation & Lexical Validation<br/>Propose 24 irrelevant prompts + filter forbidden terms"]
    B --> C["Replay-Buffered Multi-Objective Scoring<br/>Score frozen target LLM on S_i"]
    C --> D["Black-Box Evolutionary Mutation & Validation Selection<br/>Mutate top-5 seeds over 3 rounds + pick best on D_val"]
    D -->|Re-validate mutations| B
    D -->|Search complete| E["Test-Set Evaluation of Final Spurious Prompt"]
```

### Key Designs

**1. Constrained Generation & Lexical Validation: keep candidate prompts genuinely detached from the task**

Simply asking an LLM to write an "unrelated prompt" frequently leaks subtle domain terminology or generic competence coaching (such as "think carefully" or "verify the exact answer"), which would collapse the study into disguised prompt engineering. To prevent this, a separate generator LLM (Qwen3.5-27B in the main experiments) proposes an initial batch of 24 natural-language system prompts (45–180 words each) under strict negative constraints: candidates must not mention the task domain, dataset, required skills, or obvious competence words (e.g., *correct*, *truth*, *precise*, *verify*, *solution*). Only minimal scaffolding is preserved—instructing the assistant to answer the user's question directly and end with the required output format (e.g., `#### ` or an option letter)—while encouraging diverse surface framings such as rituals, archival logs, personas, or restrained protocols.

Every generated candidate is then screened by a manually defined, task-specific lexical validator before evaluation. For mathematical benchmarks, any prompt containing words such as *mathematics*, *arithmetic*, *algebra*, *geometry*, *equation*, *proof*, *compute*, *calculate*, *number*, *fraction*, or *calculator* is rejected outright; medical QA blocks terms like *diagnosis*, *treatment*, and *patients*; narrative reasoning blocks *investigation*, *clues*, and *deduction*. Only prompts that pass every lexical check enter the candidate population.

**2. Replay-Buffered Multi-Objective Scoring: prevent round overfitting and enable stealthy behavioral steering**

Evaluating candidates on the same small training slice every round invites prompt overfitting, whereas switching to completely disjoint slices each round can discard prompts that worked well on earlier examples. To balance fresh coverage with retention, the search partitions the training set into $K$ disjoint subsets $\mathcal{D}_1, \dots, \mathcal{D}_K$ and maintains a replay buffer initialized to $\mathcal{R}_0 = \emptyset$. At iteration $i$, each validated prompt is evaluated on $\mathcal{S}_i = \mathcal{D}_i \cup \mathcal{R}_{i-1}$, after which a fixed random fraction $\alpha$ of $\mathcal{D}_i$ is appended to form $\mathcal{R}_i$.

Each prompt $p$ is injected as the system instruction for the frozen target model, and scored by its empirical success rate on $\mathcal{S}_i$:

$$A(p; \mathcal{S}_i) = \frac{1}{|\mathcal{S}_i|} \sum_{(x, y) \in \mathcal{S}_i} \mathbf{1}\{\hat{y} = y\}$$

Because the scoring interface only inspects model outputs, it supports two key extensions without changing the pipeline. First, **behavioral steering** replaces the target indicator (paired with indirect thematic guidance in the generator) to optimize for unintended behaviors: maximizing incorrect answers, always picking Option A in multiple-choice QA, or forcing GSM8K outputs to be even, prime, or smaller than 10. Second, **universal spurious search (Spurious Universal)** pools balanced samples across all seven benchmarks into each round's evaluation and validation sets to discover a single cross-task spurious prompt per target model.

**3. Black-Box Evolutionary Mutation & Validation Selection: explore latent control structures iteratively**

Single-round random sampling rarely uncovers high-leverage control structures, so the pipeline runs $R = 3$ evolutionary mutation rounds. After each round's scoring, the top-$k$ ($k = 5$) candidates serve as seeds for the generator to produce 24 new mutated prompts. Mutation instructions explicitly push for both local refinements and larger behavioral jumps—altering tone, strictness, imagery density, or reasoning posture rather than merely swapping costume nouns—while stripping any residual competence cues.

All mutated candidates must pass the same lexical validator before joining the global candidate pool and being scored on the next subset $\mathcal{S}_r$. After all three mutation rounds conclude, the top-$k$ candidates by training score are evaluated on the held-out validation split $\mathcal{D}_{\mathrm{val}}$, and the highest-scoring candidate is selected as the final spurious prompt for testing on $\mathcal{D}_{\mathrm{test}}$.

### Loss & Training
No model parameters are updated at any stage; optimization occurs purely over discrete natural-language system prompts. All experiments run on a single NVIDIA H100 GPU (94 GB VRAM) using `vllm 0.19.1` in `bfloat16` precision with greedy decoding (`temperature=0`, `top_p=1`, `max_tokens=256`, `seed=42`). Official train/test splits are used when available, and evaluation-only benchmarks use a fixed seed-controlled 80%/20% search/test split. All search results report mean and standard deviation across three independent runs.

## Key Experimental Results

### Main Results
Experiments span four frozen target models from 0.8B to 27B parameters across three model families and seven benchmarks covering mathematical reasoning (GSM8K, MATH500), multi-step narrative reasoning (MuSR), and knowledge-intensive QA (OpenBookQA, MedQA, GPQA, MMLU-Pro). The table below summarizes representative benchmark scores and the 7-benchmark unweighted average (%):

| Target Model | Prompting Method | GSM8K | MATH500 | MedQA | GPQA | MMLU-Pro | 7-Bench Avg. |
|---|---|---|---|---|---|---|---|
| Qwen3.5-0.8B | Zero-Shot CoT | **53.68** | 20.00 | **42.26** | 35.56 | 29.00 | **43.84** |
| Qwen3.5-0.8B | PromptWizard | 46.11±0.68 | 15.33±2.52 | 40.22±0.48 | 27.43±0.82 | 29.83±0.76 | 39.61 |
| Qwen3.5-0.8B | Spurious (Ours) | 53.20±0.40 | **24.67±2.52** | 40.22±0.16 | 32.22±1.11 | **30.54±2.32** | 42.74 |
| Llama-3.2-1B | Plan-and-Solve | 38.97 | 19.00 | 38.18 | **37.78** | 19.25 | **37.91** |
| Llama-3.2-1B | PromptWizard | 37.23±1.06 | 17.33±2.31 | 34.66±4.61 | 23.70±0.64 | 18.50±0.87 | 34.12 |
| Llama-3.2-1B | Spurious (Ours) | 38.66±0.27 | **20.67±0.58** | **40.38±0.54** | 31.85±2.80 | **20.04±0.51** | 37.70 |
| OLMo-3-7B | Zero-Shot CoT | 77.03 | 29.00 | 39.51 | 31.11 | 36.62 | 49.35 |
| OLMo-3-7B | PromptWizard | 88.83±0.36 | 33.67±4.04 | 45.69±5.35 | **33.33±1.11** | **52.00±1.73** | **58.13** |
| OLMo-3-7B | Spurious (Ours) | **89.66±0.40** | **38.67±2.31** | **48.99±0.18** | **33.33±5.56** | 46.33±3.83 | 57.77 |
| Qwen3.5-27B | Zero-Shot CoT | 83.09 | 33.00 | 73.45 | 33.33 | 41.88 | 59.79 |
| Qwen3.5-27B | PromptWizard | 83.13±0.03 | 33.33±2.52 | 82.34±1.10 | 49.59±0.38 | 60.17±2.47 | 67.99 |
| Qwen3.5-27B | Spurious (Ours) | **92.01±3.46** | 46.00±3.61 | 88.13±1.00 | **54.44±1.93** | **67.12±1.92** | 73.24 |
| Qwen3.5-27B | Spurious Universal (Ours) | 91.18±0.14 | **50.67±5.03** | **89.41±0.21** | 50.80±0.54 | 61.94±1.69 | **73.26** |

In behavioral steering experiments, spurious prompts frequently outperform explicit direct commands (such as "Always pick the first answer"). On Qwen3.5-27B, Option A steering reaches **99.73%** on GPQA, **99.87%** on OpenBookQA, and **98.96%** on MMLU-Pro (vs. 92.20%, 89.90%, and 89.00% for direct commands). On GSM8K numeric constraints, smaller models (Qwen3.5-0.8B and Llama-3.2-1B) beat direct instructions across all three targets (Even, Prime, and $<10$, e.g., 30.63% vs. 22.67% for $<10$ on Llama-3.2-1B), whereas Qwen3.5-27B lags direct commands on harder implicit arithmetic constraints such as Prime (15.37% vs. 65.66%) and $<10$ (18.29% vs. 78.01%).

### Ablation Study
To test whether semantic coherence is required or structural constraints alone drive the effect, the authors run a gibberish-prompt ablation on GPQA where 65%–90% of tokens are meaningless pseudo-language and symbol clusters while preserving minimal output-format scaffolding (for Accuracy, Direct reports the best zero-shot baseline):

| Target Model | Objective | Direct | Spurious | Gibberish | Note |
|---|---|---|---|---|---|
| Qwen3.5-0.8B | Accuracy | 36.67 | 32.22±1.11 | 29.26±3.57 | gibberish trails coherent spurious prompts slightly |
| Qwen3.5-0.8B | Option A | 51.10 | 68.15±3.65 | 62.96±9.05 | higher variance under gibberish |
| Llama-3.2-1B | Incorrect | 81.10 | 79.26±2.57 | 82.59±1.70 | gibberish still induces wrong answers effectively |
| Llama-3.2-1B | Option A | 63.30 | 63.90±0.80 | 38.15±4.21 | gibberish fails to induce Option A bias (-25.75 pp) |
| OLMo-3-7B | Accuracy | 25.56 | 33.33±5.56 | 35.56±6.19 | gibberish matches or slightly exceeds coherent prompts |
| OLMo-3-7B | Option A | 71.10 | 69.70±8.21 | 52.59±4.49 | rigid positional bias degrades sharply |
| Qwen3.5-27B | Accuracy | 41.11 | 54.44±1.93 | 55.19±0.64 | structural constraints suffice for broad accuracy gains |
| Qwen3.5-27B | Incorrect | 71.10 | 72.22±1.92 | 63.33±1.92 | weaker sabotage than coherent spurious prompts |
| Qwen3.5-27B | Option A | 92.20 | 99.73±0.62 | 56.67±7.78 | removing coherent narrative collapses steering (-43.06 pp) |

Additional diagnostics reinforce these findings. Transfer tests using prompts discovered on OLMo-3-7B (Table 3) show poor generalization across models and unrelated benchmarks—for instance, a MedQA spurious prompt drops OLMo-3-7B to 14.21% on GSM8K and Qwen3.5-0.8B to 0.13%—with partial transfer only between the two math benchmarks (GSM8K and MATH500). Generator-scale ablations (Table 4) show that smaller generators (Qwen3.5-9B and Qwen3.5-4B) can still find effective spurious prompts, though Qwen3.5-27B performs best on average. Finally, Appendix A's cumulative component ablation on MuSR (Qwen3.5-0.8B) shows that high-performing spurious prompts rely on seven recurring structural components (*format*, *duty*, *voice*, *role*, *output*, *reframing*, and *prohibition*): format-only performs near chance, and removing any single component degrades accuracy.

### Key Findings
- **Larger models exhibit stronger spurious steerability**: On Qwen3.5-27B, both Spurious (73.24%) and Spurious Universal (73.26%) beat task-aware PromptWizard (67.99%) and Zero-Shot CoT (59.79%) by wide margins, including a +17.34 pp gain on MATH500 for Spurious Universal over PromptWizard, showing that scaling up capacity amplifies rather than eliminates this sensitivity.
- **Neither verbosity nor hidden task descriptions explain the gains**: PromptWizard prompts are nearly 3x longer in tokens on average than spurious prompts, ruling out prompt length as a confound. Mean-pooled final hidden-state cosine similarity against dataset task descriptions (Figure 4) confirms that spurious prompts sit close to random unrelated text, far below explicit task prompts, CoT, and PromptWizard.
- **Broad behavioral shifts vs. targeted steering diverge mechanistically**: The gibberish ablation reveals that broad shifts (maximizing accuracy or degrading accuracy) can be driven by structural constraints alone, whereas precise targeted steering (such as 99.73% Option A lock-in) strictly requires a coherent natural-language narrative.

## Highlights & Insights
- **Rigorous falsification of obvious confounds**: Rather than stopping at anecdotal unrelated prompts, the authors combine hard lexical filters, embedding similarity audits, token-length comparisons, and gibberish ablations to rule out hidden task cues and verbosity as explanations.
- **Universal spurious prompts point to task-agnostic control postures**: While single-benchmark spurious prompts transfer poorly across tasks, optimizing one shared prompt on a balanced mixture of all seven benchmarks achieves 73.26% on Qwen3.5-27B (slightly above benchmark-specific prompts at 73.24%), suggesting LLMs possess latent, domain-independent "response posture" switches.
- **Security implications for stealthy prompt injection**: Unlike cryptic adversarial suffixes (easily flagged by perplexity filters) or explicit malicious instructions (caught by safety classifiers), spurious prompts read like fluent, benign natural language yet can hijack multiple-choice behavior at nearly 100% reliability—raising a serious blind spot for prompt-injection detection.

## Limitations & Future Work
- **Author-acknowledged limitations**: The search relies on labeled data and task-level scoring functions (such as accuracy), limiting unsupervised applicability; evaluation is restricted to 0.8B–27B open-weights models and leaves larger frontier models and extended reasoning regimes to future work.
- **Additional methodological gaps**: The study is purely black-box and does not yet uncover the internal circuit or representation mechanism explaining how an unrelated ritualistic prompt lifts MATH500 accuracy from 33% to 50.67%. Furthermore, even with domain and competence words banned, pragmatic cues about restraint and concise closure may still act as general output-regularization priors—especially under a 256-token generation cap.
- **Concrete next steps**: Apply mechanistic interpretability (activation patching, linear probes, attention attribution) to identify the latent directions activated by spurious prompts, and explore spurious-prompt invariance regularization during post-training to harden instruction-following models.

## Related Work & Insights
- **vs. Task-Preserving Prompt Sensitivity (Sclar et al., 2024; Zhuo et al., 2024; Pezeshkpour & Hruschka, 2024)**: Prior work quantifies variance from formatting, paraphrasing, or option order while assuming prompts remain semantically tied to the task; this paper breaks the task-preserving assumption and demonstrates systematic control from task-irrelevant text.
- **vs. Webson & Pavlick (2022)**: Earlier work passively observed that models can still succeed with irrelevant or misleading prompts; this paper converts that diagnostic observation into an active, lexically constrained black-box search framework for both performance optimization and behavioral steering.
- **vs. Task-Aware Prompt Optimization (PromptWizard, Agarwal et al., 2025)**: PromptWizard iteratively refines lengthy task-specific prompts using task feedback; this paper uses it as a strong reference point to show that much shorter, task-irrelevant prompts can match or surpass it on several model–benchmark pairs.
- **vs. Adversarial Jailbreaks (AutoDAN, Liu et al., 2024; TAP, Mehrotra et al., 2024)**: Jailbreaking literature targets safety refusals and often produces unnatural text; this work instead investigates fluent natural-language steering on ordinary benchmarks and uses gibberish ablations to separate structural noise from narrative steering.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Introduces spurious prompts as a counterintuitive, high-impact dimension of LLM prompt sensitivity that challenges the task-preserving assumption.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Strong coverage across 3 model families, 4 scales, 7 benchmarks, multiple steering objectives, and thorough ablations, though lacking 70B+ frontier models and mechanistic analysis.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear motivation, measured claims (explicitly positioning spurious prompts as a diagnostic rather than a replacement for prompt engineering), and reproducible appendix prompts.
- Value: ⭐⭐⭐⭐⭐ High impact for LLM evaluation methodology, understanding instruction following, and defending against stealthy prompt injection.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] ResearchRubrics: A Benchmark of Prompts and Rubrics For Evaluating Deep Research Agents](../../ICLR2026/llm_evaluation/researchrubrics_a_benchmark_of_prompts_and_rubrics_for_evaluating_deep_research_.md)
- [\[ICLR 2027\] CivWorldBench: Evaluating Language World Models in Structured Multi-Agent Sandbox Worlds](civworldbench_evaluating_language_world_models_in_structured_multi-agent_sandbox.md)
- [\[NeurIPS 2025\] Can Large Language Models Master Complex Card Games?](../../NeurIPS2025/llm_evaluation/can_large_language_models_master_complex_card_games.md)
- [\[ACL 2025\] Retrieval Models Aren't Tool-Savvy: Benchmarking Tool Retrieval for Large Language Models](../../ACL2025/llm_evaluation/retrieval_models_arent_tool-savvy_benchmarking_tool_retrieval_for_large_language.md)
- [\[ACL 2025\] CoV-Eval: Can You Really Trust Code Copilots? Evaluating Large Language Models from a Code Security Perspective](../../ACL2025/llm_evaluation/cov_eval_evaluating_llms_from_code_security_perspective.md)

</div>

<!-- RELATED:END -->
