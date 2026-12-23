---
title: >-
  [Paper Note] Who&When Pro: Can LLMs Really Attribute Failures in AI Agents?
description: >-
  [NeurIPS 2026][LLM (Other)][agent failure attribution] Introduces Who&When Pro, a large-scale failure attribution benchmark for AI agents built via deterministic warm-start prefix replay and controlled error injection, delivering 12,326 multimodal golden failure traces and benchmarking ten frontier LLMs across localization protocols.
tags:
  - "NeurIPS 2026"
  - "LLM (Other)"
  - "agent failure attribution"
  - "error injection"
  - "multimodal agents"
  - "benchmark evaluation"
  - "self-evolving agents"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_nlp/whowhen_pro_can_llms_really_attribute_failures_in_ai_agents/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_nlp/whowhen_pro_can_llms_really_attribute_failures_in_ai_agents/) for clean math rendering, diagrams, and cross-venue search.

# Who&When Pro: Can LLMs Really Attribute Failures in AI Agents?

**Conference**: NeurIPS 2026  
**arXiv**: [2607.09996](https://arxiv.org/abs/2607.09996)  
**OpenReview**: [https://openreview.net/forum?id=ot6saieu5V](https://openreview.net/forum?id=ot6saieu5V)  
**Code**: [https://whowhenpro.github.io](https://whowhenpro.github.io)  
**Area**: LLM Agent  
**Keywords**: agent failure attribution, error injection, multimodal agents, benchmark evaluation, self-evolving agents  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_nlp/whowhen_pro_can_llms_really_attribute_failures_in_ai_agents/](https://en.papernotes.org/NeurIPS2026/llm_nlp/whowhen_pro_can_llms_really_attribute_failures_in_ai_agents/)  

## TL;DR
Introduces Who&When Pro, a large-scale failure attribution benchmark for AI agents built via deterministic warm-start prefix replay and controlled error injection, delivering 12,326 multimodal golden failure traces and benchmarking ten frontier LLMs across localization protocols.

## Background & Motivation
Recent scaling of foundation models paired with rigorous harness engineering has produced AI agents capable of operating across diverse software environments, demonstrating remarkable capabilities in software development, scientific discovery, complex web browsing, and multi-step reasoning. However, as agent capabilities advance, failures in agentic systems become increasingly subtle, multi-step, and deceptive. Accurately diagnosing where, when, and by whom an agent fails (automated failure attribution) is crucial not only for system debugging and process reward modeling, but also for providing human-free feedback signals to drive self-evolving agent loops.

Prior failure attribution benchmarks suffer from a severe trilemma among annotation fidelity, scale, and modality coverage. Pioneering benchmarks such as Who&When rely on expert-curated traces but are constrained to small-scale text corpora (184 traces), failing to reflect modern multimodal deployments. Later automatic generation pipelines like AEGIS and AgenTracer scale synthetic traces by re-running tasks from scratch and injecting faults during the new rollout; however, due to the non-deterministic nature of LLM generation, the new trajectory invariably suffers from pre-injection drift before reaching the corrupted step, rendering the decisive-error label approximate rather than ground truth. Furthermore, prior suites isolate either single-agent or multi-agent regimes and overlook visual and video environments.

To overcome the tension between label precision and scalable multimodal coverage, this work introduces a controlled failure generation pipeline based on warm-starting from verified successful seeds. By deterministically replaying the successful prefix and perturbing only a single step using on-policy error generation, the pipeline guarantees that task failure is causally attributable to the injected step. **Core idea: construct 12,326 high-fidelity multimodal failure traces via deterministic prefix warm-start replay and on-policy error injection, establishing a rigorous benchmark to evaluate frontier LLMs on agent localization, decisive step identification, and root-cause failure mode diagnosis.**

## Method

### Overall Architecture
The benchmark formalizes failure attribution under the decisive-error formulation: given an execution trajectory $\tau = (a_1, a_2, \ldots, a_T)$, the decisive step $t^*$ is the earliest step such that correcting $a_{t^*}$ converts the failed trajectory into a successful execution; in multi-agent traces, the agent producing $a_{t^*}$ is the decisive agent. The construction begins by running 15 agent frameworks across 26 source benchmarks spanning text, image, and video modalities, collecting both successful and failed trajectories. Natural failures are inspected by domain experts to curate a unified taxonomy of 18 failure modes across 6 families. Successful trajectories serve as seeds for controlled warm-start injection, followed by automated artifact filtering. Finally, attribution performance across LLMs is evaluated under All-at-Once, Step-by-Step, and Binary-Search protocols.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multimodal Agent Environments<br/>26 benchmarks / 15 frameworks"] --> B["Trace Collection & Partitioning<br/>Successful Seeds & Natural Failures"]
    B --> C["Taxonomy Distillation<br/>6 families / 18 failure modes"]
    C --> D["Two-Stage On-Policy Error Generation<br/>Frontier steering prompt + native agent synthesis"]
    B --> E["Deterministic Warm-Start Replay<br/>SQLite tool cache + browser fidelity checks"]
    D --> F["Single-Step Replacement & Rollout"]
    E --> F
    F --> G["Post-Hoc Quality Filtering<br/>Leakage suppression & answer visibility checks"]
    G --> H["Who&When Pro Benchmark<br/>12,326 golden multimodal traces"]
    H --> I["Attribution Evaluation<br/>All-at-Once / Step-by-Step / Binary-Search"]
```

### Key Designs

**1. Deterministic warm-start replay: eliminating pre-injection drift for strict causal labels**
Synthetic failure generation typically suffers from pre-injection drift if trajectories are rolled out afresh from the start. To enforce strict counterfactual causality, the pipeline starts from a verified successful trajectory $(a_1, \ldots, a_T)$ and targets a candidate step $t$. Instead of re-sampling, the framework replays $(a_1, \ldots, a_{t-1})$ through the execution pipeline to restore the exact environment state. For stateless external tool interactions (web searches, Wikipedia queries, image retrieval), an intercepting SQLite cache keyed by the SHA-256 hash of canonicalized parameters serves identical responses byte-for-byte. For stateful environments such as Magentic-One operating real Playwright browsers or shell executors, the replay wraps every action in assertions; any DOM element mismatch or unexpected exception raises an error and aborts the trajectory immediately. This guarantees that at step $t$, the agent context and environment state are bit-level identical to the successful seed.

**2. Two-stage on-policy error construction: preserving native stylistic consistency**
If injected errors exhibit linguistic artifacts or prompt leaking, evaluator models can identify decisive steps via surface shortcuts rather than causal reasoning. The pipeline decouples error synthesis into two stages: first, a frontier model reviews the seed's context up to step $t-1$, the overarching task, and the target error mode to identify a plausible confusion point or broken invariant, synthesizing an adaptive steering prompt; second, this steering prompt is patched into the base agent model's internal prompt call at step $t$. The base agent model itself generates the corrupted action $\tilde{a}_t$ from its native context. Consequently, the faulty action preserves the agent's characteristic code structure, variable naming, and conversational style, yielding an authentic on-policy perturbation.

**3. Comprehensive 18-mode taxonomy with multi-stage verification: spanning full agent breakdowns**
Grounding in naturally occurring agent breakdowns, the taxonomy categorizes failures into 6 operational families comprising 18 fine-grained modes: Perception (visual misidentification, grounding error), Reasoning (hallucination, reasoning error, calculation error, task misunderstanding), Planning (ineffective planning, goal drift), Action (tool parameter error, hallucinated tool, output format error, premature termination, looping behavior), Verification (context loss, inadequate verification), and Coordination (delegation and orchestration error, communication failure, over-reliance). All post-injection rollouts must terminate in genuine task failure under official benchmark evaluators. Surviving traces undergo filtering to discard instances where the injection prompt is referenced in actions or where the reference answer was already salient prior to step $t$, securing 12,326 golden diagnostic items.

## Key Experimental Results

### Main Results
Evaluated under the All-at-Once protocol across 10 frontier closed-source and open-weight LLMs, tracking responsible agent accuracy (Agent, MAS only), exact-match decisive step localization (Step), failure-mode macro-F1 (Error), and simultaneous Joint accuracy:

| Model Type | Evaluated Model | Text Step (%) | Text Error (F1) | Text Joint (%) | Image Step (%) | Image Error (F1) | Image Joint (%) | Video Step (%) | Video Error (F1) | Video Joint (%) |
|---|---|---|---|---|---|---|---|---|---|---|
| Closed-source | GPT-5.4 | 72.3 | 15.3 | 21.3 | 65.2 | 26.5 | 30.2 | 60.5 | 33.8 | 21.6 |
| Closed-source | Claude Sonnet 4.6 | 69.8 | 19.1 | 22.4 | 63.8 | 29.5 | 29.6 | 64.4 | 37.4 | 26.4 |
| Closed-source | Gemini 3 Flash | 71.2 | 16.2 | 17.3 | 63.9 | 26.0 | 29.6 | 59.8 | 40.0 | 23.0 |
| Closed-source | Grok 4.1 | 65.9 | 18.6 | 19.9 | 60.5 | 21.4 | 26.4 | 53.4 | 36.7 | 23.8 |
| Open-weight | gpt-oss-120b | 63.9 | 10.8 | 16.2 | — | — | — | — | — | — |
| Open-weight | GLM-5 | 71.1 | 22.2 | 25.3 | — | — | — | — | — | — |
| Open-weight | DeepSeek-V4-Pro | 68.7 | 16.6 | 17.5 | — | — | — | — | — | — |
| Open-weight | Gemma 4 | 68.4 | 16.1 | 17.1 | 62.6 | 19.1 | 24.3 | 58.7 | 35.7 | 27.7 |
| Open-weight | Llama-4 Maverick | 66.7 | 20.6 | 16.5 | 54.9 | 20.6 | 19.0 | 59.5 | 36.4 | 30.4 |
| Open-weight | Qwen3.5-122B | 73.9 | 17.0 | 21.6 | 60.9 | 21.8 | 24.5 | 60.3 | 35.2 | 16.1 |

### Ablation Study
On a stratified representative ablation subset of 1,444 multimodal traces, comparing All-at-Once, Step-by-Step, and Binary-Search protocols:

| Model | All-at-Once Step (%) | All-at-Once Error (F1) | All-at-Once Joint (%) | Step-by-Step Step (%) | Step-by-Step Error (F1) | Step-by-Step Joint (%) | Binary-Search Step (%) | Binary-Search Error (F1) | Binary-Search Joint (%) |
|---|---|---|---|---|---|---|---|---|---|
| GPT-5.4 | 65.5 | 24.9 | 25.0 | 55.8 | 19.6 | 17.9 | 62.8 | 23.0 | 25.0 |
| Claude Sonnet 4.6 | 64.1 | 26.3 | 22.8 | 54.1 | 20.3 | 19.6 | 57.7 | 21.0 | 20.8 |
| Gemini 3 Flash | 63.9 | 26.5 | 21.3 | 54.0 | 22.5 | 19.1 | 59.7 | 22.2 | 21.0 |
| Grok 4.1 | 57.9 | 28.3 | 23.9 | 56.2 | 25.5 | 19.4 | 54.2 | 28.1 | 21.3 |
| GLM-5 (text-only) | 67.4 | 20.5 | 20.0 | 63.0 | 21.0 | 20.3 | 63.6 | 21.9 | 19.2 |
| Gemma 4 | 59.7 | 24.0 | 21.1 | 51.4 | 22.1 | 15.8 | 58.9 | 22.6 | 20.6 |
| Llama-4 Maverick | 61.0 | 25.1 | 21.1 | 51.1 | 17.9 | 15.3 | 53.1 | 14.2 | 14.1 |
| Qwen3.5-122B | 63.5 | 23.1 | 22.1 | 56.1 | 23.1 | 17.3 | 59.0 | 23.4 | 18.3 |

### Key Findings
- **Cross-modality divergence in localization vs. diagnosis**: Step localization is easiest on text traces (averaging 69% accuracy) but degrades on image and video tasks (dropping below 60%); conversely, failure mode classification F1 increases from 17% on text to 37% on video. Multimodal observations provide distinctive behavioral signals for why an agent failed, whereas long interleaved video steps introduce severe temporal noise for exact step localization.
- **Symptom absorption over root causes**: Confusion matrix analysis indicates that planning failures, verification omissions, and multi-agent coordination breakdowns are heavily mislabeled as reasoning errors (more than 50% on multimodal traces). Evaluators fixate on visible downstream symptoms at the failure point rather than tracing back the causal chain to the initiating strategic lapse.
- **Protocol dynamics and length sensitivity**: Traces exceeding 12K tokens suffer a sharp step accuracy decline (dropping to 50% from 94% on traces under 3K tokens). Step-by-Step evaluation suffers from systematic early-commitment bias, anchoring prematurely onto innocuous intermediate actions before observing the decisive failure.

## Highlights & Insights
- **Strict counterfactual causality via warm-start replay**: Bypassing the non-deterministic trajectory divergence that plagues end-to-end re-rollouts, the deterministic replay protocol guarantees that reverting the injected step recovers a verified successful execution, creating unimpeachable golden labels.
- **Dominant Pareto efficiency of All-at-Once protocol**: Presenting the full transcript dominates the cost-accuracy Pareto frontier across modalities, while open-weight models (Qwen3.5-122B, GLM-5) match or exceed frontier closed-source models at a fraction of the token cost.
- **Double-edged nature of ground truth guidance**: Supplying ground truth answers improves perception error diagnosis by providing an unambiguous visual reference, but paradoxically degrades reasoning error attribution by inducing judges to rely on outcome-matching shortcuts rather than inspecting execution processes.

## Limitations & Future Work
- **Single decisive error assumption**: In complex open-ended workflows, failures frequently stem from interacting chains of compounding minor lapses; expanding from single-step decisive points to multi-step causal graphs remains an open direction.
- **Extensibility of the 18-mode taxonomy**: The current categorization focuses on digital, web, and reasoning agents; extending the taxonomy to physical robotics dynamics and emergent organizational behaviors in large societies of minds will be necessary.
- **Closing the loop with self-evolution**: A key next step is feeding Who&When Pro fine-grained step and mode annotations into process reward models (PRM) to benchmark whether attribution feedback directly improves test-time self-correction and trajectory fine-tuning.

## Related Work & Insights
- **vs Who&When (Zhang et al., 2025)**: Established the original "who and when" formulation on 184 text-only multi-agent traces; Who&When Pro scales to 12,326 traces across text, image, and video modalities, unifying single-agent and multi-agent regimes.
- **vs AEGIS (Kong et al., 2026) & AgenTracer (Zhang et al., 2026)**: Prior automated injection pipelines rolled out trajectories from scratch, suffering from pre-injection drift; Who&When Pro introduces deterministic cache-backed warm-start replay to produce golden counterfactual labels by construction.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant deterministic warm-start replay and on-policy injection resolving the fundamental tension between label fidelity and scale in agent benchmarking.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 10 frontier LLMs, 3 attribution protocols, 26 source benchmarks, and 15 agent frameworks.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear conceptual definitions, rigorous mathematical framing of decisive errors, and illuminating qualitative case analyses.
- Value: ⭐⭐⭐⭐⭐ Provides foundational benchmarks and empirical insights essential for agent debugging, process supervision, and self-improving agentic systems.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICML 2026\] Preregistration for Experiments with AI Agents](../../ICML2026/llm_nlp/preregistration_for_experiments_with_ai_agents.md)
- [\[NeurIPS 2026\] When Attention Closes: How LLMs Lose the Thread in Multi-Turn Interaction](when_attention_closes_how_llms_lose_the_thread_in_multi-turn_interaction.md)
- [\[ACL 2026\] From Fallback to Frontline: When Can LLMs be Superior Annotators of Human Perspectives?](../../ACL2026/llm_nlp/from_fallback_to_frontline_when_can_llms_be_superior_annotators_of_human_perspec.md)
- [\[NeurIPS 2026\] Evaluating Whether LLMs Can Reliably Connect the DOTs?](https://en.papernotes.org/NeurIPS2026/llm_nlp/evaluating_whether_llms_can_reliably_connect_the_dots/)
- [\[ICLR 2026\] Speculative Actions: A Lossless Framework for Faster AI Agents](../../ICLR2026/llm_nlp/speculative_actions_faster_ai_agents.md)

</div>

<!-- RELATED:END -->
