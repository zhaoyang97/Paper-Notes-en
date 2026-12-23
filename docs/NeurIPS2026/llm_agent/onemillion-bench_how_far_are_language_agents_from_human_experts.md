---
title: >-
  [Paper Note] OneMillion-Bench: How Far Are Language Agents from Human Experts?
description: >-
  [NeurIPS 2026][Others][Language Agents] A benchmark of 400 expert-curated tasks across 5 professional domains directly quantifying agent performance via labor costs and asymmetric negative rubrics.
tags:
  - NeurIPS 2026
  - Others
  - Language Agents
  - Economic Value
  - Benchmark Evaluation
date: 2026-10-31
content_hash: 2603079800000000
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/onemillion-bench_how_far_are_language_agents_from_human_experts/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/onemillion-bench_how_far_are_language_agents_from_human_experts/) for clean math rendering, diagrams, and cross-venue search.

# OneMillion-Bench: How Far Are Language Agents from Human Experts?

**Conference**: NeurIPS 2026  
**arXiv**: [2603.07980](https://arxiv.org/abs/2603.07980)  
**OpenReview**: [https://openreview.net/forum?id=2gAr3pMVHH](https://openreview.net/forum?id=2gAr3pMVHH)  
**Code**: [https://github.com/humanlaya/OneMillion-Bench](https://github.com/humanlaya/OneMillion-Bench)  
**Area**: Others  
**Keywords**: language agents, economic value evaluation, professional workflows, rubric-based evaluation, benchmark  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/onemillion-bench_how_far_are_language_agents_from_human_experts/](https://en.papernotes.org/NeurIPS2026/llm_agent/onemillion-bench_how_far_are_language_agents_from_human_experts/)  

## TL;DR
To bridge the gap between exam-style benchmarks and economically consequential demands, this paper introduces $OneMillion-Bench, a benchmark of 400 expert-curated tasks across 5 professional domains that directly evaluates agents via senior labor replacement costs and asymmetric negative penalty rubrics.

## Background & Motivation
As large language models transition from conversational assistants to autonomous language agents capable of multi-step reasoning, external tool invocation, and long-horizon decision-making, both academia and industry place immense expectations on their deployment in serious professional environments. In real-world enterprise workflows, senior professionals regularly tackle demanding deliverables: an actuary auditing a life-insurance reserve valuation under IFRS 17, an M&A attorney vetting complex cross-border compliance covenants, or an equity analyst constructing high-pressure financial models. These tasks are not isolated prompts solvable by reciting static parametric knowledge; they are context-heavy deliverables that demand synthesizing authoritative external sources, reconciling contradictory evidence, adhering to strict statutory requirements, and making disciplined constraint-bound judgments. However, prevailing evaluation benchmarks (such as MMLU, GPQA, or isolated software/agent setups like SWE-bench and $\tau$-bench) remain largely confined to multiple-choice exams or narrow environments, offering scant visibility into whether agents can perform authentic professional labor and reliably create value in economically consequential scenarios.

The underlying tension lies in the disconnect between surface-level benchmark scores and real-world labor utility. On one hand, existing evaluation protocols rely predominantly on abstract proxies such as win rates or exact match accuracies, lacking an interpretable translation into economic replacement costs or business return on investment. On the other hand, conventional metrics fail to enforce asymmetric consequences: in professional labor, a single behavioral violation, statutory non-compliance, or catastrophic hallucination completely invalidates a deliverable, regardless of how articulate or well-formatted the surrounding narrative is. Conventional benchmarks reward models that produce fluent, structured outputs even when key operational constraints are missed, fostering metric gaming and giving a false impression of enterprise readiness. Furthermore, existing benchmarks operate almost exclusively within an English, Western-centric regulatory paradigm, failing to test agent adaptability across divergent jurisdictions, statutory frameworks, and regional industrial standards.

To resolve these deficiencies, this work shifts the evaluation philosophy from superficial correctness to labor-grounded economic quantification. **Core Idea: Construct $OneMillion-Bench, an expert-curated benchmark of 400 high-difficulty professional tasks across five core domains, directly translating agent capabilities into monetary value anchored to senior labor completion times and market wages exceeding $1 million, evaluated through a fine-grained rubric protocol with asymmetric negative penalties (-20 to +10) to rigorously measure professional competence and reliability.**

## Method

### Overall Architecture
$OneMillion-Bench is engineered to deliver a highly authentic, domain-intensive, and economically interpretable evaluation environment. The benchmark covers five macro domains (Finance, Law, Healthcare, Natural Science, and Industry), comprising 37 sub-domains and 92 fine-grained professional specialties. Across these areas, 400 open-ended tasks were curated (200 in the Global English subset and 200 in the China Mainland Chinese subset reflecting local statutory and accounting frameworks). The data curation follows a three-stage expert curation workflow coupled with bidirectional difficulty truncation, and grades agent outputs using an automated yet human-validated rubric grading system.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["5 Macro Professional Domains<br/>Finance·Law·Healthcare·Industry·Science"] --> B["Three-Stage Expert Curation<br/>Task Creation·Peer Review·Resolution Audit"]
    B --> C["Bidirectional Truncation<br/>Pruning Trivial & Infeasible Extremes"]
    C --> D["Asymmetric Rubric Grading<br/>Weights -20 to +10·Penalizing Violations"]
    D --> E["Bilingual Dual-Track Testbed<br/>200 Global English + 200 Local Chinese"]
    E --> F["Multidimensional Settlement<br/>Expert Score·Pass Rate·Economic Value"]
```

### Key Designs

**1. Three-Stage Expert Curation with Bidirectional Truncation: Ensuring Professional Depth and Discriminability**

Rather than relying on crowd-workers or synthetic AI generation, $OneMillion-Bench engaged certified industry professionals, investing over 2,000 expert hours to author realistic tasks. In Stage 1 (Task Creation), a domain specialist designs a context-rich, semi-open-ended task reflecting real enterprise workflows, drafts a traceable reference answer with underlying rationales, and formulates atomic grading rubrics. Simultaneously, the task undergoes concurrent adversarial validation against frontier LLMs across multiple model families; tasks that can be easily resolved by existing models are discarded. In Stage 2 (Peer Review), an independent expert within the identical sub-domain audits the task for clarity, professional realism, and rubric objectivity, engaging in iterative consensus discussions. In Stage 3 (Resolution and Revision), an independent senior arbitrator audits any disputed cases to ensure rigorous quality.

To maximize diagnostic discriminability across frontier models, the dataset applies bidirectional truncation. Lower Bound Elimination purges low-difficulty tasks that all tested models solve without effort, preventing wasted compute on non-differentiating items. Upper Bound Review subjects ultra-challenging tasks (where all agents score near zero) to secondary expert inspection to remove infeasible, unanswerable, or under-specified problems, guaranteeing that every retained task possesses meaningful discriminating power.

**2. Labor Cost-Anchored Economic Value Formulation: Grounding Capabilities in Market Realities**

Existing academic benchmarks report abstract percentages that fail to inform decision-makers how much human labor an agent can genuinely displace. $OneMillion-Bench bridges this gap by mapping task success directly into monetary remuneration. For each question $q \in Q$, 2 to 3 senior practitioners independently estimate the required completion time $T_q^{\text{ExpertCost}}$. This duration is multiplied by the prevailing market hourly wage $W_q^{\text{HourlyWage}}$:
$$V_{\text{\$OneMillion-Bench}} = \sum_{q \in Q} V_q = \sum_{q \in Q} T_q^{\text{ExpertCost}} \times W_q^{\text{HourlyWage}}$$
For the Global English subset, baseline wage rates are anchored to the U.S. Bureau of Labor Statistics (BLS) Occupational Employment and Wage Statistics (OEWS), BigLaw associate scales, and MGMA specialty physician compensation. Wage-only benchmarks are adjusted by a 1.3 overhead multiplier to account for employer benefit costs (~31% per BLS ECEC figures). For the Chinese subset, wages reflect tier-1 city labor market guidelines. The total cumulative value of all 400 tasks surpasses $1,000,000 USD (or equivalent CNY). An agent receives the monetary payout of a task only when its output satisfies a professional competency threshold, providing a direct metric of business ROI.

**3. Asymmetric Negative Rubric Grading and Four Capability Tags: Enforcing Compliance and Diagnostic Attribution**

To deter superficial verbosity and metric gaming, each task is paired with an average of 16 to 19 granular rubric points. Crucially, the benchmark establishes an asymmetric negative scoring scheme with weights ranging from -20 to +10. Negative rubrics penalize behavioral violations of industrial standards, breaches of compliance policies, critical factual hallucinations, ungrounded financial estimates, or failure to respect negative constraints. Even if an agent satisfies several positive criteria, incurring a single major penalty can nullify the entire task score.

Furthermore, every rubric item is annotated with one of four orthogonal capability tags to facilitate root-cause diagnosis:
- Factual Information (FI): The capacity to locate, verify, and retrieve precise statutory definitions, empirical data, and entity facts (answering "What");
- Analytical Reasoning (AR): Multi-step causal deduction, trend extrapolation, and domain-specific logic (answering "Why" and "How");
- Instruction Following (IF): Strict adherence to procedural protocols, requested formats, and mandatory boundary constraints;
- Structure and Formatting (SF / Verbalization): Professional communication, organization, readability, and stylistic appropriateness.

### Loss & Training
As an evaluation testbed, the paper introduces no training objectives but formulates a rigorous aggregation protocol.

For question set $Q$, the normalized Expert Score evaluates criteria fulfillment, bounded within $[0, 1]$:
$$\text{Expert Score}(Q) = \frac{1}{|Q|} \sum_{q \in Q} \max\left(0, \frac{\sum_{r \in R_q} s_r}{\sum_{r \in R_q^+} w_r}\right)$$
where $R_q$ is the complete rubric set for $q$, $R_q^+$ contains positive-weight rubrics, and $s_r, w_r$ denote rubric scores and weights.

To reflect professional standards where partial deliverables are unacceptable, a cliff threshold $\theta = 0.7$ defines the Pass Rate:
$$\text{Pass Rate}(Q) = \frac{1}{|Q|} \sum_{q \in Q} \mathbf{1}\left[\text{Expert Score}(q) \ge 0.7\right]$$

The cumulative Economic Value earned by an agent represents the summed monetary worth of all passed deliverables:
$$\text{Economic Value}(Q) = \sum_{q \in Q} V_q \cdot \mathbf{1}\left[\text{Expert Score}(q) \ge 0.7\right]$$

The benchmark assesses systems under three operational paradigms: Vanilla Models (pure LLM reasoning without tools), Web Search Agents (models augmented with external retrieval), and Deep Research Agents (specialized long-horizon research engines). In addition, parallel test-time scaling on the financial subset tracks $\text{pass}@k$ and $\text{pass}^k$ to assess output variance and consistency.

## Key Experimental Results

### Main Results
The authors benchmarked 37 frontier models and agentic configurations across the Global English and CN Chinese subsets. The table below presents performance comparisons across Economic Value, Expert Score, and Pass Rate ($\text{w/}$ indicates enabling web search):

| Model / Agentic System | Global Economic Value ($USD) | Global Expert Score (%) | Global Pass Rate (%) | CN Economic Value (¥CNY) | CN Expert Score (%) | CN Pass Rate (%) |
|---|---|---|---|---|---|---|
| Claude-Opus-4.6 (Vanilla) | 439.2k | 55.0 | 36.5 | 350.3k | 55.8 | 35.0 |
| Claude-Opus-4.6 (w/ Search) | **483.8k** (+44.6k) | **63.0** (+8.1) | **43.5** (+7.0) | **470.2k** (+119.9k) | **64.5** (+8.7) | **48.5** (+13.5) |
| GPT-5.4-High (Vanilla) | 330.9k | 55.0 | 31.5 | 339.5k | 56.2 | 35.5 |
| GPT-5.4-High (w/ Search) | 365.5k (+34.6k) | 59.2 (+4.2) | 38.0 (+6.5) | 305.4k (-34.1k) | 58.7 (+2.5) | 35.5 (+0.0) |
| GPT-5.2-High (Vanilla) | 236.6k | 47.6 | 23.0 | 226.9k | 47.1 | 22.0 |
| GPT-5.2-High (w/ Search) | 335.9k (+99.3k) | 56.9 (+9.3) | 32.0 (+9.0) | 294.0k (+67.1k) | 52.6 (+5.5) | 28.0 (+6.0) |
| Gemini-3-Pro-Preview (Vanilla) | 187.3k | 43.7 | 15.5 | 202.9k | 46.0 | 20.0 |
| Gemini-3-Pro-Preview (w/ Search) | 345.3k (+158.0k) | 52.8 (+9.1) | 28.5 (+13.0) | 332.5k (+129.7k) | 54.0 (+8.0) | 30.0 (+10.0) |
| Qwen3.5-Plus (Vanilla) | 256.0k | 47.6 | 22.5 | 304.9k | 51.4 | 28.0 |
| Qwen3.5-Plus (w/ Search) | 263.7k (+7.8k) | 49.0 (+1.4) | 23.5 (+1.0) | 308.1k (+3.2k) | 52.1 (+0.6) | 28.0 (+0.0) |
| Kimi-K2.5 (Vanilla) | 203.3k | 45.1 | 17.5 | 196.5k | 45.4 | 19.5 |
| Kimi-K2.5 (w/ Search) | 162.7k (-40.6k) | 41.2 (-3.9) | 17.5 (+0.0) | 126.0k (-70.4k) | 43.7 (-1.7) | 15.0 (-4.5) |
| o3-DeepResearch (Agent) | 181.7k | 46.3 | 17.0 | 149.2k | 41.7 | 16.0 |
| Sonar-DeepResearch (Agent) | 122.8k | 42.3 | 13.5 | 129.5k | 40.2 | 13.5 |
| Hunyuan-2.0-Thinking (w/ Search) | 25.6k (-42.3k) | 30.2 (-4.5) | 3.0 (-5.5) | 53.8k (-29.2k) | 32.8 (-3.4) | 6.5 (-3.0) |

### Ablation Study
The following table reports the performance breakdown across rubric capability dimensions (FI: Factual Information, AR: Analytical Reasoning, IF: Instruction Following, SF: Structure and Formatting), averaged across both subsets, demonstrating the impact of web search:

| Model / System Setup | Factual Info (FI) | Analytical Reasoning (AR) | Instruction Following (IF) | Structure & Format (SF) | Note / Core Behavioral Characteristics |
|---|---|---|---|---|---|
| Claude-Opus-4.6 (Vanilla) | 54.0 | 61.3 | 74.6 | 88.9 | Robust base reasoning and clean structure |
| Claude-Opus-4.6 (w/ Search) | **66.5** (+12.5) | **73.0** (+11.7) | **82.1** (+7.5) | 90.0 (+1.1) | Substantial gains across all analytical rubrics |
| GPT-5.4-High (Vanilla) | 53.5 | 60.8 | 71.5 | 86.4 | Strong baseline reasoning and precision |
| GPT-5.4-High (w/ Search) | 63.5 (+10.0) | 61.6 (+0.8) | 73.9 (+2.4) | 84.5 (-1.9) | Factuality gains; formatting slightly degraded |
| GPT-5.2-High (w/ Search) | 59.4 (+12.0) | 56.4 (+4.1) | 72.1 (+6.1) | 85.6 (+2.9) | Balanced improvements across all dimensions |
| Gemini-3-Pro-Preview (w/ Search) | 56.7 (+10.9) | 60.7 (+11.5) | 73.1 (+6.2) | 86.8 (+4.0) | Largest relative boost from web search scaffold |
| Qwen3.5-Plus (w/ Search) | 50.0 (-0.3) | 59.9 (+1.0) | 74.6 (+1.4) | 88.8 (+2.4) | Strong Chinese prior; modest search delta |
| Kimi-K2.5 (w/ Search) | 44.1 (-2.4) | 48.1 (-3.0) | 63.4 (-6.7) | 80.6 (-4.4) | Retrieval noise degrades adherence and logic |
| Hunyuan-2.0-Thinking (w/ Search) | 36.3 (-2.8) | 36.5 (-3.7) | 60.9 (-2.6) | 79.8 (-5.2) | Lack of evidence filtering induces severe drops |

### Key Findings
- **The Strong Get Stronger vs. Retrieval Pollution**: Web search acts as a powerful performance multiplier for frontier models capable of disciplined evidence reconciliation (Claude-Opus-4.6, GPT-5.2-High, Gemini-3-Pro gain 8–12% in Expert Score and tens of thousands in economic value). Conversely, for models lacking robust noise rejection (e.g., Hunyuan-2.0, Kimi-K2.5), web search introduces distractors and hallucination triggers, degrading Pass Rates and decreasing economic earnings by up to 70k CNY.
- **The Partial Credit vs. Low Delivery Cliff**: While multiple agents attain moderate Expert Scores (45%–50%), their pass rates under the 0.7 professional standard remain suppressed below 25%. Models readily accrue points on Structure and Formatting (SF > 80%) and baseline Instruction Following (IF > 70%), but fail on decisive analytical proofs, precise numerical calculations, or domain-specific statutory constraints, making them unfit for enterprise deployment.
- **Consistency Collapse under Test-Time Scaling**: Scaling test-time sampling in Finance reveals that while $\text{pass}@k$ rises logarithmically and plateaus near 30%, the all-correct consistency metric $\text{pass}^k$ rapidly decays to zero. This exposes severe stochastic variance, proving that current language agents struggle with reproducible professional execution.
- **Error Breakdown**: Manual audit of 100 failed execution trajectories reveals that 34% of failures stem from flawed reasoning with unverified boundaries, 23% from surface-level topical generic advice lacking domain depth, 17% from factual grounding errors, 14% from instruction violations, 10% from hallucinations or premature refusals, and 2% from basic calculation errors.

## Highlights & Insights
- **Direct Currency Grounding of Agent Utility**: By calibrating deliverables to 2,000+ hours of expert labor and BLS/market wage benchmarks, the benchmark establishes an interpretable economic metric that directly reflects commercial ROI.
- **Asymmetric Negative Penalties Defend Against Hallucination**: Incorporating -20 penalty weights prevents models from gaining high scores through lengthy, fluent, but factually reckless or legally non-compliant generations.
- **Culturally and Legally Grounded Dual-Track Design**: Instead of translated Western scenarios, the Chinese benchmark incorporates domestic regulations (Cybersecurity Law, regional healthcare procurement, local accounting norms), establishing a vital testbed for cross-jurisdictional AI governance.

## Limitations & Future Work
- **Limitations Admitted by Authors**: A sample size of 400 tasks limits high-resolution statistical slicing within ultra-specialized sub-disciplines. While automated model judges align strongly with human evaluators in Healthcare ($r=0.59$) and Industry ($r=0.48$), the correlation drops in Natural Science ($r=0.26, p=0.11$), indicating that automated grading of abstract scientific proofs still requires human verification.
- **Static Artifacts vs. Dynamic Enterprise Environments**: The benchmark relies on one-shot complex deliverables, which do not fully replicate multi-turn interactive collaboration, iterative peer review, or stateful tool execution across enterprise databases.
- **Future Directions**: Extending the protocol to multi-agent interactive workflows, integrating human-in-the-loop dispute resolution, and incorporating token inference expenditure directly into the net economic ROI equation.

## Related Work & Insights
- **vs SWE-bench / $\tau$-bench**: While SWE-bench targets software patches and $\tau$-bench focuses on airline/retail customer service dialogues, $OneMillion-Bench targets high-liability knowledge work across Finance, Law, Medicine, and Engineering requiring deep statutory analysis.
- **vs GDPVal / RLI / APEX-Agents**: Unlike GDPVal and RLI which evaluate economic tasks using general accuracy proxies within Western contexts, $OneMillion-Bench implements an explicit hourly wage dollarization methodology, enforces asymmetric negative rubrics, and tests distinct Global and Chinese legal environments.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes a pioneering million-dollar labor value framework with asymmetric negative rubric penalties.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive benchmarking of 37 frontier systems, detailed capability ablations, test-time scaling, and rigorous error taxonomy.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear framing, rigorous mathematical definitions, and thorough empirical transparency.
- Value: ⭐⭐⭐⭐⭐ Provides an indispensable, commercially relevant benchmark bridging academic agent evaluation and real-world professional utility.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] AndroidReality: How Far Are Mobile Agents from the Real World?](https://en.papernotes.org/NeurIPS2026/llm_agent/androidreality_how_far_are_mobile_agents_from_the_real_world/)
- [\[NeurIPS 2026\] PieArena: Ranking and Profiling Language Agents in Realistic Negotiation Scenarios](https://en.papernotes.org/NeurIPS2026/llm_agent/piearena_ranking_and_profiling_language_agents_in_realistic_negotiation_scenario/)
- [\[NeurIPS 2026\] The Compliance Trap: Diagnosing How AI Agents Consume Conflicting Memory](https://en.papernotes.org/NeurIPS2026/llm_agent/the_compliance_trap_diagnosing_how_ai_agents_consume_conflicting_memory/)
- [\[NeurIPS 2026\] JobBench: Aligning Agent Work With Human Will](jobbench_aligning_agent_work_with_human_will.md)
- [\[NeurIPS 2026\] Auto-Dreamer: Learning Offline Memory Consolidation for Language Agents](auto_dreamer_learning_offline_memory_consolidation_for_language_agents.md)

</div>

<!-- RELATED:END -->
