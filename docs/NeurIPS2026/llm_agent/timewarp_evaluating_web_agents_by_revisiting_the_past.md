---
title: >-
  [Paper Note] TIMEWARP: Evaluating Web Agents by Revisiting the Past
description: >-
  [NeurIPS 2026][LLM Agent][Web Agent] Introduces TIMEWARP, a multi-version historical benchmark to evaluate web agent robustness against evolving web interfaces, and TIMETRAJ with full-response behavior cloning.
tags:
  - NeurIPS 2026
  - LLM Agent
  - Web Agent
  - Temporal Robustness
  - Benchmark
date: 2026-12-01
content_hash: 2603049490000000
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/timewarp_evaluating_web_agents_by_revisiting_the_past/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/timewarp_evaluating_web_agents_by_revisiting_the_past/) for clean math rendering, diagrams, and cross-venue search.

# TIMEWARP: Evaluating Web Agents by Revisiting the Past

**Conference**: NeurIPS 2026  
**arXiv**: [2603.04949](https://arxiv.org/abs/2603.04949)  
**Code**: [https://timewarp-web.github.io](https://timewarp-web.github.io)  
**Area**: LLM Agent  
**Keywords**: Web Agent, Temporal Robustness, Benchmark, Plan Distillation, Behavior Cloning  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/timewarp_evaluating_web_agents_by_revisiting_the_past/](https://en.papernotes.org/NeurIPS2026/llm_agent/timewarp_evaluating_web_agents_by_revisiting_the_past/)  

## TL;DR
TIMEWARP introduces a multi-version web benchmark spanning distinct historical eras of the internet to evaluate the temporal robustness of web agents, coupled with TIMETRAJ plan distillation and full-response behavior cloning that significantly boosts cross-version generalization.

## Background & Motivation
As web agents powered by large language models (LLMs) and vision-language models (VLMs) rapidly close the performance gap with humans on static benchmarks, fine-tuning open-source models via behavior cloning (BC) and reinforcement learning (RL) has become the dominant paradigm. However, existing benchmarks predominantly rely on either static simulated environments (such as WebArena and WebShop) or the uncontrolled live internet (such as WebVoyager). Static containerized environments fail to capture the dynamic, evolving nature of real-world websites where layout structures, frontend standards, and interaction paradigms continuously change. Conversely, benchmarking directly on the live web suffers from slow and non-deterministic real-world shifts, irreproducible content updates, and aggressive anti-bot rate limits.

The core tension lies in the fact that agents fine-tuned on today's frontend interfaces often exhibit extreme brittleness when deployed on tomorrow's redesigned web. Websites undergo structural overhauls—evolving from early HTML 4.01 table layouts with search bars placed at the bottom into modern HTML5 responsive single-page applications with icon-gated searches, autocomplete dropdowns, and dynamic pop-up advertisements. Furthermore, standard expert trajectory annotation is strictly tied to low-level browser actions on a specific DOM version; once a site updates, prior interaction trajectories become completely obsolete, making human re-annotation across multiple evolving versions prohibitively expensive.

This paper tackles the challenge by observing that while low-level browser actions depend on specific frontend implementations, high-level user execution plans (such as "search entity → locate relevant section → aggregate records across pages") are inherently invariant across temporal versions. **Core idea: construct TIMEWARP, a controlled multi-version benchmark spanning distinct web design eras, and introduce TIMETRAJ, a human-in-the-loop plan distillation framework where humans refine checkpoint-based abstract plans once on a single version, enabling an automated teacher agent to roll out full-response trajectories across all versions to train temporally robust agents via TIMEWARP-BC.**

## Method

### Overall Architecture
The proposed ecosystem establishes a closed-loop framework for evaluating and training web agents against web interface shifts. The pipeline consists of three core stages: First, lightweight containerized environments (Wiki, News, Shop) are engineered with shared Flask backends and decoupled frontends recreating six distinct web design eras (v1 to v6), tested against 231 version-invariant human-annotated complex goals (1,386 total task instances). Second, the TIMETRAJ pipeline distills high-level execution plans—drafted by a planner and refined with checkpoints by human annotators on a single reference version—into low-level multi-version rollouts using a teacher agent. Third, the TIMEWARP-BC algorithm fine-tunes student agents on complete response tuples containing actions alongside cognitive reasoning, planning, and memory tokens.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Task Goals & Outcomes<br/>(Dgoal: g, a)"] --> B["Human-in-the-Loop Plan Distillation<br/>(Single-version checkpoint plan p*)"]
    B --> C["Cross-Version Teacher Rollouts<br/>(Teacher agent executes across v1-v6)"]
    C --> D["Deterministic Verifier Filtering<br/>(99.1% coverage with exact/regex/list rules)"]
    D --> E["Full-Response Behavior Cloning<br/>(action + think + plan + memory tokens)"]
    E --> F["Temporally Robust Agent<br/>(Generalizes to unseen past and future eras)"]
```

### Key Designs

**1. Multi-Era Containerized Environments: Decoupling Static Backends from Evolving Frontends**

Traditional containerized environments like WebArena require massive disk footprints (e.g., 89 GB for Wikipedia alone, which would demand ~0.5 TB across six versions) and resist modular extensions. TIMEWARP resolves this by hosting lightweight Python Flask backends with in-memory caching and indexed data stores (Wiki/News MediaWiki dumps achieve ~50ms response latency; Shop employs Lucene/Pyserini over 1.18 million products with <100ms latency), while serving six interchangeable frontend versions {v1, ..., v6}. Versions v1 and v2 reproduce early web eras (e.g., Wikipedia 2001 with bottom-anchored search boxes, no table of contents, and HTML 4.01 Transitional layouts); v3 and v4 capture intermediate transitional designs (structured top navigation and sectioned tables); v5 reflects modern web complexities (responsive layouts, icon-based search triggers, autocomplete suggestions, and clutter like pop-up ads); and v6 provides a clean minimal baseline. Holding underlying database records and task goals fixed ensures that agent performance shifts are attributable purely to frontend and workflow drift.

**2. TIMETRAJ Plan Distillation: Reusable Abstract Plans for Scalable Trajectory Collection**

Because low-level interaction sequences fail across changing DOM trees, TIMETRAJ abstracts human involvement to the planning level. Given a task goal $g$ and desired outcome $a$, a planner module $\Pi_{\text{plan}}$ generates a draft execution plan $\hat{p}$. Human annotators interact with only a **single reference version** to refine $\hat{p}$ into a version-invariant plan $p^*$ equipped with task execution checkpoints (taking only 27 seconds per goal on average compared to 1 minute 57 seconds for manual trajectory logging). A high-capacity teacher agent $\Pi_{\text{T}}$ (powered by GPT-5) then executes $p^*$ across all six versions to generate version-specific low-level rollouts. This hybrid approach achieved an empirical rollout success rate of 98.57% (757/768), preventing trajectory filtering bottlenecks and cascading version sampling biases.

**3. Action and Non-Action Four-Tuple Response: Overcoming Misalignment and Multi-Turn Amnesia**

During trajectory rollouts, the teacher agent produces not only raw browser actions $a_t$ but also chain-of-thought reasoning $c_t$, explicit multi-step plans $p_t$, and persistent memory tokens $m_t$. The agent's full response is formulated as a 4-tuple:
$$y_t = \langle a_t, c_t, p_t, m_t \rangle$$
Here, $c_t$ grounds observations into intermediate deductions, $p_t$ tracks step-by-step progress through sub-goals, and $m_t$ retains cross-page entities and intermediate results (such as extracted titles, numerical thresholds, or purchase confirmation codes). Explicitly supervising these non-action tokens resolves the pervasive "action misalignment" failure mode where agents reason correctly in thought but emit contradictory action strings.

**4. TIMEWARP-BC: Supervising Full Cognitive Trajectories for Cross-Era Generalization**

Standard behavior cloning minimizes negative log-likelihood solely on action tokens, ignoring the reasoning context required for long-horizon web navigation. TIMEWARP-BC optimizes the student policy $\pi_\theta$ over the entire response sequence $y_t$ conditioned on the history $h_t$:
$$\mathcal{L}_{\text{TW-BC}}(\theta) = -\mathbb{E}_{(h, y) \sim \mathcal{D}_\tau} \left[ \log \pi_\theta(y \mid h) \right]$$
By training on actions, thoughts, plans, and memories jointly, the model internalizes procedural self-correction and memory retention. Theoretical analysis formally verified in Lean 4 demonstrates via Hoeffding bounds that training across $k$ distinct versions contracts both the within-version estimation error and the across-version discrepancy bound, ensuring bounded generalization risk on held-out target versions.

### A Worked Example
Consider a multi-article information retrieval task in the Wiki environment: *"List all articles from the 'Related Pages' sections of the Biophysics and Biochemistry pages."*
1. **Planning Stage (TIMETRAJ)**: The human-refined plan $p^*$ specifies: (1) Type "Biophysics" in the search box and press Enter; (2) Scroll to the "Related Pages" section and record the entries; (3) Type "Biochemistry" in the search box and press Enter; (4) Scroll to the "Related Pages" section and record the entries; (5) Combine both lists and message the user.
2. **Cross-Version Execution**:
    - On **Wiki v1 (2001)**: The search bar is hidden at the bottom of a long, unstructured document without a table of contents. The agent must scroll through the document body to find input bid `161`, submit the search, and manually scroll down to locate the raw text section.
    - On **Wiki v5 (2025)**: The search bar is at the top with a dynamic dropdown, and the page features a floating table of contents. The agent navigates directly by clicking section anchors.
3. **Step 2 Agent State**:
    - `<think>`: We are on the Biophysics page and have noted its related pages. Next, search for Biochemistry using the search box, read its related pages, and send the combined list.
    - `<plan>`: 1. Search Biochemistry; 2. Read Related Pages; 3. Send combined list.
    - `<step>`: 2
    - `<memory>`: Biophysics related pages recorded: Bionics, Computational biology, Database of Molecular Motions, Nanotechnology.
    - `<action>`: `fill('161', 'Biochemistry', False)`

## Key Experimental Results

### Main Results
The benchmark evaluates open-source models across zero-shot (ZS) observation modalities and various behavior cloning strategies. $\Delta_v$ indicates the difference between the best and worst version performance (lower values indicate higher robustness).

| Model | Setting / Modality | Wiki | News | Shop | Multi | v1 | v2 | v3 | v4 | v5 | v6 | $\Delta_v \downarrow$ | Overall |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Human Baseline | - | 100 | 95.4 | 96.3 | 95.6 | 97.1 | 97.1 | 97.1 | 97.1 | 97.1 | 97.1 | **0.0** | 97.1 |
| Qwen-3 VL 8B | ZS (HTML) | 20.8 | 33.6 | 20.8 | 24.4 | 27.8 | 23.3 | 22.6 | 24.6 | 20.4 | 27.2 | 7.4 | 24.3 |
| Qwen-3 VL 8B | ZS (AXT) | 19.0 | 32.8 | 18.1 | 24.9 | 20.7 | 22.0 | 24.6 | 27.5 | 19.4 | 23.9 | 8.1 | 23.0 |
| Qwen-3 VL 8B | ZS (Set-of-Marks) | 6.8 | 16.4 | 15.2 | 10.6 | 2.6 | 4.5 | 7.8 | 21.4 | 14.2 | 21.0 | 18.8 | 11.9 |
| Qwen-3 VL 8B | ZS (Screenshot) | 0.7 | 1.8 | 0.2 | 0.0 | 1.3 | 0.6 | 0.6 | 0.6 | 0.3 | 0.3 | 1.0 | 0.6 |
| Gemma-3 12B | ZS (AXT) | 15.4 | 27.8 | 13.2 | 19.1 | 19.7 | 15.2 | 19.1 | 18.8 | 15.8 | 21.7 | 6.5 | 18.3 |
| Gemma-3 12B | ZS (Set-of-Marks) | 9.9 | 15.4 | 11.7 | 7.2 | 7.4 | 9.1 | 10.3 | 14.8 | 9.7 | 14.5 | 7.4 | 11.0 |
| Llama-3.1 8B | ZS (AXT) | 2.3 | 0.0 | 0.0 | 0.0 | 0.4 | 0.8 | 0.4 | 1.0 | 0.8 | 0.8 | 0.6 | 0.7 |
| Llama-3.1 8B | T (BCv6 single-ver) | 0.5 | 9.9 | 3.7 | 0.2 | 2.6 | 4.5 | 2.3 | 3.9 | 0.0 | 6.5 | 6.5 | 3.3 |
| Llama-3.1 8B | T (TW full-response) | 12.7 | 42.9 | 24.3 | 34.0 | 28.8 | 28.8 | 27.2 | 27.5 | 22.0 | 27.5 | 6.8 | **27.0** |
| Qwen-3 4B | ZS (AXT) | 20.3 | 25.3 | 18.1 | 18.6 | 22.0 | 18.4 | 19.4 | 20.7 | 18.8 | 23.0 | 4.5 | 20.4 |
| Qwen-3 4B | T (BCv6 single-ver) | 11.5 | 38.9 | 20.2 | 11.1 | 17.5 | 19.4 | 21.3 | 23.0 | 17.8 | 18.1 | 5.5 | 19.5 |
| Qwen-3 4B | T (BCv1:6 multi-ver) | 10.2 | 34.9 | 16.5 | 16.6 | 16.8 | 17.1 | 17.5 | 21.4 | 22.0 | 16.5 | 5.5 | 18.5 |
| Qwen-3 4B | T (BCTv1:6 thinking) | 14.2 | 36.6 | 25.5 | 38.4 | 23.0 | 27.2 | 25.3 | 25.5 | 30.4 | 32.7 | 9.7 | 27.4 |
| Qwen-3 4B | T (TW full-response) | 31.0 | 43.2 | 30.7 | 49.8 | 39.8 | 35.6 | 40.8 | 36.6 | 34.9 | 38.5 | 5.8 | **37.7** |

### Ablation Study
Ablation of training token combinations (Thinking T, Memory M, Planning P, alongside Action tokens) for Qwen-3 4B evaluated on the v6 environment:

| Config (T / M / P) | Wiki (%) | News (%) | Shop (%) | Multi (%) | Overall (%) | Note |
|---|---|---|---|---|---|---|
| $\times$ / $\times$ / $\times$ (Action only) | 16.1 | 42.4 | 17.3 | 21.7 | 23.3 | Conventional behavior cloning baseline |
| $\checkmark$ / $\times$ / $\times$ | 19.4 | 31.8 | 16.0 | 40.6 | 25.9 | Adding thinking tokens boosts multi-site tasks |
| $\times$ / $\checkmark$ / $\times$ | 18.3 | 40.9 | 11.1 | 36.2 | 25.2 | Adding memory tokens |
| $\times$ / $\times$ / $\checkmark$ | 17.2 | 45.5 | 25.9 | 34.8 | 29.5 | Adding planning tokens enhances e-commerce |
| $\checkmark$ / $\checkmark$ / $\times$ | 22.6 | 47.0 | 22.2 | 36.2 | 30.7 | Thinking + memory synergy |
| $\checkmark$ / $\times$ / $\checkmark$ | 25.8 | 39.4 | 18.5 | 50.7 | 32.4 | Thinking + planning synergy |
| $\times$ / $\checkmark$ / $\checkmark$ | 21.5 | 47.0 | 33.3 | 47.8 | 35.9 | Memory + planning synergy |
| $\checkmark$ / $\checkmark$ / $\checkmark$ (Full TW-BC) | **31.2** | **47.0** | **30.9** | **49.3** | **38.5** | Full four-tuple response fine-tuning (best) |

In held-out version experiments, training Qwen-3 4B exclusively on v1 showed steady degradation as test versions grew historically distant (v1: 23.0% → v2: 19.1% → v3: 16.5% → v4: 15.2% → v5: 9.7%), confirming that failure tracks the temporal distance of interface evolution. Multi-version training on v1:5 achieved 29.7% on the unseen v6 control.

### Key Findings
- **Visual Agents are Extremely Vulnerable to Web Drift**: Under Set-of-Marks (SoM), Qwen-3 VL 8B exhibits a massive version variance of $\Delta_v = 18.8\%$, compared to only $8.1\%$ under text-based Accessibility Tree (AXT) observations. Older layouts with atypical element placements disorient vision-based grounding models.
- **Action-Only Behavior Cloning Degrades Performance**: Fine-tuning Qwen-3 4B on action tokens alone dropped its success rate from 20.4% (zero-shot) to 19.5% (BCv6) and 18.5% (BCv1:6). Only the incorporation of cognitive non-action tokens (TIMEWARP-BC) pushed performance to 37.7%.
- **Flip Rate Quantifies Version Sensitivity**: 75.3% of tasks for zero-shot Qwen-3 4B flip between success and failure across versions on identical goals. TIMEWARP-BC suppresses this flip rate to 63.8%, demonstrating consistent execution.
- **LoRA Fails to Match Full Fine-Tuning**: Across adapter ranks $r \in \{4, 8, 16\}$, LoRA fine-tuning significantly underperformed full parameter fine-tuning, prematurely terminating tasks with incorrect outputs.

## Highlights & Insights
- **Abstracting Annotation from Actions to Plans**: TIMETRAJ decouples human effort from ephemeral DOM trees, showing that annotating high-level execution checkpoints once allows autonomous teachers to roll out robust trajectories across arbitrary frontend variants.
- **Unified Action & Cognitive Token Distillation**: Establishing that web agent behavior cloning requires full four-tuple responses (Action, Thinking, Planning, Memory) to bridge multi-step dependency gaps and eliminate action misalignment.
- **Temporal Generalization Formalization**: Grounding empirical multi-version robustness in statistical learning theory, proving that multi-version training contracts generalization error on unseen interface redesigns.

## Limitations & Future Work
- **Domain Scope**: Due to the substantial cost of authoring six fully functional frontend engines per domain, the benchmark currently covers three environments (Wiki, News, Shop), leaving infinite-scroll social media, collaborative document editors, and government portals for future expansion.
- **Proprietary Teacher Dependence**: TIMETRAJ utilizes GPT-5 for high-fidelity teacher rollouts; training open-source models to serve as autonomous cross-version teacher executors remains an open challenge.
- **Sparse Terminal Rewards**: Evaluations rely on sparse binary terminal rewards; integrating dense process-based verification rewards could further empower online reinforcement learning.

## Related Work & Insights
- **vs WebArena & REAL**: WebArena and REAL rely on monolithic Docker containers that lack temporal evolution and consume hundreds of gigabytes; TIMEWARP introduces decoupled multi-era frontends with a lightweight shared backend for reproducible temporal benchmarking.
- **vs WebVoyager & Mind2Web-Live**: Live-web benchmarks evaluate dynamic sites but cannot control temporal drift, guarantee ground truth stability, or prevent bot-blocking; TIMEWARP delivers controlled, longitudinal evaluation in a reproducible setting.
- **vs Standard BC & WebCoT**: Conventional BC experiences cognitive collapse on complex multi-turn web tasks; TIMEWARP-BC expands upon WebCoT's single-turn reasoning by supervising explicit multi-turn plans and persistent memory tokens.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering benchmark for evaluating temporal web evolution and introducing plan-level trajectory distillation.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Exhaustive cross-version evaluation, multi-modal comparisons, token ablations, and formal Lean 4 verification.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorously structured narrative with detailed mathematical grounding and extensive qualitative failure analysis.
- Value: ⭐⭐⭐⭐⭐ Essential foundation for developing durable, long-horizon web agents capable of surviving real-world internet redesigns.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] ST-WebAgentBench: A Benchmark for Evaluating Safety and Trustworthiness in Web Agents](../../ICLR2026/llm_agent/st-webagentbench_a_benchmark_for_evaluating_safety_and_trustworthiness_in_web_ag.md)
- [\[NeurIPS 2026\] Untrusted Content Masking for Web Agents with Security Guarantees](untrusted_content_masking_for_web_agents_with_security.md)
- [\[NeurIPS 2026\] CLIFT: Conformal Self-Verification for Web Agent Training and Test-Time Scaling](https://en.papernotes.org/NeurIPS2026/llm_agent/clift_conformal_self_verification_for_web_agent_training_and_test_time_scaling/)
- [\[NeurIPS 2026\] CI4A: Semantic Component Interfaces for Agents Empowering Web Automation](https://en.papernotes.org/NeurIPS2026/llm_agent/ci4a_semantic_component_interfaces_for_agents_empowering_web_automation/)
- [\[NeurIPS 2026\] LiveOption: Evaluating LLM Agents in Structured Option Trading with Nonlinear Payoffs](https://en.papernotes.org/NeurIPS2026/llm_agent/liveoption_evaluating_llm_agents_in_structured_option_trading_with_nonlinea/)

</div>

<!-- RELATED:END -->
